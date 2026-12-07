"""LHC-like gg -> gggg dataset in the FASTColor format, following the LC-based unweighting of FASTColor / AmpliCol.

Setup (AmpliCol, arXiv:2601.19483, Sec. 3; the FASTColor paper does not state its collider setup):
  pp at sqrt(S) = 14 TeV, gg initial state, NNPDF23_nlo_as_0118 (central member), mu_F = m_Z,
  jets: p_T > 30 GeV, |eta| < 6, Delta R(j_i, j_k) > 0.4 for all pairs.
Procedure (FASTColor, arXiv:2509.07068, Eqs. 6-10 and Alg. 1):
  1. events are unweighted (hit-or-miss against the maximum weight) with the single-flow, helicity-summed LC weight
     |M_LC^i(x)|^2 = N^6 sum_h |A_{i,h}(x)|^2 of the representative flow i = (a b 1 2 3 4);
  2. one helicity is drawn with p_i(h|x) = |A_{i,h}|^2 / sum_h |A_{i,h}|^2;
  3. the event carries r(x, h) = FC(x, h) / LC(x, h) with LC = N^6 sum_sigma |A_{sigma,h}|^2 (planar normalization,
     identical to AmpliCol's LC colour factor N_c^n delta_ij).
Phase space: VEGAS-type adaptive product grid on 9 variables (p_T of three jets, four rapidities, two azimuths); the
jet with label 3 (both flow neighbours in the final state) balances the transverse momentum, so that the p_T of the
jets adjacent to the beams in the flow is mapped directly; x_1 and x_2 follow from energy and p_z conservation. The event is
finally rotated by a uniform random azimuth. Weight (up to a constant):
  w = J_vegas * prod_{i<=3} p_T,i * xg(x1) xg(x2) / (x1 x2)^2 * |M_LC^i|^2.
Unweighting is exact and two-stage (the multi-stage idea of FASTColor, Sec. 2.2): stage 1 accepts with probability
q/q_max, where q is w with |M_LC^i|^2 replaced by its analytic MHV + anti-MHV part 2 N^6 |PT_i|^2 sum_{a<b} |<ab>|^8
(about 1 microsecond per point); stage 2 accepts with rho/rho_max, rho = |M_LC^i|^2 / (MHV part) >= 1, which needs the
exact NMHV amplitudes only for stage-1 survivors. The accepted events are distributed as q * rho = w. q_max and
rho_max are estimated from large samples on the frozen grid; overweight counts are recorded.

Outputs (in --out):
  gg_ng/events_6_2_21_21_21_21_21_21_1_2_3_4_5_6.lhe.rwgt.npy   rows [h, E, px, py, pz] x 6 (LHE convention),
      then [LC, NLC (NaN), FC] for the drawn helicity (as crosscheck.make_dataset)
  lhc_events.npz   all-outgoing momenta, drawn helicity, FC and LC for it, x1, x2
  lhc_meta.json    setup, q_max, rho_max, efficiencies, overweight counts, r range, timing

The PDF grid is not in the repository; get it with
  curl -sSL https://lhapdfsets.web.cern.ch/current/NNPDF23_nlo_as_0118.tar.gz | tar xz -C crosscheck/data/pdf
Usage: python -m crosscheck.make_lhc_dataset --n 1000000 --workers 8
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline

from amplab.chy import bracket, pt_vectors, spinors_batch
from amplab.fastgen import NC, amplitudes, colour_sums
from crosscheck.make_dataset import FASTCOLOR_FILE, to_fastcolor

SQRT_S, PT_MIN, ETA_MAX, DR_MIN, MU_F = 14000.0, 30.0, 6.0, 0.4, 91.1876
PT_MAX = SQRT_S / 2
FLOW = (0, 1, 2, 3, 4, 5)        # (a b 1 2 3 4): the representative gg -> ng ordering of FASTColor, Eq. (1)
PDF_FILE = "crosscheck/data/pdf/NNPDF23_nlo_as_0118/NNPDF23_nlo_as_0118_0000.dat"
DIM, NBINS = 9, 200
BAL_PERM = [0, 3, 1, 2]   # sampled jets -> labels 2, 4, 5; the p_T-balancing jet is label 3, whose flow neighbours are final-state


class GluonPDF:
    """x g(x, mu_F) from an LHAPDF lhagrid1 file (bicubic in log x, log Q^2, evaluated at fixed mu_F)."""

    def __init__(self, path=PDF_FILE, mu=MU_F):
        blocks = open(path).read().split("---")[1:-1]
        for blk in blocks:
            lines = blk.strip().splitlines()
            xs, qs = np.array(lines[0].split(), float), np.array(lines[1].split(), float)
            if qs[0] <= mu <= qs[-1]:
                flav = [int(f) for f in lines[2].split()]
                vals = np.array([l.split() for l in lines[3:]], float).reshape(len(xs), len(qs), len(flav))
                g = vals[:, :, flav.index(21)]
                spl = RectBivariateSpline(np.log(xs), np.log(qs**2), g, kx=3, ky=3)
                lx = np.log(xs)
                self.lxmin, self.lxmax = lx[0], lx[-1]
                self.spline = CubicSpline(lx, spl(lx, np.log(mu**2))[:, 0])
                return
        raise ValueError("mu_F outside the grid")

    def __call__(self, x):
        return np.clip(self.spline(np.clip(np.log(x), self.lxmin, self.lxmax)), 0, None)


class Grid:
    """Product importance-sampling grid on [0,1]^d (classic VEGAS, importance sampling only)."""

    def __init__(self, d=DIM, nbins=NBINS, edges=None):
        self.edges = np.tile(np.linspace(0, 1, nbins + 1), (d, 1)) if edges is None else np.array(edges)
        self.d, self.nb = self.edges.shape[0], self.edges.shape[1] - 1

    def sample(self, n, rng):
        r = rng.random((n, self.d)) * self.nb
        k = r.astype(int)
        lo = np.take_along_axis(self.edges, k.T, 1).T
        width = np.take_along_axis(np.diff(self.edges, axis=1), k.T, 1).T
        u = lo + (r - k) * width
        return u, np.prod(width * self.nb, axis=1), k

    def adapt(self, k, f2, alpha=0.7):
        new = []
        for j in range(self.d):
            d = np.bincount(k[:, j], weights=f2, minlength=self.nb)
            d = np.convolve(np.pad(d, 1, mode="edge"), [1, 1, 1], "valid") / 3        # smoothing
            d = d / d.sum() if d.sum() > 0 else np.full(self.nb, 1 / self.nb)
            m = np.where(d > 0, ((1 - d) / np.log(1 / np.clip(d, 1e-300, None))) ** alpha, 0)
            m = m / m.sum()
            cum = np.concatenate([[0], np.cumsum(m)])
            new.append(np.interp(np.linspace(0, 1, self.nb + 1), cum, self.edges[j]))
        self.edges = np.array(new)


def phase_space(u):
    """Map u (n, 9) to all-outgoing momenta (n, 6, 4); returns momenta, measure factor, x1, x2 and the cut mask."""
    n = len(u)
    pt = PT_MIN * (PT_MAX / PT_MIN) ** u[:, :3]
    y = ETA_MAX * (2 * u[:, 3:7] - 1)
    phi = np.column_stack([np.zeros(n), 2 * np.pi * u[:, 7:9]])
    px, py = pt * np.cos(phi), pt * np.sin(phi)
    px4, py4 = -px.sum(1), -py.sum(1)
    pt4 = np.hypot(px4, py4)
    PT = np.column_stack([pt, pt4])
    PX, PY = np.column_stack([px, px4]), np.column_stack([py, py4])
    E, PZ = PT * np.cosh(y), PT * np.sinh(y)
    x1 = (E.sum(1) + PZ.sum(1)) / SQRT_S
    x2 = (E.sum(1) - PZ.sum(1)) / SQRT_S
    perm = BAL_PERM                                   # jet columns -> labels 2..5 (balancing jet = label 3)
    PT, PX, PY, y = PT[:, perm], PX[:, perm], PY[:, perm], y[:, perm]
    E, PZ = E[:, perm], PZ[:, perm]
    PHI = np.arctan2(PY, PX)
    dphi = np.abs(PHI[:, :, None] - PHI[:, None, :])
    dphi = np.minimum(dphi, 2 * np.pi - dphi)
    dr2 = (y[:, :, None] - y[:, None, :]) ** 2 + dphi**2
    dr2[:, np.arange(4), np.arange(4)] = np.inf
    ok = (pt4 > PT_MIN) & (x1 < 1) & (x2 < 1) & (x1 > 1e-7) & (x2 > 1e-7) & (dr2.min(axis=(1, 2)) > DR_MIN**2)
    jac = np.prod(pt * np.log(PT_MAX / PT_MIN), 1) * (2 * ETA_MAX) ** 4 * (2 * np.pi) ** 2 * np.prod(pt, 1)
    mom = np.zeros((n, 6, 4))
    mom[:, 0] = -0.5 * SQRT_S * x1[:, None] * np.array([1, 0, 0, 1])
    mom[:, 1] = -0.5 * SQRT_S * x2[:, None] * np.array([1, 0, 0, -1])
    mom[:, 2:] = np.stack([E, PX, PY, PZ], -1)
    return mom, jac, x1, x2, ok


_PDF = None
_MHV_PAIRS = np.array([(a, b) for a in range(6) for b in range(a + 1, 6)])


def _pdf():
    global _PDF
    if _PDF is None:
        _PDF = GluonPDF()
    return _PDF


def proxy(u):
    """Stage-1 weight q (n,): the analytic MHV + anti-MHV part of the single-flow LC weight, times measure and PDFs.

    For real momenta |A_{i,h}|^2 = |<ab>|^8 |PT_i|^2 for each of the 15 MHV and 15 anti-MHV helicities, so
    LC_i^MHV = 2 N^6 |PT_i|^2 sum_{a<b} |<ab>|^8 <= LC_i. Returns q, momenta, x1, x2 and LC_i^MHV.
    """
    mom, jac, x1, x2, ok = phase_space(u)
    q, lcq = np.zeros(len(u)), np.zeros(len(u))
    if ok.any():
        la, _ = spinors_batch(mom[ok])
        ang = np.abs(bracket(la))
        pt = np.abs(pt_vectors(la, [FLOW])[:, 0])
        lcq[ok] = 2 * NC**6 * pt**2 * (ang[:, _MHV_PAIRS[:, 0], _MHV_PAIRS[:, 1]] ** 8).sum(1)
        g = _pdf()
        q[ok] = jac[ok] * g(x1[ok]) * g(x2[ok]) / (x1[ok] * x2[ok]) ** 2 * lcq[ok]
    return q, mom, x1, x2, lcq


def flow_helicities(mom):
    """|A_{i,h}|^2 (n, 64) of the representative flow (exact, with the NMHV sector)."""
    return np.abs(amplitudes(mom, orders=[FLOW])[:, :, 0]) ** 2


def _eval_q(args):
    edges, n, seed = args
    u, gj, k = Grid(edges=edges).sample(n, np.random.default_rng(seed))
    return proxy(u)[0] * gj, k


def _stage1(edges, n, rng, qmax):
    u, gj, _ = Grid(edges=edges).sample(n, rng)
    q, mom, x1, x2, lcq = proxy(u)
    q = q * gj
    acc = rng.random(n) * qmax < q
    return acc, int((q > qmax).sum()), mom[acc], x1[acc], x2[acc], lcq[acc]


def _rho(args):
    edges, n, seed, qmax = args
    acc, _, mom, _, _, lcq = _stage1(edges, n, np.random.default_rng(seed), qmax)
    return NC**6 * flow_helicities(mom).sum(1) / lcq if len(mom) else np.zeros(0)


def _produce(args):
    edges, n, seed, qmax, rhomax, C = args
    rng = np.random.default_rng(seed)
    acc, n_over1, mom, x1, x2, lcq = _stage1(edges, n, rng, qmax)
    out = dict(n_tried=n, n_stage1=int(acc.sum()), n_over1=n_over1, n_over2=0)
    empty = dict(mom=np.zeros((0, 6, 4)), h=np.zeros(0, int), fc=np.zeros(0), lc=np.zeros(0),
                 x1=np.zeros(0), x2=np.zeros(0))
    if not len(mom):
        return out | empty
    hel = flow_helicities(mom)
    rho = NC**6 * hel.sum(1) / lcq                                     # >= 1: LC_i / LC_i^MHV
    out["n_over2"] = int((rho > rhomax).sum())
    acc2 = rng.random(len(rho)) * rhomax < rho
    if not acc2.any():
        return out | empty
    mom, hel, x1, x2 = mom[acc2], hel[acc2], x1[acc2], x2[acc2]
    p = hel / hel.sum(1, keepdims=True)
    h = np.minimum((p.cumsum(1) < rng.random(len(p))[:, None]).sum(1), 63)
    rot = rng.uniform(0, 2 * np.pi, len(mom))                          # uniform global azimuth
    c, s = np.cos(rot)[:, None], np.sin(rot)[:, None]
    px, py = mom[..., 1].copy(), mom[..., 2].copy()
    mom[..., 1], mom[..., 2] = c * px - s * py, s * px + c * py
    fc, _, lcp = colour_sums(amplitudes(mom), C)
    idx = np.arange(len(mom))
    return out | dict(mom=mom, h=h, fc=fc[idx, h], lc=lcp[idx, h], x1=x1, x2=x2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--adapt-iters", type=int, default=30)
    ap.add_argument("--adapt-points", type=int, default=10_000_000)
    ap.add_argument("--qmax-points", type=int, default=50_000_000)
    ap.add_argument("--rho-points", type=int, default=300_000, help="stage-1 survivors used for rho_max")
    ap.add_argument("--chunk", type=int, default=250_000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="crosscheck/data/lhc")
    args = ap.parse_args()
    C = np.load("trackb/data/color_matrix.npy")
    t0 = time.time()
    grid, seed = Grid(), args.seed * 1_000_000
    log = lambda s: print(f"{s}  [{time.time() - t0:.0f}s]", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        for it in range(args.adapt_iters):                              # 1. adapt the grid on the proxy
            jobs = [(grid.edges, args.chunk, seed + j) for j in range(args.adapt_points // args.chunk)]
            seed += len(jobs)
            res = list(ex.map(_eval_q, jobs))
            w, k = np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])
            log(f"adapt {it}: rel. error {w.std() / w.mean() / np.sqrt(len(w)):.4f}, efficiency <q>/q_max "
                f"{w.mean() / w.max():.4f}")
            grid.adapt(k, w**2)
        jobs = [(grid.edges, args.chunk, seed + j) for j in range(args.qmax_points // args.chunk)]
        seed += len(jobs)
        q = np.concatenate([r[0] for r in ex.map(_eval_q, jobs)])         # 2. stage-1 maximum
        qmax, eff1 = float(q.max()), float(q.mean() / q.max())
        log(f"q_max from {len(q)} points: stage-1 efficiency {eff1:.5f}")
        n_rho = int(args.rho_points / eff1 / args.chunk) + 1               # 3. stage-2 maximum
        jobs = [(grid.edges, args.chunk, seed + j, qmax) for j in range(n_rho)]
        seed += len(jobs)
        rho = np.concatenate(list(ex.map(_rho, jobs)))
        rhomax, eff2 = float(rho.max()), float(rho.mean() / rho.max())
        log(f"rho = LC_i/LC_i^MHV on {len(rho)} stage-1 events: min {rho.min():.4f}, mean {rho.mean():.3f}, "
            f"max {rhomax:.3f}; stage-2 efficiency {eff2:.4f}")
        parts, n_acc, tot = [], 0, dict(n_tried=0, n_stage1=0, n_over1=0, n_over2=0)
        while n_acc < args.n:                                               # 4. two-stage hit-or-miss
            need = int(1.1 * (args.n - n_acc) / (eff1 * eff2)) + args.chunk
            jobs = [(grid.edges, args.chunk, seed + j, qmax, rhomax, C) for j in range(need // args.chunk + 1)]
            seed += len(jobs)
            for r in ex.map(_produce, jobs):
                parts.append(r)
                n_acc += len(r["h"])
                for key in tot:
                    tot[key] += r[key]
            log(f"accepted {n_acc}; {tot}")
    cat = lambda key: np.concatenate([p[key] for p in parts])[:args.n]
    mom, h, fc, lc, x1, x2 = (cat(k) for k in ("mom", "h", "fc", "lc", "x1", "x2"))
    os.makedirs(os.path.join(args.out, "gg_ng"), exist_ok=True)
    np.save(os.path.join(args.out, "gg_ng", FASTCOLOR_FILE), to_fastcolor(mom, h, lc, fc))
    np.savez_compressed(os.path.join(args.out, "lhc_events.npz"), mom=mom, hsel=h, fc_sel=fc, lcp_sel=lc,
                        x1=x1, x2=x2, grid=grid.edges)
    r = fc / lc
    meta = dict(sqrt_s=SQRT_S, pt_min=PT_MIN, eta_max=ETA_MAX, dr_min=DR_MIN, mu_f=MU_F,
                pdf="NNPDF23_nlo_as_0118/0", flow=FLOW, n=len(mom), q_max=qmax, qmax_points=args.qmax_points,
                rho_max=rhomax, rho_points=len(rho), stage1_efficiency=tot["n_stage1"] / tot["n_tried"],
                total_efficiency=n_acc / tot["n_tried"], overweight_stage1=tot["n_over1"],
                overweight_stage2=tot["n_over2"], exact_evaluations=tot["n_stage1"],
                r_min=float(r.min()), r_max=float(r.max()), r_mean=float(r.mean()), seconds=round(time.time() - t0))
    with open(os.path.join(args.out, "lhc_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
