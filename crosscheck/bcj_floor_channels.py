"""The six-point BCJ floor depends on the scattering channel: it holds for 2 -> 4 kinematics and fails for 3 -> 3.

For any vector A obeying U(1) decoupling, the partial-sum formula gives at six points
    r = (1 - N^-2) (1 + N^-2 Gamma_1 / L),   Gamma_1 = A^dag (1 + G_1) A,   L = A^dag A,
with G_1 the 0/1 matrix of genus-one pairs (c(sigma-hat tau-hat^-1) = 4), so the floor r >= 1 - N^-2 is the
N-independent statement Gamma_1 >= 0. This script samples real massless kinematics with a prescribed set of incoming
legs (2 -> 4 or 3 -> 3) in D = 4, 5 and 10 and reports, per channel:
  (a) the smallest value of Gamma_1 / L on the BCJ subspace and how often it is negative (floor violated);
  (b) the number of real solutions of the scattering equations (Dolan-Goddard sextic, amplab.chy; the gauge points
      0, 1, infinity are real, so a solution is real iff its free coordinates are) and whether, on every real solution,
      the incoming and outgoing legs alternate around the circle;
  (c) in D = 4, r of every non-vanishing helicity amplitude (Berends-Giele, amplab.run_checks.amps), by class;
and, for 2 -> 4 kinematics, the structure of the floor in the basis of Parke-Taylor vectors at the six solutions:
  (d) D = 4 selection rule: sum_col M(h) M(h') = (1 - N^-2) N^6 sum_sigma A_sigma(h) A_sigma(h') (no conjugation) unless h and h'
      carry six negative helicities together; hence Gamma_1 is block-diagonal in the helicity sectors (MHV, NMHV, anti-MHV);
  (e) D = 4 NMHV sector: with conjugate pairs (y1, y1bar), (y2, y2bar), the floor is |alpha| + |beta| <= sqrt(g1 g2), alpha, beta the
      Gamma_1 couplings of y1 to y2 and y2bar, g_a = Gamma_1(PT(y_a)) >= 0 (six-point MHV floor at a complex point);
  (f) D = 5: the floor is lambda_min(K) >= -1 for the normalised couplings K between the three conjugate pairs.
SU(3) values quoted as r = (8/9)(1 + gamma/9).

Usage: python -m crosscheck.bcj_floor_channels [--points 300] [--amp-points 60]
Output: crosscheck/data/bcj_floor_channels.json
"""

import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from amplab import chy  # noqa: E402
from amplab.chy import _equations, _polish, _roots, _sextic, homogeneous, pt_vectors  # noqa: E402
from amplab.gluon_bg import canonical_orders  # noqa: E402
from amplab.run_checks import amps, setup  # noqa: E402
from crosscheck.bcj_floor_search import bcj_basis_fast  # noqa: E402

N_LEGS = 6
CHANNELS = {"2->4": (0, 1), "3->3": (0, 1, 2)}       # incoming legs (negative energy in the all-outgoing convention)


def genus_one_form(orders):
    """1 + G_1 on the (n-1)! cyclic orderings, from the cycle counts c(sigma-hat tau-hat^-1)."""
    n = len(orders[0])
    hat = np.array([[o[(o.index(i) + 1) % n] for i in range(n)] for o in orders])
    inv = np.argsort(hat, axis=1)
    comp = hat[np.arange(len(orders))[:, None, None], inv[None, :, :]]     # comp[i, j] = hat_i o hat_j^-1
    cyc = np.zeros(comp.shape[:2], int)
    for k in range(n):
        x = np.full(comp.shape[:2], k)
        low = x.copy()
        for _ in range(n - 1):
            x = np.take_along_axis(comp, x[..., None], -1)[..., 0]
            low = np.minimum(low, x)
        cyc += low == k
    return cyc, ((cyc == n) | (cyc == n - 2)).astype(float)


def kinematics(D, incoming, rng):
    """Six real massless momenta in R^{1,D-1}, summing to zero, with negative energy exactly on `incoming`."""
    metric = np.array([1.0] + [-1.0] * (D - 1))
    dot = lambda a, b: np.sum(a * b * metric)
    sign = np.array([-1.0 if i in incoming else 1.0 for i in range(N_LEGS)])

    def null():
        v = rng.normal(size=D - 1)
        return np.concatenate([[1.0], v / np.linalg.norm(v)])

    while True:
        ps = [sign[i] * rng.exponential() * null() for i in range(4)]
        P = sum(ps)
        n5 = null()
        if abs(dot(P, n5)) < 1e-6:
            continue
        p5 = -dot(P, P) / (2 * dot(P, n5)) * n5
        p6 = -P - p5
        mom = np.array(ps + [p5, p6])
        if np.all(np.sign(mom[:, 0]) == sign) and abs(dot(p6, p6)) < 1e-10 * np.abs(mom).max() ** 2:
            return mom


def mandelstam(mom):
    D = mom.shape[1]
    s = 2 * np.einsum("im,jm,m->ij", mom, mom, np.array([1.0] + [-1.0] * (D - 1)))
    np.fill_diagonal(s, 0.0)
    return s / np.abs(s).max()


def solutions(s):
    """The six solutions (z_2, z_3, z_4) in the gauge legs (0, 1, 5) -> (0, 1, infinity), and the residual."""
    S = s[None]
    with np.errstate(all="ignore"):
        a, back = _sextic(S)
        zf = _polish(back(_roots(a)), S, 10)
        E, _, scale = _equations(zf, S)
    return zf[0], float(np.max(np.abs(E) / scale))


def alternates(z, energies):
    """Do incoming and outgoing legs alternate around the circle of the real solution z?"""
    x = np.concatenate([[0.0, 1.0], z.real])                # legs 0..4; leg 5 sits at infinity
    sg = np.sign(energies[list(np.argsort(x)) + [5]])
    return bool(np.all(sg != np.roll(sg, 1)))


def structure(orders, cyc, GAM, rng, points):
    """(d)-(f) of the docstring, at 2 -> 4 points."""
    lam = 3.0 ** 6 * (1 - 1 / 9)
    C3 = 3.0 ** cyc
    rule = {}
    for _ in range(min(points, 20)):                                    # (d)
        A = amps(kinematics(4, CHANNELS["2->4"], rng))
        norm = np.linalg.norm(A, axis=0)
        hs = [h for h in range(64) if norm[h] > 1e-9 * norm.max()]
        CA = C3 @ A[:, hs]
        for i, h in enumerate(hs):
            for j, hp in enumerate(hs):
                k = (N_LEGS - bin(h).count("1"), N_LEGS - bin(hp).count("1"))
                d = abs(A[:, h] @ CA[:, j] - lam * (A[:, h] @ A[:, hp])) / (norm[h] * norm[hp] * 3.0 ** 6)
                key = f"{min(k)}+{max(k)}"
                rule[key] = max(rule.get(key, 0.0), float(d))
    cross = ratio = 0.0
    for _ in range(points):                                             # (e)
        sig, dg = chy.solve(kinematics(4, CHANNELS["2->4"], rng)[None])
        if not dg["ok"][0]:
            continue
        U = chy.pt_vectors(sig[0], orders)                              # MHV, NMHV x 4, anti-MHV
        U = U / np.linalg.norm(U, axis=1, keepdims=True)
        M = U.conj() @ GAM @ U.T
        g = M.diagonal().real
        cross = max(cross, float(np.abs(M[[0, 5]][:, 1:5]).max() / np.sqrt(g[[0, 5]].max() * g[1:5].max())))
        part = chy.conjugate_partner(chy.finite_chart(sig[0])[None, 1:5, :, 1])[0][0]
        a2 = [k for k in range(4) if k not in (0, part[0])][0]
        ratio = max(ratio, float((abs(M[1, 1 + a2]) + abs(M[1, 1 + part[a2]])) / np.sqrt(g[1] * g[1 + a2])))
    kmin, used = np.inf, 0
    for _ in range(points):                                             # (f)
        s = mandelstam(kinematics(5, CHANNELS["2->4"], rng))
        zf, res = solutions(s)
        size = 1 + np.abs(zf).max(1)
        dist = np.abs(zf[:, None, :] - np.conj(zf[None, :, :])).max(-1) / size[:, None]
        partner = dist.argmin(1)
        if res > 1e-9 or np.any(partner == np.arange(6)) or np.any(partner[partner] != np.arange(6)) \
                or dist[np.arange(6), partner].max() > 1e-8:
            continue                                                    # unconverged solve or pairing not clean
        U = pt_vectors(homogeneous(zf[None]), orders)[0]
        U = U / np.linalg.norm(U, axis=1, keepdims=True)
        reps = []
        for a in range(6):
            if a not in reps and partner[a] not in reps:
                reps.append(a)
        V = U[[r for a in reps for r in (a, partner[a])]]
        M = V.conj() @ GAM @ V.T
        g = M.diagonal().real
        if g.min() < 1e-8:
            continue                                                    # a pair on the MHV-floor locus: K not defined
        used += 1
        kmin = min(kmin, float(np.linalg.eigvalsh(M / np.sqrt(np.outer(g, g))).min() - 1))
    print("D=4 2->4 selection rule, max deviation by negative-helicity counts:", {k: f"{v:.1e}" for k, v in sorted(rule.items())})
    print(f"D=4 2->4: MHV/anti-MHV vs NMHV Gamma_1 coupling (normalised) max {cross:.1e}; "
          f"NMHV pair ratio (|alpha|+|beta|)/sqrt(g1 g2) max {ratio:.3f} (floor <=> <= 1)")
    print(f"D=5 2->4: smallest eigenvalue of the normalised cross-pair coupling {kmin:+.3f} at {used} points (floor <=> >= -1)",
          flush=True)
    return dict(selection_rule=rule, sector_coupling=cross, nmhv_pair_ratio=ratio, d5_coupling_min=kmin, d5_points=used,
                points=points)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=300)
    ap.add_argument("--amp-points", type=int, default=60)
    ap.add_argument("--structure-points", type=int, default=100)
    args = ap.parse_args()
    orders = canonical_orders(N_LEGS)
    cyc, GAM = genus_one_form(orders)
    _, C3 = setup(N_LEGS)
    rng = np.random.default_rng(20261106)
    s = mandelstam(kinematics(4, CHANNELS["2->4"], rng))
    Q = bcj_basis_fast(s, N_LEGS, orders)
    dev = np.abs(Q.T @ (C3.real - 3.0 ** cyc) @ Q).max() / 3 ** 6
    print(f"colour matrix N^c(sigma tau^-1) = repo SU(3) matrix on the BCJ subspace: deviation {dev:.1e}")
    out = dict(colour_matrix_check=dev, subspace={}, amplitudes={})
    for D in (4, 5, 10):
        for ch, inc in CHANNELS.items():
            g, nreal, alt, nalt, worst_res = [], 0, 0, 0, 0.0
            for _ in range(args.points):
                mom = kinematics(D, inc, rng)
                s = mandelstam(mom)
                Q = bcj_basis_fast(s, N_LEGS, orders)
                g.append(float(np.linalg.eigvalsh(Q.T @ GAM @ Q).min()))
                zf, res = solutions(s)
                worst_res = max(worst_res, res)
                real = np.abs(zf.imag).max(1) / (1 + np.abs(zf).max(1)) < 1e-8
                nreal += bool(real.any())
                for zr in zf[real]:
                    nalt += 1
                    alt += alternates(zr, mom[:, 0])
            g = np.array(g)
            key = f"D{D} {ch}"
            out["subspace"][key] = dict(points=args.points, min_gamma=float(g.min()),
                                        min_r_su3=float(8 / 9 * (1 + g.min() / 9)), violated=int((g < -1e-10).sum()),
                                        with_real_solution=nreal, real_solutions=nalt, alternating=alt,
                                        max_residual=worst_res)
            print(f"{key}: min Gamma_1/L {g.min():+.3f} (SU(3) r {8 / 9 * (1 + g.min() / 9):.3f}), floor violated at "
                  f"{(g < -1e-10).sum()}/{args.points}; points with a real solution {nreal}; "
                  f"real solutions alternating in/out {alt}/{nalt}", flush=True)
    for ch, inc in CHANNELS.items():
        res = {}
        for _ in range(args.amp_points):
            mom = kinematics(4, inc, rng)
            A = amps(mom)
            norm = np.linalg.norm(A, axis=0)
            for h in np.where(norm > 1e-9 * norm.max())[0]:
                k = N_LEGS - bin(int(h)).count("1")
                cls = {2: "MHV", 3: "NMHV", 4: "anti-MHV"}[k]
                a = A[:, h]
                gam = float(np.vdot(a, GAM @ a).real / np.vdot(a, a).real)
                r = res.setdefault(cls, dict(amplitudes=0, below_floor=0, min_gamma=np.inf))
                r["amplitudes"] += 1
                r["below_floor"] += gam < -1e-9
                r["min_gamma"] = min(r["min_gamma"], gam)
        for cls, r in res.items():
            r["min_r_su3"] = 8 / 9 * (1 + r["min_gamma"] / 9)
            print(f"D=4 {ch} {cls}: {r['amplitudes']} amplitudes, below the floor {r['below_floor']}, "
                  f"min r (SU(3)) {r['min_r_su3']:.4f}", flush=True)
        out["amplitudes"][ch] = res
    out["structure"] = structure(orders, cyc, GAM, rng, args.structure_points)
    with open("crosscheck/data/bcj_floor_channels.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
