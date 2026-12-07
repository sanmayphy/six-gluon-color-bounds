"""Training/evaluation data for the Track B 6-gluon amplitude network.

Every sample stores momenta (all-outgoing), the exact prefactors PT(sigma) and Phi_h/|Phi_h|, the
U(1)+BCJ basis Q(x), and targets for the 10 canonical NMHV helicities (leg 0 positive, three
negative-helicity legs among 1..5). The other NMHV helicities follow by parity, A(x,-h) = -conj A(x,h).

Sets:
  bulk      physical 2->4 points with cuts; target = exact A (Berends-Giele)
  collinear 2->3 point + CS splitting (y ~ 1e-10..1e-8); target from 5-point amplitude x 2-leg current
  soft      2->3 point + soft gluon (lambda ~ 1e-8..1e-6); target = eikonal x 5-point amplitude
  residue   3->3 point exactly on a 3-particle pole; target residue = -i A_4(P ...) x 3-leg current
Only lower-point objects enter the collinear/soft/residue targets.

Usage: python -m trackb.data --out trackb/data --bulk 6000 --lim 1500 --workers 10
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from amplab.color import color_matrix, fc_lc, sun_generators
from amplab.gluon_bg import canonical_orders, ordered_amplitudes
from amplab.kinematics import mdot, two_to_n
from amplab.relations import bcj_basis
from amplab.spinors import all_pol_vectors_spinor, all_spinors, angle, helicity_prefactor, parke_taylor

from .factorization import (collinear_point, collinear_targets, on_pole_point, residue_targets,
                            soft_point, soft_targets)

N = 6
ORDERS = canonical_orders(N)
CANON = [h for h in range(2**N) if bin(h).count("1") == 3 and (h >> (N - 1)) & 1 == 1]  # 10 configs
SQRT_S = 1000.0


def bits(h):
    return [(h >> (N - 1 - l)) & 1 for l in range(N)]


def prefactors(mom):
    la, lt = all_spinors(mom)
    ang = angle(la)
    pt = np.array([parke_taylor(ang, o) for o in ORDERS])
    phi = np.array([helicity_prefactor(ang, bits(h)) for h in CANON])
    return pt, phi / np.abs(phi), np.abs(phi)


def passes_cuts(mom):
    fin = mom[2:]
    pt = np.hypot(fin[:, 1], fin[:, 2])
    s = np.abs(2 * mdot(fin[:, None, :], fin[None, :, :]))
    np.fill_diagonal(s, np.inf)
    return pt.min() > 0.02 * SQRT_S and s.min() > 1e-3 * SQRT_S**2


def exact_amps(mom):
    la, lt = all_spinors(mom)
    return ordered_amplitudes(mom, all_pol_vectors_spinor(la, lt), ORDERS)


def _bulk_worker(args):
    seed, npts, C = args
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("mom", "pt", "phase", "absphi", "Q", "A", "fc", "lc")}
    while len(out["mom"]) < npts:
        mom = two_to_n(N - 2, SQRT_S, rng)
        if not passes_cuts(mom):
            continue
        A = exact_amps(mom)
        FC, LC = fc_lc(A, C)
        pt, phase, absphi = prefactors(mom)
        out["mom"].append(mom)
        out["pt"].append(pt)
        out["phase"].append(phase)
        out["absphi"].append(absphi)
        out["Q"].append(bcj_basis(mom, ORDERS))
        out["A"].append(A[:, CANON].T)
        out["fc"].append(FC)
        out["lc"].append(LC)
    return {k: np.array(v) for k, v in out.items()}


def _limit_worker(args):
    kind, seed, npts = args
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("mom", "pt", "phase", "absphi", "Q", "T", "mask", "chan")}
    while len(out["mom"]) < npts:
        if kind == "collinear":
            m, k = rng.choice([2, 3, 4], size=2, replace=False)
            y = 10 ** rng.uniform(-10, -8)
            z = rng.uniform(0.2, 0.8)
            v = np.concatenate([[0.0], rng.normal(size=3)])
            prev, mom = collinear_point(rng, int(m), int(k), y, z, v)
            mask, T = collinear_targets(prev, mom, int(m))
            chan = np.array([-1, -1, -1])
        elif kind == "soft":
            m, k = rng.choice([2, 3, 4], size=2, replace=False)
            lam = 10 ** rng.uniform(-8, -6)
            v = np.concatenate([[0.0], rng.normal(size=3)])
            prev, mom = soft_point(rng, int(m), int(k), lam, a=rng.uniform(0.3, 1.5), b=rng.uniform(0.3, 1.5), v=v)
            T = soft_targets(prev, mom)
            mask = np.ones(len(ORDERS), bool)
            chan = np.array([-1, -1, -1])
        else:  # residue: relabel legs randomly so the pole channel is not tied to fixed labels
            mom0 = on_pole_point(rng, mass=0.0, e_left=rng.uniform(300, 900), e_right=rng.uniform(300, 900))
            perm = rng.permutation(N)           # new label of old leg l is perm[l]
            mom = np.empty_like(mom0)
            mom[perm] = mom0
            chan = np.sort(perm[[0, 1, 2]])
            mask, T = residue_targets(mom, tuple(int(c) for c in chan))
        pt, phase, absphi = prefactors(mom)
        out["mom"].append(mom)
        out["pt"].append(pt)
        out["phase"].append(phase)
        out["absphi"].append(absphi)
        out["Q"].append(bcj_basis(mom, ORDERS))
        out["T"].append(T[:, CANON].T)
        out["mask"].append(mask)
        out["chan"].append(chan)
    return {k: np.array(v) for k, v in out.items()}


def merge(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="trackb/data")
    ap.add_argument("--bulk", type=int, default=6000)
    ap.add_argument("--lim", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    C = color_matrix(sun_generators(3), N, ORDERS)
    np.save(os.path.join(args.out, "color_matrix.npy"), C)
    chunk = 100
    with ProcessPoolExecutor(args.workers) as ex:
        jobs = [(args.seed + i, chunk, C) for i in range(args.bulk // chunk)]
        bulk = merge(list(ex.map(_bulk_worker, jobs)))
        np.savez_compressed(os.path.join(args.out, "bulk.npz"), **bulk, canon=np.array(CANON))
        print(f"bulk: {len(bulk['mom'])} points")
        for j, kind in enumerate(("collinear", "soft", "residue")):
            jobs = [(kind, args.seed + 10_000 * (j + 1) + i, chunk) for i in range(args.lim // chunk)]
            d = merge(list(ex.map(_limit_worker, jobs)))
            np.savez_compressed(os.path.join(args.out, f"{kind}.npz"), **d, canon=np.array(CANON))
            print(f"{kind}: {len(d['mom'])} points")


if __name__ == "__main__":
    main()
