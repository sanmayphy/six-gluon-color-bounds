"""Validate the fast generator (Parke-Taylor + CHY/RSV + parity) against Berends-Giele on fresh points.

Stores, for --n points, the relative amplitude deviations per (helicity class, ordering) and the FC deviations,
in crosscheck/data/fastgen_vs_bg.npz, together with the timings of both methods.

Usage: python -m crosscheck.validate_fastgen --n 300
"""

import argparse
import time

import numpy as np

from amplab.color import fc_lc
from amplab.fastgen import N_PLUS, ORDERS, amplitudes, colour_sums
from amplab.gluon_bg import ordered_amplitudes
from amplab.kinematics import two_to_n
from amplab.spinors import all_pol_vectors_spinor, all_spinors
from trackb.data import passes_cuts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    C = np.load("trackb/data/color_matrix.npy")
    moms = []
    while len(moms) < args.n:
        m = two_to_n(4, 1000.0, rng)
        if passes_cuts(m):
            moms.append(m)
    mom = np.array(moms)
    t0 = time.time()
    A = amplitudes(mom)
    fc, _, _ = colour_sums(A, C)
    t_fast = (time.time() - t0) / len(mom)
    t0 = time.time()
    Abg = np.stack([ordered_amplitudes(m, all_pol_vectors_spinor(*all_spinors(m)), ORDERS).T for m in mom])
    t_bg = (time.time() - t0) / len(mom)
    fcb = np.stack([fc_lc(a.T, C)[0] for a in Abg])
    scale = np.abs(Abg).max(axis=2, keepdims=True)          # per point and helicity
    dev = np.abs(A - Abg) / np.where(scale > 0, scale, 1)
    nz = fcb > 1e-12 * fcb.max(1, keepdims=True)
    fc_dev = np.abs(fc[nz] / fcb[nz] - 1)
    cls = {"MHV": N_PLUS == 4, "NMHV": N_PLUS == 3, "anti-MHV": N_PLUS == 2}
    out = {f"dev_{k}": dev[:, m].ravel() for k, m in cls.items()}
    np.savez_compressed("crosscheck/data/fastgen_vs_bg.npz", fc_dev=fc_dev, t_fast=t_fast, t_bg=t_bg, n=len(mom),
                        **{k.replace("-", "_"): v for k, v in out.items()})
    for k, v in out.items():
        print(f"{k:9s}: max |A_fast - A_BG| / max_sigma |A_BG| = {v.max():.2e}  (median {np.median(v):.1e})")
    print(f"FC per helicity: max rel. deviation {fc_dev.max():.2e}; time per point: fast {1e3 * t_fast:.2f} ms, "
          f"BG {1e3 * t_bg:.1f} ms")


if __name__ == "__main__":
    main()
