"""Generate a gg -> gggg dataset with the exact fast generator, in the FASTColor file format.

Events: flat RAMBO phase space at sqrt(s) = 1 TeV with the Track B cuts (p_T > 20 GeV, |s_ij| > 10^-3 s for the
final state). For every event all 64 helicities are evaluated (amplab.fastgen) and one helicity is drawn with
probability LC(x, h) / sum_h LC(x, h), as in the FASTColor LC -> FC chain.

Outputs (in --out):
  gg_ng/events_6_2_21_21_21_21_21_21_1_2_3_4_5_6.lhe.rwgt.npy   FASTColor format: per particle [h, E, px, py, pz]
      in the LHE convention (incoming momenta with E > 0, physical helicities), then [LC, NLC, FC] for the
      drawn helicity. LC is the planar normalization N^6 sum|A|^2; NLC is not computed (NaN; FASTColor's
      r-target path discards it); couplings are stripped.
  events.npz   all-outgoing momenta, drawn helicity, FC/LC for the drawn helicity, helicity-summed FC/LC,
               and the full 64-helicity FC/LC arrays for the first --n-full events (used for the MG5 comparison).

Usage: python -m crosscheck.make_dataset --n 300000 --workers 8
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from amplab.fastgen import amplitudes, colour_sums
from amplab.kinematics import two_to_n
from trackb.data import passes_cuts

SQRT_S = 1000.0
FASTCOLOR_FILE = "events_6_2_21_21_21_21_21_21_1_2_3_4_5_6.lhe.rwgt.npy"
HEL_SIGNS = np.array([[1 if (h >> (5 - l)) & 1 else -1 for l in range(6)] for h in range(64)])


def _worker(args):
    seed, n, C = args
    rng = np.random.default_rng(seed)
    moms = []
    while len(moms) < n:
        mom = two_to_n(4, SQRT_S, rng)
        if passes_cuts(mom):
            moms.append(mom)
    mom = np.array(moms)
    out = {k: [] for k in ("fc", "lcp", "lcd")}
    for i in range(0, n, 1000):
        fc, lcd, lcp = colour_sums(amplitudes(mom[i:i + 1000]), C)
        out["fc"].append(fc)
        out["lcp"].append(lcp)
        out["lcd"].append(lcd)
    fc, lcp, lcd = (np.concatenate(out[k]) for k in ("fc", "lcp", "lcd"))
    prob = lcp / lcp.sum(1, keepdims=True)
    hsel = np.array([rng.choice(64, p=p) for p in prob])
    return mom, fc, lcp, lcd, hsel


def to_fastcolor(mom, hsel, lc, fc):
    """FASTColor rows: [h, E, px, py, pz] x 6 (LHE convention), then [LC, NLC, FC]."""
    p = mom.copy()
    h = HEL_SIGNS[hsel].astype(float)
    p[:, :2] *= -1.0   # incoming momenta with positive energy
    h[:, :2] *= -1.0   # physical helicities of the incoming gluons
    parts = np.concatenate([h[..., None], p], axis=-1).reshape(len(mom), -1)
    return np.concatenate([parts, lc[:, None], np.full((len(mom), 1), np.nan), fc[:, None]], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300_000)
    ap.add_argument("--n-full", type=int, default=20_000)
    ap.add_argument("--chunk", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="crosscheck/data")
    args = ap.parse_args()
    C = np.load("trackb/data/color_matrix.npy")
    jobs = [(args.seed + i, args.chunk, C) for i in range(args.n // args.chunk)]
    with ProcessPoolExecutor(args.workers) as ex:
        parts = list(ex.map(_worker, jobs))
    mom, fc, lcp, lcd, hsel = (np.concatenate([p[i] for p in parts]) for i in range(5))
    idx = np.arange(len(mom))
    os.makedirs(os.path.join(args.out, "gg_ng"), exist_ok=True)
    rows = to_fastcolor(mom, hsel, lcp[idx, hsel], fc[idx, hsel])
    np.save(os.path.join(args.out, "gg_ng", FASTCOLOR_FILE), rows)
    nf = args.n_full
    np.savez_compressed(
        os.path.join(args.out, "events.npz"),
        mom=mom, hsel=hsel, fc_sel=fc[idx, hsel], lcp_sel=lcp[idx, hsel], lcd_sel=lcd[idx, hsel],
        fc_sum=fc.sum(1), lcp_sum=lcp.sum(1), fc_full=fc[:nf], lcp_full=lcp[:nf], lcd_full=lcd[:nf],
        c11=C[0, 0].real)
    r = rows[:, -1] / rows[:, -3]
    print(f"{len(mom)} events; r = FC/LC in [{r.min():.6f}, {r.max():.6f}], mean {r.mean():.6f}; "
          f"{len(np.unique(hsel))} helicity configurations drawn")


if __name__ == "__main__":
    main()
