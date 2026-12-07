"""Collinear, soft and on-pole limits of the exact six-gluon generator (Parke-Taylor + CHY/RSV + parity).

For each limit and approach parameter, per helicity class (MHV, NMHV, anti-MHV), maxima over the test points of
  gen-BG : max |A_gen - A_BG| / S, with S = max over all helicities and orderings of |A_BG| at the point
           (generator vs Berends-Giele at the same point, relative to the dominant amplitude)
  fact   : max |c A / T - 1| over the dominant targets (|T| > 1e-3 max|T|) of the orderings where the limit is
           singular, for A = A_gen and, in brackets, for A = A_BG (c = s_c for the pole, 1 otherwise); T is the
           leading-power prediction from lower-point objects (trackb.factorization)
and the helicity-summed |FC_gen / FC_BG - 1|. Exactly on a pole: whether the generator is finite and exact on the
orderings without that planar channel.

Usage: python -m crosscheck.limit_checks [--points 3]
Output: printed tables and crosscheck/data/limit_checks.json
"""

import argparse
import itertools
import json
import time

import numpy as np

from amplab.color import fc_lc
from amplab.fastgen import N_PLUS, ORDERS, amplitudes, colour_sums
from amplab.gluon_bg import ordered_amplitudes
from amplab.spinors import all_pol_vectors_spinor, all_spinors
from trackb.factorization import (collinear_point, collinear_targets, on_pole_point, residue_targets, soft_point,
                                  soft_targets)

CLASSES = {"MHV": N_PLUS == 4, "NMHV": N_PLUS == 3, "anti": N_PLUS == 2}
C = np.load("trackb/data/color_matrix.npy")


def bg(mom):
    return ordered_amplitudes(mom, all_pol_vectors_spinor(*all_spinors(mom)), ORDERS).T  # (64, 120)


def compare(mom, target=None, mask=None, scale=1.0):
    with np.errstate(all="ignore"):
        A = amplitudes(mom[None], fallback=False)[0]  # raw RSV evaluator (64, 120)
        Af, used = amplitudes(mom[None], return_fallback=True)
    B = bg(mom)
    S = np.abs(B).max()
    out = {"finite": bool(np.isfinite(A).all()), "fallback": bool(used[0]),
           "with_fallback": float(np.nanmax(np.abs(Af[0] - B)) / S),
           "fc_sum": float(abs(np.real(np.einsum("hs,st,ht->", A, C, A.conj()))
                               / np.real(np.einsum("hs,st,ht->", B, C, B.conj())) - 1))}
    for cls, sel in CLASSES.items():
        m = {"gen_bg": float(np.nanmax(np.abs(A[sel] - B[sel])) / S)}
        if target is not None:
            T = target[mask].T[sel]  # (n_h, n_masked)
            big = np.abs(T) > 1e-3 * np.abs(target[mask]).max()
            if big.any():
                m["fact_gen"] = float(np.nanmax(np.abs(scale * A[sel][:, mask][big] / T[big] - 1)))
                m["fact_bg"] = float(np.max(np.abs(scale * B[sel][:, mask][big] / T[big] - 1)))
        out[cls] = m
    return out


def table(title, param, rows):
    print(f"\n=== {title} " + "=" * max(0, 100 - len(title)))
    print("raw RSV evaluator (no fallback); last columns: generator with the BG fallback")
    print(f"{param:>8s} | " + " | ".join(f"{c:^27s}" for c in CLASSES) + " | FC(sum)  | fallback: used, gen-BG")
    print(f"{'':>8s} | " + " | ".join(f"{'gen-BG':>8s} {'fact gen (BG)':>18s}" for _ in CLASSES) + " |")
    for val, res in rows:
        cells = []
        for c in CLASSES:
            vals = [r[c] for r in res]
            g = max(v["gen_bg"] for v in vals)
            fg = [v["fact_gen"] for v in vals if "fact_gen" in v]
            fb = [v["fact_bg"] for v in vals if "fact_bg" in v]
            fs = f"{max(fg):8.1e} ({max(fb):7.1e})" if fg else f"{'-':>18s}"
            cells.append(f"{g:8.1e} {fs}")
        fc = max(r["fc_sum"] for r in res)
        flag = "" if all(r["finite"] for r in res) else "  non-finite!"
        nfb = sum(r["fallback"] for r in res)
        wf = max(r["with_fallback"] for r in res)
        print(f"{val:8.0e} | " + " | ".join(cells) + f" | {fc:7.1e}{flag} | {nfb}/{len(res)} {wf:9.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=3)
    args = ap.parse_args()
    rng = np.random.default_rng(2026)
    report = {}

    # collinear: final-state leg m splits into (m, 5); spectator k recoils
    rows = []
    setups = [(2, 3), (3, 4), (4, 2)][: args.points]
    seeds = [int(rng.integers(1 << 30)) for _ in setups]
    for y in (1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13):
        res = []
        for (m, k), sd in zip(setups, seeds):
            prev, mom = collinear_point(np.random.default_rng(sd), m, k, y, 0.37, (0.0, 0.3, -0.7, 0.2))
            mask, T = collinear_targets(prev, mom, m)
            res.append(compare(mom, T, mask))
        rows.append((y, res))
    table("collinear i || j  (y -> 0; fact ~ sqrt(y))", "y", rows)
    report["collinear"] = {str(v): r for v, r in rows}

    # soft: leg 5 soft
    rows = []
    for lam in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
        res = []
        for (m, k), sd in zip(setups, seeds):
            prev, mom = soft_point(np.random.default_rng(sd), m, k, lam)
            res.append(compare(mom, soft_targets(prev, mom), np.ones(len(ORDERS), bool)))
        rows.append((lam, res))
    table("soft gluon 5  (lambda -> 0; fact ~ lambda)", "lambda", rows)
    report["soft"] = {str(v): r for v, r in rows}

    # near a three-particle pole: exchanged Q with Q^2 = s_c > 0, channel {0,1,2}
    rows = []
    seeds_p = [int(rng.integers(1 << 30)) for _ in range(args.points)]
    for sc in (1.0, 1e-2, 1e-4, 1e-6, 1e-8):
        res = []
        for sd in seeds_p:
            mom = on_pole_point(np.random.default_rng(sd), mass=np.sqrt(sc))
            mask, T = residue_targets(mom)
            res.append(compare(mom, T, mask, scale=sc))
        rows.append((sc, res))
    table("three-particle pole s_012 -> 0  (s_c A vs residue; GeV^2)", "s_c", rows)
    report["pole"] = {str(v): r for v, r in rows}

    # exactly on the pole: generator on the orderings without the planar channel {0,1,2}
    print("\n=== exactly on the pole s_012 = 0 " + "=" * 55)
    on = []
    for sd in seeds_p:
        mom = on_pole_point(np.random.default_rng(sd), mass=0.0)
        mask, _ = residue_targets(mom)
        with np.errstate(all="ignore"):
            A = amplitudes(mom[None], fallback=False)[0]
            Af, used = amplitudes(mom[None], return_fallback=True)
            B = bg(mom)
        keep = ~mask
        good = np.isfinite(A[:, keep]).all()
        ref = np.abs(B[:, keep]).max(1)
        live = ref > 1e-12 * np.nanmax(ref)
        dev = {c: float(np.nanmax(np.abs(A[sel & live][:, keep] - B[sel & live][:, keep]).max(1) / ref[sel & live]))
               for c, sel in CLASSES.items()}
        nan_planar = int((~np.isfinite(A[:, mask])).sum())
        fb_dev = float(np.nanmax(np.abs(Af[0][:, keep] - B[:, keep])) / np.nanmax(np.abs(B[:, keep])))
        on.append({"finite_nonplanar": bool(good), "dev_nonplanar": dev, "nonfinite_planar_entries": nan_planar,
                   "fallback": bool(used[0]), "fallback_dev_nonplanar": fb_dev})
        print(f"point: finite on the {keep.sum()} non-channel orderings: {good}; max rel dev vs BG there: "
              + ", ".join(f"{c} {v:.1e}" for c, v in dev.items())
              + f"; non-finite entries on the {mask.sum()} channel orderings: {nan_planar}"
              + f"\n       with fallback (used: {bool(used[0])}): max dev vs BG on the non-channel orderings {fb_dev:.1e}")
    report["on_pole"] = on

    # physical sample after cuts: how close do events come to the regime above?
    ev = np.load("crosscheck/data/events.npz")["mom"]
    md = lambda p: p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1)
    shat = md(ev[:, 0] + ev[:, 1])
    trip = [c for c in itertools.combinations(range(6), 3) if 0 in c]
    s3 = np.stack([np.abs(md(ev[:, list(c)].sum(1))) for c in trip], 1).min(1) / shat
    worst = np.argsort(s3)[:40]
    A = amplitudes(ev[worst])
    t0 = time.time()
    _, used = amplitudes(ev[:20000], return_fallback=True)
    t_fb = (time.time() - t0) / 20000
    dev = np.array([np.abs(A[k] - bg(ev[i])).max() / np.abs(bg(ev[i])).max() for k, i in enumerate(worst)])
    print(f"\n=== physical sample ({len(ev)} events after cuts) " + "=" * 45)
    print(f"min |s_ijk|/s_hat = {s3.min():.1e} (0.1% quantile {np.quantile(s3, 1e-3):.1e}); on the 40 events closest to a"
          f" three-particle pole the generator agrees with BG to {dev.max():.1e} (median {np.median(dev):.1e})")
    print(f"fallback triggered on {used.sum()} of the first 20000 events; {1e3 * t_fb:.2f} ms per event")
    report["physical"] = {"min_s3": float(s3.min()), "q001_s3": float(np.quantile(s3, 1e-3)),
                          "worst40_max_dev": float(dev.max()), "worst40_median_dev": float(np.median(dev)),
                          "fallback_used_of_20000": int(used.sum()), "ms_per_event": 1e3 * t_fb}
    with open("crosscheck/data/limit_checks.json", "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
