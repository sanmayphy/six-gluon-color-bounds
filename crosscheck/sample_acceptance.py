"""Reweighting factors and acceptance rates of the two gg -> gggg event samples (Paper I, Sec. VI F and App. A; 5 December 2026).

For each sample (fixed-energy: crosscheck/data/events.npz, 300 000 events; LHC-like: crosscheck/data/lhc/lhc_events.npz, 10^6 events) it
computes r = FC/LC at the drawn helicity, the share of MHV and anti-MHV events, the range and mean of r over all events and over the MHV
events, and the average acceptance <r>/r_max of the full-colour reweighting for r_max = 28/27 (the MHV ceiling), 104/81 (the KK bound) and the
largest r in the sample. The results go to crosscheck/data/sample_acceptance.json, which proof_check (C13.9) compares with Paper I.

Usage: python -m crosscheck.sample_acceptance
"""

import json
from fractions import Fraction

import numpy as np

from crosscheck.paths import DATA

SIGNS = np.array([[1 if (h >> (5 - l)) & 1 else -1 for l in range(6)] for h in range(64)])


def summary(path):
    d = np.load(path)
    r = d["fc_sel"] / d["lcp_sel"]
    neg = (SIGNS[d["hsel"]] < 0).sum(-1)
    mhv = (neg == 2) | (neg == 4)
    out = {"n": int(len(r)), "mhv_share": float(mhv.mean()), "r_min": float(r.min()), "r_max": float(r.max()), "r_mean": float(r.mean()),
           "mhv_r_min": float(r[mhv].min()), "mhv_r_max": float(r[mhv].max()), "mhv_r_mean": float(r[mhv].mean()),
           "nmhv_r_max": float(r[~mhv].max())}
    ceiling, kk = float(Fraction(28, 27)), float(Fraction(104, 81))
    out["accept_mhv_ceiling"] = out["mhv_r_mean"] / ceiling
    out["accept_mhv_empirical"] = out["mhv_r_mean"] / out["mhv_r_max"]
    out["accept_all_kk"] = out["r_mean"] / kk
    out["accept_all_empirical"] = out["r_mean"] / out["r_max"]
    return out


if __name__ == "__main__":
    res = {"fixed": summary(DATA / "events.npz"), "lhc": summary(DATA / "lhc" / "lhc_events.npz")}
    (DATA / "sample_acceptance.json").write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res.items():
        print(k, {a: round(b, 4) for a, b in v.items()})
