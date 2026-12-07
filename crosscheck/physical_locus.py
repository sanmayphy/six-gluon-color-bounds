"""The MHV equality locus on physical 2 -> n-2 kinematics: it is exactly the (2+1)-dimensional (planar) configurations.

Punctures: for every gluon, z_i = (n1 + i n2) / (1 + n3) of its direction of motion n (incoming and outgoing), checked
against the generator's spinors. In the frame with beams along +-z the beams sit at z = 0 and z = infinity. If n-1
punctures are concyclic, the circle contains a beam; the jets on it then have transverse directions in an open
half-plane unless the circle is a line through 0 (a plane containing the beam axis), and transverse-momentum
balance forces every jet onto that plane. Hence on physical kinematics r_MHV = 1 - 1/N^2 only for planar events.
Numerical checks:
  1. puncture map vs spinors (LHC-like sample);
  2. on the 10^6-event LHC-like sample, the smallest delta = r_MHV / (8/9) - 1 in bins of the non-planarity
     f = s_3 / s_1 (singular values of the 6 x 3 matrix of 3-momenta);
  3. adversarial: minimize delta over physical 2 -> 4 kinematics at fixed non-planarity f >= f0.
Usage: python -m crosscheck.physical_locus
Output: crosscheck/data/physical_locus.json
"""

import json

import numpy as np
from scipy.optimize import minimize

from amplab.chy import pt_vectors, spinors_batch
from amplab.gluon_bg import canonical_orders
from crosscheck.bcj_floor_search import momenta
from crosscheck.mhv_allpoint import cycle_matrix

ORD = canonical_orders(6)
_, CYC = cycle_matrix(6)
C3 = 3.0 ** CYC


def r_mhv(mom):
    la, _ = spinors_batch(mom)
    pt = pt_vectors(la, ORD)
    return np.einsum("ps,st,pt->p", pt.conj(), C3, pt).real / (3**6 * (np.abs(pt) ** 2).sum(1))


def flatness(mom):
    sv = np.linalg.svd(mom[..., 1:], compute_uv=False)
    return sv[..., 2] / sv[..., 0]


def main():
    out = {}
    d = np.load("crosscheck/data/lhc/lhc_events.npz")
    mom = d["mom"]
    la, _ = spinors_batch(mom[:20000])
    k = np.where(mom[:20000, :, :1] < 0, -mom[:20000], mom[:20000])
    n = k[..., 1:] / np.linalg.norm(k[..., 1:], axis=-1, keepdims=True)
    with np.errstate(all="ignore"):
        z, w = la[..., 1] / la[..., 0], (n[..., 0] + 1j * n[..., 1]) / (1 + n[..., 2])
    fin = np.isfinite(z) & np.isfinite(w)
    out["puncture_map_max_rel_dev"] = float((np.abs(z - w) / np.maximum(1, np.abs(w)))[fin].max())
    out["beam_punctures"] = [str(z[0, 0]), str(z[0, 1])]
    delta = np.concatenate([r_mhv(mom[i:i + 50000]) for i in range(0, len(mom), 50000)]) / (8 / 9) - 1
    f = flatness(mom)
    edges = np.logspace(-4, 0, 13)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f >= lo) & (f < hi)
        if m.sum() >= 20:
            rows.append(dict(f_lo=float(lo), f_hi=float(hi), n=int(m.sum()), delta_min=float(delta[m].min()),
                             delta_min_over_f2=float((delta[m] / f[m] ** 2).min())))
    out["lhc_bins"] = rows
    print(f"puncture map: max rel. deviation {out['puncture_map_max_rel_dev']:.1e}; beams at {out['beam_punctures']}")
    print("LHC-like sample: smallest delta_MHV in bins of the non-planarity f")
    for r in rows:
        print(f"  f in [{r['f_lo']:.1e}, {r['f_hi']:.1e}): n={r['n']:7d}  min delta {r['delta_min']:.2e}  "
              f"min delta/f^2 {r['delta_min_over_f2']:.3f}")
    rng = np.random.default_rng(3)
    adv = []
    for f0 in (0.3, 0.1, 0.03, 0.01):
        best = np.inf
        for _ in range(12):
            x0 = rng.normal(size=15)

            def obj(x):
                p = momenta(x, 6, 4)[None]
                fl = flatness(p)[0]
                return r_mhv(p)[0] / (8 / 9) - 1 + 1e3 * max(0.0, f0 - fl) ** 2

            res = minimize(obj, x0, method="Nelder-Mead", options=dict(maxiter=8000, xatol=1e-10, fatol=1e-16))
            p = momenta(res.x, 6, 4)[None]
            if flatness(p)[0] >= 0.999 * f0:
                best = min(best, r_mhv(p)[0] / (8 / 9) - 1)
        adv.append(dict(f0=f0, delta_min=float(best), delta_min_over_f0sq=float(best / f0**2)))
        print(f"adversarial, non-planarity f >= {f0}: min delta_MHV = {best:.3e}  (/f0^2 = {best / f0**2:.3f})",
              flush=True)
    out["adversarial"] = adv
    with open("crosscheck/data/physical_locus.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
