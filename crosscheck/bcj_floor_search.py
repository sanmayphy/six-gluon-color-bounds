"""Adversarial search for the six-point BCJ colour floor: lambda_min( Q^T C Q / N^n ) >= 1 - 1/N^2 on the BCJ subspace.

The BCJ subspace (dimension (n-3)! = 6) is built from the Mandelstam matrix alone, so the statement covers every
helicity sector (and any D). The objective is a smooth function of unconstrained momentum parameters of 2 -> 4
kinematics: n-2 final-state D-momenta (massless, energies |k|), boosted to their rest frame, plus the beam direction.
Every run is recorded with its seed, its distance above 8/9, a flatness measure (the smallest singular value of the
(n x D) momentum matrix relative to the largest, zero for kinematics in a (2+1)-dimensional subspace, i.e. rank <= 3)
and a collinearity measure (min |s_ij| / max |s_ij|, zero in a collinear limit). The restriction to 2 -> 4 matters:
for 3 -> 3 kinematics the floor fails (crosscheck/bcj_floor_channels.py).

Usage: python -m crosscheck.bcj_floor_search [--starts 40] [--workers 2]
Output: crosscheck/data/bcj_floor_search.json
"""

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from amplab.gluon_bg import canonical_orders  # noqa: E402
from amplab.run_checks import setup  # noqa: E402
from crosscheck.colour_structure import _canon, bcj_basis_s, mandelstam_D  # noqa: E402

N_LEGS, NC = 6, 3
FLOOR = 1 - 1 / NC ** 2


def momenta(x, n, D):
    k = x[:(n - 2) * (D - 1)].reshape(n - 2, D - 1)
    k = np.column_stack([np.linalg.norm(k, axis=1), k])
    P = k.sum(0)
    b = P[1:] / P[0]
    g = 1 / np.sqrt(max(1 - b @ b, 1e-300))

    def boost(p):
        bp = p[1:] @ b
        b2 = b @ b
        return np.concatenate([[g * (p[0] - bp)], p[1:] + ((g - 1) * bp / b2 - g * p[0]) * b if b2 > 0 else p[1:]])

    k = np.array([boost(p) for p in k])
    E = k[:, 0].sum()
    u = x[(n - 2) * (D - 1):]
    u = u / np.linalg.norm(u)
    pin = [-0.5 * E * np.concatenate([[1], u]), -0.5 * E * np.concatenate([[1], -u])]
    return np.vstack(pin + list(k)) / E


def relation_tensors(n, orders):
    """The U(1) and BCJ rows of bcj_basis_s, precomputed: U (R, m) constant, T (R, m, n, n) with BCJ = T . s."""
    idx = {o: i for i, o in enumerate(orders)}
    U, T = [], []
    for b in range(n):
        for a in range(n):
            if a == b:
                continue
            others = [l for l in range(n) if l not in (a, b)]
            for R in itertools.permutations(others):
                u1 = np.zeros(len(orders))
                tb = np.zeros((len(orders), n, n))
                for k in range(n - 1):
                    col = idx[_canon([b, *R[:k], a, *R[k:]])]
                    u1[col] += 1.0
                    for j in R[:k]:
                        tb[col, a, j] += 1.0
                U.append(u1)
                T.append(tb)
    return np.array(U), np.array(T)


_REL = {}


def bcj_basis_fast(s, n, orders):
    if n not in _REL:
        _REL[n] = relation_tensors(n, orders)
    U, T = _REL[n]
    L = np.concatenate([U, np.einsum("rcij,ij->rc", T, s)])
    L = L / np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-300)
    _, sv, Vh = np.linalg.svd(L, full_matrices=False)     # L is tall: Vh is m x m, no need for the big U
    return Vh[sv < 1e-9 * sv[0]].T


def lam_min(x, n, D, orders, C):
    mom = momenta(x, n, D)
    Q = bcj_basis_fast(mandelstam_D(mom), n, orders)
    M = Q.conj().T @ C @ Q / NC ** n
    return float(np.linalg.eigvalsh((M + M.conj().T) / 2).min().real)


def flatness(x, n, D):
    sv = np.linalg.svd(momenta(x, n, D), compute_uv=False)
    return float(sv[3] / sv[0]) if len(sv) > 3 else 0.0


def _run(args):
    D, seed, maxiter = args
    orders, C = setup(N_LEGS)
    C = C.real
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=(N_LEGS - 2) * (D - 1) + (D - 1))
    r = minimize(lam_min, x0, args=(N_LEGS, D, orders, C), method="Nelder-Mead",
                 options=dict(maxiter=maxiter, xatol=1e-10, fatol=1e-14, adaptive=True))
    s = mandelstam_D(momenta(r.x, N_LEGS, D))
    collinear = float(np.abs(s[np.triu_indices(N_LEGS, 1)]).min() / np.abs(s).max())
    return float(r.fun - FLOOR), flatness(r.x, N_LEGS, D), collinear, int(r.nfev), seed


def classify(flat, collinear):
    """Where a minimum sits: an exact collinear limit, near a planar event, or neither."""
    if collinear < 1e-10:
        return "collinear"
    return "near-planar" if flat < 1e-2 else "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", type=int, default=40)
    ap.add_argument("--maxiter", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    orders, C = setup(N_LEGS)
    s = mandelstam_D(momenta(np.random.default_rng(1).normal(size=(N_LEGS - 2) * 3 + 3), N_LEGS, 4))
    Q1, Q2 = bcj_basis_s(s, orders), bcj_basis_fast(s, N_LEGS, orders)
    dev = np.abs(Q1 @ Q1.conj().T - Q2 @ Q2.conj().T).max()
    t0 = time.time()
    for _ in range(20):
        lam_min(np.random.default_rng(2).normal(size=(N_LEGS - 2) * 3 + 3), N_LEGS, 4, orders, C.real)
    print(f"fast BCJ basis agrees with bcj_basis_s: projector deviation {dev:.1e}; "
          f"{(time.time() - t0) / 20 * 1e3:.1f} ms per evaluation", flush=True)
    out = {}
    for D in (4, 10):
        t0 = time.time()
        nst = args.starts if D == 4 else args.starts // 2
        with ProcessPoolExecutor(args.workers) as ex:
            res = sorted(ex.map(_run, [(D, 1000 * D + k, args.maxiter) for k in range(nst)]))
        runs = [dict(seed=sd, value_minus_floor=v, flatness=f, collinear=c, where=classify(f, c), nfev=e)
                for v, f, c, e, sd in res]
        kinds = {k: sum(r["where"] == k for r in runs) for k in ("collinear", "near-planar", "other")}
        out[f"D{D}"] = {"starts": nst, "min_minus_floor": res[0][0], "max_minus_floor": res[-1][0],
                        "within_1e-13": sum(v <= 1e-13 for v, *_ in res), "below_floor": sum(v < 0 for v, *_ in res),
                        "where": kinds, "runs": runs, "seconds": round(time.time() - t0)}
        print(f"D={D}: {nst} starts; lambda_min - 8/9 in [{res[0][0]:+.1e}, {res[-1][0]:+.1e}], "
              f"{out[f'D{D}']['within_1e-13']} within 1e-13, {out[f'D{D}']['below_floor']} below the floor; "
              f"minima: {kinds}  [{time.time() - t0:.0f}s]", flush=True)
    with open("crosscheck/data/bcj_floor_search.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
