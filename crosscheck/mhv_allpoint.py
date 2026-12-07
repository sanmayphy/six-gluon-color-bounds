"""All-n structure of the MHV colour floor (notes, Sec. "All-n structure").

For Parke-Taylor vectors PT(z) at n punctures and the U(N) colour form C_N[sigma, tau] = N^cyc(sigma tau^-1):
  (1) genus partial sums Gamma_k = H_0 + ... + H_k, with r = (1 - 1/N^2)(1 + sum_k N^-2k Gamma_k / L);
      truncation: Gamma_k = 0 for k > max(0, floor((n-4)/2)) on KK vectors (random KK vectors and PT vectors);
  (2) positivity of every Gamma_k on PT vectors (random complex punctures);
  (3) equality locus: all Gamma_k vanish when n-1 punctures are concyclic (real), not for n-2;
  (4) polarized identity in residue form: R_j^T (C_N - (N^n - N^(n-2))) R_l = 0 for all j, l, complex shared
      punctures and several (also non-integer) N;
  (5) the double-pole coefficients of the induction: 2N (unmarked collision) and N (collision with a marked leg),
      for both sides.

Usage: python -m crosscheck.mhv_allpoint [--nmax 8]      (n = 8 builds a 5040 x 5040 cycle matrix, ~30 s)
Output: printed checks and crosscheck/data/mhv_allpoint.json
"""

import argparse
import json

import numpy as np

from amplab.chy import pt_vectors
from amplab.gluon_bg import canonical_orders
from crosscheck.colour_structure import kk_matrix


def cycle_matrix(n):
    """cyc(sigma tau^-1) for all pairs of canonical orderings (int8, m x m)."""
    orders = canonical_orders(n)
    m = len(orders)
    perm = np.zeros((m, n), np.int16)
    for i, o in enumerate(orders):
        for k in range(n):
            perm[i, o[k]] = o[(k + 1) % n]
    inv = np.argsort(perm, axis=1).astype(np.int16)
    cyc = np.zeros((m, m), np.int8)
    ar = np.arange(m)
    for i in range(m):
        comp = perm[i][inv]
        seen = np.zeros((m, n), bool)
        cnt = np.zeros(m, np.int8)
        for s in range(n):
            new = ~seen[:, s]
            cnt += new
            cur = np.full(m, s)
            for _ in range(n):
                seen[ar, cur] |= new
                cur = comp[ar, cur]
        cyc[i] = cnt
    return orders, cyc


def partial_sums(V, cyc, n):
    """Gamma_k / L for k = 1..(n-1)//2, per row of V (vectors over orderings)."""
    L = (np.abs(V) ** 2).sum(1)
    H = [np.real(np.einsum("ps,ps->p", V.conj(), V @ (cyc == n - 2 * g).astype(np.float64).T))
         for g in range((n - 1) // 2 + 1)]
    return np.cumsum(H, 0)[1:] / L


def residue_vectors(orders, x):
    """R_j (n-1, m): PT(x, u) = sum_j R_j / (u - x_j), leg n-1 free, x the n-1 shared punctures."""
    n = len(orders[0])
    last = n - 1

    def pt(o, z):
        return 1 / np.prod([z[o[k]] - z[o[(k + 1) % len(o)]] for k in range(len(o))])

    R = np.zeros((n - 1, len(orders)), complex)
    for i, o in enumerate(orders):
        k = o.index(last)
        a, b = o[k - 1], o[(k + 1) % n]
        p = pt(tuple(v for v in o if v != last), x)
        R[b, i] += p
        R[a, i] -= p
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nmax", type=int, default=8)
    args = ap.parse_args()
    rng = np.random.default_rng(2026)
    out = {}
    cycs = {}
    for n in range(4, args.nmax + 1):
        orders, cyc = cycle_matrix(n)
        cycs[n] = (orders, cyc)
        kmax = max(0, (n - 4) // 2)
        # (1) truncation on random KK vectors and PT vectors
        K = kk_matrix(n)
        W = (K @ (rng.normal(size=(K.shape[1], 50)) + 1j * rng.normal(size=(K.shape[1], 50)))).T
        z = rng.normal(size=(400, n)) + 1j * rng.normal(size=(400, n))
        V = pt_vectors(np.stack([np.ones_like(z), z], -1), orders)
        GK, GP = partial_sums(W, cyc, n), partial_sums(V, cyc, n)
        trunc_kk = float(np.abs(GK[kmax:]).max()) if kmax < len(GK) else 0.0
        trunc_pt = float(np.abs(GP[kmax:]).max()) if kmax < len(GP) else 0.0
        # (2) positivity of the surviving Gamma_k on PT vectors; indefiniteness on KK vectors
        pos = {f"Gamma_{k + 1}": dict(min_pt=float(GP[k].min()), min_kk=float(GK[k].min())) for k in range(kmax)}
        # (3) equality locus
        eq = {}
        for nreal in (n - 1, n - 2):
            zr = rng.normal(size=(100, n)) + 0j
            zr[:, nreal:] += 1j * rng.normal(size=(100, n - nreal))
            G = partial_sums(pt_vectors(np.stack([np.ones_like(zr), zr], -1), orders), cyc, n)
            eq[f"{nreal}_concyclic_max_abs_Gamma"] = float(np.abs(G[:max(kmax, 1)]).max())
        # (4) polarized identity, residue form
        x = rng.normal(size=n - 1) + 1j * rng.normal(size=n - 1)
        R = residue_vectors(orders, x)
        pol = 0.0
        for N in (2.0, 3.0, 4.7):
            CN = N ** cyc.astype(np.float64)
            lhs = R @ CN @ R.T
            pol = max(pol, float(np.abs(lhs - (N ** n - N ** (n - 2)) * (R @ R.T)).max() / np.abs(lhs).max()))
        out[n] = dict(kmax=kmax, truncation_kk=trunc_kk, truncation_pt=trunc_pt, positivity=pos,
                      equality=eq, polarized=pol)
        print(f"n={n}: Gamma_k=0 for k>{kmax}: KK {trunc_kk:.0e}, PT {trunc_pt:.0e} | "
              + "; ".join(f"{k}: min PT {v['min_pt']:.2e} (KK {v['min_kk']:.2f})" for k, v in pos.items())
              + f" | (n-1)-concyclic {eq[f'{n - 1}_concyclic_max_abs_Gamma']:.0e}, (n-2) {eq[f'{n - 2}_concyclic_max_abs_Gamma']:.1e}"
              + f" | polarized {pol:.0e}")
    # (5) double-pole coefficients of the induction at m = 6 shared punctures (n = 7), N = 3
    if args.nmax >= 7:
        N, m = 3.0, 6
        orders7, cyc7 = cycs[7]
        orders6, cyc6 = cycs[6]
        x = rng.normal(size=m) + 1j * rng.normal(size=m)
        j, l, p = 0, 1, 5
        lam = lambda k: N ** k - N ** (k - 2)
        coef = {}
        for q, label in ((3, "unmarked"), (0, "marked")):
            red = [v for v in range(m) if v != p]
            Rr = residue_vectors(orders6, x[red])
            xx = x.copy()
            w = 1e-4
            xx[q], xx[p] = x[q] + w / 2, x[q] - w / 2
            Rm = residue_vectors(orders7, xx)
            jr, lr = red.index(j), red.index(l)
            lhs = w * w * (Rm[j] @ (N ** cyc7.astype(float)) @ Rm[l]) / (Rr[jr] @ (N ** cyc6.astype(float)) @ Rr[lr])
            rhs = w * w * lam(7) * (Rm[j] @ Rm[l]) / (lam(6) * (Rr[jr] @ Rr[lr]))
            coef[label] = dict(lhs=float(lhs.real), rhs=float(rhs.real))
        out["double_pole_coefficients_N3"] = coef
        print(f"double-pole coefficients (N=3; expect 2N=6 unmarked, N=3 marked): {coef}")
    with open("crosscheck/data/mhv_allpoint.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
