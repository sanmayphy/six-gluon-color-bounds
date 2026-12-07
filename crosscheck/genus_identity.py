"""Genus decomposition of the bilinear colour form on Parke-Taylor vectors (U(N), any N).

For U(N) generators with Tr(T^a T^b) = delta, sum_a Tr_sigma(a) Tr_tau(a) = N^{cyc(sigma o tau)} (cyclic
permutations composed). The conjecture PT^T (C/N^n - (1 - 1/N^2)) PT = 0 for all N is equivalent to
    F_g(z) = sum_{sigma, tau : cyc = n - 2g} PT_sigma(z) PT_tau(z) = P, -P, 0, 0, ...   for g = 0, 1, 2, ...
with P = (-1)^n sum_sigma PT_sigma(z)^2 (sums over the (n-1)! cyclic orderings).
"""
import itertools
import sys

import numpy as np

from amplab.chy import pt_vectors
from amplab.gluon_bg import canonical_orders


def cycle_count_matrix(n):
    orders = canonical_orders(n)
    perms = []
    for o in orders:  # cyclic permutation sending o_k -> o_{k+1}
        p = np.empty(n, int)
        for k in range(n):
            p[o[k]] = o[(k + 1) % n]
        perms.append(p)
    P = np.array(perms)                                  # (m, n)
    m = len(P)
    cyc = np.zeros((m, m), np.int8)
    for i in range(m):
        comp = P[:, P[i]]                                # comp[j] = P_j o P_i
        seen = np.zeros((m, n), bool)
        count = np.zeros(m, int)
        for start in range(n):
            new = ~seen[:, start]
            count += new
            cur = np.full(m, start)
            for _ in range(n):
                seen[np.arange(m), cur] |= new
                cur = comp[np.arange(m), cur]
        cyc[i] = count
    return orders, cyc


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for n in [int(a) for a in sys.argv[1:]] or (4, 5, 6, 7):
        orders, cyc = cycle_count_matrix(n)
        z = rng.normal(size=(20, n)) + 1j * rng.normal(size=(20, n))
        V = pt_vectors(np.stack([np.ones_like(z), z], -1), orders)       # (20, m)
        Pn = (-1) ** n * (V**2).sum(1)
        gs = sorted(set((n - cyc.ravel()) // 2))
        line = []
        for g in gs:
            M = (cyc == n - 2 * g).astype(float)
            F = np.einsum("ps,st,pt->p", V, M, V)
            line.append(f"g={g}: F/P = {np.median((F / Pn).real):+.6f} (spread {np.abs(F / Pn - np.median(F / Pn)).max():.0e})")
        print(f"n={n}: " + "; ".join(line))
