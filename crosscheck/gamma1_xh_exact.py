"""Exact proof that Gamma_1 = 2 X_h on the Kleiss-Kuijf subspace at six points.

Gamma_1 = H_0 + H_1 is the partial genus sum of Lemma 7 (pairs with cyc(sigma tau^-1) in {6, 4}); X_h is the
Mangano-Parke (D.25) interference term, X_h = sum_sigma sum_i conj(A_sigma) A_{sigma pi_i}. Both are Hermitian forms
with integer matrices on C^{O_6}. The KK subspace is the image of the integer matrix K (orderings x DDM basis), so
the identity holds on it if and only if the 24 x 24 integer matrix K^T (M_Gamma1 - 2 M_X) K vanishes. This is checked
in exact integer arithmetic. Also reported: the cycle type of the edge-disjoint pairs, and that the difference is
nonzero on the full space C^120 (the KK relations are essential).

Usage: python -m crosscheck.gamma1_xh_exact
"""

import collections

import numpy as np

from crosscheck.colour_structure import _canon, kk_matrix
from crosscheck.mhv_allpoint import cycle_matrix

CROSS = [(0, 2, 4, 1, 5, 3), (0, 4, 2, 5, 1, 3), (0, 2, 5, 3, 1, 4)]   # pi_1, pi_2, pi_3 of Mangano-Parke (D.25)


def main():
    orders, cyc = cycle_matrix(6)
    idx = {o: i for i, o in enumerate(orders)}
    MX = np.zeros((len(orders),) * 2, dtype=object)
    for i, s in enumerate(orders):
        for c in CROSS:
            MX[i, idx[_canon(tuple(s[k] for k in c))]] += 1
    MG = ((cyc == 6) | (cyc == 4)).astype(object)
    K = np.rint(kk_matrix(6)).astype(np.int64).astype(object)
    R = K.T.dot(MG - 2 * MX).dot(K)                       # Python-int arithmetic throughout
    print("cycle counts c(sigma tau^-1) of the edge-disjoint pairs:", dict(collections.Counter(cyc[MX > 0].tolist())))
    print("M_Gamma1 - 2 M_X nonzero on C^120:", any(v != 0 for v in (MG - 2 * MX).ravel()))
    print("K^T (M_Gamma1 - 2 M_X) K == 0 exactly:", all(v == 0 for v in R.ravel()), f"({R.shape[0]}x{R.shape[1]})")


if __name__ == "__main__":
    main()
