"""Exact (rational) spectra of r on the Kleiss-Kuijf subspace, n = 4..7, N = 3.

On KK vectors the SU(N) colour sum equals the U(N) one, C[sigma, tau] = N^cyc(sigma tau^-1), an integer matrix,
and the KK map K (orderings x DDM basis) has integer entries. r on span(K) is the generalized eigenvalue problem
    (K^T C K) v = lambda N^n (K^T K) v .
Each claimed eigenvalue lambda = p/q with multiplicity m is certified exactly: the integer matrix
q (K^T C K) - p N^n (K^T K) has rank dim - m (fraction-free Gaussian elimination over the integers), and the
multiplicities add up to dim = (n-2)!. Candidates come from a floating-point solve.

Usage: python -m crosscheck.kk_spectra_exact
Output: crosscheck/data/kk_spectra_exact.json
"""

import json
from fractions import Fraction

import numpy as np
import scipy.linalg as sla

from crosscheck.colour_structure import kk_matrix
from crosscheck.mhv_allpoint import cycle_matrix

NC = 3


def int_rank(M):
    """Exact rank of an integer matrix (Bareiss fraction-free elimination on Python ints)."""
    A = [[int(x) for x in row] for row in M]
    rows, cols = len(A), len(A[0])
    rank, prev = 0, 1
    for c in range(cols):
        piv = next((r for r in range(rank, rows) if A[r][c] != 0), None)
        if piv is None:
            continue
        A[rank], A[piv] = A[piv], A[rank]
        for r in range(rank + 1, rows):
            for k in range(c + 1, cols):
                A[r][k] = (A[r][k] * A[rank][c] - A[r][c] * A[rank][k]) // prev
            A[r][c] = 0
        prev = A[rank][c]
        rank += 1
        if rank == rows:
            break
    return rank


def main():
    out = {}
    for n in (4, 5, 6, 7):
        _, cyc = cycle_matrix(n)
        C = np.power(NC, cyc.astype(np.int64))                 # integer U(3) colour matrix
        K = np.rint(kk_matrix(n)).astype(np.int64)
        M, G = K.T @ C @ K, K.T @ K                            # integers
        dim = M.shape[0]
        ev = sla.eigh(M.astype(float), NC ** n * G.astype(float), eigvals_only=True)
        cands = sorted({Fraction(float(x)).limit_denominator(5000) for x in ev})
        spec, total = [], 0
        for lam in cands:
            A = lam.denominator * M - lam.numerator * NC ** n * G
            mult = dim - int_rank(A.tolist())
            if mult > 0:
                spec.append([str(lam), mult])
                total += mult
        out[n] = dict(dim=dim, spectrum=spec, multiplicities_sum=total, complete=(total == dim))
        print(f"n={n}: dim {dim}, exact spectrum {spec}, certified complete: {total == dim}", flush=True)
    with open("crosscheck/data/kk_spectra_exact.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
