"""Sum-of-squares certificate for X_h >= 0 at six points (equivalently r_MHV >= 1 - 1/N^2 for SU(N), n = 6).

Notation (docs, Secs. 13-14):
  X_h = sum_{sigma, tau edge-disjoint} conj(PT_sigma) PT_tau     (the Mangano-Parke D.25 interference term)
  P   = |V|^2 X_h,  V = prod_{i<j} z_ij,   s_ij = |z_ij|^2,   W = sum over the 15 perfect matchings M of s_M > 0
  Z_i = (1, x_i, y_i, |z_i|^2) (lift to the paraboloid / null cone),   [Q] = det(Z_q)_{q in Q}, Q increasing,
  Bh_ij = (-1)^(i+j+1) [V minus {i,j}] for i < j,  Bh_ji = -Bh_ij   (= kappa * omega_i ^ omega_j, Gale dual in R^2).
  For a perfect matching M = {a, b, e} (duads):   T_M = Bh_a Bh_b Bh_e.
  For a duad e in M, with the other duads a = (a1, a2), b = (b1, b2):
      B_c = Bh_{a1 b1} Bh_{a2 b2},  B_d = Bh_{a1 b2} Bh_{a2 b1},  s_c = s_{a1 b1} s_{a2 b2},  s_d = s_{a1 b2} s_{a2 b1},
      Y_{M,e} = Bh_a Bh_b (s_c - s_d) - s_a s_b (B_c + B_d)      (independent of all orientation choices).
Theorem:   P * W = 192 sum_M T_M^2 + 16 sum_{(M,e)} Y_{M,e}^2      (15 + 45 squares),   hence X_h >= 0.

Complexified form: with w_i an independent variable in place of conj(z_i), rows (1, z_i, w_i, z_i w_i), the bracket
is multiplied by -2i and the identity becomes the integer identity  P W = -3 sum T'^2 + sum Y'^2.

Usage:
  python -m crosscheck.xh_certificate            # floating-point check on random configurations
  python -m crosscheck.xh_certificate --exact    # deterministic proof on a 5^6 grid (gauge z_{1,2,3} = w_{1,2,3} = (0,1,-1))
"""

import argparse
import itertools
import time
from fractions import Fraction

import numpy as np

CROSS = [(0, 2, 4, 1, 5, 3), (0, 4, 2, 5, 1, 3), (0, 2, 5, 3, 1, 4)]
ORDERS = [(0,) + p for p in itertools.permutations(range(1, 6))]
PAIRS = [(s, tuple(s[i] for i in c)) for s in ORDERS for c in CROSS]
DUADS = list(itertools.combinations(range(6), 2))
MATCHINGS = sorted({frozenset(frozenset(e) for e in (a, b, c))
                    for a in DUADS for b in DUADS for c in DUADS
                    if len(set(a) | set(b) | set(c)) == 6}, key=lambda m: sorted(tuple(sorted(e)) for e in m))
assert len(MATCHINGS) == 15


def _det(rows):
    """Exact determinant (Laplace), works for ints / Fractions / complex."""
    if len(rows) == 1:
        return rows[0][0]
    return sum((-1) ** j * rows[0][j] * _det([r[:j] + r[j + 1:] for r in rows[1:]]) for j in range(len(rows)))


def sides(z, w, det=_det):
    """Return (P W, -3 sum T'^2 + sum Y'^2) for points z, w (w = conj z on the physical slice)."""
    n = range(6)
    s = lambda i, j: (z[i] - z[j]) * (w[i] - w[j])

    def u(o, x):  # V(x) / cyc_o(x): the Parke-Taylor factor times the Vandermonde
        V = 1
        for i, j in itertools.combinations(n, 2):
            V *= x[i] - x[j]
        c = 1
        for k in range(6):
            c *= x[o[k]] - x[o[(k + 1) % 6]]
        return Fraction(V, c) if isinstance(V, int) else V / c

    uz = {o: u(o, z) for o in ORDERS}
    uw = {o: u(o, w) for o in ORDERS}
    P = sum(uw[a] * uz[b] for a, b in PAIRS)
    W = 0
    for M in MATCHINGS:
        term = 1
        for e in M:
            term *= s(*sorted(e))
        W += term
    rows = [[1, z[i], w[i], z[i] * w[i]] for i in n]
    br = {e: det([rows[q] for q in n if q not in e]) for e in DUADS}
    Bh = lambda i, j: (-1) ** (i + j + 1) * br[(i, j)] if i < j else -((-1) ** (i + j + 1)) * br[(j, i)]
    T2 = Y2 = 0
    for M in MATCHINGS:
        es = [tuple(sorted(e)) for e in M]
        T = Bh(*es[0]) * Bh(*es[1]) * Bh(*es[2])
        T2 += T * T
        for e in es:
            (a1, a2), (b1, b2) = [x for x in es if x != e]
            Bc, Bd = Bh(a1, b1) * Bh(a2, b2), Bh(a1, b2) * Bh(a2, b1)
            sc, sd = s(a1, b1) * s(a2, b2), s(a1, b2) * s(a2, b1)
            Y = Bh(a1, a2) * Bh(b1, b2) * (sc - sd) - s(a1, a2) * s(b1, b2) * (Bc + Bd)
            Y2 += Y * Y
    return P * W, -3 * T2 + Y2


def float_check(n_pts=200, seed=0):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_pts):
        z = list(rng.normal(size=6) + 1j * rng.normal(size=6))
        lhs, rhs = sides(z, [np.conj(x) for x in z], det=lambda r: np.linalg.det(np.array(r, complex)))
        worst = max(worst, abs(lhs - rhs) / abs(lhs))
    print(f"physical slice, {n_pts} random configurations: max relative |LHS - RHS| = {worst:.1e}")
    for _ in range(20):  # independent w (complexified identity)
        z = list(rng.normal(size=6) + 1j * rng.normal(size=6))
        w = list(rng.normal(size=6) + 1j * rng.normal(size=6))
        lhs, rhs = sides(z, w, det=lambda r: np.linalg.det(np.array(r, complex)))
        worst = max(worst, abs(lhs - rhs) / abs(lhs))
    print(f"including 20 configurations with independent w: max relative deviation = {worst:.1e}")


def exact_check():
    """Deterministic proof of the polynomial identity.

    Both sides transform as prod_i (c z_i + d)^(-4) (c' w_i + d')^(-4) under independent Moebius maps of z and w
    (each bracket row is (1, z_i) (x) (1, w_i)), so it suffices to take z_{1,2,3} = w_{1,2,3} = (0, 1, -1). The
    difference is then a polynomial of degree <= 4 in each of z4, z5, z6, w4, w5, w6; vanishing on a product of six
    5-point sets proves it is identically zero.
    """
    grids = [range(2 + 5 * k, 7 + 5 * k) for k in range(6)]  # pairwise distinct values, no collisions
    t0, count = time.time(), 0
    for z4, z5, z6, w4, w5, w6 in itertools.product(*grids):
        lhs, rhs = sides([0, 1, -1, z4, z5, z6], [0, 1, -1, w4, w5, w6])
        if lhs != rhs:
            raise AssertionError(f"identity fails at z=(.., {z4}, {z5}, {z6}), w=(.., {w4}, {w5}, {w6})")
        count += 1
    print(f"exact identity verified on all {count} grid points ({time.time() - t0:.0f} s): P W = -3 sum T'^2 + sum Y'^2")


def equality_check():
    """Converse of the equality statement: X_h = 0 whenever five of the six points are concyclic.

    By Moebius invariance put the five points on the real line, three of them at 0, 1, -1 (PSL2(R) is 3-transitive
    on RP^1). With w = conj(z) this is P(z, w) at z = (0, 1, -1, x4, x5, t), w = (0, 1, -1, x4, x5, u): a polynomial of
    degree <= 6 in x4, x5 and <= 3 in t, u. Vanishing on a 7 x 7 x 4 x 4 grid proves P = 0 there identically.
    """
    count = 0
    for x4, x5, t, u in itertools.product(range(2, 9), range(10, 17), range(20, 24), range(30, 34)):
        z, w = [0, 1, -1, x4, x5, t], [0, 1, -1, x4, x5, u]
        uz = {}
        for o in ORDERS:
            V = 1
            for i, j in itertools.combinations(range(6), 2):
                V *= z[i] - z[j]
            c = 1
            for k in range(6):
                c *= z[o[k]] - z[o[(k + 1) % 6]]
            uz[o] = Fraction(V, c)
        uw = {}
        for o in ORDERS:
            V = 1
            for i, j in itertools.combinations(range(6), 2):
                V *= w[i] - w[j]
            c = 1
            for k in range(6):
                c *= w[o[k]] - w[o[(k + 1) % 6]]
            uw[o] = Fraction(V, c)
        if sum(uw[a] * uz[b] for a, b in PAIRS) != 0:
            raise AssertionError((x4, x5, t, u))
        count += 1
    print(f"five concyclic points => X_h = 0: verified exactly on {count} grid points")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", action="store_true")
    args = ap.parse_args()
    float_check()
    if args.exact:
        exact_check()
        equality_check()
