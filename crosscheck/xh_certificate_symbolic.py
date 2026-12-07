"""Independent symbolic verification of the six-point sum-of-squares identity (Theorem 12), sharing no code with
crosscheck/xh_certificate.py.

Everything is rebuilt from the definitions of the paper:
  PT factors via V * PT_tau = (-1)^{#descending cycle edges} * prod_{pairs not in the cycle} (x_i - x_j);
  X_h pairs (sigma, sigma o pi_i) with the Mangano-Parke relabellings pi = 135264, 153624, 136425 (acting on positions);
  perfect matchings, d_ij, W, brackets [Q] = det of 4 lifted rows, Bhat_ij = (-1)^(i+j+1) [complement], T_M, Y_{M,e}.
Checks:
  A. complexified identity  V(z)V(w) X(z,w) W = -3 sum T'^2 + sum Y'^2  (rows (1, z, w, z w)) expanded exactly as an
     integer polynomial in (z4, z5, z6, w4, w5, w6) on the gauge slice z_{1,2,3} = w_{1,2,3} = (0, 1, -1): the
     difference is the zero polynomial (no interpolation argument needed);
  B. the real identity  |V|^2 X_h W = 192 sum T^2 + 16 sum Y^2  (rows (1, x, y, x^2 + y^2)) expanded exactly in
     (x4, y4, x5, y5, x6, y6) with z_{1,2,3} = (0, 1, -1) (a slice reachable by complex Moebius maps acting on z and,
     conjugated, on z-bar);
  C. both sides of A at random rational points without gauge fixing, in exact arithmetic (tests Moebius covariance).
Usage: python -m crosscheck.xh_certificate_symbolic
"""

import itertools
import random
import time
from fractions import Fraction

import sympy as sp

N = 6
ORDERS = [(0,) + p for p in itertools.permutations(range(1, N))]
PI = [tuple(int(c) - 1 for c in s) for s in ("135264", "153624", "136425")]
PAIRS = [(i, j) for i in range(N) for j in range(i + 1, N)]
MATCHINGS = []
for a in PAIRS:
    for b in PAIRS:
        for c in PAIRS:
            if a < b < c and len(set(a + b + c)) == N:
                MATCHINGS.append((a, b, c))
assert len(MATCHINGS) == 15


def v_pt(order, x):
    """V(x) * PT_order(x) as a product: V / prod_k (x_{o_k} - x_{o_{k+1}})."""
    edges = {tuple(sorted((order[k], order[(k + 1) % N]))) for k in range(N)}
    sign = (-1) ** sum(order[k] > order[(k + 1) % N] for k in range(N))
    out = sign
    for i, j in PAIRS:
        if (i, j) not in edges:
            out *= x[i] - x[j]
    return out


def mp_pairs():
    return [(s, tuple(s[k] for k in p)) for s in ORDERS for p in PI]


def det4(rows):
    return sp.Matrix(rows).det(method="berkowitz")


def sides(z, w, rows, mul=lambda a, b: a * b):
    """(P W, list of bracket functions) for points z, w and lifted rows; generic in the arithmetic."""
    P = 0
    for s, t in mp_pairs():
        P += v_pt(s, w) * v_pt(t, z)
    d = {(i, j): (z[i] - z[j]) * (w[i] - w[j]) for i, j in PAIRS}
    d.update({(j, i): v for (i, j), v in list(d.items())})   # d_ij is symmetric
    W = sum(d[a] * d[b] * d[c] for a, b, c in MATCHINGS)
    br = {}
    for i, j in PAIRS:
        comp = [q for q in range(N) if q not in (i, j)]
        br[(i, j)] = (-1) ** (i + j + 1) * det4([rows[q] for q in comp])

    def B(i, j):
        return br[(i, j)] if i < j else -br[(j, i)]

    T2 = 0
    Y2 = 0
    for M in MATCHINGS:
        T = B(*M[0]) * B(*M[1]) * B(*M[2])
        T2 += T * T
        for e in M:
            (a1, a2), (b1, b2) = [p for p in M if p != e]
            Bc, Bd = B(a1, b1) * B(a2, b2), B(a1, b2) * B(a2, b1)
            dc, dd = d[(a1, b1)] * d[(a2, b2)], d[(a1, b2)] * d[(a2, b1)]
            Y = B(a1, a2) * B(b1, b2) * (dc - dd) - d[(a1, a2)] * d[(b1, b2)] * (Bc + Bd)
            Y2 += Y * Y
    return P * W, T2, Y2


def check_complexified():
    z4, z5, z6, w4, w5, w6 = gens = sp.symbols("z4 z5 z6 w4 w5 w6")
    z = [sp.Integer(0), sp.Integer(1), sp.Integer(-1), z4, z5, z6]
    w = [sp.Integer(0), sp.Integer(1), sp.Integer(-1), w4, w5, w6]
    rows = [[1, z[i], w[i], z[i] * w[i]] for i in range(N)]
    t0 = time.time()
    lhs, T2, Y2 = sides(z, w, rows)
    diff = sp.Poly(sp.expand(lhs + 3 * T2 - Y2), *gens, domain="ZZ")
    L = sp.Poly(sp.expand(lhs), *gens, domain="ZZ")
    print(f"A. complexified identity on the gauge slice: P W has {len(L.terms())} monomials, "
          f"degrees {L.degree_list()}; difference is zero: {diff.is_zero}  [{time.time() - t0:.0f}s]", flush=True)
    return diff.is_zero


def check_real():
    xs = sp.symbols("x4 y4 x5 y5 x6 y6", real=True)
    x4, y4, x5, y5, x6, y6 = xs
    zc = [sp.Integer(0), sp.Integer(1), sp.Integer(-1), x4 + sp.I * y4, x5 + sp.I * y5, x6 + sp.I * y6]
    wc = [sp.conjugate(v) for v in zc]
    wc = [sp.Integer(0), sp.Integer(1), sp.Integer(-1), x4 - sp.I * y4, x5 - sp.I * y5, x6 - sp.I * y6]
    X = [0, 1, -1, x4, x5, x6]
    Yc = [0, 0, 0, y4, y5, y6]
    rows = [[1, X[i], Yc[i], X[i] ** 2 + Yc[i] ** 2] for i in range(N)]
    t0 = time.time()
    lhs, T2, Y2 = sides(zc, wc, rows)
    diff = sp.expand(lhs - 192 * T2 - 16 * Y2)
    zero = sp.Poly(diff, *xs, domain="QQ_I").is_zero if diff != 0 else True
    print(f"B. real identity with constants 192 and 16, expanded in (x, y): difference is zero: {zero}  "
          f"[{time.time() - t0:.0f}s]", flush=True)
    return zero


def check_random(npts=6, seed=1):
    rnd = random.Random(seed)
    ok = True
    for _ in range(npts):
        z = [Fraction(rnd.randint(-50, 50), rnd.randint(1, 9)) for _ in range(N)]
        w = [Fraction(rnd.randint(-50, 50), rnd.randint(1, 9)) for _ in range(N)]
        rows = [[1, z[i], w[i], z[i] * w[i]] for i in range(N)]
        rows = [[sp.Rational(v.numerator, v.denominator) if isinstance(v, Fraction) else v for v in r] for r in rows]
        zs = [sp.Rational(v.numerator, v.denominator) for v in z]
        ws = [sp.Rational(v.numerator, v.denominator) for v in w]
        lhs, T2, Y2 = sides(zs, ws, rows)
        ok &= sp.simplify(lhs + 3 * T2 - Y2) == 0
    print(f"C. complexified identity at {npts} random rational points without gauge fixing: {ok}", flush=True)
    return ok


def main():
    a = check_complexified()
    c = check_random()
    b = check_real()
    print("ALL CHECKS PASSED" if (a and b and c) else "CHECK FAILED")


if __name__ == "__main__":
    main()
