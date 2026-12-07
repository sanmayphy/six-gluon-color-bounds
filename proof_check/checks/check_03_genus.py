"""Part 3: genus expansion and partial sums (tags C3.x)."""

import numpy as np
import sympy as sp

from common import O, RNG, check, compose, cycles, hat, inverse, kk_matrix, summary

Nsym = sp.Symbol("N")


def genus_matrix(n):
    orders = O(n)
    return np.array([[(n - cycles(compose(hat(s), inverse(hat(t))))) // 2 for t in orders] for s in orders])


ok = True
for n in range(3, 8):
    orders = O(n)
    c = np.array([[cycles(compose(hat(s), inverse(hat(t)))) for t in orders] for s in orders])
    G = (n - 1) // 2
    ok &= bool(np.all((n - c) % 2 == 0) and c.min() >= 1 and c.max() <= n
               and np.all((c == n) == np.eye(len(orders), dtype=bool)) and (n - c).max() // 2 <= G)
import itertools
from collections import Counter


def pmat(p, n):
    """Permutation matrix of Sec. 3.1, (P_p)_{lm} = delta_{l, p(m)}: column m holds one 1, in row p(m)."""
    P = np.zeros((n, n), dtype=int)
    for m in range(1, n + 1):
        P[p[m] - 1, m - 1] = 1
    return P


def zrank(M):
    """Exact rank over Q of an integer matrix (fraction-free elimination on Python integers)."""
    M = [[int(x) for x in row] for row in M]
    r = 0
    for col in range(len(M[0]) if M else 0):
        piv = next((i for i in range(r, len(M)) if M[i][col] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        for i in range(r + 1, len(M)):
            if M[i][col]:
                a, b = M[r][col], M[i][col]
                M[i] = [a * x - b * y for x, y in zip(M[i], M[r])]
        r += 1
    return r


def inversions(p):
    """Number of pairs l < m with p(l) > p(m); (-1)^inversions is the sign, independently of cycle counting."""
    keys = sorted(p)
    return sum(p[keys[i]] > p[keys[j]] for i in range(len(keys)) for j in range(i + 1, len(keys)))


# the n = 4 example and its matrices, as printed in Sec. 3.1
st, tu = hat((1, 2, 3, 4)), hat((1, 2, 4, 3))
pi = compose(st, inverse(tu))
I4 = np.eye(4, dtype=int)
Ps, Pt, Pti, Ppi = pmat(st, 4), pmat(tu, 4), pmat(inverse(tu), 4), pmat(pi, 4)
printed = {"Ps": [[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
           "Pt": [[0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]],
           "Pti": [[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0]],
           "Ppi": [[0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]],
           "diff": [[0, 0, -1, 1], [0, 0, 0, 0], [0, 1, 0, -1], [0, -1, 1, 0]]}
S = I4[:, [0, 3, 2, 1]]                                  # basis listed as e1, e4, e3, e2
block = np.zeros((4, 4), dtype=int)
block[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
block[3, 3] = 1
D = Ps - Pt
ok_a = (pi == {1: 4, 4: 3, 3: 1, 2: 2} and cycles(pi) == 2
        and all((M_ == printed[k]).all() for M_, k in ((Ps, "Ps"), (Pt, "Pt"), (Pti, "Pti"), (Ppi, "Ppi"), (D, "diff")))
        and (Pti == Pt.T).all() and (Ps @ Pti == Ppi).all() and (S.T @ Ppi @ S == block).all()
        and np.trace(Ppi) == 1 and np.trace(Ps) == np.trace(Pt) == 0
        and sp.Matrix(Ps).det() == -1 and sp.Matrix(Pti).det() == -1 and sp.Matrix(Ppi).det() == 1
        and not ((Ppi - I4) @ np.array([1, 0, 1, 1])).any() and not ((Ppi - I4) @ np.array([0, 1, 0, 0])).any()
        and zrank(Ppi - I4) == 2 and zrank(D) == 2 and not D[:, 0].any()
        and (D[:, 1:] == np.array([I4[2] - I4[3], I4[3] - I4[0], I4[0] - I4[2]]).T).all())
check("C3.1a", "n=4 example: hat(1234) hat(1243)^-1 = (1 4 3)(2), c = 2; matrices, product, block form, trace, "
      "determinants, fixed vectors, P_s - P_t of rank 2, as printed", bool(ok_a))

# the matrix facts (3.Pmat) and (3.rank) in general
ok_c = True
for n in range(2, 7):
    perms = [dict(zip(range(1, n + 1), q)) for q in itertools.permutations(range(1, n + 1))]
    mats = [pmat(p, n) for p in perms]
    In = np.eye(n, dtype=int)
    pairs = (itertools.product(range(len(perms)), repeat=2) if n <= 5
             else (tuple(RNG.integers(0, len(perms), 2)) for _ in range(3000)))
    for i, j in pairs:
        ok_c &= bool((mats[i] @ mats[j] == pmat(compose(perms[i], perms[j]), n)).all())
    for p, P in zip(perms, mats):
        c = cycles(p)
        ok_c &= bool((pmat(inverse(p), n) == P.T).all() and (P.T @ P == In).all())
        ok_c &= int(np.trace(P)) == sum(p[m] == m for m in p)
        ok_c &= sp.Matrix(P).det() == (-1) ** inversions(p) == (-1) ** (n - c)
        ok_c &= n - zrank(P - In) == c
for n in range(3, 9):
    orders = O(n)
    hats = {t: hat(t) for t in orders}
    Pm = {t: pmat(hats[t], n) for t in orders}
    for s in (orders if n <= 6 else [tuple(range(1, n + 1))]):
        hsi = inverse(hats[s])
        for t in orders:
            p, Dst = compose(hats[s], inverse(hats[t])), Pm[s] - Pm[t]
            ok_c &= zrank(Dst) == n - cycles(p)
            # trace = legs with the same left-hand neighbour = zero columns of P_s - P_t (same right-hand neighbour)
            hti = inverse(hats[t])
            ok_c &= (int(np.trace(pmat(p, n))) == sum(hsi[k] == hti[k] for k in hsi)
                     == sum(not Dst[:, m].any() for m in range(n)))
for n, Ns in ((4, (2, 3)), (5, (2,))):
    for N in Ns:
        R = np.array(list(itertools.product(range(N), repeat=n)))      # every assignment of colour indices
        for s in O(n):
            for t in O(n):
                hs, hti = hat(s), inverse(hat(t))
                p = compose(hs, hti)
                fixed = int((R @ pmat(p, n).T == R).all(axis=1).sum())   # r with P_pi r = r
                glued = np.ones((len(R), len(R)), dtype=bool)            # explicit sum over r and u of (3.glue)
                for m in range(1, n + 1):
                    glued &= R[:, m - 1][:, None] == R[:, hti[m] - 1][None, :]
                    glued &= R[:, hs[m] - 1][:, None] == R[:, m - 1][None, :]
                ok_c &= int(glued.sum()) == fixed == N ** cycles(p)
check("C3.1c", "P_p P_q = P_pq, P_p^-1 = P_p^T, tr = fixed points, det = (-1)^inversions = (-1)^(n-c), dim ker(P - 1) "
      "= c on S_n, n <= 6; n - c = rank(P_s - P_t), tr P_(s t^-1) = shared neighbours (all pairs n <= 6, a row at "
      "n = 7, 8); colour sum = #{r: P r = r} = N^c (n = 4, 5)", bool(ok_c))
table = {3: [1, 1], 4: [1, 5], 5: [1, 15, 8], 6: [1, 35, 84], 7: [1, 70, 469, 180]}
ok_t = True
for n, row in table.items():
    gm_ = np.array([[(n - cycles(compose(hat(s_), inverse(hat(t_))))) // 2 for t_ in O(n)] for s_ in O(n)])
    for r_ in gm_:
        cnt = Counter(r_.tolist())
        ok_t &= [cnt.get(g, 0) for g in range(len(row))] == row and sum(row) == len(O(n))
check("C3.1b", "genus count table, every row, n = 3..7", ok_t)
check("C3.1", "c(hat s hat t^-1) = n mod 2, 1 <= c <= n, c = n iff s = t, g <= floor((n-1)/2), n = 3..7", ok)


def rand_vec(m, zero_sum=False):
    v = [sp.Rational(int(x), 7) + sp.I * sp.Rational(int(y), 5) for x, y in RNG.integers(-9, 10, size=(m, 2))]
    if zero_sum:
        v[-1] = -sum(v[:-1])
    return sp.Matrix(v)


ok2 = ok3 = ok4 = ok5 = ok6 = True
for n in range(4, 8):
    gm = genus_matrix(n)
    m = gm.shape[0]
    G = (n - 1) // 2
    A = rand_vec(m)
    Ac = A.conjugate().T
    H = [(Ac * sp.Matrix(m, m, lambda i, j: 1 if gm[i, j] == g else 0) * A)[0] for g in range(G + 1)]
    CN = sp.Matrix(m, m, lambda i, j: Nsym ** (n - 2 * gm[i, j]))
    ok2 &= sp.expand((Ac * CN * A)[0] - sum(Nsym ** (n - 2 * g) * H[g] for g in range(G + 1))) == 0
    ok2 &= sp.simplify(H[0] - (Ac * A)[0]) == 0
    ok3 &= sp.expand(sum(H) - abs(sum(A)) ** 2) == 0
    # zero-sum vector: partial-sum formula, symbolic in N
    A = rand_vec(m, zero_sum=True)
    Ac = A.conjugate().T
    H = [sp.expand((Ac * sp.Matrix(m, m, lambda i, j: 1 if gm[i, j] == g else 0) * A)[0]) for g in range(G + 1)]
    Gam = [sum(H[:k + 1]) for k in range(G + 1)]
    lhs = sp.expand((Ac * CN * A)[0])
    ok4 &= sp.expand(lhs - (Nsym ** 2 - 1) * sum(Nsym ** (n - 2 - 2 * k) * Gam[k] for k in range(G))) == 0
    L = H[0]
    r = lhs / (Nsym ** n * L)
    ok4 &= sp.simplify(r - (1 - Nsym ** -2) * (1 + sum(Nsym ** (-2 * k) * Gam[k] / L for k in range(1, G)))) == 0
    if n == 6:
        ok5 &= sp.simplify(r - (1 - Nsym ** -2) * (1 + Nsym ** -2 * (L + H[1]) / L)) == 0
    if n % 2 == 1:
        ok6 &= sp.expand(Gam[G - 1] + H[G]) == 0
H0s, H1s = sp.symbols("H0 H1")
ok4a = sp.expand(Nsym**6 * H0s + Nsym**4 * H1s + Nsym**2 * (-H0s - H1s)
                 - (Nsym**2 - 1) * (Nsym**4 * H0s + Nsym**2 * (H0s + H1s))) == 0
H0s5 = H0s
ok4a &= sp.expand(Nsym**5 * H0s + Nsym**3 * H1s + Nsym * (-H0s - H1s)
                  - (Nsym**2 - 1) * (Nsym**3 * H0s + Nsym * (H0s + H1s))) == 0
check("C3.4a", "explicit elimination of H_2 at n = 5 and n = 6 (SymPy)", ok4a)
check("C3.2", "A^dag C_N A = sum_g N^(n-2g) H_g and H_0 = A^dag A (N symbolic, n = 4..7)", ok2)
check("C3.3", "Gamma_gmax = sum_g H_g = |sum_sigma A_sigma|^2 (n = 4..7)", ok3)
check("C3.4", "partial-sum formula for A^dag C_N A and r, N symbolic, sum A = 0 (n = 4..7)", ok4)
check("C3.5", "n = 6: r = (1 - N^-2)(1 + N^-2 (L + H_1)/L)", ok5)
check("C3.6", "odd n: Gamma_(G-1) = -H_G (n = 5, 7)", ok6)

# KK matrix sanity: A = K A_DDM on Parke--Taylor vectors (they satisfy KK)
from common import PT, canonical, random_punctures, rel
dev = 0
for n in (4, 5, 6, 7):
    Kn, basis = kk_matrix(n)
    zz = random_punctures(n)
    Avec = np.array([PT(s_, zz) for s_ in O(n)])
    dev = max(dev, rel(Kn.astype(float) @ np.array([PT(canonical(b_), zz) for b_ in basis]), Avec))
check("C3.K", "KK matrix from BHPZ (1.157) reproduces PT vectors, n = 4..7", dev)

# Finding 3.1 at n = 5: H_2 vanishes on the KK subspace (exact), but not on zero-sum vectors
gm = genus_matrix(5)
K, _ = kk_matrix(5)
Ksp = sp.Matrix(K.tolist())
MH2 = sp.Matrix(gm.shape[0], gm.shape[1], lambda i, j: 1 if gm[i, j] == 2 else 0)
kk_zero = (Ksp.T * MH2 * Ksp) == sp.zeros(Ksp.shape[1], Ksp.shape[1])
A = rand_vec(24, zero_sum=True)
generic_nonzero = sp.simplify((A.conjugate().T * MH2 * A)[0]) != 0
check("F3.1", "n = 5: K^T M_H2 K = 0 exactly (H_2 = 0 on KK), H_2 != 0 on a generic zero-sum vector",
      bool(kk_zero and generic_nonzero))

summary("check_03_genus")
