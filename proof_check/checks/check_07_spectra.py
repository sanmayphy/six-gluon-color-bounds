"""Part 7: Rayleigh bounds, the KK subspace, exact KK spectra, textbook formula, reweighting efficiency (tags C7.1-C7.5, C7.17).

C7.17 reads the first paragraph of Sec. III, which defines the subspace S, from Paper I's source.
"""

import itertools
import re
from collections import Counter
from fractions import Fraction
from math import factorial

import numpy as np

from common import (C_N_matrix, O, PT, RNG, canonical, check, compose, cycles, hat, inverse, kk_matrix, paper_display, paper_text, random_punctures,
                    reverse, shuffles, strip_layout, summary)


def bareiss_rank(M):
    """Exact rank of an integer matrix (list of lists of Python ints) by fraction-free Gaussian elimination."""
    A = [list(map(int, row)) for row in M]
    m, n = len(A), len(A[0])
    rank, prev, row = 0, 1, 0
    for col in range(n):
        piv = next((i for i in range(row, m) if A[i][col] != 0), None)
        if piv is None:
            continue
        A[row], A[piv] = A[piv], A[row]
        for i in range(row + 1, m):
            for j in range(col + 1, n):
                A[i][j] = (A[i][j] * A[row][col] - A[i][col] * A[row][j]) // prev
            A[i][col] = 0
        prev = A[row][col]
        row += 1
        rank += 1
        if row == m:
            break
    return rank


# C7.2: 1^T K = 0 and full column rank
ok = True
KK = {}
for n in (4, 5, 6, 7):
    K, _ = kk_matrix(n)
    K = np.array(K, dtype=np.int64)
    KK[n] = K
    ok &= bool(np.all(K.sum(0) == 0)) and np.linalg.matrix_rank(K.astype(float)) == K.shape[1]
check("C7.2", "1^T K = 0 and K has full column rank (n = 4..7)", ok)



# C7.2a: S = im K is the set of all vectors that obey the KK relations, whichever two gluons are kept; what else holds on it
def kk_ends(n, i, j):
    """(K', R'): the KK relations with gluon i first and gluon j kept read A = K' R' A, where R' picks the components A(i, w, j)."""
    orders = O(n)
    idx = {o: k for k, o in enumerate(orders)}
    basis = [(i,) + w + (j,) for w in itertools.permutations([k for k in range(1, n + 1) if k not in (i, j)])]
    col = {b: k for k, b in enumerate(basis)}
    K = np.zeros((len(orders), len(basis)), dtype=np.int64)
    for row, o in zip(K, orders):
        t = o[o.index(i):] + o[:o.index(i)]
        m = t.index(j)
        for sh in shuffles(t[1:m], tuple(reversed(t[m + 1:]))):
            row[col[(i,) + sh + (j,)]] += (-1) ** len(t[m + 1:])
    R = np.zeros((len(basis), len(orders)), dtype=np.int64)
    for k, b in enumerate(basis):
        R[k, idx[canonical(b)]] = 1
    return K, R


def sun_matrix(n, N):
    """N^n C^SU(N), exact: the U(1) gluons removed by inclusion and exclusion, sum_J (-1/N)^|J| C_N[sigma - J, tau - J]."""
    orders = O(n)
    idx = {o: k for k, o in enumerate(orders)}
    row = []
    for t in orders:
        tot = 0
        for m in range(n + 1):
            for J in itertools.combinations(range(1, n + 1), m):
                a, b = (tuple(x for x in o if x not in J) for o in (orders[0], t))
                tot += (-1) ** m * N ** (n - m) * N ** (cycles(compose(hat(a), inverse(hat(b)))) if m < n else 2)
        row.append(tot)
    out = np.zeros((len(orders), len(orders)), dtype=np.int64)
    for i, o in enumerate(orders):                                   # both matrices are invariant under relabelling
        rel = {leg: k + 1 for k, leg in enumerate(o)}
        for k, t in enumerate(orders):
            out[i, k] = row[idx[canonical(tuple(rel[x] for x in t))]]
    return out


ok = True
npairs = 0
for n in (4, 5, 6, 7):
    orders = O(n)
    idx = {o: k for k, o in enumerate(orders)}
    K, R = kk_ends(n, 1, n)
    d = factorial(n - 2)
    ok &= np.array_equal(K, KK[n]) and K.shape == (factorial(n - 1), d) and np.array_equal(R @ K, np.eye(d, dtype=np.int64))
    P = K @ R
    ok &= np.array_equal(P @ P, P) and not np.array_equal(P, P.T)                     # a projector onto S, not an orthogonal one
    # every column of K obeys the KK relations with any other two gluons kept, and the other way round
    pairs = list(itertools.permutations(range(1, n + 1), 2))
    pairs = pairs if n < 7 else [pairs[k] for k in RNG.choice(len(pairs), 12, replace=False)]
    for i, j in pairs:
        Kp, Rp = kk_ends(n, i, j)
        ok &= np.array_equal(Kp @ (Rp @ K), K) and np.array_equal(K @ (R @ Kp), Kp)
        npairs += 1
    # reflection and U(1) decoupling of every gluon hold for every column, hence on S
    ok &= np.array_equal(K[[idx[reverse(o)] for o in orders]], (-1) ** n * K)
    for j in range(1, n + 1):
        groups = {}
        for o in orders:
            rest = tuple(x for x in o if x != j)
            m = rest.index(min(rest))
            groups.setdefault(rest[m:] + rest[:m], []).append(idx[o])
        ok &= len(groups) == d and all(len(g) == n - 1 and not K[g].sum(0).any() for g in groups.values())
    # column w of K has (-1)^|beta| once for each choice of the gluons in beta
    ok &= all(sorted(c[c != 0].tolist()) == sorted((-1) ** b for b in range(n - 1) for _ in itertools.combinations(range(n - 2), b)) for c in K.T)
    if n < 7:
        for N in (2, 3):
            CS = sun_matrix(n, N)
            ok &= np.array_equal(K.T @ CS @ K, N ** n * (K.T @ np.array(C_N_matrix(n, N), dtype=np.int64) @ K))
            if N == 3:                                               # the SU(3) diagonal that Paper I quotes after Eq. (4)
                ok &= f"{CS[0, 0] / 3 ** (2 * n):.3f}" == {4: "0.626", 5: "0.555", 6: "0.493"}[n]
K4 = [KK[4][O(4).index(o)].tolist() for o in ((1, 2, 3, 4), (1, 3, 2, 4), (1, 2, 4, 3), (1, 3, 4, 2), (1, 4, 2, 3), (1, 4, 3, 2))]
ok &= K4 == [[1, 0], [0, 1], [-1, -1], [-1, -1], [0, 1], [1, 0]]
check("C7.2a", f"S = im K (n = 4..7): R K = 1 and K R projects on the solutions of the KK relations, the same for every two gluons kept ({npairs} pairs); "
      "reflection and U(1) decoupling on every column, so K^T C^SU(N) K = K^T C_N K (n = 4..6, N = 2, 3)", bool(ok))

# C7.1: Rayleigh bounds on random KK vectors, against the generalized eigenvalues; these are the stationary values on S
dev_ok = True
for n in (5, 6):
    K = KK[n].astype(float)
    for N in (2, 3):
        C = C_N_matrix(n, N).astype(float)
        A_ = K.T @ C @ K / N ** n
        B_ = K.T @ K
        L = np.linalg.cholesky(B_)
        Li = np.linalg.inv(L)
        mu, U = np.linalg.eigh(Li @ A_ @ Li.T)
        V = K @ Li.T @ U                                             # the eigenvectors, as vectors of S
        P = K @ np.linalg.solve(B_, K.T)                             # orthogonal projector onto S
        dev_ok &= max(abs(P @ P - P).max(), abs(P - P.T).max(), abs(P @ K - K).max()) < 1e-10
        dev_ok &= abs(P @ (C @ V / N ** n - V * mu)).max() < 1e-9    # the gradient of the quotient within S vanishes there ...
        w = K @ RNG.normal(size=K.shape[1])
        q = (w @ C @ w) / (N ** n * (w @ w))
        dev_ok &= n == 5 or abs(P @ (C @ w / N ** n - q * w)).max() > 1e-3   # ... but not at a random vector (at n = 5 the quotient is constant)
        pcp = np.linalg.eigvalsh(P @ C @ P / N ** n)                 # on S these are the roots, outside S zero
        dev_ok &= abs(pcp[-len(mu):] - mu).max() < 1e-9 and abs(pcp[:-len(mu)]).max() < 1e-9
        dev_ok &= abs(C @ V / N ** n - V * mu).max() > 1e-2          # C_N does not map S into itself: no eigenvectors of C_N
        for _ in range(200):
            a = RNG.normal(size=K.shape[1]) + 1j * RNG.normal(size=K.shape[1])
            v = K @ a
            r = (v.conj() @ C @ v).real / (N ** n * (v.conj() @ v).real)
            dev_ok &= mu[0] - 1e-12 <= r <= mu[-1] + 1e-12
check("C7.1", "r(Ka) lies between the extreme roots of the pencil (n = 5, 6; N = 2, 3; random complex a); the roots are the stationary values of the "
      "quotient on S and the eigenvalues of P C_N P/N^n there, but C_N itself maps S out of S", bool(dev_ok))

# C7.3: exact multiplicities as rank deficits (N = 3)
spec = {4: {Fraction(8, 9): 2}, 5: {Fraction(8, 9): 6},
        6: {Fraction(40, 81): 10, Fraction(200, 189): 9, Fraction(104, 81): 5},
        7: {Fraction(40, 81): 84, Fraction(1000, 729): 15, Fraction(440, 243): 21}}
ok = True
for n, roots in spec.items():
    K = KK[n]
    C = np.array(C_N_matrix(n, 3), dtype=np.int64)
    KCK = K.T @ C @ K
    KTK = K.T @ K
    d = K.shape[1]
    tot = 0
    for mu, m in roots.items():
        M = (mu.denominator * KCK - mu.numerator * 3 ** n * KTK).tolist()
        defic = d - bareiss_rank(M)
        ok &= defic == m
        tot += defic
    ok &= tot == d
check("C7.3", "exact KK spectra for SU(3): deficits 2 | 6 | 10,9,5 | 84,15,21 sum to d (n = 4,5,6,7)", ok)

# C7.4: textbook formula with explicit bound
ok = True
for n in (5, 6):
    o = O(n)
    gm = np.array([[(n - cycles(compose(hat(s), inverse(hat(t))))) // 2 for t in o] for s in o])
    dg = Counter(gm[0].tolist())
    for N in (2, 3, 5):
        C = C_N_matrix(n, N).astype(float)
        bound = N ** 2 / (N ** 2 - 1) * (N ** -2 + sum(dg[g] * N ** (-2 * g) for g in dg if g >= 1))
        for _ in range(50):
            A = RNG.normal(size=len(o)) + 1j * RNG.normal(size=len(o))
            A -= A.mean()
            L = (A.conj() @ A).real
            delta = (A.conj() @ C @ A).real / (N ** (n - 2) * (N ** 2 - 1) * L) - 1
            ok &= abs(delta) <= bound
check("C7.4", "A^dag C_N A = N^(n-2)(N^2-1) L (1+delta), |delta| <= bound (n = 5, 6; N = 2, 3, 5)", ok)

# C7.5: efficiency arithmetic, sampled MHV range at six points, and the numerical maximum 28/27
from scipy.optimize import minimize
C = C_N_matrix(6, 3).astype(float)
o6 = O(6)


def r6(z):
    v = np.array([PT(s, z) for s in o6])
    return (v.conj() @ C @ v).real / (3 ** 6 * (v.conj() @ v).real)


rs = np.array([r6(random_punctures(6)) for _ in range(20000)])
best = 0
for _ in range(12):
    res = minimize(lambda x: -r6({i + 1: x[i] + 1j * x[6 + i] for i in range(6)}), RNG.normal(size=12),
                   method="Nelder-Mead", options=dict(maxiter=6000, xatol=1e-10, fatol=1e-13))
    best = max(best, -res.fun)
check("C7.5", f"(8/9)/(104/81) = 9/13; sampled r_MHV in [8/9, 28/27]; maximization -> {best:.10f} vs 28/27",
      Fraction(8, 9) / Fraction(104, 81) == Fraction(9, 13) and Fraction(8, 9) / Fraction(28, 27) == Fraction(6, 7)
      and rs.min() >= 8 / 9 - 1e-12 and rs.max() <= 28 / 27 + 1e-12 and abs(best - 28 / 27) < 1e-8)


# C7.17: the definition of S and of the eigenvalues on S in Paper I, and one name for the colour matrix
T = paper_text()
first = T[T.index("\\section{Spectral bounds}"):T.index("The physics behind these bounds is interference.")]
m = re.search(r"Linear relations among the color-ordered amplitudes, such as the (\w+) relations, confine the amplitude vector \$A\$ to the subspace "
              r"\$S\\subset\\mathbb C\^\{\((n-\d)\)!\}\$ of all vectors that obey them\. The ratio \$r\$ of Eq\.~\\eqref\{eq:r\} then lies between the (\w+) and the "
              r"(\w+) of \$([^$]+)/\(([^$]+)\)\$ over the nonzero vectors \$v\\in S\$\. We call the stationary values of this quotient the eigenvalues of "
              r"\$([^$]+)\$ on \$S\$; they are the roots of Eq\.~\\eqref\{(eq:\w+)\} below\. The more relations we know, the smaller is \$S\$ and the "
              r"narrower this range\.", first)
ok = bool(m)
if ok:
    rel, dim, lo, hi, num, den, name, pencil = m.groups()
    four = re.search(r"r=.*=\\frac\{(.*?)\}\{(.*?)\}", paper_display("eq:r"))           # Eq. (4): the quotient at v = A
    ok &= (rel, lo, hi) == ("KK", "minimum", "maximum") and all(len(O(n)) == factorial(n - int(dim[2:])) for n in (4, 5, 6, 7))
    ok &= tuple(strip_layout(x).replace("v", "A") for x in (num, den)) == four.groups() == ("A^\\daggerC_NA", "N^nA^\\daggerA") and name == "C_N/N^n"
    # since 5 Dec 2026 (thirteenth round): "they are the roots of Eq. (12) below". Eq. (12) is det(K^T C_N K - mu N^n K^T K) = 0, and its
    # roots are the stationary values of the quotient on S: the eigenvalues of Q^T C_N Q / N^n for an orthonormal basis Q of S = range K.
    ok &= pencil == "eq:pencil" and paper_display("eq:pencil").endswith("\\det\\big(K^TC_NK-\\muN^nK^TK\\big)=0.")
    for nn in (5, 6):
        Kp = np.array(kk_matrix(nn)[0], dtype=float); Cp = np.array(C_N_matrix(nn, 3), dtype=float)
        roots = np.sort(np.real(np.linalg.eigvals(np.linalg.solve(3 ** nn * Kp.T @ Kp, Kp.T @ Cp @ Kp))))
        Qp, _ = np.linalg.qr(Kp)
        ok &= np.allclose(roots, np.linalg.eigvalsh(Qp.T @ Cp @ Qp / 3 ** nn), atol=1e-9)
ok &= "C/N^" not in T                                                # C is the SU(N) matrix of Eq. (2), C_N the one of Eq. (4)
for phrase in ("On the KK subspace the eigenvalues of $C_N/N^n$ can be computed exactly", "Exact spectrum of $C_N/N^n$ on the Kleiss-Kuijf subspace",
               "Smallest eigenvalue of $C_N/N^n$ on the BCJ subspace", "the largest eigenvalue of $C_N/N^6$ on the KK subspace"):
    ok &= T.count(phrase) == 1
check("C7.17", "Paper I, first paragraph of Sec. III: S is the set of all vectors in C^((n-1)!) that obey the relations, the quotient is the one of Eq. (4), the "
      "eigenvalues on S are its stationary values, the roots of Eq. (12) (equal to the eigenvalues of Q^T C_N Q/N^n, Q an "
      "orthonormal basis of S, at n = 5, 6); the matrix is C_N in the four other places", bool(ok))

summary("check_07_spectra")
