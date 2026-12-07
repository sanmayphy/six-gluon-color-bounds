"""Part 3, Sec. 3.3: the genus forms of Paper I Eq. (9), clause by clause (tags C3.14-C3.22)."""

import itertools
import math
import re
from fractions import Fraction as Fr

import numpy as np
import sympy as sp

from common import (O, PT, C_N_matrix, canonical, check, compose, cycles, hat, inverse, kk_matrix, latex_expr, paper_display,
                    paper_source, paper_text, reverse, strip_layout, summary)

rng = np.random.default_rng(20261109)


def genus(s, t):
    return (len(s) - cycles(compose(hat(s), inverse(hat(t))))) // 2


def genus_matrices(n):
    """Orderings, the genus of every pair, and the 0/1 genus matrices M_0..M_gmax (Eq. 3.Mg)."""
    orders = O(n)
    hats = [hat(s) for s in orders]
    invs = [inverse(h) for h in hats]
    G = np.array([[(n - cycles(compose(hs, it))) // 2 for it in invs] for hs in hats])
    return orders, G, [(G == g).astype(np.int64) for g in range((n - 1) // 2 + 1)]


GM = {n: genus_matrices(n) for n in range(3, 8)}


def rand_c(m):
    return rng.normal(size=m) + 1j * rng.normal(size=m)


def forms(A, M):
    return [np.conj(A) @ Mg @ A for Mg in M]


# ----------------------------------------------------------------------------------------------- C3.14
ok = True
for n, (orders, G, M) in GM.items():
    m = len(orders)
    idx = {s: i for i, s in enumerate(orders)}
    d = [int(Mg[0].sum()) for Mg in M]
    ok &= all((Mg == Mg.T).all() for Mg in M)
    ok &= (M[0] == np.eye(m, dtype=np.int64)).all() and (sum(M) == 1).all()
    ok &= all((Mg.sum(axis=1) == d[g]).all() for g, Mg in enumerate(M))
    if n <= 6:
        for N in (2, 3, 5):
            ok &= (np.array(C_N_matrix(n, N), dtype=np.int64) == sum(N ** (n - 2 * g) * Mg for g, Mg in enumerate(M))).all()
    perms = list(itertools.permutations(range(1, n + 1)))
    sample = perms if n <= 5 else [perms[k] for k in rng.choice(len(perms), 10, replace=False)]
    for p in sample:
        relab = [idx[canonical(tuple(p[x - 1] for x in s))] for s in orders]
        ok &= (G[np.ix_(relab, relab)] == G).all()
    rev = [idx[reverse(s)] for s in orders]
    ok &= (G[np.ix_(rev, rev)] == G).all()
check("C3.14", "M_g symmetric 0/1, M_0 = 1, sum_g M_g = J, rows of M_g sum to d_g, invariant under relabelling and "
      "reversal; C_N = sum_g N^(n-2g) M_g (n = 3..7)", ok)

# ----------------------------------------------------------------------------------------------- C3.15, C3.15a
ok, ok_b = True, True
for n in range(3, 8):
    orders, G, M = GM[n]
    m = len(orders)
    d = [int(Mg[0].sum()) for Mg in M]
    for _ in range(3):
        A = rand_c(m)
        H = forms(A, M)
        L = float(np.vdot(A, A).real)
        ok &= all(abs(h.imag) <= 1e-9 * L for h in H) and abs(H[0].real - L) <= 1e-9 * L
        if n <= 6:
            iu, ju = np.triu_indices(m, 1)
            for g in range(1, len(M)):
                sel = G[iu, ju] == g
                explicit = 2 * np.sum((np.conj(A[iu[sel]]) * A[ju[sel]]).real)
                ok &= abs(explicit - H[g].real) <= 1e-9 * L and sel.sum() == m * d[g] // 2
        ok_b &= all(abs(H[g]) <= d[g] * L * (1 + 1e-12) for g in range(len(M)))
    u = np.ones(m)
    ok_b &= all(abs(h - d[g] * m) < 1e-6 for g, h in enumerate(forms(u, M)))      # equality on the all-ones vector
ok &= (GM[3][2][1] == np.array([[0, 1], [1, 0]])).all() and (GM[4][2][1] == np.ones((6, 6)) - np.eye(6)).all()
orders4, _, M4 = GM[4]
for _ in range(5):
    z = {i + 1: complex(*rng.normal(size=2)) for i in range(4)}
    v = np.array([PT(s, z) for s in orders4])
    H = forms(v, M4)
    ok &= abs(H[1] + H[0]) <= 1e-12 * abs(H[0])                                    # four gluons: H_1 = -L
check("C3.15", "H_g real; H_0 = L, H_g = 2 sum over unordered genus-g pairs of Re(conj(A_s) A_t); M_1 at n = 3, 4; "
      "H_1 = -L for four-gluon amplitudes", ok)
check("C3.15a", "|H_g| <= d_g L for random vectors (n = 3..7), with equality on the all-ones vector", ok_b)

# ----------------------------------------------------------------------------------------------- C3.15b
# the sign of H_g on general vectors and on amplitudes
ok = True
for n in range(3, 7):
    for Mg in GM[n][2][1:]:
        ev = np.linalg.eigvalsh(Mg.astype(float))
        ok &= int(np.trace(Mg)) == 0 and Mg.any() and ev[0] < -0.5 and ev[-1] > 0.5
K5 = np.array(kk_matrix(5)[0], dtype=float)
for _ in range(5):
    H = forms(K5 @ rand_c(K5.shape[1]), GM[5][2])
    ok &= abs(H[2]) < 1e-9 * H[0].real and abs(H[1] + H[0]) < 1e-9 * H[0].real                  # five gluons: H_2 = 0, H_1 = -L
signs = set()
moeb = lambda w: (w + 0.3 - 0.2j) / (0.4j * w + 1.1)                                             # moves infinity to a finite point
octa = [moeb(w) for w in (0, 1, -1, 1j, -1j)] + [1 / 0.4j]                                        # the octahedral event
events6 = [[complex(*rng.normal(size=2)) for _ in range(6)] for _ in range(200)] + [list(rng.normal(size=6)), octa]
for zz in events6:
    v = np.array([PT(s, {i + 1: zz[i] for i in range(6)}) for s in GM[6][0]])
    H = [h.real / np.vdot(v, v).real for h in forms(v, GM[6][2])]
    ok &= H[2] < 1e-9 and -1 - 1e-9 < H[1] < 0.5 + 1e-9                                         # six-gluon MHV: H_2 <= 0
    signs.add(np.sign(round(H[1], 6)))
ok &= signs >= {-1.0, 1.0}
# Eq. (9) of Paper I as printed, its real form for g >= 1 (wherever it is printed), and the number of terms in the sentence after it
disp = paper_display("eq:Hg")
first = re.search(r"H_g=\\sum_\{\\substack\{\\sigma,\\tau\\in\\mathcalO_nc\(\\hat\\sigma\\hat\\tau\^\{-1\}\)=([^{}]*)\}\}"
                  r"\\overline\{A_\\sigma\}A_\\tau,", disp).group(1)
(fac, second, low), = re.findall(r"H_g=(\d*)\\sum_\{\\substack\{\\\{\\sigma,\\tau\\\}\\subset\\mathcalO_nc\(\\hat\\sigma\\hat\\tau\^\{-1\}\)="
                                 r"([^{}]*)\}\}\{\\rmRe\}\\big\(\\overline\{A_\\sigma\}A_\\tau\\big\)\(g\\ge(\d)\)", strip_layout(paper_source()))
upto = re.search(r"\\Gamma_k=\\sum_\{g=(\d)\}\^kH_g", disp).group(1)
# the sentence after it (since 6 December 2026): the pairs counted in the rows of the colour matrix, Eq. (3)
m = re.search(
    r"The summation runs over the \$\{?\(n-1\)!\\,d_g\(n\)/(\d)\}?\$ unordered pairs at genus \$g\$: each of the \$\(n-1\)!\$ rows of the color "
    r"matrix~\\eqref\{(eq:\w+)\} has \$d_g\(n\)\$ entries equal to \$N\^\{([^{}]*)\}\$, one for each ordering \$\\tau\$ that forms a genus-\$g\$ "
    r"pair with the ordering \$\\sigma\$ of that row, and each pair appears in (\w+) rows \(App\.~\\ref\{app:genus\}\)\.", paper_text())
ok &= m is not None                                     # a wrong copy of the sentence fails here instead of stopping the script
pairs, cn_lab, entry, in_rows = m.groups() if m else ("1", "eq:CN", "n-2g", "none")
times = {"two": 2, "three": 3, "four": 4}.get(in_rows, 0)
ok &= paper_display(cn_lab).endswith(r"C_N[\sigma,\tau]=N^{c(\hat\sigma\hat\tau^{-1})}") and int(pairs) == times
ns, gs = sp.symbols("n g")
for n in range(3, 7):
    orders, G, M = GM[n]
    loops = n - 2 * G
    A = rand_c(len(orders))
    for N in (5, 7):                                     # the entries N^(n-2g) of C_N lie exactly on the genus-g pairs, as many in every row
        CN = np.array(C_N_matrix(n, N), dtype=np.int64)
        for g in range(len(M)):
            hit = CN == N ** int(latex_expr(entry).subs({ns: n, gs: g}))
            ok &= np.array_equal(hit, M[g].astype(bool)) and len(set(hit.sum(axis=1).tolist())) == 1
    for g in range(len(M)):
        want = int(latex_expr(first).subs({ns: n, gs: g}))
        h1 = sum(np.conj(A[i]) * A[j] for i, j in zip(*np.nonzero(loops == want)))
        ok &= abs(h1 - forms(A, M)[g]) < 1e-9 * np.vdot(A, A).real
        if g >= int(low):
            want = int(latex_expr(second).subs({ns: n, gs: g}))
            sel = [(i, j) for i, j in zip(*np.nonzero(loops == want)) if i < j]
            h2 = int(fac or 1) * sum((np.conj(A[i]) * A[j]).real for i, j in sel)
            ok &= abs(h1 - h2) < 1e-9 * np.vdot(A, A).real and len(sel) == len(orders) * int(M[g][0].sum()) // int(pairs)
            ok &= int(M[g].sum()) == times * len(sel) and not M[g].diagonal().any()   # each pair in two different rows, sigma's and tau's
ok &= (int(low), int(upto)) == (1, 0)
check("C3.15b", "M_g (g >= 1) has trace 0 and eigenvalues of both signs (n = 3..6); H_1 = -L and H_2 = 0 at five gluons, H_2 <= 0 and both signs "
      "of H_1 for six-gluon MHV; Paper I's Eq. (9) and its real form as printed: equal for g >= 1, with (n-1)! d_g/2 terms; the sentence "
      "after it: the entries N^(n-2g) of C_N (N = 5, 7) lie on the genus-g pairs, d_g(n) in every row, each pair in two rows", ok)

# ----------------------------------------------------------------------------------------------- C3.16
dev = 0.0
for n in range(3, 7):
    orders, G, M = GM[n]
    for N in (2, 3):
        CN = np.array(C_N_matrix(n, N), dtype=float)
        A = rand_c(len(orders))
        H = forms(A, M)
        L = H[0].real
        r = (np.conj(A) @ CN @ A).real / (N ** n * L)
        dev = max(dev, abs(r - sum(N ** (-2 * g) * H[g].real for g in range(len(M))) / L))
check("C3.16", "r = sum_g N^(-2g) H_g / L, only the powers N^(n-2g) (n = 3..6, N = 2, 3)", dev)

# ----------------------------------------------------------------------------------------------- C3.17
ok = True
for n in range(3, 11):
    for s in [tuple(range(1, n + 1)), (1,) + tuple(rng.permutation(range(2, n + 1)).tolist())]:
        sh = hat(s)
        c2 = cycles(compose(sh, sh))
        ok &= c2 == (1 if n % 2 else 2) and genus(s, reverse(s)) == (n - 1) // 2
        ok &= compose(sh, inverse(hat(reverse(s)))) == compose(sh, sh)
for n, (orders, G, M) in GM.items():
    ok &= all(int(Mg.sum()) > 0 for Mg in M)
for n in range(3, 13):
    ok &= all(sp.functions.combinatorial.numbers.stirling(n + 1, n - 2 * g, kind=1, signed=False) > 0
              for g in range((n - 1) // 2 + 1))
check("C3.17", "hat s hat(s^R)^-1 = hat s^2 has 1 cycle (odd n) or 2 (even n): the reversed ordering is at g_max "
      "(n = 3..10); every genus 0..g_max occurs", ok)


# ----------------------------------------------------------------------------------------------- C3.18
def block_exchanges(s):
    """All exchanges of two disjoint blocks of s: three cuts (A,B,C) -> (A,C,B), four cuts (A,B,C,D) -> (A,D,C,B).
    Returns {tau: (kind, blocks)}; raises if two cut sets give the same tau."""
    n, out = len(s), {}
    for i, j, k in itertools.combinations(range(n), 3):
        blocks = (s[i:j], s[j:k], s[k:] + s[:i])
        t = canonical(blocks[0] + blocks[2] + blocks[1])
        assert t not in out
        out[t] = (3, blocks)
    for i, j, k, l in itertools.combinations(range(n), 4):
        blocks = (s[i:j], s[j:k], s[k:l], s[l:] + s[:i])
        t = canonical(blocks[0] + blocks[3] + blocks[2] + blocks[1])
        assert t not in out
        out[t] = (4, blocks)
    return out


def perm_from_cycles(n, cyc):
    p = {m: m for m in range(1, n + 1)}
    for c in cyc:
        for a, b in zip(c, c[1:] + c[:1]):
            p[a] = b
    return p


ok = True
for n in range(3, 9):
    sigmas = O(n) if n <= 5 else [tuple(range(1, n + 1)), (1,) + tuple(rng.permutation(range(2, n + 1)).tolist())]
    for s in sigmas:
        be = block_exchanges(s)                               # distinct by construction (assert)
        ok &= len(be) == math.comb(n, 3) + math.comb(n, 4) == math.comb(n + 1, 4)
        for t, (kind, blocks) in be.items():
            pi = compose(hat(s), inverse(hat(t)))
            a = [b[0] for b in blocks]                       # first legs alpha_A, alpha_B, ...
            want = (perm_from_cycles(n, [(a[2], a[1], a[0])]) if kind == 3
                    else perm_from_cycles(n, [(a[1], a[3]), (a[0], a[2])]))
            ok &= pi == want and cycles(pi) == n - 2
        if n <= 7:
            orders, G, M = GM[n]
            i = orders.index(s)
            ok &= set(be) == {orders[j] for j in np.nonzero(G[i] == 1)[0]}
        else:
            ok &= set(be) == {t for t in O(n) if genus(s, t) == 1}
# Step 3: (x y z) hat s is an n-cycle iff x, y, z lie in this cyclic order in s; (x y)(z w) hat s iff the pairs interleave
for n in (5, 6, 7):
    s = tuple(range(1, n + 1))
    sh = hat(s)
    pos = {m: k for k, m in enumerate(s)}
    for x, y, z in itertools.permutations(range(1, n + 1), 3):
        in_order = (pos[y] - pos[x]) % n < (pos[z] - pos[x]) % n
        ok &= (cycles(compose(perm_from_cycles(n, [(x, y, z)]), sh)) == 1) == in_order
    for x, y, z, w in itertools.permutations(range(1, n + 1), 4):
        crossing = ((pos[z] - pos[x]) % n < (pos[y] - pos[x]) % n) != ((pos[w] - pos[x]) % n < (pos[y] - pos[x]) % n)
        ok &= (cycles(compose(perm_from_cycles(n, [(x, y), (z, w)]), sh)) == 1) == crossing
# the examples of the text
s6 = (1, 2, 3, 4, 5, 6)
ok &= [genus(s6, t) for t in [(1, 2, 4, 3, 5, 6), (1, 4, 5, 2, 3, 6), (1, 5, 3, 4, 2, 6), (1, 6, 5, 4, 3, 2)]] == [1, 1, 1, 2]
check("C3.18", "genus one = exchange of two blocks: pi = (aC aB aA) or (aB aD)(aA aC); all C(n+1,4) distinct and "
      "exhaustive (n = 3..8); the cyclic-order and interleaving conditions; examples", ok)


# ----------------------------------------------------------------------------------------------- C3.19
def transposition(n, a, b):
    return perm_from_cycles(n, [(a, b)])


def cycle_sets(p):
    seen, out = set(), []
    for x in p:
        if x not in seen:
            c, y = set(), x
            while y not in c:
                c.add(y)
                y = p[y]
            seen |= c
            out.append(c)
    return out


def one_step(s, t):
    """The construction of Statement 3.4: a block exchange s' of s with g(s', t) = g(s, t) - 1."""
    n = len(s)
    sh, th = hat(s), hat(t)
    pi = compose(sh, inverse(th))
    x = next(m for m in sorted(pi) if pi[m] != m)
    y = pi[x]
    s1 = compose(transposition(n, x, y), sh)
    parts = cycle_sets(s1)
    assert len(parts) == 2
    A = parts[0]
    pi1 = compose(transposition(n, x, y), pi)
    cyc = next(c for c in cycle_sets(pi1) if c & A and c - A)
    u, v = min(cyc & A), min(cyc - A)
    sp_ = compose(transposition(n, u, v), s1)
    assert cycles(sp_) == 1 and (u, v) != (x, y) and {u, v} != {x, y}
    seq = [1]
    while len(seq) < n:
        seq.append(sp_[seq[-1]])
    return tuple(seq)


ok = True
for n in range(3, 9):
    s = tuple(range(1, n + 1))
    dist, frontier = {s: 0}, [s]
    while frontier:
        nxt = []
        for x in frontier:
            for y in block_exchanges(x):
                if y not in dist:
                    dist[y] = dist[x] + 1
                    nxt.append(y)
        frontier = nxt
    ok &= len(dist) == math.factorial(n - 1) and all(dist[t] == genus(s, t) for t in O(n))
for n in range(3, 7):
    sigmas = O(n) if n <= 5 else [tuple(range(1, n + 1))]
    for s in sigmas:
        be = list(block_exchanges(s))
        for t in O(n):
            g = genus(s, t)
            ok &= all(abs(genus(sp_, t) - g) <= 1 for sp_ in be)            # one exchange moves the genus by <= 1
            if g:
                s1 = one_step(s, t)
                ok &= genus(s, s1) == 1 and genus(s1, t) == g - 1
for _ in range(400):
    n = int(rng.integers(7, 11))
    s = (1,) + tuple(rng.permutation(range(2, n + 1)).tolist())
    t = (1,) + tuple(rng.permutation(range(2, n + 1)).tolist())
    g = genus(s, t)
    while g:
        s1 = one_step(s, t)
        ok &= genus(s, s1) == 1 and genus(s1, t) == g - 1
        s, g = s1, g - 1
check("C3.19", "g(s,t) = least number of block exchanges: BFS distance = genus (n = 3..8), one exchange moves g by "
      "<= 1, and the construction of the proof lowers g by one (all pairs n <= 6, random pairs n = 7..10)", ok)

# ----------------------------------------------------------------------------------------------- C3.20
q = sp.Symbol("q")
ok = True
for n in range(4, 8):
    orders, G, M = GM[n]
    u = np.ones(len(orders))
    for N in (2, 3):
        C = sum(float(N ** (n - 2 * g)) * Mg for g, Mg in enumerate(M))
        Pn = int(((sp.rf(q, n + 1) - sp.ff(q, n + 1)) / (n * (n + 1))).subs(q, N))
        ev = np.linalg.eigvalsh(C)
        ok &= np.allclose(C @ u, Pn * u) and abs(ev[-1] - Pn) < 1e-9 * Pn and ev[-2] < Pn * (1 - 1e-6)
        ok &= abs(min(ev)) <= Pn
    z = {i + 1: complex(*rng.normal(size=2)) for i in range(n)}
    v = np.array([PT(s, z) for s in orders])
    ok &= abs(u @ v) <= 1e-12 * np.linalg.norm(v) * len(v)
ok &= Fr(729 + 35 * 81 + 84 * 9, 729) == Fr(160, 27)
check("C3.20", "J = u u^T; C_N u = P_n(N) u with P_n(N) the largest eigenvalue (simple), u^T PT = 0; "
      "r(u) = P_6(3)/3^6 = 160/27 (n = 4..7, N = 2, 3)", ok)

# ----------------------------------------------------------------------------------------------- C3.21
x = sp.Symbol("x")
ok = True
for n in range(4, 8):
    orders, G, M = GM[n]
    Gm = (n - 1) // 2
    A = [sp.Rational(int(a), 7) + sp.I * sp.Rational(int(b), 5) for a, b in rng.integers(-9, 10, size=(len(orders), 2))]
    Av = np.array(A, dtype=object)
    Ac = np.array([sp.conjugate(a) for a in A], dtype=object)
    H = [sp.expand(Ac @ (Mg @ Av)) for Mg in M]
    Gam = [sp.expand(sum(H[:k + 1])) for k in range(Gm + 1)]
    p = sum(H[g] * x ** (Gm - g) for g in range(Gm + 1))
    quo, rem = sp.div(sp.expand(p), x - 1, x)
    ok &= sp.expand(quo - sum(Gam[k] * x ** (Gm - 1 - k) for k in range(Gm))) == 0 and sp.expand(rem - Gam[Gm]) == 0
    N = sp.Symbol("N")
    full = sum(N ** (n - 2 * g) * H[g] for g in range(Gm + 1))
    ok &= sp.expand(full - (N ** 2 - 1) * sum(N ** (n - 2 - 2 * k) * Gam[k] for k in range(Gm))
                    - N ** (n - 2 * Gm) * Gam[Gm]) == 0
    for k in range(Gm + 1):                                   # Gamma_k = genus-<=k truncation at N = 1
        ok &= sp.expand(sum(N ** (n - 2 * g) * H[g] for g in range(k + 1)).subs(N, 1) - Gam[k]) == 0
# six points, KK subspace: Gamma_1/L has the eigenvalues -4 (x10), 12/7 (x9), 4 (x5), i.e. both signs
orders, G, M = GM[6]
K, _ = kk_matrix(6)
K = K.astype(float)
Q, _ = np.linalg.qr(K)
w = np.linalg.eigvalsh(Q.T @ (M[0] + M[1]) @ Q)
vals = sorted(set(np.round(w, 9)))
ok &= len(vals) == 3 and np.allclose(vals, [-4, 12 / 7, 4]) and [int(np.sum(np.isclose(w, v))) for v in vals] == [10, 9, 5]
check("C3.21", "p(x) = (x-1) sum Gamma_k x^(G-1-k) + Gamma_G (quotient = partial sums, remainder = Gamma_G), "
      "Gamma_k = truncation at N = 1 (n = 4..7); on KK at n = 6, Gamma_1/L in {-4, 12/7, 4}", ok)


# ----------------------------------------------------------------------------------------------- C3.22
class GQ:
    """Gaussian rationals, for exact Parke-Taylor factors."""

    def __init__(s, a, b=0):
        s.a, s.b = Fr(a), Fr(b)

    def __add__(s, o):
        return GQ(s.a + o.a, s.b + o.b)

    def __sub__(s, o):
        return GQ(s.a - o.a, s.b - o.b)

    def __mul__(s, o):
        return GQ(s.a * o.a - s.b * o.b, s.a * o.b + s.b * o.a)

    def inv(s):
        nrm = s.a * s.a + s.b * s.b
        return GQ(s.a / nrm, -s.b / nrm)

    def conj(s):
        return GQ(s.a, -s.b)


def exact_forms(z, M, orders):
    pts = []
    for s in orders:
        prod = GQ(1)
        for k in range(len(s)):
            prod = prod * (z[s[k]] - z[s[(k + 1) % len(s)]])
        pts.append(prod.inv())
    out = []
    for Mg in M:
        tot = Fr(0)
        for i, j in zip(*np.nonzero(Mg)):
            tot += (pts[i].conj() * pts[j]).a
        out.append(tot)
    return out


orders, G, M = GM[6]
planar = exact_forms({i + 1: GQ(v) for i, v in enumerate((0, 1, 3, -2, Fr(1, 2), 7))}, M, orders)
mu = lambda a, b: (GQ(a, b) + GQ(2)) * (GQ(a, b) + GQ(3)).inv()                    # (z + 2)/(z + 3)
octa = [mu(0, 0), GQ(1), mu(1, 0), mu(-1, 0), mu(0, 1), mu(0, -1)]                 # images of 0, inf, 1, -1, i, -i
octahedral = exact_forms({i + 1: v for i, v in enumerate(octa)}, M, orders)
L1, L2 = planar[0], octahedral[0]
ok = planar == [L1, -L1, 0] and octahedral == [L2, L2 / 2, -3 * L2 / 2]
lo, hi = 0.0, -1.0
for _ in range(1500):
    z = {i + 1: complex(*rng.normal(size=2)) for i in range(6)}
    H = [h.real for h in forms(np.array([PT(s, z) for s in orders]), M)]
    lo, hi = min(lo, H[1] / H[0]), max(hi, H[1] / H[0])
    ok &= -1 - 1e-9 <= H[1] / H[0] <= 0.5 + 1e-9 and H[2] <= 1e-9 * H[0] and abs(sum(H)) <= 1e-9 * H[0]
check("C3.22", "six-gluon MHV: (H0, H1, H2) = (L, -L, 0) at a planar event and (L, L/2, -3L/2) at the octahedral "
      f"event (exact); random events: -L <= H1 <= L/2, H2 <= 0 (H1/L in [{lo:.3f}, {hi:.3f}])", ok)

summary("check_03c_forms")
