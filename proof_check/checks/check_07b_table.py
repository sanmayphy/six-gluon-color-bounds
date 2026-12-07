"""Part 7: Paper I's Table I derived by hand: cubic diagrams, the top genus at odd n, SU(2), the vectors v, u, w (tags C7.6-C7.16).

Exact integer arithmetic throughout (C7.16: the BCJ part modulo a prime). Paper I's Table I, its Eqs. (12)-(23), the arithmetic of its
Secs. III A and III B, the statements of the roadmap that opens its Sec. III and the sentences on Sec. III in the outline of its Sec. I are
read from the source of the paper (C7.15).
"""

import itertools
import random
import re
from collections import Counter
from fractions import Fraction as Fr
from math import comb, factorial, isqrt

import numpy as np
import sympy as sp

from common import O, canonical, check, hat, kk_matrix, latex_expr, paper_display, paper_source, paper_text, strip_layout, summary

PRIME = 998244353
rnd = random.Random(20261129)


# ----------------------------------------------------------------------------------------------- tools
def cycle_matrix(n):
    """c(sigma-hat tau-hat^-1) for all pairs of orderings, as a matrix of small integers."""
    orders = O(n)
    H = np.array([[hat(s)[i] - 1 for i in range(1, n + 1)] for s in orders], dtype=np.int64)
    Hi = np.argsort(H, axis=1)
    out = np.empty((len(orders), len(orders)), dtype=np.int8)
    for a in range(len(orders)):
        out[a] = row_cycles(H[a], Hi, n)
    return out


def row_cycles(h, Hi, n):
    """number of cycles of h o Hi[b] for every row b"""
    P = h[Hi]
    lab, cur = np.tile(np.arange(n), (len(P), 1)), P.copy()
    for _ in range(n - 1):
        lab = np.minimum(lab, cur)
        cur = np.take_along_axis(P, cur, axis=1)
    return (lab == np.arange(n)).sum(1)


def rank_mod(M):
    """rank modulo a prime: a lower bound on the rank over Q, equal to it unless the prime is exceptional"""
    A = np.array(M, dtype=np.int64) % PRIME
    r = 0
    for c in range(A.shape[1]):
        nz = np.nonzero(A[r:, c])[0]
        if len(nz) == 0:
            continue
        A[[r, r + nz[0]]] = A[[r + nz[0], r]]
        A[r] = A[r] * pow(int(A[r, c]), PRIME - 2, PRIME) % PRIME
        f = A[:, c].copy()
        f[r] = 0
        rows = np.nonzero(f)[0]
        A[rows] = (A[rows] - f[rows, None] * A[r][None, :]) % PRIME
        r += 1
        if r == A.shape[0]:
            break
    return r


def partitions(n, m=None):
    m = n if m is None else m
    if n == 0:
        yield ()
        return
    for k in range(min(n, m), 0, -1):
        for p in partitions(n - k, k):
            yield (k,) + p


def mn(lam, mu):
    """Murnaghan-Nakayama: the character of S_n"""
    if not mu:
        return 1 if not lam else 0
    k, rest, l = mu[0], mu[1:], len(lam)
    beta = [lam[i] + l - 1 - i for i in range(l)]
    tot = 0
    for i, b in enumerate(beta):
        if b - k >= 0 and b - k not in beta:
            nb = sorted(beta[:i] + [b - k] + beta[i + 1:], reverse=True)
            nl = tuple(x for x in (nb[j] - (l - 1 - j) for j in range(l)) if x > 0)
            tot += (-1) ** sum(1 for x in beta if b - k < x < b) * mn(nl, rest)
    return tot


def hook_dim(lam):
    col = [sum(1 for r in lam if r > c) for c in range(lam[0])]
    h = 1
    for i, r in enumerate(lam):
        for c in range(r):
            h *= r - c + col[c] - i - 1
    return factorial(sum(lam)) // h


def class_rep(mu):
    p, k = {}, 1
    for m in mu:
        c = list(range(k, k + m))
        p.update(zip(c, c[1:] + c[:1]))
        k += m
    return p


def class_size(mu):
    z = 1
    for k in set(mu):
        z *= k ** mu.count(k) * factorial(mu.count(k))
    return factorial(sum(mu)) // z


def decompose(char, n):
    """multiplicities of the irreducible representations from a class function with exact integer values"""
    out = {}
    for lam in partitions(n):
        s = sum(class_size(mu) * mn(lam, mu) * char[mu] for mu in partitions(n))
        assert s % factorial(n) == 0
        if s:
            out[lam] = s // factorial(n)
    return out


def act_index(orders, idx, p):
    """index array a with (p A)[a] = A, i.e. (p A)_{p sigma} = A_sigma"""
    return np.array([idx[canonical(tuple(p.get(x, x) for x in s))] for s in orders])


def sgn(p):
    s, seen = 1, set()
    for i in range(len(p)):
        l = 0
        while i not in seen:
            seen.add(i)
            i = p[i]
            l += 1
        s *= -1 if l and l % 2 == 0 else 1
    return s


def young_vectors(lam, n, K, want):
    """integer vectors e_T K e_j for the first columns j on which the Young symmetrizer of the row-filled tableau does not vanish"""
    orders = O(n)
    idx = {s: i for i, s in enumerate(orders)}
    rows, k = [], 1
    for r in lam:
        rows.append(list(range(k, k + r)))
        k += r
    cols = [[row[c] for row in rows if len(row) > c] for c in range(lam[0])]

    def group(blocks):
        out = [({}, 1)]
        for b in blocks:
            out = [({**p, **dict(zip(b, q))}, s * sgn([b.index(x) for x in q])) for p, s in out for q in itertools.permutations(b)]
        return out
    R = [act_index(orders, idx, p) for p, _ in group(rows)]
    C = [(s, act_index(orders, idx, p)) for p, s in group(cols)]
    vecs = []
    for j in range(K.shape[1]):
        v = np.zeros(len(orders), dtype=np.int64)
        for a in R:
            v[a] += K[:, j]
        w = np.zeros_like(v)
        for s, a in C:
            w[a] += s * v
        if w.any():
            w = w // int(np.gcd.reduce(np.abs(w[w != 0])))
            if rank_mod(np.array(vecs + [w])) == len(vecs) + 1:
                vecs.append(w)
                if len(vecs) == want:
                    break
    return vecs


# ---- cubic diagrams as nested brackets (tuples) of integers (gluons) or letters
def words(t):
    """nested bracket -> {word: coefficient}"""
    if not isinstance(t, tuple):
        return {(t,): 1}
    a, b = words(t[0]), words(t[1])
    out = Counter()
    for x, cx in a.items():
        for y, cy in b.items():
            out[x + y] += cx * cy
            out[y + x] -= cx * cy
    return {w: c for w, c in out.items() if c}


EPS = np.zeros((3, 3, 3), dtype=np.int64)
for _p in itertools.permutations(range(3)):
    EPS[_p] = sgn(list(_p))


def tensor(t):
    """SU(2): nested cross product, as an array [component, one axis per gluon] and the list of gluons"""
    if not isinstance(t, tuple):
        return np.eye(3, dtype=np.int64), [t]
    (A, la), (B, lb) = tensor(t[0]), tensor(t[1])
    return np.tensordot(np.tensordot(EPS, A, axes=([1], [0])), B, axes=([1], [0])), la + lb


def diagrams(terms, root, n):
    """vector over O(n) and SU(2) tensor of a sum of Tr(B T_root), terms = [(coefficient, B)]"""
    orders = O(n)
    idx = {s: i for i, s in enumerate(orders)}
    A, E = np.zeros(len(orders), dtype=np.int64), np.zeros((3,) * n, dtype=np.int64)
    for c, t in terms:
        for w, cw in words(t).items():
            A[idx[canonical((root,) + w)]] += c * cw
        X, legs = tensor(t)
        src = [root] + legs
        E += c * np.transpose(X, [src.index(l) for l in range(1, n + 1)])
    return A, E


def ladder(mid, last):
    t = last
    for x in reversed(mid):
        t = (x, t)
    return t


def all_trees(legs):
    if len(legs) == 1:
        yield legs[0]
        return
    for k in range(len(legs) - 1):
        for sub in itertools.combinations(legs[1:], k):
            left = [legs[0]] + list(sub)
            for a in all_trees(left):
                for b in all_trees([x for x in legs if x not in left]):
                    yield (a, b)


def evaluate(E, args):
    for a in reversed(args):
        E = np.tensordot(E, a, axes=([-1], [0]))
    return int(E)


def forms(A, n):
    """H_0, ..., H_gmax of an integer vector, from the orderings"""
    return [int(A @ ((CYC[n] == n - 2 * g).astype(np.int64) @ A)) for g in range((n - 1) // 2 + 1)]


KK = {n: np.array(kk_matrix(n)[0], dtype=np.int64) for n in (4, 5, 6, 7)}
CYC = {n: cycle_matrix(n) for n in (4, 5, 6, 7)}
power = lambda n, N: np.array([N ** k for k in range(n + 1)], dtype=np.int64)[CYC[n]]

# ----------------------------------------------------------------------------------------------- C7.6 cubic diagrams
ok, counts, VEC = True, [], {}
for n in (4, 5, 6, 7):
    half = np.array([diagrams([(1, ladder(w, n))], 1, n)[0] for w in itertools.permutations(range(2, n))]).T
    ok &= bool(np.array_equal(half, KK[n]))
    V = np.array([diagrams([(1, t)], 1, n)[0] for t in all_trees(list(range(2, n + 1)))]).T
    counts.append(V.shape[1])
    VEC[n] = V
    ok &= bool((np.abs(V) <= 1).all()) and bool(((V * V).sum(0) == 2 ** (n - 2)).all())
    for N in (2, 3, 5):
        ok &= bool((np.einsum("ij,ij->j", V, power(n, N) @ V) == (2 * N) ** (n - 2) * (N * N - 1)).all())
    ok &= rank_mod(V) == KK[n].shape[1] == rank_mod(np.hstack([KK[n], V]))
check("C7.6", f"half-ladders = columns of K; all {counts} cubic diagrams: entries 0, +-1, L = 2^(n-2), colour sum (2N)^(n-2)(N^2-1)", ok)

# ----------------------------------------------------------------------------------------------- C7.7 representations in S
CONTENT = {4: {(2, 2): 1}, 5: {(3, 1, 1): 1}, 6: {(3, 1, 1, 1): 1, (4, 2): 1, (2, 2, 2): 1},
           7: {(4, 2, 1): 1, (3, 2, 1, 1): 1, (2, 2, 1, 1, 1): 1, (5, 1, 1): 1, (3, 3, 1): 1},
           8: {(6, 2): 1, (5, 2, 1): 1, (5, 1, 1, 1): 1, (4, 4): 1, (4, 3, 1): 1, (4, 2, 2): 2, (4, 2, 1, 1): 1, (4, 1, 1, 1, 1): 1,
               (3, 3, 1, 1): 2, (3, 2, 2, 1): 1, (3, 2, 1, 1, 1): 1, (2, 2, 2, 2): 1, (2, 2, 1, 1, 1, 1): 1}}
K8 = np.array(kk_matrix(8)[0], dtype=np.int64)
ok = True
for n in (4, 5, 6, 7, 8):
    K, orders = (KK[n] if n < 8 else K8), O(n)
    idx = {s: i for i, s in enumerate(orders)}
    ddm = [idx[(1,) + w + (n,)] for w in itertools.permutations(range(2, n))]
    char = {}
    for mu in partitions(n):
        p = class_rep(mu)
        inv = {v: k for k, v in p.items()}
        PK = K[[idx[canonical(tuple(inv[x] for x in s))] for s in orders]]
        rho = PK[ddm]
        ok &= bool(np.array_equal(PK, K @ rho))
        char[mu] = int(np.trace(rho))
    ok &= decompose(char, n) == CONTENT[n]
    ok &= sum(m * hook_dim(l) for l, m in CONTENT[n].items()) == factorial(n - 2)
check("C7.7", "representations of S_n in the KK subspace, n = 4..8 (integer traces, all classes): each once up to n = 7, "
      "(4,2,2) and (3,3,1,1) twice at n = 8", ok)

# ----------------------------------------------------------------------------------------------- C7.8 one vector each
SPEC = {}                                     # (n, lambda) -> (dim, Gamma_1/L, r for SU(3))
ok = True
for n in (4, 5, 6, 7):
    for lam in CONTENT[n]:
        A = young_vectors(lam, n, KK[n], 1)[0]
        H = forms(A, n)
        SPEC[n, lam] = (hook_dim(lam), Fr(H[0] + H[1], H[0]), sum(Fr(h, H[0]) / 9 ** g for g, h in enumerate(H)))
        ok &= n % 2 == 0 or H[-1] == 0
        ok &= SPEC[n, lam][2] == Fr(8, 9) * (1 + SPEC[n, lam][1] / 9)
want = {4: {Fr(8, 9): 2}, 5: {Fr(8, 9): 6}, 6: {Fr(40, 81): 10, Fr(200, 189): 9, Fr(104, 81): 5},
        7: {Fr(40, 81): 84, Fr(1000, 729): 15, Fr(440, 243): 21}}
for n in want:
    got = Counter()
    for (m, lam), (d, g, r) in SPEC.items():
        if m == n:
            got[r] += d
    ok &= dict(got) == want[n]
exc = {n: {rank_mod(np.hstack([KK[n], power(n, N) @ KK[n]])) for N in (2, 3, 5)} for n in (4, 5, 6, 7)}
ok &= exc == {4: {2}, 5: {12}, 6: {38}, 7: {156}}
check("C7.8", "e_T K e_j for every representation gives the whole of Table I (n = 4..7), top genus 0 at n = 5, 7; "
      "ranks of (K | C_N K) = 2, 12, 38, 156", ok)


# ----------------------------------------------------------------------------------------------- C7.9 the top genus at odd n
def vertices(t, tag):
    """vertices of Tr(t T_0) as ordered triples of line names"""
    out, k = [], itertools.count()

    def rec(s, up):
        ln = [x if not isinstance(x, tuple) else (tag, next(k)) for x in s]
        out.append(ln + [up])
        for x, l in zip(s, ln):
            if isinstance(x, tuple):
                rec(x, l)
    rec(t, 0)
    return out


def loop_counts(T1, T2, n, full):
    V = vertices(T1, "L") + vertices(T2, "R")
    ends = {}
    for v, tri in enumerate(V):
        for k, line in enumerate(tri):
            ends.setdefault(line, []).append(3 * v + k)
    opp = [0] * (3 * len(V))
    for a, b in ends.values():
        assert a // 3 != b // 3
        opp[a], opp[b] = b, a

    def loops(eps):
        """number of index loops, and for a single loop the number of steps down at every vertex"""
        seen, F, order = [False] * len(opp), 0, {}
        for d0 in range(len(opp)):
            if seen[d0]:
                continue
            F += 1
            d = d0
            while not seen[d]:
                seen[d] = True
                order[d] = len(order)
                v, k = divmod(opp[d], 3)
                d = 3 * v + (k + eps[v]) % 3
        return F, order
    coef, kinds = Counter(), Counter()
    for eps in itertools.product((1, -1), repeat=len(V)):
        F, order = loops(eps)
        s = 1
        for e in eps:
            s *= e
        coef[F] += s
        if F == 1 and full:
            one = two = 0
            for v in range(len(V)):
                down = sum(order[3 * v + (k + eps[v]) % 3] < order[3 * v + k] for k in range(3))
                e2 = list(eps)
                e2[v] = -e2[v]
                f, o2 = loops(e2)
                d2 = sum(o2[3 * v + (k + e2[v]) % 3] < o2[3 * v + k] for k in range(3))
                one += down == 1 and f == 1 and d2 == 1
                two += down == 2 and f == 3
            kinds[one, two] += 1
    return coef, kinds


def rtree(legs):
    items = list(legs)
    while len(items) > 1:
        i, j = sorted(rnd.sample(range(len(items)), 2))
        b = items.pop(j)
        items.append((items.pop(i), b))
    return items[0]


coef, kinds = loop_counts((1, 2), (1, 2), 3, True)
ok = abs(coef[3]) == 2 and abs(coef[1]) == 2 and set(kinds) == {(0, 2)}
for n, reps in ((5, 12), (7, 8), (9, 2)):
    for _ in range(reps):
        coef, kinds = loop_counts(rtree(range(1, n)), rtree(range(1, n)), n, True)
        ok &= coef[1] == 0 and set(kinds) == {(n - 3, n - 1)}
for n in (5, 7):                              # one half-ladder against all of them: the whole form, by relabelling
    for w in itertools.permutations(range(1, n - 1)):
        ok &= loop_counts(ladder(range(1, n - 1), n - 1), ladder(w, n - 1), n, False)[0][1] == 0


def direct(n):
    """sum of A_sigma A'_tau over the pairs of orderings with one colour loop, for two random cubic diagrams"""
    data = []
    for _ in range(2):
        w = words(rtree(range(1, n)))
        S, H = np.array([(0,) + k for k in w], dtype=np.int64), np.empty((len(w), n), dtype=np.int64)
        for k in range(n):
            H[np.arange(len(S)), S[:, k]] = S[:, (k + 1) % n]
        data.append((H, np.array(list(w.values()), dtype=np.int64)))
    (H, a), (G, b) = data
    Gi, tot = np.argsort(G, axis=1), 0
    for h, x in zip(H, a):
        tot += int(x) * int(b[row_cycles(h, Gi, n) == 1].sum())
    return tot


ok &= abs(direct(3)) == 2 and all(direct(n) == 0 for n, reps in ((5, 20), (7, 20), (9, 20), (11, 5), (13, 1)) for _ in range(reps))
MH = {n: (CYC[n] == 1).astype(np.int64) for n in (5, 7)}
ok &= all(not (KK[n].T @ MH[n] @ KK[n]).any() for n in MH)
check("C7.9", "pairs of cubic diagrams at n = 5, 7, 9: every one-loop diagram has n-3 vertices with one step down (reversal keeps one "
      "loop and the kind) and n-1 with two (three loops); signed count 0, but not at n = 3; directly on orderings 0 at n = 5..13; K^T M_top K = 0 at n = 5, 7", ok)

# ----------------------------------------------------------------------------------------------- C7.10 SU(2)
ok = True
for n in (4, 5, 6, 7):
    mids = list(itertools.permutations(range(2, n)))
    for _ in range(6):
        pick = [(rnd.randint(-5, 5), ladder(m, n)) for m in rnd.sample(mids, min(len(mids), 9))]
        A, E = diagrams(pick, 1, n)
        H = forms(A, n)
        ok &= H[0] == 0 or Fr(H[0] + H[1], H[0]) == 4 * (Fr(int((E * E).sum()), 3 * H[0]) - 1)
        ok &= int(A @ (power(n, 2) @ A)) == 2 ** (n - 2) * int((E * E).sum())
    EK = np.array([diagrams([(1, ladder(m, n))], 1, n)[1].ravel() for m in mids])
    ok &= bool(np.array_equal(3 * (KK[n].T @ (CYC[n] >= n - 2).astype(np.int64) @ KK[n]), 4 * (EK @ EK.T - 3 * (KK[n].T @ KK[n]))))
ranks = {n: rank_mod(KK[n].T @ power(n, 2) @ KK[n]) for n in (4, 5, 6, 7)}
ok &= ranks == {4: 2, 5: 6, 6: 14, 7: 36}
spins = {1: [0, 1]}                           # number of ways to couple n unit spins to spin j
for n in range(2, 8):
    old = spins[n - 1] + [0, 0]
    spins[n] = [old[1]] + [old[j - 1] + old[j] + old[j + 1] for j in range(1, n + 1)]
ok &= spins[4] == [3, 6, 6, 3, 1] and spins[5] == [6, 15, 15, 10, 4, 1] and spins[6] == [15, 36, 40, 29, 15, 5, 1] and spins[7][0] == 36


def invariant_character(mu):
    """character of S_n on the rotation-invariant tensors of rank n: (coefficient of z^0) - (of z^1) of prod (z^-k + 1 + z^k)"""
    poly = Counter({0: 1})
    for k in mu:
        new = Counter()
        for e, c in poly.items():
            for s in (-k, 0, k):
                new[e + s] += c
        poly = new
    return poly[0] - poly[1]


INV = {n: decompose({mu: invariant_character(mu) for mu in partitions(n)}, n) for n in (6, 7)}
ok &= INV == {6: {(6,): 1, (4, 2): 1, (2, 2, 2): 1}, 7: {(5, 1, 1): 1, (3, 3, 1): 1}}
ok &= all(sum(hook_dim(l) for l in INV[n]) == spins[n][0] for n in INV)
ok &= all((SPEC[n, l][1] == -4) == (l not in INV[n]) for n in (6, 7) for l in CONTENT[n])
ok &= sum(SPEC[n, l][0] for n, l in SPEC if n == 6 and l not in INV[6]) == 24 - 14 == 10
ok &= sum(SPEC[n, l][0] for n, l in SPEC if n == 7 and l not in INV[7]) == 120 - 36 == 84
check("C7.10", "Gamma_1 = 4(|E|^2/3 - L) as forms on the KK subspace, SU(2) sum 2^(n-2)|E|^2 (n = 4..7); rank of K^T C_2 K = 2, 6, 14, 36; "
      "invariant functions: 15 = (6)+(4,2)+(2^3), 36 = (5,1^2)+(3^2,1); E = 0 on 10 and 84 dimensions", ok)

# ----------------------------------------------------------------------------------------------- gradient rule
xs, ys, zs, ls = (sp.symbols(f"{c}1:4") for c in "xyzl")


def grad_norm(q, groups):
    """q(d) q for a polynomial q in the listed variables (monomials pair with themselves)"""
    var = [v for g in groups for v in g]
    P = sp.Poly(sp.expand(q), *var)
    out = 0
    for exps, c in P.terms():
        f = 1
        for e in exps:
            f *= factorial(e)
        out += c * c * f
    return out


dot = lambda a, b: sum(p * q for p, q in zip(a, b))
cross = lambda a, b: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def symmetric_dim(n, gens):
    """dimension of the KK vectors with g A = s A for all generators (g, s)"""
    orders = O(n)
    idx = {s: i for i, s in enumerate(orders)}
    rows = [KK[n][act_index(orders, idx, {v: k for k, v in g.items()})] - s * KK[n] for g, s in gens]
    return KK[n].shape[1] - rank_mod(np.vstack(rows))


sw = lambda a, b: {a: b, b: a}
PRINTED = {}                                  # vector -> (L, |E|^2, Gamma_1/L)

# ----------------------------------------------------------------------------------------------- C7.11 v
ok = True
for n in (4, 5, 6, 7):
    A, E = diagrams([(1, ladder(m, n)) for m in itertools.permutations(range(2, n))], 1, n)
    L, E2, H = int(A @ A), int((E * E).sum()), forms(A, n)
    ok &= L == factorial(n - 2) * sum(comb(n - 2, k) ** 2 for k in range(n - 1)) == factorial(n - 2) * comb(2 * n - 4, n - 2)
    ok &= all(int(a) == (-1) ** (n - 1 - s.index(n)) * comb(n - 2, n - 1 - s.index(n)) for s, a in zip(O(n), A))
    ok &= symmetric_dim(n, [(sw(k, k + 1), 1) for k in range(2, n - 1)]) == 1
    # the function at equal vectors, and the norm by the gradient rule
    f = list(zs)
    for _ in range(n - 2):
        f = cross(xs, f)
    p = sp.expand(factorial(n - 2) * dot(ys, f))
    X, Y, Z = ([rnd.randint(-7, 7) for _ in range(3)] for _ in range(3))
    ok &= evaluate(E, [np.array(Y)] + [np.array(X)] * (n - 2) + [np.array(Z)]) == p.subs(dict(zip(xs + ys + zs, X + Y + Z)))
    ok &= Fr(int(grad_norm(p, [xs, ys, zs])), factorial(n - 2)) == E2
    x2 = dot(xs, xs)
    if n == 6:
        ok &= sp.expand(p - 24 * x2 * dot(cross(xs, ys), cross(xs, zs))) == 0
    if n == 7:
        ok &= sp.expand(p - 120 * x2 ** 2 * dot(ys, cross(xs, zs))) == 0
    g = 4 * (Fr(E2, 3 * L) - 1)
    ok &= Fr(H[0] + H[1], H[0]) == g
    PRINTED[n, "v"] = (L, E2, g)
    # raising operators: replacing y (and z) by x gives zero
    q = p.subs(dict(zip(zs, ys))) if n == 6 else p
    ok &= n < 6 or sp.expand(sum(a * sp.diff(q, b) for a, b in zip(xs, ys))) == 0
# the two steps of the norm as printed
x2 = dot(xs, xs)
d2 = lambda e: sum(sp.diff(e, v, 2) for v in xs)
Q6 = [[x2 * (x2 * int(a == b) - xs[a] * xs[b]) for b in range(3)] for a in range(3)]
ok &= all(sp.expand(d2(Q6[a][b]) - (18 * x2 * int(a == b) - 14 * xs[a] * xs[b])) == 0 for a in range(3) for b in range(3))
tot = sum(d2(d2(Q6[a][a])) for a in range(3)) - sum(sp.diff(d2(Q6[a][b]), xs[a], xs[b]) for a in range(3) for b in range(3))
ok &= sp.expand(tot) == 300
ok &= all(sp.expand(d2(d2(x2 ** 2 * c)) - 280 * c) == 0 for c in xs)
ok &= [PRINTED[n, "v"] for n in (4, 5, 6, 7)] == [(12, 36, 0), (120, 360, 0), (1680, 7200, Fr(12, 7)), (30240, 201600, Fr(44, 9))]
check("C7.11", "v (n = 4..7): unique, entries (-1)^k binom(n-2, k), L, E, |E|^2 by the gradient rule and from 3^n coefficients, "
      "Gamma_1 from the orderings: 0, 0, 12/7, 44/9", ok)

# ----------------------------------------------------------------------------------------------- C7.12 u
CYC3, CYC6 = [(1, 2, 3), (2, 3, 1), (3, 1, 2)], [(4, 5, 6), (5, 6, 4), (6, 4, 5)]


def u_vector(build):
    A = E = 0
    for i, i1, i2 in CYC3:
        for j, j1, j2 in CYC6:
            a, e = diagrams([(1, build(i, i1, i2, j, j1, j2)[0])], build(i, i1, i2, j, j1, j2)[1], 6)
            A, E = A + a, E + e
    return A, E


A, E = u_vector(lambda i, i1, i2, j, j1, j2: ((((i1, i2), (i, j)), j1), j2))
hist = Counter()
for s, a in zip(O(6), A):
    pat = "".join("a" if g <= 3 else "b" for g in s)
    hist[min(pat[k:] + pat[:k] for k in range(6)), abs(int(a))] += 1
ok = hist == {("aaabbb", 2): 36, ("aababb", 1): 36, ("aabbab", 1): 36, ("ababab", 0): 12}
ok &= bool(np.array_equal(E, -6 * np.einsum("abc,def->abcdef", EPS, EPS)))
anti = [(sw(1, 2), -1), (sw(2, 3), -1), (sw(4, 5), -1), (sw(5, 6), -1)]
ok &= symmetric_dim(6, anti) == 1
o6 = O(6)
i6 = {s: i for i, s in enumerate(o6)}
ok &= all(bool(np.array_equal(A[act_index(o6, i6, g)], s * A)) for g, s in anti)


def antisym(t, root):
    """antisymmetrization of a cubic diagram in both triples"""
    out = 0
    for p in itertools.permutations((1, 2, 3)):
        for q in itertools.permutations((4, 5, 6)):
            r = dict(zip(range(1, 7), p + q))
            rep = lambda s: (rep(s[0]), rep(s[1])) if isinstance(s, tuple) else r[s]
            out = out + sgn([x - 1 for x in p]) * sgn([x - 4 for x in q]) * diagrams([(1, rep(t))], r[root], 6)[0]
    return out


mult = []
for t in all_trees([1, 2, 3, 4, 5]):           # every cubic diagram, antisymmetrized, is a multiple of u
    B = antisym(t, 6)
    mult.append(Fr(int(B @ A), int(A @ A)))
    ok &= bool((B * int(A @ A) == int(B @ A) * A).all())
ok &= any(mult) and len(mult) == 105
ok &= not antisym((((1, 4), (2, 5)), 3), 6).any() and not antisym((((1, 2), 3), (4, 5)), 6).any()   # mixed pairs; [[1,2],3]
L, E2, H = int(A @ A), int((E * E).sum()), forms(A, 6)
ok &= (L, E2) == (216, 1296) and Fr(H[0] + H[1], L) == 4 * (Fr(E2, 3 * L) - 1) == 4
e = np.eye(3, dtype=np.int64)
ok &= evaluate(E, [e[0], e[1], e[2]] * 2) == sum((1 if i == j else 0) - 1 for i in range(3) for j in range(3)) == -6
PRINTED[6, "u"] = (L, E2, Fr(4))
check("C7.12", "u: antisymmetric in both triples, unique (all 105 cubic diagrams antisymmetrize to multiples of it), entries 2, 1, 0 on 36, 72, 12 "
      "orderings, L = 216, E = -6 det det, |E|^2 = 1296, Gamma_1/L = 4", ok)


# ----------------------------------------------------------------------------------------------- C7.13 w
def letters(t):
    """Tr(P T_7) summed over the assignments of 1,2,3 to the letters X and 4,5,6 to the letters Y"""
    terms = []
    for p in itertools.permutations((1, 2, 3)):
        for q in itertools.permutations((4, 5, 6)):
            it = {"X": iter(p), "Y": iter(q)}
            rep = lambda s: (rep(s[0]), rep(s[1])) if isinstance(s, tuple) else next(it[s])
            terms.append((1, rep(t)))
    return diagrams(terms, 7, 7)


U = ("X", "Y")
W = ("X", ("Y", U))
P1, P2, P3 = (("X", U), ("Y", U)), ("X", ("Y", W)), ("Y", ("X", W))
ok = words(W) == words(("Y", ("X", U)))


def lin(*terms):
    out = Counter()
    for c, t in terms:
        for w, k in words(t).items():
            out[w] += c * k
    return {w: k for w, k in out.items() if k}


NEST = {"XXYY": ("X", ("X", ("Y", ("Y", U)))), "YYXX": ("Y", ("Y", ("X", ("X", U)))), "XYXY": ("X", ("Y", ("X", ("Y", U)))),
        "XYYX": ("X", ("Y", ("Y", ("X", U)))), "YXXY": ("Y", ("X", ("X", ("Y", U)))), "YXYX": ("Y", ("X", ("Y", ("X", U))))}
ok &= lin((1, NEST["XXYY"])) == lin((1, P1), (2, P2), (-1, P3)) and lin((1, NEST["YYXX"])) == lin((1, P1), (-1, P2), (2, P3))
ok &= all(lin((1, NEST[k])) == lin((1, P2)) for k in ("XYXY", "XYYX")) and all(lin((1, NEST[k])) == lin((1, P3)) for k in ("YXXY", "YXYX"))
ok &= words((U, W)) == lin((1, P2), (-1, P3))
pw = words(P1)
NWORDS, SQUARES = len(pw), sum(c * c for c in pw.values())
ok &= NWORDS == 18 and SQUARES == 72
ok &= words(("X", U)) == {tuple("XXY"): 1, tuple("XYX"): -2, tuple("YXX"): 1}
ok &= words(("Y", U)) == {tuple("XYY"): -1, tuple("YXY"): 2, tuple("YYX"): -1}
(A, E), (B2, E2_), (B3, E3) = letters(P1), letters(P2), letters(P3)
swap = {1: 4, 2: 5, 3: 6, 4: 1, 5: 2, 6: 3}
o7 = O(7)
i7 = {s: i for i, s in enumerate(o7)}
ai = act_index(o7, i7, swap)
ok &= bool(np.array_equal(A[ai], -A)) and bool(np.array_equal((B2 + B3)[ai], -(B2 + B3))) and bool(np.array_equal((B2 - B3)[ai], B2 - B3))
ok &= not (E2_ - E3).any() and rank_mod(np.array([E.ravel(), (E2_ + E3).ravel()])) == 2 and int(A @ (B2 - B3)) == 0
s33 = [(sw(1, 2), 1), (sw(2, 3), 1), (sw(4, 5), 1), (sw(5, 6), 1)]
ok &= symmetric_dim(7, s33) == 3 and symmetric_dim(7, s33 + [(swap, -1)]) == 2 and rank_mod(np.array([A, B2, B3])) == 3
ell = cross(xs, ys)
p = sp.expand(36 * dot(ell, ell) * dot(zs, ell))
p2 = sp.expand(36 * dot(xs, ys) ** 2 * dot(zs, ell))
for _ in range(3):
    X, Y, Z = ([rnd.randint(-5, 5) for _ in range(3)] for _ in range(3))
    sub = dict(zip(xs + ys + zs, X + Y + Z))
    args = [np.array(X)] * 3 + [np.array(Y)] * 3 + [np.array(Z)]
    ok &= evaluate(E, args) == p.subs(sub) and evaluate(E2_ + E3, args) == 2 * p2.subs(sub)
ok &= sp.expand(dot(zs, cross(cross(xs, ell), cross(ys, ell))) - dot(ell, ell) * dot(zs, ell)) == 0
ok &= all(sp.expand(sum(a * sp.diff(p, b) for a, b in zip(f, g))) == 0 for f, g in ((xs, ys), (xs, zs), (ys, zs)))
l2 = dot(ls, ls)
fin = sum(sp.diff(sum(sp.diff(l2 * a, v, 2) for v in ls), a) for a in ls)
ok &= sp.expand(fin) == 30
for f in (ls[2] ** 3, l2 * ls[0], ls[0] * ls[1] * ls[2] + 5 * ls[1] ** 3, ls[0] ** 2 - 3 * ls[1] * ls[2], ls[0] + 2 * ls[2]):   # Cayley's identity
    k = sp.Poly(f, *ls).total_degree()
    ok &= grad_norm(f.subs(dict(zip(ls, ell)), simultaneous=True), [xs, ys]) == factorial(k + 1) * grad_norm(f, [ls])
L, E2, H = int(A @ A), int((E * E).sum()), forms(A, 7)
ok &= (L, E2) == (36 * SQUARES, 36 * 24 * 30) == (2592, 25920)
ok &= Fr(int(grad_norm(p, [xs, ys, zs])), 36) == E2
ok &= Fr(H[0] + H[1], L) == 4 * (Fr(E2, 3 * L) - 1) == Fr(28, 3) and H[3] == 0
PRINTED[7, "w"] = (L, E2, Fr(28, 3))
check("C7.13", "w: reduction of the six nested brackets to P_1, P_2, P_3; odd sector two-dimensional with independent E; 18 words, L = 2592, "
      "E = 36 l^2 z.l, raising operators, Cayley's identity, |E|^2 = 25920, Gamma_1/L = 28/3", ok)

# ----------------------------------------------------------------------------------------------- C7.14 eight points
orders8 = O(8)
H8 = np.array([[hat(s)[i] - 1 for i in range(1, 9)] for s in orders8], dtype=np.int64)
H8i = np.argsort(H8, axis=1)
t = sp.symbols("t")
polys = {}
for lam in ((3, 3, 1, 1), (4, 2, 2)):
    V = np.array(young_vectors(lam, 8, K8, 2)).T
    MV = {g: np.zeros_like(V) for g in range(4)}
    for a in range(len(orders8)):
        c = row_cycles(H8[a], H8i, 8)
        for g in range(4):
            MV[g][a] = V[c == 8 - 2 * g].sum(0)
    F = [sp.Matrix(2, 2, lambda i, j: sum(int(x) * int(y) for x, y in zip(V[:, i], MV[g][:, j]))) for g in range(4)]
    assert F[0] + F[1] + F[2] + F[3] == sp.zeros(2, 2)
    for key, M in (("gamma", F[0] + F[1]), ("su3", sum((F[g] * sp.Rational(1, 9 ** g) for g in range(4)), sp.zeros(2, 2)))):
        q = sp.Poly((M - t * F[0]).det(), t)
        polys[lam, key] = sp.Poly(q.as_expr() / q.LC(), t)
square = lambda r: isqrt(int(sp.numer(r) * sp.denom(r))) ** 2 == int(sp.numer(r) * sp.denom(r))
ok = all(not square(q.discriminant()) for q in polys.values())
ok &= sp.expand(polys[(3, 3, 1, 1), "gamma"].as_expr() - ((t + 4) ** 2 - sp.Rational(324, 41))) == 0
ok &= sp.expand(polys[(3, 3, 1, 1), "su3"].as_expr() - ((t - sp.Rational(40, 81)) ** 2 - sp.Rational(6400, 81 ** 2 * 41))) == 0
ok &= sp.expand(15 * polys[(4, 2, 2), "gamma"].as_expr() - (15 * t ** 2 - 232 * t - 1068)) == 0
ok &= sp.expand(polys[(4, 2, 2), "su3"].as_expr() - (t ** 2 - sp.Rational(2512, 729) * t + sp.Rational(799040, 531441))) == 0
check("C7.14", "eight points: the pencils on the two copies of (3^2,1^2) and (4,2^2) have irrational roots, Gamma_1/L = -4 +- 18/sqrt(41), ...", ok)

# ----------------------------------------------------------------------------------------------- C7.15 Paper I as printed
problems = []


def expect(name, cond):
    if not cond:
        problems.append(name)


src = paper_source()
tab = src[src.index("\\begin{table}", src.index("\\section{Spectral bounds}")):]
tab = tab[:tab.index("\\end{table}")]
expect("table label", "\\label{tab:spectra}" in tab)
rows, n = {}, None
for line in tab[tab.index("\\hline") + 6:tab.index("\\end{tabular}")].split("\\\\"):
    c = [x.strip().strip("$") for x in line.split("&")]
    if len(c) != 8:
        continue
    n = int(c[0]) if c[0] else n
    lam = tuple(v for part in c[1].strip("()").split(",") for v in [int(part.split("^")[0])] * (int(part.split("^")[1].strip("{}")) if "^" in part else 1))
    rows[n, lam] = dict(dim=int(c[2]), vec=c[3], L=int(c[4]) if c[4] else None, E2=int(c[5]), g=Fr(c[6]), r=Fr(c[7]))
expect("ten rows", set(rows) == set(SPEC) and len(rows) == 10)
for key, row in rows.items():
    expect(("dim, Gamma_1/L, r", key), (row["dim"], row["g"], row["r"]) == SPEC.get(key))
    if row["vec"]:
        expect(("L, |E|^2", key), (row["L"], row["E2"], row["g"]) == PRINTED.get((key[0], row["vec"])))
    else:
        expect(("E = 0", key), row["E2"] == 0 and row["g"] == -4 and row["L"] is None)
expect("caption formula", "\\frac89(1+\\frac19\\Gamma_1/L)" in strip_layout(tab))

# displays
D = {k: paper_display(k) for k in ("eq:pencil", "eq:halfladder", "eq:onediagram", "eq:quartic", "eq:su2", "eq:Lv", "eq:Ev", "eq:normv", "eq:udef",
                                   "eq:Eu", "eq:wdef", "eq:Ew")}
expect("(12)", "\\det\\big(K^TC_NK-\\muN^nK^TK\\big)=0" in D["eq:pencil"])
expect("(13)", "\\Tr\\big(T_1[T_{\\omega_2},[\\cdots,[T_{\\omega_{n-1}},T_n]\\cdots]]\\big)=\\sum_{\\sigma\\in\\mathcalO_n}K_{\\sigma\\omega}t_\\sigma" in D["eq:halfladder"])
expect("(14)", "L=2^{n-2},A^\\daggerC_NA=(2N)^{n-2}(N^2-1)" in D["eq:onediagram"])
expect("(15)", "A^\\daggerC_NA=(N^2-1)\\big(N^{n-2}L+N^{n-4}\\Gamma_1\\big)" in D["eq:quartic"])
expect("(16)", "\\frac{\\Gamma_1}{L}=4\\Big(\\frac{|\\mathcalE|^2}{3L}-1\\Big)\\ge-4" in D["eq:su2"])
expect("(17)", "L(v)=(n-2)!\\sum_{k=0}^{n-2}\\binom{n-2}{k}^2=(n-2)!\\binom{2n-4}{n-2}" in D["eq:Lv"])


def vec_eval(expr, env):
    """value of a product of scalars, x^2, dot products and cross products, e.g. 4! x^2 (x \\times y) \\cdot (x \\times z)"""
    toks = re.findall(r"\\times|\\cdot|\\ell|x_\d|[xyz]|\d+!?|\^\d|[()\[\]-]", expr.replace("\\big", "").replace("\\Big", ""))
    pos = 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def take():
        nonlocal pos
        pos += 1
        return toks[pos - 1]

    def atom():
        k = take()
        if k in "([":
            v = term()
            take()
            return v
        if k[0].isdigit():
            return factorial(int(k[:-1])) if k.endswith("!") else int(k)
        v = env[k]
        if peek() and peek()[0] == "^":
            return dot(v, v) ** (int(take()[1:]) // 2)
        return v

    def unit():
        a = atom()
        while peek() == "\\times":
            take()
            a = cross(a, atom())
        if peek() == "\\cdot":
            take()
            b = atom()
            while peek() == "\\times":
                take()
                b = cross(b, atom())
            return dot(a, b)
        return a

    def term():
        sign, val, vec = 1, 1, None
        if peek() == "-":
            take()
            sign = -1
        while peek() is not None and peek() not in ")]":
            u = unit()
            if isinstance(u, (list, tuple)):
                vec = u
            else:
                val *= u
        return [sign * val * c for c in vec] if vec is not None else sign * val
    return term()


ev = D["eq:Ev"].split("\\begin{cases}")[1].split("\\end{cases}")[0]
# the two cases as printed since 6 Dec 2026: "..., for n=6" and "..., for n=7" (until then without "for")
m6, m7 = re.search(r"(4!.*?),\{\\rmfor\}~n=6", ev), re.search(r"(5!.*?),\{\\rmfor\}~n=7", re.sub(r"\[2pt\]", "", ev[ev.index("n=6") + 3:]))
vdata = {n: diagrams([(1, ladder(m, n)) for m in itertools.permutations(range(2, n))], 1, n)[1] for n in (6, 7)}
udat, wdat = u_vector(lambda i, i1, i2, j, j1, j2: ((((i1, i2), (i, j)), j1), j2))[1], letters(P1)[1]
for _ in range(3):
    X, Y, Z = ([rnd.randint(-6, 6) for _ in range(3)] for _ in range(3))
    env = {"x": X, "y": Y, "z": Z, "\\ell": cross(X, Y)}
    for n, m in ((6, m6), (7, m7)):
        expect(("(18)", n), bool(m) and vec_eval(m.group(1), env) == evaluate(vdata[n], [np.array(Y)] + [np.array(X)] * (n - 2) + [np.array(Z)]))
    six = [[rnd.randint(-6, 6) for _ in range(3)] for _ in range(6)]
    m = re.search(r"\\mathcalE\(u\)=(.*?),\|", D["eq:Eu"])
    expect("(21)", bool(m) and vec_eval(m.group(1), {f"x_{k + 1}": v for k, v in enumerate(six)}) == evaluate(udat, [np.array(v) for v in six]))
    m = re.search(r"\\mathcalE\(w\)=(.*?),\|", D["eq:Ew"])
    expect("(23)", bool(m) and vec_eval(m.group(1), env) == evaluate(wdat, [np.array(X)] * 3 + [np.array(Y)] * 3 + [np.array(Z)]))
m = re.search(r"\(\\partial\^2\\delta_\{ab\}-\\partial_a\\partial_b\)\((\d+)x\^2\\delta_\{ab\}-(\d+)x_ax_b\)=(\d+),2\\sum_\{c=1\}\^\{3\}\\partial_c\((\d+)x_c\)=(\d+)", D["eq:normv"])
expect("(19)", bool(m) and tuple(map(int, m.groups())) == (18, 14, 300, 280, 1680))


def brackets(text):
    """'[[a,b],c]' -> nested tuple of the strings between brackets and commas"""
    pos = 0

    def rec():
        nonlocal pos
        if text[pos] == "[":
            pos += 1
            a = rec()
            assert text[pos] == ","
            pos += 1
            b = rec()
            assert text[pos] == "]"
            pos += 1
            return (a, b)
        k = pos
        while text[pos] not in ",[]" or text[k:pos].count("{") > text[k:pos].count("}"):
            pos += 1
            if pos == len(text):
                break
        return text[k:pos]
    a = rec()
    return a, text[pos:]


m = re.search(r"u=\\sum_\{i=1\}\^\{3\}\\sum_\{j=4\}\^\{6\}\\Tr\\big\((.*)\\big\)", D["eq:udef"])
try:
    first, rest = brackets(m.group(1))
    second, rest = brackets(rest)
    names = lambda i, i1, i2, j, j1, j2: {"T_i": i, "T_{i'}": i1, "T_{i''}": i2, "T_j": j, "T_{j'}": j1, "T_{j''}": j2}
    put = lambda s, e: (put(s[0], e), put(s[1], e)) if isinstance(s, tuple) else e[s]
    A_, E_ = u_vector(lambda *a: ((put(first, names(*a)), put(second[0], names(*a))), put(second[1], names(*a))))
    A0, E0 = u_vector(lambda i, i1, i2, j, j1, j2: ((((i1, i2), (i, j)), j1), j2))
    expect("(20)", rest == "" and bool(np.array_equal(A_, A0)) and bool(np.array_equal(E_, E0)))
except (AttributeError, KeyError, AssertionError, IndexError):
    expect("(20) not readable", False)
m = re.search(r"w=\\Tr\\big\((.*)T_7\\big\),U=(\[X,Y\])", D["eq:wdef"])
try:
    e, rest = brackets(m.group(1))
    put = lambda s: (put(s[0]), put(s[1])) if isinstance(s, tuple) else ("X", "Y") if s == "U" else s
    expect("(22)", rest == "" and words(put(e)) == words(P1))
except (AttributeError, AssertionError, IndexError):
    expect("(22) not readable", False)
m = re.search(r"\|\\mathcalE\(w\)\|\^2=36\\cdot4!\\sum_\{a=1\}\^\{3\}\\partial_a\\partial\^2\(\\ell\^2\\ell_a\)=(\d+)", D["eq:Ew"])
expect("(23) norm", bool(m) and int(m.group(1)) == PRINTED[7, "w"][1])
m = re.search(r"\|\\mathcalE\(u\)\|\^2=36\\cdot6\\cdot6=(\d+)", D["eq:Eu"])
expect("(21) norm", bool(m) and int(m.group(1)) == PRINTED[6, "u"][1])

# sentences
T = paper_text()
i = T.index("\\subsection{The Kleiss-Kuijf subspace}")
sec = T[i:T.index("\\subsection{The BCJ subspace}")]


def sentence(name, pattern, want, text=None):
    m = re.search(pattern, sec if text is None else text)
    expect(name, bool(m) and m.groups() == want)


sentence("orderings of u", r"each of the (\d+) orderings in which both triples are consecutive, none to the (\d+) orderings in which the triples "
         r"alternate, and one to each of the other (\d+)", (str(hist["aaabbb", 2]), str(hist["ababab", 0]), str(hist["aababb", 1] + hist["aabbab", 1])))
sentence("words of w", r"the squared coefficients of the (\d+) words in \$\[\[X,U\],\[Y,U\]\]\$ add up to \$2\\cdot6\\cdot6=(\d+)\$", (str(NWORDS), str(SQUARES)))
sentence("couplings", r"couple \$n\$ unit spins to spin zero, namely (\d+) for six vectors and (\d+) for seven", (str(spins[6][0]), str(spins[7][0])))
sentence("dimensions", r"belong to \$\(4,2\)\$ and \$\(2\^3\)\$, of dimensions (\d+) and (\d+), and to \$\(5,1\^2\)\$ and \$\(3\^2,1\)\$, of dimensions (\d+) and (\d+)",
         tuple(str(hook_dim(l)) for l in ((4, 2), (2, 2, 2), (5, 1, 1), (3, 3, 1))))
sentence("L and ratio of v", r"With \$L\(v\)=(\d+)\$ and \$(\d+)\$ the ratio \$\\Gamma_1/L\$ is \$(\d+)/(\d+)\$ and \$(\d+)/(\d+)\$",
         ("1680", "30240", "12", "7", "44", "9"))
sentence("L and norm of v at four and five points", r"\$L\(v\)=(\d+)\$ and \$(\d+)\$ and \$\|\\mathcal E\(v\)\|\^2=(\d+)\$ and \$(\d+)\$, so that",
         tuple(str(PRINTED[k, "v"][j]) for j in (0, 1) for k in (4, 5)))
lap = {"x^4": x2 ** 2, "x2xx": [[x2 * xs[a] * xs[b] for b in range(3)] for a in range(3)], "x4x": [x2 ** 2 * c for c in xs], "x2x": [x2 * c for c in xs]}
m = re.search(r"\$\\partial\^2x\^4=(\d+)x\^2\$ and \$\\partial\^2\(x\^2x_ax_b\)=(\d+)x_ax_b\+(\d+)x\^2\\delta_\{ab\}\$", sec)
expect("Laplacians at six points", bool(m) and sp.expand(d2(lap["x^4"]) - int(m.group(1)) * x2) == 0
       and all(sp.expand(d2(lap["x2xx"][a][b]) - int(m.group(2)) * xs[a] * xs[b] - int(m.group(3)) * x2 * int(a == b)) == 0 for a in range(3) for b in range(3)))
m = re.search(r"\$\\partial\^2\(x\^4x_c\)=(\d+)x\^2x_c\$ and \$\\partial\^2\(x\^2x_c\)=(\d+)x_c\$", sec)
expect("Laplacians at seven points", bool(m) and all(sp.expand(d2(f) - int(m.group(1)) * x2 * c) == 0 and sp.expand(d2(g) - int(m.group(2)) * c) == 0
                                                     for f, g, c in zip(lap["x4x"], lap["x2x"], xs)))
# since 6 Dec 2026 the right side is printed as -x^2\,(x\times z) (until then -x^2\,x\times z)
m = re.search(r"Since \$(x\\times\(x\\times\(x\\times z\)\))=(-x\^2\\,\(x\\times z\))\$", sec)
expect("triple cross product", bool(m) and vec_eval(m.group(1), env) == vec_eval(m.group(2).replace("\\,", ""), env))
sentence("eight points", r"At eight points two representations, \$\((\S+)\)\$ and \$\((\S+)\)\$, occur twice, and the spectrum is no longer rational",
         ("4,2^2", "3^2,1^2"))
sentence("range at six points", r"would allow \$r\$ anywhere between \$(\d+/\d+)\$ and \$(\d+/\d+)\$", ("40/81", "104/81"))
sentence("lowest eigenvalue", r"has \$r\\ge\(1-N\^\{-2\}\)\((1-4N\^\{-2\})\)\$. This is the lowest eigenvalue, \$(\d+/\d+)\$ for SU\(3\)", ("1-4N^{-2}", "40/81"))
sentence("example of the reduction", r"For example, \$\[X,\[X,\[Y,\[Y,U\]\]\]\]=\[\[X,U\],\[Y,U\]\]([+-]\d?)\[X,\[Y,W\]\]([+-]\d?)\[Y,\[X,W\]\]\$", ("+2", "-"))
sentence("[X,U], [Y,U]", r"From \$\[X,U\]=(\S+)\$ and \$\[Y,U\]=(\S+)\$ the", ("XXY-2XYX+YXX", "-XYY+2YXY-YYX"))
sentence("derivatives of Q", r"\$\\partial\^2Q_\{ab\}=(\d+)x\^2\\delta_\{ab\}-(\d+)x_ax_b\$\. .*?\$\\partial\^2\\partial\^2\(x\^4x_c\)=(\d+)x_c\$", ("18", "14", "280"))
# the roadmap at the start of Sec. III and the two sentences of Sec. III C that use Eq. (16)
road = T[T.index("\\section{Spectral bounds}"):i]
bcjsec = T[T.index("\\subsection{The BCJ subspace}"):T.index("\\section{Exact identities for MHV amplitudes}")]
m = re.search(r"A single cubic diagram has \$r=(\S+)\$, because the only effect of subleading color on its color sum is that a gluon has \$(\S+)\$ colors "
              r"instead of \$(\S+)\$ \[Eq\.~\\eqref\{eq:onediagram\}\]", road)
m14 = re.search(r"L=(.*?),A\^\\daggerC_NA=(.*?)\.$", D["eq:onediagram"])
good = bool(m) and bool(m14)
if good:
    one, colours, lead, L14, sum14 = (latex_expr(e) for e in m.groups() + m14.groups())
    at = lambda e, N, n: e.subs({sp.Symbol("N"): N, sp.Symbol("n"): n})
    for N in (2, 3, 5):
        for n in (4, 5, 6, 7):
            good &= at(sum14, N, n) == (2 * N) ** (n - 2) * at(colours, N, n) and N ** n * at(L14, N, n) == (2 * N) ** (n - 2) * at(lead, N, n)
            good &= at(one, N, n) == at(colours, N, n) / at(lead, N, n)
expect("roadmap: a single diagram", good)
gs = {n: [g for (k, _), (_, g, _) in SPEC.items() if k == n] for n in (4, 5, 6, 7)}
expect("roadmap: up to five points", "Up to five points they still exclude any deviation." in road and set(gs[4] + gs[5]) == {0})
sentence("roadmap: the KK range at six points", r"At six points the interference can have either sign, \$(-?\d+)\\le\\Gamma_1/L\\le(\d+)\$ in Eq\.~\\eqref\{eq:partial\}",
         (str(min(gs[6])), str(max(gs[6]))), road)
sentence("roadmap: SU(2)", r"at its most destructive the diagrams cancel completely for SU\((\d)\)",
         tuple(str(N) for N in (2, 3, 4, 5) if (1 - Fr(1, N * N)) * (1 + min(gs[6]) / N ** 2) == 0), road)
sentence("roadmap: BCJ", r"For two incoming gluons this seems to exclude destructive interference at (\w+) points, \$\\Gamma_1\\ge(0)\$, but not at (\w+)",
         ("six", "0", "seven"), road)
m = re.search(r"At (\w+) points the phases make the interference constructive, \$(\d)\\le\\Gamma_1/L\\le\\frac(\d)(\d)\$ "
              r"\(Secs\.~\\ref\{sec:floor\} and \\ref\{sec:ceiling\}\)", road)
band = re.search(r"\\Big\(1\+\\frac\{(\d)\}\{(\d)N\^2\}\\Big\)", paper_display("eq:band"))
expect("roadmap: the MHV range is Eq. (52)", bool(m) and bool(band) and m.group(1) == "six" and m.group(2) == "0" and Fr(int(m.group(3)), int(m.group(4))) == Fr(int(band.group(1)), int(band.group(2))))
mhv = T[T.index("\\section{Exact identities for MHV amplitudes}"):T.index("\\subsection{Consequences for event generation}")]
inside = [lab for lab in ["sec:spectra", "sec:kkspace", "sec:kkderivation", "sec:bcjspace", "tab:spectra"] + list(D) if "ref{" + lab + "}" in mhv]
# the MHV proofs use K (Sec. III A) and, for the Mangano-Parke form, the representations of Sec. III B; the structure of the bounds (Sec. VI E,
# not a proof) also cites Table I and Eq. (16)
mhv_proofs = mhv[:mhv.index("\\subsection{The structure of the bounds}")]
inside_proofs = [lab for lab in ["sec:spectra", "sec:kkspace", "sec:kkderivation", "sec:bcjspace", "tab:spectra"] + list(D) if "ref{" + lab + "}" in mhv_proofs]
expect("roadmap: the MHV proofs use K and the representations of Sec. III B",
       "The MHV proofs use its matrix $K$ and, for the Mangano-Parke form of Sec.~\\ref{sec:floor}, the representations of Sec.~\\ref{sec:kkderivation}. A reader "
       "interested mainly in them can go directly to Sec.~\\ref{sec:identities} and return to Sec.~\\ref{sec:kkderivation} when it is needed." in road
       and inside_proofs == ["sec:kkspace", "sec:kkderivation", "tab:spectra", "eq:onediagram"] and mhv_proofs.count("ref{sec:kkspace}") == 1
       and "with the KK matrix $K\\in\\mathbb Z^{120\\times24}$ of Sec.~\\ref{sec:kkspace}" in mhv_proofs
       and all(mhv_proofs.index(x) > mhv_proofs.index("\\subsection{Reduction to one interference term}") for x in ("ref{sec:kkderivation}", "ref{tab:spectra}", "eqref{eq:onediagram}"))
       and inside == ["sec:kkspace", "sec:kkderivation", "tab:spectra", "eq:onediagram", "eq:su2"])
# the outline in Sec. I says in words what Sec. III does
intro = T[T.index("\\section{Introduction}"):T.index("\\section{Color sums and the ratio $r$}")]
sentence("outline in Sec. I", r"Section~\\ref\{sec:spectra\} opens with a short roadmap of our bounds and of the physics behind them, the (\w+) of different cubic "
         r"diagrams\. It then derives the range of \$r\$ that the (\w+) relations allow, with the representations of the permutation group that organize it, "
         r"and studies (\w+) how far the (\w+) relations narrow it\. "
         r"Section~\\ref\{sec:identities\} proves", ("interference", "KK", "numerically", "BCJ"), intro)
heads = re.findall(r"\\subsection\{(.*?)\}", T[T.index("\\section{Spectral bounds}"):T.index("\\section{Exact identities for MHV amplitudes}")])
expect("Sec. III does what the outline says", "The physics behind these bounds is interference." in road and "the narrower this range." in road
       and heads == ["The Kleiss-Kuijf subspace", "Derivation of the spectrum", "The BCJ subspace"] and "lead us to conjecture a BCJ floor" in bcjsec)
m = re.search(r"By Eq\.~\\eqref\{eq:su2\} it states that \$\|\\mathcal E\|\^2\\ge(\d)L\$, that is, the SU\((\d)\) color sum", bcjsec)
m16 = re.search(r"=(\d)\\Big\(\\frac\{\|\\mathcalE\|\^2\}\{(\d)L\}-1\\Big\)", D["eq:su2"])
expect("Sec. III C: SU(2) form of the BCJ floor", bool(m) and bool(m16) and m.group(1) == m16.group(2)
       and Fr(int(m.group(1)), 4) == 1 - Fr(1, int(m.group(2)) ** 2))             # |E|^2/(4L) at the bound is the textbook value of SU(2)
m = re.search(r"There the BCJ subspace reaches down to about \$(\d+)/(\d+)\$ at every point we examined, close to vectors whose SU\(2\) color factor vanishes", bcjsec)
expect("Sec. III C: seven points", bool(m) and bool(m16) and Fr(int(m.group(1)), int(m.group(2))) == Fr(8, 9) * (1 - Fr(int(m16.group(1)), 9)) == Fr(8, 9) * (1 + min(gs[7]) / 9))
# since 6 Dec 2026: the rule for the squared coefficients of a symmetric function, as printed, and what it gives for v
for name, phrase in (("form of Eq. (18)", "Equation~\\eqref{eq:Ev} has the form $\\mathcal E(v)=(n-2)!\\sum_{a,b=1}^{3}y_az_bQ_{ab}(x)$."),
                     ("rule for symmetric functions", "Let $F(x_1,\\dots,x_m)$ be linear in each of the $m$ vectors and unchanged when they are "
                      "permuted, and let $Q(x)=F(x,\\dots,x)$. Then the squares of the $3^m$ coefficients of $F$ add up to $Q(\\partial)Q(x)/m!$, "
                      "where $Q(\\partial)$ is $Q$ with every component $x_a$ replaced by $\\partial/\\partial x_a$. The $m$ derivatives can act on "
                      "the $m$ factors of $x$ in $m!$ ways, and because $F$ is symmetric, each way gives the sum of the squared coefficients."),
                     ("rule applied to v", "the coefficient of $y_az_b$ in $\\mathcal E(v)$ is such a function of the vectors of the $n-2$ gluons "
                      "$2,\\dots,n-1$, and it equals $(n-2)!\\,Q_{ab}(x)$ when they are all $x$. Hence "
                      "$|\\mathcal E(v)|^2=(n-2)!\\sum_{a,b=1}^{3}Q_{ab}(\\partial)Q_{ab}(x)$.")):
    expect(name, sec.count(phrase) == 1)
for m_ in (4, 5):                                    # the rule on random symmetric integer tensors, m = n - 2 for n = 6, 7
    vals = {}
    Ften = {a: vals.setdefault(tuple(sorted(a)), rnd.randint(-5, 5)) for a in itertools.product(range(3), repeat=m_)}
    Qp = sp.expand(sum(c * sp.prod([xs[i] for i in a]) for a, c in Ften.items()))
    expect(("rule for symmetric functions", m_), Fr(int(grad_norm(Qp, [xs])), factorial(m_)) == sum(c * c for c in Ften.values()))
for n_, want in ((6, 7200), (7, 201600)):            # |E(v)|^2 = (n-2)! sum_ab Q_ab(d) Q_ab(x), Q_ab = coefficient of y_a z_b / (n-2)!
    f_ = list(zs)
    for _ in range(n_ - 2):
        f_ = cross(xs, f_)
    p_ = sp.expand(factorial(n_ - 2) * dot(ys, f_))
    Qab = [[sp.expand(sp.diff(p_, ys[a], zs[b]) / factorial(n_ - 2)) for b in range(3)] for a in range(3)]
    expect(("|E(v)|^2 from Q_ab", n_), factorial(n_ - 2) * sum(int(grad_norm(Qab[a][b], [xs])) for a in range(3) for b in range(3)) == want)
eqs = 0
for m in re.finditer(r"(?<![\w^_}!)\]|])((?:\d+!?(?:\\cdot ?|\+|-))+\d+!?)=(\d+)", sec.replace("\\,", "")):
    val = eval(re.sub(r"(\d+)!", r"factorial(\1)", m.group(1).replace("\\cdot", "*")))
    eqs += 1
    expect(("arithmetic", m.group(0)), val == int(m.group(2)))
expect(("number of arithmetical equalities", eqs), eqs >= 11)
check("C7.15", f"Paper I's Table I (ten rows), its Eqs. (12)-(23), eighteen statements (with the rule for the squared coefficients of symmetric functions, checked for m = 4, 5) and {eqs} arithmetical equalities of Secs. III A and III B, "
      "seven statements of the roadmap of Sec. III, the outline of Sec. I on it, and two statements of Sec. III C as printed", not problems)
for p in problems:
    print("   ", p)


# ----------------------------------------------------------------------------------------------- C7.16 the weights of the diagrams
def leaves(t):
    return leaves(t[0]) + leaves(t[1]) if isinstance(t, tuple) else [t]


def channels(t, top=True):
    """internal lines of a nested bracket: the gluons inside each proper sub-bracket"""
    if not isinstance(t, tuple):
        return []
    return ([] if top else [tuple(leaves(t))]) + channels(t[0], False) + channels(t[1], False)


def generic_s(n):
    """random s_ij modulo PRIME with zero row sums: n massless gluons with momentum conservation in a large dimension"""
    s = {p: rnd.randrange(1, PRIME) for p in itertools.combinations(range(1, n), 2)}
    s[1, 2] = (s[1, 2] - sum(s.values())) % PRIME
    s.update({(j, i): v for (i, j), v in list(s.items())})
    for i in range(1, n):
        s[i, n] = s[n, i] = -sum(s[i, j] for j in range(1, n) if j != i) % PRIME
    return s


def mulmod(A, B):
    out = np.zeros((A.shape[0], B.shape[1]), dtype=np.int64)
    for k in range(A.shape[1]):
        out = (out + A[:, k][:, None] * B[k][None, :] % PRIME) % PRIME
    return out


ok = True
for n in (4, 5, 6, 7):
    V, orders = VEC[n], O(n)
    idx = {o: k for k, o in enumerate(orders)}
    # (a) the deviation from 1 - 1/N^2 is interference of different diagrams, of which leading colour (V^T V) keeps a part
    for N in (2, 3, 5):
        W = V.T @ power(n, N) @ V - (N ** n - N ** (n - 2)) * (V.T @ V)
        off = W[~np.eye(len(W), dtype=bool)]
        ok &= not np.diag(W).any() and (not off.any() if n < 6 else off.min() < 0 < off.max())
    ok &= bool((V.T @ V != 2 ** (n - 2) * np.eye(V.shape[1], dtype=np.int64)).any())
    # (b) weights n_i/D_i, with numerators that obey every linear relation of the colour factors, give exactly the BCJ subspace
    X = V[[idx[(1,) + w + (n,)] for w in itertools.permutations(range(2, n))]]       # coefficients on the half-ladders
    ok &= bool(np.array_equal(V, KK[n] @ X))
    s, den = generic_s(n), []
    for t in all_trees(list(range(2, n + 1))):
        d = 1
        for ch in channels(t):
            d = d * sum(s[p] for p in itertools.combinations(ch, 2)) % PRIME
        den.append(d)
    ok &= all(den)
    M = (X * np.array([pow(int(d), PRIME - 2, PRIME) for d in den], dtype=np.int64)) @ X.T % PRIME   # A_DDM = M n, M = sum_i x_i x_i^T/D_i
    rel = np.zeros((factorial(n) if n < 7 else 900, len(orders)), dtype=np.int64)      # fundamental BCJ relations and their relabellings
    perms = list(itertools.permutations(range(1, n + 1)))
    for row, p in zip(rel, perms if n < 7 else rnd.sample(perms, 900)):
        acc = 0
        for i in range(2, n):
            acc = (acc + s[p[1], p[i]]) % PRIME
            row[idx[canonical((p[0],) + p[2:i + 1] + (p[1],) + p[i + 1:])]] += acc
    RK = (rel % PRIME) @ KK[n] % PRIME
    ok &= rank_mod(M) == factorial(n - 3) == KK[n].shape[1] - rank_mod(RK) and not mulmod(RK, M).any()
check("C7.16", "all pairs of cubic diagrams (n = 4..7, N = 2, 3, 5): c_i.c_j - (N^n - N^(n-2)) v_i.v_j is 0 for i = j and for all pairs at n = 4, 5, of either "
      "sign at n = 6, 7; weights n_i/D_i with numerators that obey the Jacobi identities: rank (n-3)!, all BCJ relations (n = 4..7, generic s_ij modulo a prime)", ok)

summary("check_07b_table")
