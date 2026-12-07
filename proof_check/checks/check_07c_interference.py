"""Part 7: the interference of two cubic diagrams (Paper I, Sec. III B, Eq. (15), and App. I, Eqs. (I1)-(I5), Figs. 6 and 7;
tags C7.18-C7.21).

C7.18 tests the rules for adjoint loops with explicit matrices of SU(2), SU(3) and SU(4) (floating point). C7.19 (colour sums
of pairs of diagrams) and C7.20 (crossings, odd n) are exact. C7.21 reads the passage of Sec. III B, App. I and the two
figures from the source of Paper I.
"""

import importlib.util
import itertools
import random
import re
import sys
from collections import Counter
from fractions import Fraction as Fr

import numpy as np
import sympy as sp

from common import (PAPER_DIR, O, adjoint_generators, canonical, check, compose, cycles, hat, inverse, kk_matrix, latex_expr, paper_display,
                    paper_source, paper_text, structure_constants, strip_layout, summary, un_generators)

rnd = random.Random(20261201)


# =============================================================================================== C7.18 adjoint loops
def trace4(T):
    P = np.einsum("aij,bjk->abik", T, T)
    return np.einsum("abik,cdki->abcd", P, P, optimize=True)


worst = {}
for N in (2, 3, 4):
    f = structure_constants(un_generators(N))[1:, 1:, 1:]
    T = adjoint_generators(f)                                   # (T^a)_bc = -i sqrt2 f^abc
    ft = 1j * np.sqrt(2) * f                                    # Tr([T^a,T^b]T^c) of the fundamental generators
    CA, dim = 2 * N, N * N - 1
    dev = {}
    comm = np.einsum("aij,bjk->abik", T, T)
    dev["commutator"] = np.abs(comm - comm.transpose(1, 0, 2, 3) - np.einsum("abc,cik->abik", ft, T)).max()
    dev["antisymmetric"] = np.abs(T + T.transpose(0, 2, 1)).max()
    dev["two lines"] = max(np.abs(np.einsum("aij,bji->ab", T, T) - CA * np.eye(dim)).max(),
                           np.abs(np.einsum("aij,ajk->ik", T, T) - CA * np.eye(dim)).max())
    dev["three lines"] = np.abs(np.einsum("abik,cki->abc", comm, T) - CA / 2 * ft).max()
    box = trace4(T)
    d = sum(box.transpose((0,) + p) for p in itertools.permutations((1, 2, 3))) / 6
    tree = np.einsum("ade,bce->abcd", f, f) - np.einsum("abe,cde->abcd", f, f)
    dev["four lines (I1)"] = np.abs(box - d - CA / 3 * tree).max()
    dev["d symmetric"] = max(np.abs(d - d.transpose(p)).max() for p in itertools.permutations(range(4)))
    dev["f d = 0"] = np.abs(np.einsum("abe,abcd->ecd", f, d)).max()
    dev["d invariant"] = np.abs(sum(np.moveaxis(np.tensordot(T, d, axes=([2], [k])), 1, k + 1) for k in range(4))).max()
    d44 = np.einsum("abcd,abcd->", d, d).real
    dev["d44"] = abs(d44 - 2 / 3 * N * N * dim * (N * N + 36))
    dev["d44 for C_A = N"] = abs(d44 / 2 ** 4 / dim - N * N * (N * N + 36) / 24)
    # two tensors joined by four lines, with a gluon exchanged between any two of them: T_i.T_j = -C_A/3
    TT = np.einsum("cab,cde->abde", T, T)                       # sum_c (T^c)_ab (T^c)_de
    ex = []
    for i, j in itertools.combinations(range(4), 2):
        rest = [k for k in range(4) if k not in (i, j)]
        M = d.transpose([i, j] + rest).reshape(dim * dim, -1)
        ex.append(np.einsum("xr,xy,yr->", M, TT.transpose(0, 2, 1, 3).reshape(dim * dim, dim * dim), M).real)
    dev["gluon between two tensors"] = max(abs(x / d44 + CA / 3) for x in ex)
    cube = np.einsum("abcd,abcd->", box, box).real
    wagner = np.einsum("abcd,abdc->", box, box).real
    dev["(I2)(a)"] = max(abs(cube - d44 - CA ** 4 * dim / 12), abs(cube - 2 * N * N * dim * (N * N + 12)))
    dev["(I2)(b)"] = max(abs(wagner - d44 + CA ** 4 * dim / 24), abs(wagner - 24 * N * N * dim))
    A1, A2, A3 = (np.einsum(e, f, f) for e in ("abe,cde->abcd", "ade,bce->abcd", "ace,dbe->abcd"))
    n0 = N * N * dim
    dev["trees"] = max(np.abs(A1 + A2 + A3).max(), *(abs((x * x).sum() - n0) for x in (A1, A2, A3)), abs((A1 * A2).sum() + n0 / 2),
                       abs((tree * tree).sum() - 3 * n0), abs((tree * (A1 - A3)).sum() + 1.5 * n0))
    if N < 4:
        pent = np.einsum("abij,cdjk,eki->abcde", comm, comm, T, optimize=True)
        dev["five lines, reversed"] = np.abs(pent + pent.transpose(4, 3, 2, 1, 0)).max()
        # 2 Tr(12345) = -Tr([1,5]432) - Tr(14[3,2]5) - Tr(1[4,2]35) - Tr(12[4,3]5), with [x,y] = sum_z f~^xyz z
        red = (np.einsum("aez,zdcb->abcde", ft, box) + np.einsum("cbz,adze->abcde", ft, box)
               + np.einsum("dbz,azce->abcde", ft, box) + np.einsum("dcz,abze->abcde", ft, box))
        dev["five lines, reduced"] = np.abs(2 * pent + red).max()
    if N == 2:
        delta = np.eye(3)
        dev["SU(2) loop of four lines"] = np.abs(box - 4 * (np.einsum("ab,cd->abcd", delta, delta) + np.einsum("ad,bc->abcd", delta, delta))).max()
        dev["SU(2) cube, Wagner"] = max(abs(cube - 384), abs(wagner - 288))
    worst[N] = max(dev.items(), key=lambda kv: kv[1])
check("C7.18", "adjoint loops, SU(2), SU(3), SU(4): two lines C_A, three C_A/2, four lines (I1), five reduced to four; f d_A = 0, d_A invariant, a gluon between "
      "two tensors -C_A/3, d_44 = (2/3)N^2(N^2-1)(N^2+36), both lines of (I2)", max(v for _, v in worst.values()), 1e-8)


# =============================================================================================== C7.19 colour sums of two diagrams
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


def vertices(t, tag, root):
    """vertices of Tr(t T_root): (a, b, c) stands for Tr([a, b] c); gluons are ('L', k), internal lines (tag, k)"""
    out, k = [], itertools.count()

    def rec(s):
        a, b = (rec(x) if isinstance(x, tuple) else ("L", x) for x in s)
        e = (tag, next(k))
        out.append((a, b, e))
        return e
    rec(t)
    a, b, _ = out[-1]
    out[-1] = (a, b, ("L", root))
    return out


def join(t1, t2, root):
    return vertices(t1, "A", root) + vertices(t2, "B", root)


def colour(G):
    """signed number of double-line diagrams with F index loops: {F: sum of signs}; the colour factor is the sum over F of N^F"""
    where = {}
    for v, tri in enumerate(G):
        for s, e in enumerate(tri):
            where.setdefault(e, []).append(3 * v + s)
    opp = [0] * (3 * len(G))
    for a, b in where.values():
        opp[a], opp[b] = b, a
    nxt = [[3 * v + (s + 1) % 3 for v in range(len(G)) for s in range(3)], [3 * v + (s - 1) % 3 for v in range(len(G)) for s in range(3)]]
    res = Counter()
    for eps in itertools.product((0, 1), repeat=len(G)):
        seen, F = bytearray(len(opp)), 0
        for h0 in range(len(opp)):
            if seen[h0]:
                continue
            F += 1
            h = h0
            while not seen[h]:
                seen[h] = 1
                o = opp[h]
                h = nxt[eps[o // 3]][o]
        res[F] += -1 if sum(eps) % 2 else 1
    return {k: c for k, c in res.items() if c}


def neighbours(G):
    where, adj = {}, [[] for _ in G]
    for v, tri in enumerate(G):
        for e in tri:
            where.setdefault(e, []).append(v)
    for e, (a, b) in where.items():
        adj[a].append((b, e))
        adj[b].append((a, e))
    return adj


def girth(G):
    adj, best = neighbours(G), 99
    for s in range(len(G)):
        dist, par, queue = {s: 0}, {s: None}, [s]
        for u in queue:
            for w, e in adj[u]:
                if e == par[u]:
                    continue
                if w not in dist:
                    dist[w], par[w] = dist[u] + 1, e
                    queue.append(w)
                else:
                    best = min(best, dist[u] + dist[w] + 1)
    return best


def squares(G):
    adj = [{w for w, _ in a} for a in neighbours(G)]
    return sum(k * (k - 1) // 2 for k in (len(adj[a] & adj[b]) for a, b in itertools.combinations(range(len(G)), 2))) // 2


def shape(t):
    """number of vertices of Tr(t T_root) that carry no gluon"""
    return sum(all(x[0] != "L" for x in v) for v in vertices(t, "A", 0))


def alpha_beta(w, n):
    """(alpha, beta) with colour factor (N^2-1)(alpha N^(n-2) + beta N^(n-4)), or None if it does not have this form"""
    a, b = w.get(n, 0), -w.get(n - 4, 0)
    return (a, b) if set(w) <= {n, n - 2, n - 4} and w.get(n - 2, 0) == b - a else None


ok = True
for n in (4, 5):                                                # all pairs
    trees = list(all_trees(list(range(2, n + 1))))
    for t1, t2 in itertools.product(trees, trees):
        ab = alpha_beta(colour(join(t1, t2, 1)), n)
        ok &= ab is not None and ab[1] == 0
trees = list(all_trees(list(range(2, 7))))
CLASS, kinds = Counter(), {}
for s in (0, 1):                                                # both shapes of a six-gluon diagram against all 105 diagrams
    t1 = next(t for t in trees if shape(t) == s)
    for t2 in trees:
        G = join(t1, t2, 1)
        ab, g = alpha_beta(colour(G), 6), girth(G)
        ok &= ab is not None and (ab[1] != 0) == (g >= 4) and g <= 4
        if g == 4:
            kinds.setdefault(squares(G), set()).add((abs(ab[0]), abs(ab[1]), ab[0] * ab[1] >= 0))
        CLASS[s, g] += 1
ok &= kinds == {6: {(2, 24, True)}, 4: {(0, 24, True)}}          # the cube has six squares, the Wagner graph four
ok &= sum(v for (s, g), v in CLASS.items() if g == 4) == 52
trees7 = list(all_trees(list(range(2, 8))))
for s in (0, 1):
    t1 = next(t for t in trees7 if shape(t) == s)
    for t2 in trees7:
        G = join(t1, t2, 1)
        ok &= alpha_beta(colour(G), 7) is not None and girth(G) <= 5
# every loop with at least six lines: 2 + 4 + 8 = 14 vertices; the Heawood graph has them
heawood = [(("c", k), ("c", (k - 1) % 14), ("d", min(k, (k + 5) % 14) if k % 2 == 0 else min(k, (k - 5) % 14))) for k in range(14)]
ok &= girth(heawood) == 6 and len(heawood) == 14 == sum(2 ** (k + 1) for k in range(3))
# the sign: for six gluons (even n) the colour sum of the trace vectors is the colour factor itself
orders6 = O(6)
idx6 = {s: i for i, s in enumerate(orders6)}
CYC6 = np.array([[cycles(compose(hat(s), inverse(hat(t)))) for t in orders6] for s in orders6], dtype=np.int64)


def vector6(t, root=1):
    A = np.zeros(120, dtype=np.int64)
    for w, c in words(t).items():
        A[idx6[canonical((root,) + w)]] += c
    return A


for _ in range(60):
    t1, t2 = rnd.choice(trees), rnd.choice(trees)
    w = colour(join(t1, t2, 1))
    for N in (2, 3, 5):
        ok &= abs(int(vector6(t1) @ (np.array([N ** k for k in range(7)])[CYC6] @ vector6(t2)))) == abs(sum(c * N ** F for F, c in w.items()))

# Eq. (15) as an identity between integer matrices: H_1 = Gamma_1 - L, H_2 = -Gamma_1 and, at n = 7, H_3 = 0 on the KK subspace
for n in (6, 7):
    K = np.array(kk_matrix(n)[0], dtype=np.int64)
    if n == 6:
        C = CYC6
    else:
        o7 = O(7)
        H = np.array([[hat(s)[i] - 1 for i in range(1, 8)] for s in o7], dtype=np.int64)
        Hi = np.argsort(H, axis=1)
        C = np.empty((720, 720), dtype=np.int8)
        for a in range(720):
            P = H[a][Hi]
            lab, cur = np.tile(np.arange(7), (720, 1)), P.copy()
            for _ in range(6):
                lab = np.minimum(lab, cur)
                cur = np.take_along_axis(P, cur, axis=1)
            C[a] = (lab == np.arange(7)).sum(1)
    M = [K.T @ ((C == n - 2 * g).astype(np.int64) @ K) for g in range((n - 1) // 2 + 1)]
    gamma1 = M[0] + M[1]
    ok &= np.array_equal(M[2], -gamma1) and (n == 6 or not M[3].any()) and bool(gamma1.any())

# the counting of App. I
ladder6 = lambda om: (om[0], (om[1], (om[2], (om[3], 6))))
PARTNER = {}
for om in itertools.permutations((2, 3, 4, 5)):
    G = join(ladder6((2, 3, 4, 5)), ladder6(om), 1)
    PARTNER[om] = (alpha_beta(colour(G), 6), {6: "a", 4: "b"}[squares(G)] if girth(G) == 4 else "")
sg = PARTNER[2, 3, 4, 5][0][0] // 16                            # overall sign of the convention for joining
LIST = {k: sorted(om for om, (_, c) in PARTNER.items() if c == k) for k in "ab"}
ok &= sg in (1, -1) and LIST == {"a": [(4, 5, 2, 3)], "b": [(4, 5, 3, 2), (5, 3, 4, 2), (5, 4, 2, 3), (5, 4, 3, 2)]}
ok &= all((sg * ab[0], sg * ab[1]) == {"a": (2, 24), "b": (0, 24)}[c] for ab, c in PARTNER.values() if c) and all(ab[1] == 0 for ab, c in PARTNER.values() if not c)
Lv, Gv = 24 * sg * sum(ab[0] for ab, _ in PARTNER.values()), 24 * sg * sum(ab[1] for ab, _ in PARTNER.values())
ok &= (Lv, Gv) == (1680, 24 * 5 * 24)
CYCLIC = {1: (1, 2, 3), 2: (2, 3, 1), 3: (3, 1, 2), 4: (4, 5, 6), 5: (5, 6, 4), 6: (6, 4, 5)}


def u_vertices(i, j, tag):
    """Tr([[T_i', T_i''], [T_i, T_j]] [T_j', T_j'']) as a list of vertices"""
    (i, i1, i2), (j, j1, j2) = CYCLIC[i], CYCLIC[j]
    return [(("L", i1), ("L", i2), (tag, 1)), (("L", i), ("L", j), (tag, 2)), (("L", j1), ("L", j2), (tag, 3)), ((tag, 1), (tag, 2), (tag, 3))]


UPAIR = {}
for (i, j), (k, l) in itertools.product(itertools.product((1, 2, 3), (4, 5, 6)), repeat=2):
    G = u_vertices(i, j, "A") + u_vertices(k, l, "B")
    UPAIR[i, j, k, l] = (alpha_beta(colour(G), 6), {6: "a", 4: "b"}[squares(G)] if girth(G) == 4 else "")
su = UPAIR[1, 4, 1, 4][0][0] // 16
for (i, j, k, l), (ab, c) in UPAIR.items():
    same = (i == k) + (j == l)
    ok &= (su * ab[0], su * ab[1], c) == {2: (16, 0, ""), 1: (0, 0, ""), 0: (2, 24, "a")}[same]
Lu, Gu = su * sum(ab[0] for ab, _ in UPAIR.values()), su * sum(ab[1] for ab, _ in UPAIR.values())
ok &= (Lu, Gu) == (9 * 16 + 36 * 2, 36 * 24) == (216, 864)
ok &= (Fr(Gu, Lu), Fr(Gv, Lv)) == (4, Fr(12, 7))
check("C7.19", "all pairs of cubic diagrams (n = 4, 5; both shapes against all 105 and 945 at n = 6, 7): (N^2-1)(alpha N^(n-2) + beta N^(n-4)), beta = 0 up to five points; at six "
      "beta != 0 only for the cube (2, 24) and the Wagner graph (0, 24); Eq. (15) as forms; a smallest loop of six lines needs 14 vertices; u and v counted", ok)


# =============================================================================================== C7.20 crossings and odd n
def order_signs(sig):
    """s_ab for a, b = 2..n: +1 if a stands before b when sigma is read from gluon 1"""
    n, i = len(sig), sig.index(1)
    pos = {a: k for k, a in enumerate(tuple(sig[i:]) + tuple(sig[:i]))}
    return [[0 if a == b else (1 if pos[a] < pos[b] else -1) for b in range(2, n + 1)] for a in range(2, n + 1)]


def crossing(sig, tau):
    s, t = order_signs(sig), order_signs(tau)
    return [[(x - y) // 2 for x, y in zip(r, q)] for r, q in zip(s, t)]


def rank_det(M):
    M, n, r, det = [[Fr(x) for x in row] for row in M], len(M), 0, Fr(1)
    for c in range(n):
        piv = next((i for i in range(r, n) if M[i][c] != 0), None)
        if piv is None:
            det = Fr(0)
            continue
        if piv != r:
            M[r], M[piv] = M[piv], M[r]
            det = -det
        det *= M[r][c]
        for i in range(r + 1, n):
            if M[i][c] != 0:
                q = M[i][c] / M[r][c]
                M[i] = [x - q * y for x, y in zip(M[i], M[r])]
        r += 1
    return r, det


def loops(sig, tau):
    return cycles(compose(hat(sig), inverse(hat(tau))))


ok = True
pairs = [(tuple(range(1, n + 1)), t) for n in (3, 4, 5, 6, 7) for t in O(n)]
for n in (5, 6, 7, 8, 9, 10):
    for _ in range(60):
        pairs.append(tuple(tuple(rnd.sample(range(1, n + 1), n)) for _ in range(2)))
for sig, tau in pairs:
    n, c = len(sig), loops(sig, tau)
    r, det = rank_det(crossing(sig, tau))
    ok &= r == n - c and det == (1 if c == 1 else 0)
# Fig. 5 of Paper I: six gluons, no crossing, one, all ten
six = (1, 2, 3, 4, 5, 6)
FIG5 = [(six, 0, 0), ((1, 2, 4, 3, 5, 6), 1, 2), ((1, 6, 5, 4, 3, 2), 10, 4)]
for tau, ncross, rank in FIG5:
    J = crossing(six, tau)
    ok &= sum(x != 0 for row in J for x in row) == 2 * ncross and rank_det(J)[0] == rank


def step(sig, tau, a):
    """next gap along an index loop: from the left gap below a to the right, along tau, and back to the left"""
    b = tau[(tau.index(a) + 1) % len(tau)]
    return sig[(sig.index(b) - 1) % len(sig)]


# region momenta, step by step
for sig, tau in rnd.sample([p for p in pairs if len(p[0]) >= 4], 250):
    n = len(sig)
    sig, tau = (tuple(s[s.index(1):] + s[:s.index(1)]) for s in (sig, tau))
    J = crossing(sig, tau)
    p = {a: rnd.randint(-9, 9) for a in range(2, n + 1)}
    p[1] = -sum(p.values())
    part = lambda s: dict(zip(s, itertools.accumulate(p[a] for a in s)))
    x, y = part(sig), part(tau)
    ok &= x[1] == y[1] and all(y[a] - x[a] == sum(J[a - 2][b - 2] * p[b] for b in range(2, n + 1)) for a in range(2, n + 1))      # (I3)
    left, cyc = set(sig), []
    while left:
        a = a0 = min(left)
        cyc.append([])
        while True:
            cyc[-1].append(a)
            left.discard(a)
            a = step(sig, tau, a)
            if a == a0:
                break
    F = len(cyc)
    ok &= F == loops(sig, tau)
    X = {a: rnd.randint(-9, 9) for c in cyc for a in c[:1]}
    X = {a: X[c[0]] for c in cyc for a in c}                    # one region momentum per loop
    q = {a: X[a] - X[sig[k - 1]] for k, a in enumerate(sig)}
    ok &= sum(q.values()) == 0 and all(sum(J[a - 2][b - 2] * q[b] for b in range(2, n + 1)) == 0 for a in range(2, n + 1))
    if F == 1:                                                  # any integers y_a - x_a are reached, by integers
        d = {a: rnd.randint(-5, 5) for a in range(2, n + 1)}
        d[1] = 0
        a, val = 1, {1: 0}
        for _ in range(n - 1):
            b = tau[(tau.index(a) + 1) % n]
            val[step(sig, tau, a)] = val[a] + d[a] - d[b]
            a = step(sig, tau, a)
        q = {a: val[a] - val[sig[k - 1]] for k, a in enumerate(sig)}
        ok &= all(sum(J[a - 2][b - 2] * q[b] for b in range(2, n + 1)) == d[a] for a in range(2, n + 1))

# second proof: J = -(1 - P_sigma)^-1 (P_sigma - P_tau) (1 - P_tau)^-1 on vectors whose components add up to zero
for n in (4, 5, 6, 7):
    for _ in range(12):
        sig, tau = (tuple([1] + rnd.sample(range(2, n + 1), n - 1)) for _ in range(2))
        E = np.vstack([-np.ones((1, n - 1)), np.eye(n - 1)])     # u_1 = -(u_2 + ... + u_n)
        P = []
        for s in (sig, tau):
            M = np.zeros((n, n))
            for k in range(n):
                M[s[k] - 1, s[k - 1] - 1] = 1                   # (P u)_a = u of the gluon before a
            P.append(M)
        inv = [np.linalg.pinv(np.eye(n) - M) for M in P]        # inverse on the zero-sum space
        form = -E.T @ inv[0] @ (P[0] - P[1]) @ inv[1] @ E
        ok &= bool(np.abs(form - np.array(crossing(sig, tau))).max() < 1e-9)


def ladder_order(om, kap, n):
    """the trace of the half-ladder om in which gluon i stands to the left (kap_i = 1) or right (-1) of all gluons inside its commutator"""
    w = [n]
    for i in reversed(om):
        w = [i] + w if kap[i] == 1 else w + [i]
    return (1,) + tuple(w)


prod = lambda v: int(np.prod(list(v)))
for n in (4, 5, 6, 7):                                          # entries of J and coefficients of the traces
    K, basis = kk_matrix(n)
    col, row = {b: k for k, b in enumerate(basis)}, {s: k for k, s in enumerate(O(n))}
    for om in rnd.sample(list(itertools.permutations(range(2, n))), min(6, len(basis))):
        place = {a: k for k, a in enumerate(om)}
        place[n] = n
        for ks in itertools.product((1, -1), repeat=n - 2):
            kap = dict(zip(range(2, n), ks))
            s = ladder_order(om, kap, n)
            ok &= K[row[s], col[(1,) + om + (n,)]] == prod(ks)
            S = order_signs(s)
            ok &= all(S[a - 2][b - 2] == (kap[a] if place[a] < place[b] else -kap[b]) for a in range(2, n + 1) for b in range(2, n + 1) if a != b)


def top_sum(om, om2, n):
    tot = Counter()
    for ks in itertools.product((1, -1), repeat=n - 2):
        s = ladder_order(om, dict(zip(range(2, n), ks)), n)
        for kt in itertools.product((1, -1), repeat=n - 2):
            tot[loops(s, ladder_order(om2, dict(zip(range(2, n), kt)), n))] += prod(ks) * prod(kt)
    return tot


ok &= top_sum((2,), (2,), 3)[1] == -2                           # n = 3: not zero
ok &= all(top_sum((2, 3, 4), w, 5)[1] == 0 for w in itertools.permutations((2, 3, 4)))
ok &= all(top_sum((2, 3, 4, 5, 6), tuple(rnd.sample(range(2, 7), 5)), 7)[1] == 0 for _ in range(8))
ok &= top_sum(tuple(range(2, 9)), tuple(rnd.sample(range(2, 9), 7)), 9)[1] == 0
# the polynomial: det J(kappa, kappa') has no term with more than n - 1 signs (Walsh-Hadamard transform)
for n, om2s in ((5, list(itertools.permutations((2, 3, 4)))), (7, [tuple(rnd.sample(range(2, 7), 5)) for _ in range(2)])):
    for om2 in om2s:
        vals = []
        for ks in itertools.product((1, -1), repeat=2 * (n - 2)):
            s = ladder_order(tuple(range(2, n)), dict(zip(range(2, n), ks[:n - 2])), n)
            t = ladder_order(om2, dict(zip(range(2, n), ks[n - 2:])), n)
            vals.append(1 if loops(s, t) == 1 else 0)
        V = np.array(vals, dtype=np.int64)
        m = 1
        while m < len(V):
            V = V.reshape(-1, 2, m)
            V = np.stack([V[:, 0] + V[:, 1], V[:, 0] - V[:, 1]], axis=1).reshape(-1)
            m *= 2
        ok &= all(bin(k).count("1") <= n - 1 for k in range(len(V)) if V[k])
# five gluons, twice the same half-ladder: det J = d_2^2 d_4^2 with d_i = (kappa_i - kappa'_i)/2
count5 = Counter()
for ks in itertools.product((1, -1), repeat=6):
    k1, k2 = dict(zip((2, 3, 4), ks[:3])), dict(zip((2, 3, 4), ks[3:]))
    s, t = ladder_order((2, 3, 4), k1, 5), ladder_order((2, 3, 4), k2, 5)
    det = rank_det(crossing(s, t))[1]
    ok &= det == Fr(((k1[2] - k2[2]) * (k1[4] - k2[4])) ** 2, 16)
    ok &= (det == 1) == (k1[2] != k2[2] and k1[4] != k2[4])
    count5[loops(s, t), prod(ks)] += 1
ok &= count5[1, 1] == count5[1, -1] == 8
ok &= (sum(v for (c, _), v in count5.items() if c == 5), sum(v for (c, _), v in count5.items() if c == 3)) == (8, 40)
for _ in range(40):                                             # twice the same half-ladder, n = 7: Pf J = d_2 d_4 d_6
    om = tuple(rnd.sample(range(2, 7), 5))
    k1, k2 = ({i: rnd.choice((1, -1)) for i in range(2, 7)} for _ in range(2))
    ok &= rank_det(crossing(ladder_order(om, k1, 7), ladder_order(om, k2, 7)))[1] == prod(((k1[om[j]] - k2[om[j]]) // 2) ** 2 for j in (0, 2, 4))
check("C7.20", "crossings: rank J = n - c and det J = [c = 1] for all orderings (n = 3..7) and random pairs up to n = 10; (I3), one region momentum per loop, the integer "
      "solution for a single loop, the second proof; (I5) at n = 5, 7, 9 and not at n = 3, no term of det J with more than n - 1 signs; five gluons", ok)

# =============================================================================================== C7.21 Paper I as printed
problems = []


def expect(name, cond):
    if not cond:
        problems.append(name)


T = paper_text()
i0 = T.index("The color sum of two different cubic diagrams is")
sec = T[i0:T.index("The color sum of SU(2) cannot be negative", i0)]
app = T[T.index("\\section{Color factors of interfering diagrams}"):T.index("\\bibliography{references}")]


def val(e, **kw):
    """exact value of a short LaTeX formula, as a Fraction"""
    x = latex_expr(re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", e)).subs({k: sp.Rational(Fr(v).numerator, Fr(v).denominator) for k, v in kw.items()})
    return Fr(int(sp.numer(x)), int(sp.denom(x)))




def read(name, text, pattern, want=()):
    m = re.search(pattern, text)
    expect(name, bool(m) and m.groups() == tuple(want))
    return m


# ---- Sec. III B
m = read("joined diagram", sec, r"is, up to a sign, the color factor of the vacuum diagram that results from joining their external lines\. This diagram has \$(\S+?)\$ vertices, and all "
         r"its lines are in the adjoint representation", ("2(n-2)",))
expect("number of vertices", all(val("2(n-2)", n=n) == len(join(*[next(iter(all_trees(list(range(2, n + 1)))))] * 2, 1)) for n in (4, 5, 6, 7)))
read("two and three lines", sec, r"A loop of two lines gives a factor \$C_A=(\S+?)\$, and a loop of three lines gives \$\\frac(\d)(\d)C_A\$ times a vertex\.", ("2N", "1", "2"))
read("four lines", sec, r"In a loop of four lines, the trace of four adjoint generators, exchanging two neighboring generators costs a commutator, which leaves a loop of (\w+) lines\. A loop "
     r"of four lines is therefore the symmetrized trace \$d_A\^\{abcd\}\$, plus tree diagrams with a factor \$(\S+?)\$\.", ("three", "C_A"))
read("five lines", sec, r"A loop of (\w+) lines changes sign when its direction is reversed, and the same exchanges restore the old direction, so it reduces to loops of (\w+) lines\.",
     ("five", "four"))
read("six lines", sec, r"Diagrams in which every loop has at least (\w+) lines need (\d+) vertices \(Table~2 of Ref\.~\\cite\{vanRitbergen:1998pn\}\) and do not occur up to (\w+) points\.",
     ("six", str(len(heawood)), "seven"))
read("up to five points", sec, r"Up to (\w+) points the diagram has at most (\w+) vertices\. Two lines of \$d_A\^\{abcd\}\$ then end on the same vertex, and the tensor drops out, because it is symmetric "
     r"and the structure constants are antisymmetric\. All color sums are multiples of \$(\S+?)\$, and \$r=(\S+?)\$ once more\.", ("five", "six", "C_A^{n-2}(N^2-1)", "1-1/N^2"))
m = re.search(r"At (\w+) points two tensors fit into the diagram for the first time, and the quartic Casimir known from the (\w+)-loop QCD beta "
              r"function~\\cite\{vanRitbergen:1997va,Czakon:2004bu\} appears\. In our normalization it is \$\\sum_\{a,b,c,d=1\}\^\{N\^2-1\}d_A\^\{abcd\}d_A\^\{abcd\}=(\S+?)\$\. "
              r"It comes from (\w+) diagrams only, shown in Fig\.~\\ref\{fig:quartic\}\. At (\w+) points there are (\w+) more vertices, and they give a factor \$C_A\$, even between two tensors", sec)
good = bool(m) and m.group(1, 2, 4, 5, 6) == ("six", "four", "two", "seven", "two") and len(kinds) == 2
expect("quartic Casimir", good and all(val(m.group(3), N=N) == Fr(2, 3) * N * N * (N * N - 1) * (N * N + 36) for N in (2, 3, 4, 5)))
m = re.search(r"Both color structures have the form \$(.*?)\$, and the coefficients of \$N\^n\$ and \$N\^\{n-2\}\$ in the color sum are \$H_0=L\$ and \$H_1=(\S+?)\$\.", sec)
good = bool(m) and m.group(2) == "\\Gamma_1-L"
for n in (6, 7):
    for N in (2, 3, 5):
        for al, be in ((2 ** (n - 2), 0), ((2 * Fr(2, 3)) ** (n - 6) * (Fr(2, 3) if n == 6 else 1), None)):
            be = be if be is not None else 36 * al
            kw = {"n": n, "N": N, "alpha": al, "beta": be}
            struct = (2 * N) ** (n - 2) * (N * N - 1) if be == 0 else (2 * N) ** (n - 6) * Fr(2, 3) * N * N * (N * N - 1) * (N * N + 36)
            good &= bool(m) and val(m.group(1), **kw) == struct
expect("form of both color structures", good)
D15 = paper_display("eq:quartic")
m = re.search(r"A\^\\daggerC_NA=(.*?),$", re.sub(r"\\label\{[^}]*\}", "", D15[len("\\begin{equation}"):]))
good = bool(m)
for n in (6, 7):
    for L, g1, N in ((3, 5, 2), (7, -11, 3), (2, 1, 5)):
        e = latex_expr(m.group(1).replace("\\Gamma_1", "\\gamma").replace("\\big", "")) if m else None
        want = N ** n * L + N ** (n - 2) * (g1 - L) - N ** (n - 4) * g1
        good = good and e.subs({"n": n, "N": N, "L": L, "gamma": g1}) == want
expect("(15)", good)
read("r after (15)", sec, r"and \$r=(\S+?)\$, where \$\\Gamma_1\$ comes from the quartic Casimir alone\. In the partial-sum formula~\\eqref\{eq:partial\} the top-genus form "
     r"vanishes at (\w+) points\.", ("(1-N^{-2})(1+N^{-2}\\Gamma_1/L)", "seven"))
expect("size of K", np.array(kk_matrix(7)[0]).shape == (720, 120))
read("odd n", sec, r"Appendix~\\ref\{app:interference\} proves that the top-genus form \$(\S+?)\$ vanishes on the KK subspace for every odd \$n\\ge(\d)\$, so that the sum in "
     r"Eq\.~\\eqref\{eq:partial\} then stops at \$k=(\S+?)\$\. At (\w+) points App\.~\\ref\{app:fivepoint\} derives this also from the pairing identity of "
     r"Sec\.~\\ref\{sec:pairing\}\. At (\w+) points we have confirmed it in exact integer arithmetic as a check: with \$K\$ of size \$(\S+?)\$, the \$(\S+?)\$ matrix "
     r"\$(\S+?)\$, with \$M_\{H_3\}\$ the 0/1 matrix of \$H_3\$, vanishes identically\.",
     ("H_{(n-1)/2}", "5", "(n-5)/2", "five", "seven", "720\\times120", "120\\times120", "K^TM_{H_3}K"))
expect("after the display", "In Eq.~\\eqref{eq:quartic} $L$ and $\\Gamma_1$ do not depend on $N$, so $\\Gamma_1/L$ can be computed for SU(2)." in sec)
expect("Sec. II C", "Appendix~\\ref{app:interference} shows that this form vanishes on the KK subspace for every odd $n\\ge5$, so that the sum then stops at $k=(n-5)/2$." in T)
expect("App. C", "which App.~\\ref{app:interference} proves for every odd $n\\ge5$, from the pairing identity~\\eqref{eq:polarized}." in T)
expect("outline", "draw the genus expansion in double-line notation, evaluate the color factors of interfering diagrams, and prove the color identities, the dressed eikonal insertion and the pairing identity of Sec.~\\ref{sec:identities}." in T)
expect("nothing left of the old argument", not any(w in T for w in ("step down", "steps down", "trisection", "chapuy", "eq:onestep")))

# ---- App. I: displays
D = {k: paper_display(k) for k in ("eq:box", "eq:cube", "eq:mismatch", "eq:rankJ", "eq:signsum")}
expect("(I1)", "\\Tr(\\mathbfT^a\\mathbfT^b\\mathbfT^c\\mathbfT^d)=d_A^{abcd}+\\frac{C_A}3\\sum_{e=1}^{N^2-1}\\big(f^{ade}f^{bce}-f^{abe}f^{cde}\\big)" in D["eq:box"]
       and "[Eq.~(42) of Ref.~\\cite{vanRitbergen:1998pn}]" in app)
read("adjoint generators", app, r"With the adjoint generators \$\(\\mathbf T\^a\)_\{bc\}=(\S+?)\$ of Sec\.~\\ref\{sec:colourops\} and \$C_A=(\S+?)\$, a loop of four lines", ("-i\\sqrt2f^{abc}", "2N"))
for lab, s, c in (("a", "+", 12), ("b", "-", 24)):
    m = re.search(r"\\text\{\(" + lab + r"\)\}d_\{44\}([+-])\\tfrac(\d)\{(\d+)\}C_A\^4\(N\^2-1\)=(.*?)(?:,\\text|,\\end)", D["eq:cube"])
    good = bool(m) and m.group(1) == s and (m.group(2), m.group(3)) == ("1", str(c))
    for N in (2, 3, 4, 5):
        lhs = Fr(2, 3) * N * N * (N * N - 1) * (N * N + 36) + (1 if s == "+" else -1) * Fr(1, c) * (2 * N) ** 4 * (N * N - 1)
        good = good and val(m.group(4), N=N) == lhs == (N * N - 1) * ({"a": 2, "b": 0}[lab] * N ** 4 + 24 * N * N)
    expect(f"(I2)({lab})", good)
m = re.search(r"where \$d_\{44\}=\\sum_\{a,b,c,d=1\}\^\{N\^2-1\}d_A\^\{abcd\}d_A\^\{abcd\}=(\S+?)\$ is \$(\d)\^(\d)\$ times the value for \$C_A=N\$ in "
              r"Refs\.~\\cite\{vanRitbergen:1997va,Czakon:2004bu\}\.", app)
expect("d_44 in App. I", bool(m) and all(val(m.group(1), N=N) == int(m.group(2)) ** int(m.group(3)) * Fr(N * N * (N * N + 36), 24) * (N * N - 1) for N in (2, 3, 4)))
expect("(I3)", "y_a-x_a=\\sum_{b=2}^{n}J_{ab}p_b" in D["eq:mismatch"])
expect("(I4)", "{\\rmrank}J=n-1-(F-1)=n-F=2g" in D["eq:rankJ"])
expect("(I5)", "\\sum_{\\kappa,\\kappa'=\\pm1}\\Big(\\prod_{i=2}^{n-1}\\kappa_i\\kappa'_i\\Big)\\detJ(\\kappa,\\kappa')=0(n>3)" in D["eq:signsum"])
# ---- App. I: six gluons
read("eight vertices", app, r"With six gluons the joined diagram has (\w+) vertices\. If it has a loop of two or three lines, a factor \$C_A\$ comes out and (\w+) vertices remain, so the color factor is a "
     r"multiple of \$(\S+?)\$\. Otherwise its smallest loop has (\w+) lines\. The other four vertices then form a second loop of four lines, and four lines join the two loops\.",
     ("eight", "six", "C_A^4(N^2-1)", "four"))
read("contributions", app, r"Up to a common sign, a pair of diagrams that joins to \(a\) contributes (\d+) to \$L\$ and (\d+) to \$\\Gamma_1\$, a pair that joins to \(b\) contributes (\d+) to \$\\Gamma_1\$ and "
     r"(\w+) to \$L\$, and no other pair contributes to \$\\Gamma_1\$\.", ("2", "24", "24", "nothing"))
m = re.search(r"Each of the (\w+) diagrams of \$u\$ in Eq\.~\\eqref\{eq:udef\} gives (\d+) with itself, \(a\) with the (\w+) diagrams that differ from it in both \$i\$ and \$j\$, and zero with the other "
              r"(\w+), so \$L\(u\)=(\d+)\\cdot(\d+)\+(\d+)\\cdot(\d+)=(\d+)\$ and \$\\Gamma_1\(u\)=(\d+)\\cdot(\d+)=(\d+)\$\.", app)
diff = sum(1 for (i, j, k, l), (_, c) in UPAIR.items() if (i, j) == (1, 4) and c == "a")
expect("counting u", bool(m) and m.groups() == ("nine", "16", "four", "four", "9", "16", str(9 * diff), "2", str(Lu), str(9 * diff), "24", str(Gu)) and diff == 4)
m = re.search(r"Each of the (\d+) half-ladders of \$v\$ gives \(a\) with (\w+) half-ladder and \(b\) with (\w+), for \$\\omega=(\([\d,]+\))\$ with \$(\([\d,]+\))\$ and with "
              r"\$(\([\d,]+\))\$, \$(\([\d,]+\))\$, \$(\([\d,]+\))\$ and \$(\([\d,]+\))\$\. Hence \$\\Gamma_1\(v\)=(\d+)\\cdot(\d+)\\cdot(\d+)=(\d+)\$\. With \$L\(v\)=(\d+)\$ the ratios "
              r"\$\\Gamma_1/L\$ are \$(\d+)\$ and \$(\d+)/(\d+)\$, as in", app)
tup = lambda s: tuple(int(x) for x in s.strip("()").split(","))
expect("counting v", bool(m) and m.group(1, 2, 3) == ("24", "one", "four") and tup(m.group(4)) == (2, 3, 4, 5) and [tup(m.group(5))] == LIST["a"]
       and sorted(tup(m.group(k)) for k in (6, 7, 8, 9)) == LIST["b"] and tuple(int(m.group(k)) for k in (10, 11, 12, 13, 14)) == (24, 5, 24, Gv, Lv)
       and int(m.group(15)) == Fr(Gu, Lu) and Fr(int(m.group(16)), int(m.group(17))) == Fr(Gv, Lv))
# ---- App. I: seven gluons
read("ten vertices", app, r"With seven gluons the joined diagram has (\w+) vertices\. A loop of five lines is reduced to loops of four lines\.", ("ten",))
read("after one tensor", app, r"give a factor \$C_A\$ and a diagram with (\w+) vertices\. This leaves \$d_A\^\{abcd\}\$ in place of a loop of four lines\. The other (\w+) vertices are joined by (\w+) lines, so they "
     r"contain a loop of at most (\w+) lines, which gives a factor \$C_A\$ or a second tensor\. In the latter case (\w+) vertices lie between the tensors\.", ("eight", "six", "seven", "four", "two"))
expect("six vertices, four lines to the tensor: seven lines among them", (3 * 6 - 4) // 2 == 7 and 3 * 7 > 2 * 7 and (2 * 7) // 3 == 4)
m = read("color conservation", app, r"all (\w+) pairs \$i,j\$ of these lines give the same result, and color conservation, \$\(\\sum_\{i=1\}\^4\\mathbf T_i\)\^2=(\d+)C_A\+(\d+)\\,\\mathbf T_i\\cdot\\mathbf T_j=0\$, "
         r"fixes it, \$\\mathbf T_i\\cdot\\mathbf T_j=-\\frac(\d)(\d)C_A\$ \[Eq\.~\(102\) of Ref\.~\\cite\{vanRitbergen:1998pn\}\]\.", ("six", "4", "12", "1", "3"))
expect("4 C_A + 12 T_i.T_j = 0", 4 - Fr(12, 3) == 0)
# ---- App. I: odd n
read("definition of J", app, r"For \$a,b=2,\\dots,n\$ we set \$J_\{ab\}=(\S+?)\$ if \$a\$ stands before \$b\$ in \$\\sigma\$ and behind it in \$\\tau\$, \$J_\{ab\}=(\S+?)\$ in the opposite case, and "
     r"\$J_\{ab\}=(\S+?)\$ if the two orderings agree\.", ("1", "-1", "0"))
read("region momenta", app, r"Let \$x_a\$ be the sum of the momenta of the gluons from 1 to \$a\$ in the order of \$\\sigma\$, and \$y_a\$ the same in the order of \$\\tau\$\. These are the region momenta of "
     r"the gaps below gluon \$a\$ on the two sides, and those of the gaps above it are \$(\S+?)\$ and \$(\S+?)\$\.", ("x_a-p_a", "y_a-p_a"))
read("kernel", app, r"thus form a space of \$(\S+?)\$ dimensions, and the antisymmetric matrix", ("F-1",))
read("Fig. 5", app, r"In Fig\.~\\ref\{fig:genus\} no lines cross in \(a\), (\w+) pair crosses in \(b\), and all (\w+) pairs of the gluons \$2,\\dots,6\$ cross in \(c\), and \$J\$ has rank (\d), (\d) and (\d)\.",
     ("one", "ten") + tuple(str(r) for _, _, r in FIG5))
read("determinant", app, r"A single loop requires (\w+) \$n\$, and \$J\$ is then invertible\. .*? an integer matrix as well, and \$\\det J=(\S+?)\$\. As the square of the Pfaffian it is \$\\det J=(\S+?)\$\.",
     ("odd", "\\pm1", "1"))
read("degree", app, r"Hence \$\\det J\$ is a polynomial of degree \$(\S+?)\$ in the \$(\S+?)\$ signs, and each of its terms lacks at least one of them if \$n>(\d)\$\.", ("n-1", "2(n-2)", "3"))
read("the five-gluon determinant", app, r"the determinant is \$\\frac(\d)\{(\d+)\}\(\\kappa_2-\\kappa'_2\)\^2\(\\kappa_4-\\kappa'_4\)\^2\$\. There is a single loop if gluon (\d) changes sides between the two traces and "
     r"gluon (\d) does, too, no matter where gluon (\d) is\.", ("1", "16", "2", "4", "3"))

# ---- the figures
FIGDIR = PAPER_DIR / "figures"
sys.dont_write_bytecode = True
sys.path.insert(0, str(FIGDIR))
spec = importlib.util.spec_from_file_location("make_fig_interference", FIGDIR / "make_fig_interference.py")
fig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fig)
expect("fig_quartic.tex is what the script writes", (FIGDIR / "fig_quartic.tex").read_text() == fig.build_quartic())
expect("fig_cancel.tex is what the script writes", (FIGDIR / "fig_cancel.tex").read_text() == fig.build_cancel())
cap6 = re.search(r"\\includegraphics\[[^]]*\]\{figures/fig_quartic\.pdf\} \\caption\{(.*?)\} \\label\{fig:quartic\}", app)
cap7 = re.search(r"\\includegraphics\[[^]]*\]\{figures/fig_cancel\.pdf\} \\caption\{(.*?)\} \\label\{fig:cancel\}", app)
expect("captions", bool(cap6) and bool(cap7))


def cross_point(p, q, r, s):
    """do the segments pq and rs cross?"""
    o = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return o(p, q, r) * o(p, q, s) < 0 and o(r, s, p) * o(r, s, q) < 0


for lab, g in fig.QUARTIC.items():
    lines = [tuple(e) for e in g["inner"]] + list(g["gluons"].values())
    deg = Counter(v for e in lines for v in e)
    expect((lab, "cubic, eight vertices, twelve lines"), set(deg.values()) == {3} and len(deg) == 8 and len(set(map(frozenset, lines))) == 12)
    if set(deg.values()) != {3}:
        continue
    ends = {v: [] for v in deg}
    for k, e in enumerate(lines):
        for v in e:
            ends[v].append(("e", k))
    Gf = [tuple(ends[v]) for v in sorted(ends)]
    w = colour(Gf)
    expect((lab, "smallest loop, squares"), girth(Gf) == 4 and squares(Gf) == {"a": 6, "b": 4}[lab])
    expect((lab, "color factor"), all(abs(sum(c * N ** F for F, c in w.items())) == val(g["factor"], N=N) for N in (2, 3, 4, 5)))
    first, second = set(fig.FIRST), set(deg) - set(fig.FIRST)
    inner = [tuple(e) for e in g["inner"]]
    expect((lab, "two cubic diagrams joined by six gluons"), sorted(g["gluons"]) == [1, 2, 3, 4, 5, 6]
           and all((e[0] in first) == (e[1] in first) for e in inner) and all((e[0] in first) != (e[1] in first) for e in g["gluons"].values())
           and len(inner) == 6)
    if lab == "a":                                              # the terms (i, j) = (1, 4) and (2, 5) of u
        pairs_of = lambda side: {frozenset(k for k, e in g["gluons"].items() if v in e) for v in side} - {frozenset()}
        want = lambda i, j: {frozenset(CYCLIC[i][1:]), frozenset((i, j)), frozenset(CYCLIC[j][1:])}
        m = re.search(r"In \(a\) these are the terms \$\(i,j\)=\((\d),(\d)\)\$ and \$\((\d),(\d)\)\$ of \$u\$", cap6.group(1)) if cap6 else None
        ij = tuple(int(x) for x in m.groups()) if m else ()
        expect("caption of Fig. 6: the terms of u", len(ij) == 4 and {frozenset(pairs_of(first)), frozenset(pairs_of(second))} == {frozenset(want(*ij[:2])), frozenset(want(*ij[2:]))}
               and UPAIR[ij][1] == "a")
    path = fig.CUT
    fine = [(path[k][0] + t / 40 * (path[k + 1][0] - path[k][0]) + 1e-7, path[k][1] + t / 40 * (path[k + 1][1] - path[k][1]) + 1.7e-7)
            for k in range(len(path) - 1) for t in range(40)] + [path[-1]]
    n_cross = lambda e: sum(cross_point(fig.POS[e[0]], fig.POS[e[1]], fine[k], fine[k + 1]) for k in range(len(fine) - 1))
    expect((lab, "the dashed curve cuts the six gluons and nothing else"), all(n_cross(e) == 1 for e in g["gluons"].values()) and all(n_cross(e) == 0 for e in inner))
if cap6:
    expect("caption of Fig. 6", "The two vacuum diagrams with eight vertices in which every loop has at least four lines, with their color factors up to a sign." in cap6.group(1)
           and "They are the only interference terms of six gluons that contain the quartic Casimir." in cap6.group(1) and "(blue and orange)" in cap6.group(1))
expect("the two panels of Fig. 7", [p[0] for p in fig.CANCEL] == ["a", "b"] and fig.SIGMA == (1, 2, 3, 4, 5))
signs, places = [], []
for lab, tau, _ in fig.CANCEL:
    ks, kt = fig.side_signs(fig.SIGMA), fig.side_signs(tau)
    expect((lab, "one loop, both traces in the half-ladder"), loops(fig.SIGMA, tau) == 1 == rank_det(crossing(fig.SIGMA, tau))[1] and ks is not None and kt is not None
           and ladder_order((2, 3, 4), ks, 5) == fig.SIGMA and ladder_order((2, 3, 4), kt, 5) == tau and ks[2] != kt[2] and ks[4] != kt[4])
    signs.append(prod(ks.values()) * prod(kt.values()))
    places.append((tau.index(3) < min(tau.index(4), tau.index(5)), tuple(x for x in tau if x != 3)))
expect("Fig. 7: opposite signs, only gluon 3 moves, (a) before and (b) behind 5 and 4", sum(signs) == 0 and places[0][0] and not places[1][0] and places[0][1] == places[1][1] == (1, 5, 4, 2))
for (lab, tau, _), s in zip(fig.CANCEL, signs):
    tex = (FIGDIR / "fig_cancel.tex").read_text()
    expect(("printed under panel", lab), f"({lab})\\ $\\tau=({','.join(map(str, tau))})$" in tex and tex.count(f"one loop: ${'+' if s > 0 else '-'}N$") == 1)
if cap7:
    expect("caption of Fig. 7", "with $\\sigma=(1,2,3,4,5)$. They differ only in the place of gluon 3 (orange) in $\\tau$, which the commutator with $T_3$ puts (a) before and (b) behind gluons 5 and 4, "
           "with opposite signs. Each of them is a single index loop." in cap7.group(1))
src = paper_source()
bib = (PAPER_DIR / "references.bib").read_text()
for key, where in (("vanRitbergen:1998pn", ("Int. J. Mod. Phys. A", "14", "41-96", "1999")), ("vanRitbergen:1997va", ("Phys. Lett. B", "400", "379-384", "1997")),
                   ("Czakon:2004bu", ("Nucl. Phys. B", "710", "485-498", "2005")), ("Minwalla:1999px", ("JHEP", "2000", "020", "2000"))):
    i = bib.find("@article{" + key + ",")
    rec = bib[i:bib.find("\n}\n", i)] if i >= 0 else ""
    fields = dict(re.findall(r'(\w+) = "\{?(.*?)\}?"', rec))
    expect(("reference", key), key in src and (fields.get("journal"), fields.get("volume"), fields.get("pages"), fields.get("year")) == where)
check("C7.21", "Paper I's passage on the interference of two diagrams in Sec. III B, Eq. (15), App. I with Eqs. (I1)-(I5), its counts for u and v, Figs. 6 and 7 "
      "(graphs, color factors, orderings, captions), and four references, as printed", not problems)
for p in problems:
    print("   ", p)

summary("check_07c_interference")
