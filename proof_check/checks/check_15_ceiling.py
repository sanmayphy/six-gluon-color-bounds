"""Part 15: the six-point MHV ceiling X_h <= (3/4) L and its equality locus (tags C15.1-C15.12; C15.6a, C15.6b since 5 December 2026).

Self-contained: the certificate is read from data/ceiling_certificate.json (generator lists, seeds, Gram blocks) and
every property used in the proof is re-verified here in exact arithmetic. Nothing is imported from the scratch code
that produced the certificate.
"""

import itertools
import json
import math
import pathlib
from fractions import Fraction as Fr

import numpy as np

from common import C_N_matrix, O, RNG, canonical, check, summary

HERE = pathlib.Path(__file__).resolve().parent
CERT = json.load(open(HERE / "data" / "ceiling_certificate.json"))
EDGES = [tuple(e) for e in CERT["EDGES"]]
EVEN = [tuple(m) for m in CERT["EVEN"]]
ODD = [(tuple(e), tuple(m)) for e, m in CERT["ODD"]]
EIDX = {e: k for k, e in enumerate(EDGES)}
PERMS = list(itertools.permutations(range(6)))

# ------------------------------------------------------------------------------------------------ C15.1 generators
def multigraphs(deg):
    """All loopless multigraphs on vertices 0..5 with the given degree sequence, as edge-multiplicity tuples."""
    out = []

    def rec(k, cur, rem):
        if k == len(EDGES):
            if not any(rem):
                out.append(tuple(cur))
            return
        i, j = EDGES[k]
        for m in range(min(rem[i], rem[j]) + 1):
            r2 = list(rem); r2[i] -= m; r2[j] -= m
            if any(r2[v] > 0 and not any(v in e for e in EDGES[k + 1:]) for v in (i, j)):
                continue                                            # vertex v can no longer reach its degree
            rec(k + 1, cur + [m], r2)

    rec(0, [], list(deg))
    return out


ev_ref = multigraphs([2] * 6)
od_ref = [(e, mg) for e in EDGES for mg in multigraphs([2 if v in e else 1 for v in range(6)])]
check("C15.1", "generator lists = all 2-regular multigraphs (130) and B_e x degree-(2 on e,1 off e) graphs (315)",
      set(EVEN) == set(ev_ref) and len(EVEN) == len(ev_ref) == 130 and set(ODD) == set(od_ref) and len(ODD) == 315)


def det(rows):
    if len(rows) == 1:
        return rows[0][0]
    return sum((-1) ** j * rows[0][j] * det([r[:j] + r[j + 1:] for r in rows[1:]]) for j in range(len(rows)))


def gens_complex(z, w):
    """Complexified generators: d'_ij = (z_i-z_j)(w_i-w_j); B'_ij = (-1)^(i+j+1) det[(1,z_q,w_q,z_q w_q)]_{q != i,j}."""
    d = [(z[i] - z[j]) * (w[i] - w[j]) for i, j in EDGES]
    rows = [[1, z[q], w[q], z[q] * w[q]] for q in range(6)]
    B = {e: (-1) ** (e[0] + e[1] + 1) * det([rows[q] for q in range(6) if q not in e]) for e in EDGES}

    def mono(mg):
        v = 1
        for k, m in enumerate(mg):
            if m:
                v *= d[k] ** m
        return v

    return [mono(mg) for mg in EVEN], [B[e] * mono(mg) for e, mg in ODD]


# ------------------------------------------------------------------------------------------------ S6 action
# (pi.g)(z) := g(z o pi), (z o pi)_q = z_{pi(q)}. On d-monomials this relabels edges; B'_e(z o pi) = s B'_{pi(e)}(z)
# with a sign s = +-1 that we determine by exact evaluation at two random integer points.
z0 = [int(x) for x in RNG.choice(np.arange(-40, 40), 6, replace=False)]
w0 = [int(x) for x in RNG.choice(np.arange(-40, 40), 6, replace=False)]
z1 = [int(x) for x in RNG.choice(np.arange(-40, 40), 6, replace=False)]
w1 = [int(x) for x in RNG.choice(np.arange(-40, 40), 6, replace=False)]


def Bvals(z, w):
    rows = [[1, z[q], w[q], z[q] * w[q]] for q in range(6)]
    return {e: (-1) ** (e[0] + e[1] + 1) * det([rows[q] for q in range(6) if q not in e]) for e in EDGES}


B0, B1 = Bvals(z0, w0), Bvals(z1, w1)
EVIDX = {m: k for k, m in enumerate(EVEN)}
ODIDX = {g: k for k, g in enumerate(ODD)}
ACT_E, ACT_O, sign_ok = [], [], True
for p in PERMS:
    def relabel(mg):
        new = [0] * 15
        for k, m in enumerate(mg):
            if m:
                i, j = EDGES[k]
                new[EIDX[tuple(sorted((p[i], p[j])))]] += m
        return tuple(new)

    Bp0 = Bvals([z0[p[q]] for q in range(6)], [w0[p[q]] for q in range(6)])
    Bp1 = Bvals([z1[p[q]] for q in range(6)], [w1[p[q]] for q in range(6)])
    sg = {}
    for e in EDGES:
        pe = tuple(sorted((p[e[0]], p[e[1]])))
        s0, s1 = Fr(Bp0[e], B0[pe]), Fr(Bp1[e], B1[pe])
        sign_ok &= s0 == s1 and abs(s0) == 1
        sg[e] = int(s0)
    ACT_E.append([(1, EVIDX[relabel(mg)]) for mg in EVEN])
    ACT_O.append([(sg[e], ODIDX[(tuple(sorted((p[e[0]], p[e[1]]))), relabel(mg))]) for e, mg in ODD])
# confirm the action on full generator vectors at a third point
z2, w2 = [3, -7, 11, 2, -5, 13], [-4, 9, 1, -12, 6, 8]
ge, go = gens_complex(z2, w2)
act_ok = True
for k in range(0, 720, 37):
    p = PERMS[k]
    e2, o2 = gens_complex([z2[p[q]] for q in range(6)], [w2[p[q]] for q in range(6)])
    act_ok &= e2 == [s * ge[j] for s, j in ACT_E[k]] and o2 == [s * go[j] for s, j in ACT_O[k]]
check("C15.2", "S6 action on generators: B'_e(z o pi) = +-B'_pi(e)(z), signed permutation reproduces evaluation",
      sign_ok and act_ok)


def apply(act, c):
    out = [0] * len(c)
    for k, (s, j) in enumerate(act):
        if c[k]:
            out[j] += s * c[k]
    return out


# ------------------------------------------------------------------------------------------------ C15.3 Gram blocks
def ldl_pd(G):
    A = [[Fr(x) for x in r] for r in G]
    m = len(A)
    for k in range(m):
        if A[k][k] <= 0:
            return False
        for i in range(k + 1, m):
            f = A[i][k] / A[k][k]
            for j in range(k, m):
                A[i][j] -= f * A[k][j]
    return True


blocks = CERT["blocks"]
grams = [[[Fr(x) for x in r] for r in b["gram"]] for b in blocks]
check("C15.3", "all 13 Gram blocks are symmetric and positive definite (exact LDL^T)",
      all(all(G[a][b] == G[b][a] for a in range(len(G)) for b in range(len(G))) and ldl_pd(G) for G in grams))

# ------------------------------------------------------------------------------------------------ target P_c'
O6 = O(6)
IDX6 = {s: k for k, s in enumerate(O6)}
PIS = [(1, 3, 5, 2, 6, 4), (1, 5, 3, 6, 2, 4), (1, 3, 6, 4, 2, 5)]          # Part 8: pi_1, pi_2, pi_3
MXL = [(IDX6[s], IDX6[canonical(tuple(s[p - 1] for p in pi))]) for s in O6 for pi in PIS]
MATCH = []
for p in PERMS:
    M = frozenset(frozenset(p[2 * k:2 * k + 2]) for k in range(3))
    if M not in MATCH:
        MATCH.append(M)
MATCH = [[tuple(sorted(e)) for e in M] for M in MATCH]


def VPT(z):
    """V(z) PT_sigma(z) as a polynomial value: product over non-adjacent pairs, with the orientation signs."""
    out = []
    for s in O6:
        adj = {}
        for k in range(6):
            a, c = s[k] - 1, s[(k + 1) % 6] - 1
            adj[frozenset((a, c))] = a < c
        v = 1
        for i in range(6):
            for j in range(i + 1, 6):
                f = frozenset((i, j))
                v *= (1 if adj[f] else -1) if f in adj else (z[i] - z[j])
        out.append(v)
    return out


def target(z, w):
    """P_c'(z,w) = V(z)V(w) (3L' - 4X') W', the complexification of |V|^2 (3L - 4X_h) W."""
    a, b = VPT(z), VPT(w)
    L = sum(x * y for x, y in zip(a, b))
    X2 = sum(a[s] * b[t] + a[t] * b[s] for s, t in MXL)          # = 2 X'
    dp = {e: (z[e[0]] - z[e[1]]) * (w[e[0]] - w[e[1]]) for e in EDGES}
    W = sum(dp[M[0]] * dp[M[1]] * dp[M[2]] for M in MATCH)
    return W * (3 * L - 2 * X2)


# sanity: polynomial form of VPT against the rational definition at a generic point
zz = [Fr(x) for x in (2, -3, 5, 7, -11, 13)]
Vz = 1
for i in range(6):
    for j in range(i + 1, 6):
        Vz *= zz[i] - zz[j]
ptq = [Vz / math.prod(zz[s[k] - 1] - zz[s[(k + 1) % 6] - 1] for k in range(6)) for s in O6]
check("C15.4", "V PT_sigma as a product over non-adjacent pairs equals V/prod(z_k - z_k+1)", ptq == VPT(zz))

# ------------------------------------------------------------------------------------------------ C15.5 identity
D = 1
for G in grams:
    for r in G:
        for x in r:
            D = D * x.denominator // math.gcd(D, x.denominator)
Ms = [[[int(x * D) for x in r] for r in G] for G in grams]
S5, base3 = [-2, -1, 0, 1, 2], [0, 1, -1]
LHS, GE, GO = [], [], []
for zt in itertools.product(S5, repeat=3):
    for wt in itertools.product(S5, repeat=3):
        z, w = base3 + list(zt), base3 + list(wt)
        LHS.append(4 * D * target(z, w))
        e, o = gens_complex(z, w)
        GE.append(e); GO.append(o)
gmax = max(max(abs(x) for x in g) for g in GE + GO)
bound = max(abs(x) for x in LHS)
for b, M in zip(blocks, Ms):
    m = len(M)
    h1 = max(sum(abs(x) for x in h) for h in b["seeds"])
    bound += (1 if b["parity"] == "odd" else 4) * 720 * m * m * max(abs(x) for r in M for x in r) * h1 * h1 * gmax * gmax


def isprime(n):
    if n < 2 or n % 2 == 0:
        return n == 2
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2; s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


primes, prod, q = [], 1, 2 ** 25 - 1
while prod <= 2 * bound:
    if isprime(q):
        primes.append(q); prod *= q
    q -= 2


def gram_mod(p, odd):
    acts, n = (ACT_O, 315) if odd else (ACT_E, 130)
    Gm = np.zeros((n, n), dtype=np.int64)
    for b, M in zip(blocks, Ms):
        if (b["parity"] == "odd") != odd:
            continue
        Mm = (np.array(M, dtype=object) % p).astype(np.int64)
        R = (np.array([[apply(acts[k], h) for h in b["seeds"]] for k in range(720)], dtype=object) % p).astype(np.int64)
        MR = np.einsum("cd,kdj->kcj", Mm, R) % p
        Rf, MRf = R.reshape(-1, n), MR.reshape(-1, n)
        for s in range(0, Rf.shape[0], 2000):                      # 2000 p^2 < 2^63
            Gm = (Gm + (Rf[s:s + 2000].T @ MRf[s:s + 2000]) % p) % p
    return Gm


def qform(g, Gm, p):
    Y = np.zeros((g.shape[0], Gm.shape[1]), dtype=np.int64)
    for s in range(0, Gm.shape[0], 100):                           # 100 p^2 < 2^63
        Y = (Y + (g[:, s:s + 100] @ Gm[s:s + 100]) % p) % p
    acc = np.zeros(g.shape[0], dtype=np.int64)
    for s in range(0, g.shape[1], 100):
        acc = (acc + np.sum((Y[:, s:s + 100] * g[:, s:s + 100]) % p, axis=1)) % p
    return acc


mism = 0
for p in primes:
    ge = (np.array(GE, dtype=object) % p).astype(np.int64)
    go = (np.array(GO, dtype=object) % p).astype(np.int64)
    rhs = (4 * qform(ge, gram_mod(p, False), p) - qform(go, gram_mod(p, True), p)) % p
    lhs = (np.array(LHS, dtype=object) % p).astype(np.int64)
    mism += int(np.count_nonzero((lhs - rhs) % p))
check("C15.5", f"4D P_c' = 4 g_e'G_e g_e' - g_o'G_o g_o' at all 5^6 slice points; {len(primes)} primes, "
      f"product > 2 x bound 10^{math.log10(bound):.1f}", mism == 0 and prod > 2 * bound)

# ------------------------------------------------------------------------------------------------ octahedra
class GQ:
    """Gaussian rationals a + b i."""
    __slots__ = ("a", "b")

    def __init__(s, a, b=0):
        s.a, s.b = Fr(a), Fr(b)

    def __add__(s, o):
        o = o if isinstance(o, GQ) else GQ(o); return GQ(s.a + o.a, s.b + o.b)

    __radd__ = __add__

    def __sub__(s, o):
        o = o if isinstance(o, GQ) else GQ(o); return GQ(s.a - o.a, s.b - o.b)

    def __rsub__(s, o):
        return GQ(o) - s

    def __mul__(s, o):
        o = o if isinstance(o, GQ) else GQ(o); return GQ(s.a * o.a - s.b * o.b, s.a * o.b + s.b * o.a)

    __rmul__ = __mul__

    def __truediv__(s, o):
        o = o if isinstance(o, GQ) else GQ(o); n = o.a * o.a + o.b * o.b; return s * GQ(o.a / n, -o.b / n)

    def conj(s):
        return GQ(s.a, -s.b)

    def __eq__(s, o):
        o = o if isinstance(o, GQ) else GQ(o); return s.a == o.a and s.b == o.b

    def __hash__(s):
        return hash((s.a, s.b))


# regular octahedron {0, inf, +-1, +-i}, moved off infinity by mu(z) = (z+2)/(z+3) (a Mobius map)
mu = lambda x: GQ(1) if isinstance(x, str) else (x + 2) / (x + 3)
OCT = [mu(x) for x in (GQ(0), "inf", GQ(1), GQ(-1), GQ(0, 1), GQ(0, -1))]


def X_over_L(z):
    pt = [GQ(1) / math.prod((z[s[k] - 1] - z[s[(k + 1) % 6] - 1] for k in range(6)), start=GQ(1)) for s in O6]
    L = sum((x * x.conj()).a for x in pt)
    X = sum((pt[s].conj() * pt[t]).a for s, t in MXL)
    return X / L


check("C15.6", "regular octahedron: X_h/L = 3/4 exactly, so r_MHV = (1-1/N^2)(1+3/(2N^2)) = 28/27 at N = 3",
      X_over_L(OCT) == Fr(3, 4) and (1 - Fr(1, 9)) * (1 + Fr(2, 9) * Fr(3, 4)) == Fr(28, 27))


# ------------------------------------------------------------------------------------------------ C15.6a, C15.6b
# Paper I Sec. VI C since 5 December 2026: X_h/L = 3/4 at the octahedron by hand. Gluons 1, 6 along +-z, 2, 4 along +-x,
# 3, 5 along +-y; zeta = (z, 1) for z = 0, 1, i, -1, -i and zeta_6 = (1, 0); PT_sigma = 1/prod <zeta zeta>; Table II.
import re
from common import paper_display, paper_source, strip_layout

ZETA = {1: (GQ(0), GQ(1)), 2: (GQ(1), GQ(1)), 3: (GQ(0, 1), GQ(1)), 4: (GQ(-1), GQ(1)), 5: (GQ(0, -1), GQ(1)), 6: (GQ(1), GQ(0))}
brk = lambda a, b: ZETA[a][0] * ZETA[b][1] - ZETA[a][1] * ZETA[b][0]
PTO = {s: GQ(1) / math.prod((brk(s[k], s[(k + 1) % 6]) for k in range(6)), start=GQ(1)) for s in O6}
BACK = [frozenset((1, 6)), frozenset((2, 4)), frozenset((3, 5))]
adj_of = lambda s: {frozenset((s[k], s[(k + 1) % 6])) for k in range(6)}
ell = lambda s: sum(pr in adj_of(s) for pr in BACK)
nrm = lambda x: (x * x.conj()).a
partner = lambda s, pi: canonical(tuple(s[q - 1] for q in pi))
okh = all(nrm(PTO[s]) == Fr(1, 2 ** (2 + ell(s))) for s in O6)
okh &= [sum(ell(s) == k for s in O6) for k in range(4)] == [32, 48, 24, 16]
okh &= all(sum(all(pr in adj_of(s) for pr in sub) for s in O6) == 2 ** len(sub) * math.factorial(5 - len(sub))
           for j in range(4) for sub in itertools.combinations(BACK, j))
L_o = sum(nrm(PTO[s]) for s in O6)
X_o = sum((PTO[s].conj() * PTO[partner(s, pi)]).a for s in O6 for pi in PIS)
okh &= L_o == 16 and X_o == 12
# the 48 symmetries as relabellings: rotations multiply every PT by one phase, reflections give one phase times the conjugate
DIRS = {1: (0, 0, 1), 2: (1, 0, 0), 3: (0, 1, 0), 4: (-1, 0, 0), 5: (0, -1, 0), 6: (0, 0, -1)}
INV = {v: k for k, v in DIRS.items()}
SYMS = []
for perm in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        M = [[sg[i] * (perm[i] == j) for j in range(3)] for i in range(3)]
        dt = round(np.linalg.det(np.array(M, dtype=float)))
        SYMS.append((dt, {a: INV[tuple(sum(M[i][j] * DIRS[a][j] for j in range(3)) for i in range(3))] for a in DIRS}))
okh &= len(SYMS) == 48
# they are exactly the relabellings that keep the back-to-back pairs together: 3! ways to permute the pairs, 2^3 to swap within them
STAB = {p for p in itertools.permutations(range(1, 7)) if {frozenset((p[a - 1], p[b - 1])) for a, b in ((1, 6), (2, 4), (3, 5))} == set(BACK)}
okh &= len(STAB) == 48 and {tuple(g[q] for q in range(1, 7)) for _, g in SYMS} == STAB
for dt, g in SYMS:
    gs = {s: canonical(tuple(g[x] for x in s)) for s in O6}
    ref = PTO[O6[0]]
    if dt == 1:
        kap = PTO[gs[O6[0]]] / ref
        okh &= nrm(kap) == 1 and all(PTO[gs[s]] == kap * PTO[s] for s in O6)
    else:
        kap = PTO[gs[O6[0]]] / ref.conj()
        okh &= nrm(kap) == 1 and all(PTO[gs[s]] == kap * PTO[s].conj() for s in O6)
# classes, and Re S_sigma = 16 Re sum_i conj(PT_sigma) PT_(sigma pi_i) constant on each
S16 = {s: sum((PTO[s].conj() * PTO[partner(s, pi)] for pi in PIS), GQ(0)) * 16 for s in O6}
seen, classes = set(), []
for s in O6:
    if s not in seen:
        cl = {canonical(tuple(g[x] for x in s)) for _, g in SYMS}
        seen |= cl
        classes.append(cl)
okh &= sorted(len(c) for c in classes) == [8, 16, 24, 24, 48]
okh &= all(len({S16[s].a for s in c}) == 1 and len({ell(s) for s in c}) == 1 for c in classes)
k0 = [c for c in classes if ell(next(iter(c))) == 0]
perp = lambda s: all(all(pr not in BACK for pr in (frozenset((s[k], s[(k + 1) % 6])), frozenset((s[k], s[(k + 2) % 6])))) for k in range(6))
okh &= sorted(len(c) for c in k0) == [8, 24] and {perp(s) for c in k0 if len(c) == 8 for s in c} == {True} \
    and not any(perp(s) for c in k0 if len(c) == 24 for s in c)
# pairings left by sigma and sigma pi_i (Sec. V A): moduli 2^((l_M + 1)/2) and the regrouping 96 / 16 each / 0
ALLP = {frozenset(q) for q in itertools.combinations(range(1, 7), 2)}
byM = {}
for s in O6:
    for pi in PIS:
        tpart = partner(s, pi)
        Mset = frozenset(ALLP - adj_of(s) - adj_of(tpart))
        lM = sum(pr in Mset for pr in BACK)
        term16 = PTO[s].conj() * PTO[tpart] * 16
        okh &= len(Mset) == 3 and ell(s) + ell(tpart) + lM == 3 and nrm(term16) == Fr(2) ** (lM + 1)
        byM.setdefault(Mset, []).append(term16)
regroup = {}
for Mset, ts in byM.items():
    lM = sum(pr in Mset for pr in BACK)
    regroup.setdefault(lM, set()).add((sum((x.a for x in ts), Fr(0)), sum((x.b for x in ts), Fr(0))))
okh &= regroup == {3: {(Fr(96), Fr(0))}, 1: {(Fr(16), Fr(0))}, 0: {(Fr(0), Fr(0))}} \
    and sorted(sum(1 for Mset in byM if sum(pr in Mset for pr in BACK) == lM) for lM in (0, 1, 3)) == [1, 6, 8]
# Sec. VI E: the six-point vector of the mode psi_1 = (0, 1, i, -1, -i) is this Parke-Taylor vector
Z5 = [GQ(0), GQ(1), GQ(0, 1), GQ(-1), GQ(0, -1)]
O5_ = O(5)
PT5 = {s: GQ(1) / math.prod((Z5[s[k] - 1] - Z5[s[(k + 1) % 5] - 1] for k in range(5)), start=GQ(1)) for s in O5_}
for s in O6:
    q6 = s.index(6)
    a_, b_ = s[q6 - 1], s[(q6 + 1) % 6]
    rest = canonical(tuple(x for x in s if x != 6))
    okh &= PT5[rest] * (Z5[b_ - 1] - Z5[a_ - 1]) == PTO[s]
check("C15.6a", "octahedron by hand: |PT_sigma|^2 = 2^(-2-l) for all 120 orderings, 32/48/24/16 orderings with l = 0..3 (2^j (5-j)! for every "
      "set of j back-to-back pairs), L = 16, X_h = 12; rotations multiply every PT by one phase, reflections conjugate; five classes "
      "8, 24, 48, 24, 16 (two for l = 0, the 8 with perpendicular consecutive triples), Re S constant on each; the 48 symmetries are "
      "exactly the 48 relabellings that keep the back-to-back pairs together; every term has modulus "
      "2^((l_M+1)/2)/16 and the pairings give 6 + 6 + 0; the six-point vector of psi_1 is this Parke-Taylor vector", okh)


def gval(cell):
    """A Gaussian rational printed in Table II: 2, -1+i, 2i, \\frac{1+i}2, ..."""
    c = cell.replace("$", "").replace(" ", "")
    den = 1
    m = re.fullmatch(r"\\frac\{(.*)\}(\d+)", c)
    if m:
        c, den = m.group(1), int(m.group(2))
    m = re.fullmatch(r"([+-]?\d*)(?:([+-]\d*)i)?|([+-]?\d*)i", c)
    if m.group(3) is not None:
        re_, im_ = 0, int(m.group(3) + "1" if m.group(3) in ("", "+", "-") else m.group(3))
    else:
        re_ = int(m.group(1)) if m.group(1) not in ("", "+", "-") else 0
        im_ = 0 if m.group(2) is None else int(m.group(2) + "1" if m.group(2) in ("+", "-") else m.group(2))
    return GQ(Fr(re_, den), Fr(im_, den))


SRC = paper_source()
tab = SRC[SRC.index("\\label{tab:octahedron}"):]
tab = tab[tab.index("\\hline") + len("\\hline"):tab.index("\\end{tabular}")]
rows = [[c.strip() for c in r.split("&")] for r in tab.split("\\\\") if "&" in r]
okt = len(rows) == 5
total_X, total_L, covered = Fr(0), Fr(0), set()
for r in rows:
    sig = tuple(int(x) for x in re.findall(r"\d", r[0]))
    cls = [c for c in classes if sig in c][0]
    parts = [gval(x) for x in re.split(r"\$\s*,\s*\$", r[4])]
    okt &= int(r[1]) == len(cls) and int(r[2].strip("$")) == ell(sig) and gval(r[3]) == PTO[sig] * 4
    okt &= len(parts) == 3 and all(parts[i] == PTO[partner(sig, PIS[i])] * 4 for i in range(3))
    okt &= Fr(r[5].strip("$")) == S16[sig].a and id(cls) not in covered
    covered.add(id(cls))
    total_X += len(cls) * Fr(r[5].strip("$"))
    total_L += len(cls) * nrm(gval(r[3]))
okt &= total_X == 192 and total_L == 256
TXT = re.sub(r"\s+", " ", SRC)
claims = [
    "Let gluons 1 and 6 move along $\\pm\\hat z$, gluons 2 and 4 along $\\pm\\hat x$ and gluons 3 and 5 along $\\pm\\hat y$, so that $z=(0,1,i,-1,-i,\\infty)$.",
    "$\\PT_\\sigma=\\prod_{q=1}^{6}(\\zeta^2_q)^2\\big/\\prod_{m=1}^{6}\\ang{\\zeta_{\\sigma_m}\\zeta_{\\sigma_{m+1}}}$, with $\\sigma_7=\\sigma_1$.",
    "so that $\\ang{\\zeta_i\\zeta_j}=z_i-z_j$ for $i,j\\le5$ and $\\ang{\\zeta_i\\zeta_6}=-1$.",
    "In both cases $|\\PT_\\sigma|^2=2^{-2-\\ell(\\sigma)}$.",
    "A given set of $j$ back-to-back pairs is adjacent in $2^j(5-j)!$ of the 120 orderings, and inclusion and exclusion give 32, 48, 24 and 16 orderings",
    "Hence $L=\\frac14\\big(32+\\frac{48}2+\\frac{24}4+\\frac{16}8\\big)=16$.",
    "which has modulus 1 because $|c_q|=|\\zeta_q|/|\\zeta_{q'}|$.",
    "The symmetries split the 120 orderings into five classes, with 8, 24, 48, 24 and 16 orderings.",
    "$16X_h=8\\cdot6+24\\cdot6-48\\cdot1+24\\cdot0+16\\cdot3=192$, so $X_h=12$ and $X_h/L=\\frac34$.",
    "so that $|16\\,\\overline{\\PT_\\sigma}\\PT_{\\sigma\\pi_i}|=2^{(\\ell_M+1)/2}$ with $\\ell_M$ back-to-back pairs in $M$.",
    "In fact the six-point vector of $\\psi_1$ is the Parke-Taylor vector used there, with $L=16$, as found here, and $X_h=12$",
]
miss = [c[:60] for c in claims if c not in TXT]
okt &= "Exact arithmetic in $\\mathbb Q(i)$" not in TXT
# since 6 December 2026 the 48 symmetries are said to keep the back-to-back pairs together; the printed pairs are those of BACK
mpairs = re.search(r"For \$X_h\$ we use the 48 symmetries of the octahedron, which relabel the gluons while keeping the back-to-back pairs "
                   r"\$\((\d),(\d)\)\$, \$\((\d),(\d)\)\$ and \$\((\d),(\d)\)\$ together\.", TXT)
okt &= mpairs is not None and {frozenset(map(int, mpairs.groups()[k:k + 2])) for k in (0, 2, 4)} == set(BACK)
check("C15.6b", f"Paper I Sec. VI C as printed: Table II row by row (class sizes, l, 4PT and the partners' 4PT, Re S; 16 X_h = 192, "
      f"16 L = 256) and {len(claims) - len(miss)}/{len(claims)} statements; the back-to-back pairs the 48 symmetries keep together; "
      f"the exact-arithmetic sentence is gone", okt and not miss)
for m_ in miss:
    print("    missing:", m_)


def gens_real(z):
    """Real-form generators at a physical point: d = |z_i - z_j|^2, B-hat from rows (1, x, y, x^2 + y^2)."""
    d = [((z[i] - z[j]) * (z[i] - z[j]).conj()).a for i, j in EDGES]
    rows = [[Fr(1), z[q].a, z[q].b, z[q].a ** 2 + z[q].b ** 2] for q in range(6)]
    B = {e: (-1) ** (e[0] + e[1] + 1) * det([rows[q] for q in range(6) if q not in e]) for e in EDGES}

    def mono(mg):
        v = Fr(1)
        for k, m in enumerate(mg):
            if m:
                v *= d[k] ** m
        return v

    return [mono(mg) for mg in EVEN], [B[e] * mono(mg) for e, mg in ODD]


van = True
for p in PERMS:
    e, o = gens_real([OCT[p[q]] for q in range(6)])
    for b in blocks:
        g = o if b["parity"] == "odd" else e
        van &= all(sum(c * x for c, x in zip(h, g) if c) == 0 for h in b["seeds"])
check("C15.7", "every square of the certificate vanishes on all 720 labellings of the octahedron", van)

# ------------------------------------------------------------------------------------------------ r and X_h/L <= 3/4
ok, worst = True, 0.0
C3 = np.array(C_N_matrix(6, 3), dtype=float)
for _ in range(200):
    z = RNG.normal(size=6) + 1j * RNG.normal(size=6)
    pt = np.array([1 / np.prod([z[s[k] - 1] - z[s[(k + 1) % 6] - 1] for k in range(6)]) for s in O6])
    L = (pt.conj() @ pt).real
    X = sum((np.conj(pt[s]) * pt[t]).real for s, t in MXL)
    r = (pt.conj() @ C3 @ pt).real / (3 ** 6 * L)
    ok &= X / L <= 0.75 + 1e-12 and abs(r - (1 - 1 / 9) * (1 + 2 * X / (9 * L))) < 1e-12
    worst = max(worst, X / L)
check("C15.8", f"random points: X_h/L <= 3/4 (max seen {worst:.4f}) and r_MHV = (1-N^-2)(1+2X_h/(N^2 L)) at N = 3", ok)

# ------------------------------------------------------------------------------------------------ C15.9 chart points
# The 95 polynomials of Step 5: each is h(z o pi) for an even seed h of the certificate (provenance checked exactly).
EQB = json.load(open(HERE / "data" / "ceiling_equality_basis.json"))
prov_ok = all(v == apply(ACT_E[k], blocks[bi]["seeds"][ci]) and blocks[bi]["parity"] == "even"
              for v, (bi, ci, k) in zip(EQB["basis"], EQB["provenance"]))
INF = "inf"
OCT0 = [GQ(0), INF, GQ(1), GQ(-1), GQ(0, 1), GQ(0, -1)]


def to_chart(v):
    """Mobius map sending v[0], v[1], v[2] to 0, 1, infinity; returns the images of v[3], v[4], v[5]."""
    a, b, c = v[0], v[1], v[2]
    out = []
    for x in v[3:]:
        if isinstance(a, str):
            out.append((b - c) / (x - c))
        elif isinstance(b, str):
            out.append((x - a) / (x - c))
        elif isinstance(c, str):
            out.append((x - a) / (b - a))
        elif isinstance(x, str):
            out.append((b - c) / (b - a))
        else:
            out.append((x - a) * (b - c) / ((x - c) * (b - a)))
    return tuple(out)


chart_pts = sorted({to_chart([OCT0[p[q]] for q in range(6)]) for p in PERMS}, key=repr)
vals_ok, dist_ok = True, True
for pt in chart_pts:
    zc = [GQ(0), GQ(1), None] + list(pt)
    d = []
    for i, j in EDGES:
        d.append(Fr(1) if 2 in (i, j) else ((zc[i] - zc[j]) * (zc[i] - zc[j]).conj()).a)   # d'_{3j} -> 1 at infinity
    dist_ok &= all(x != 0 for x in d)
    g = []
    for mg in EVEN:
        v = Fr(1)
        for k, m in enumerate(mg):
            if m:
                v *= d[k] ** m
        g.append(v)
    vals_ok &= all(sum(c * x for c, x in zip(f, g) if c) == 0 for f in EQB["basis"])
check("C15.9", f"{len(chart_pts)} Mobius classes of labelled octahedra on the chart (0,1,inf); all 95 polynomials F_k vanish there; "
      "punctures distinct; F_k = h(z o pi) for certificate seeds", len(chart_pts) == 30 and vals_ok and dist_ok and prov_ok
      and len(EQB["basis"]) == 95)

# ------------------------------------------------------------------------------------------------ C15.10 (Julia)
import shutil
import subprocess

jl = shutil.which("julia")
proj = HERE / "julia"
if jl and (proj / "Manifest.toml").exists():
    res = subprocess.run([jl, f"--project={proj}", str(proj / "ceiling_equality.jl")], capture_output=True, text=True)
    lines = [l for l in res.stdout.splitlines() if l.startswith("C15.10")]
    missing = res.returncode != 0 and ("not installed" in res.stderr or "ArgumentError: Package" in res.stderr)
    good = res.returncode == 0 and any("standard monomials = 30" in l for l in lines) and all("true" in l for l in lines
                                                                                              if "identity" in l)
    print("\n".join(lines))
    if missing:
        print("[ C15.10] SKIP  Julia packages not instantiated (julia --project=checks/julia -e 'using Pkg; Pkg.instantiate()')")
    else:
        check("C15.10", "Step 5(d) chain modulo 2^31-1 (the QQ run is the proof, see Part 15): exact identities, "
              "30 standard monomials", good)
else:
    print("[ C15.10] SKIP  Julia/Groebner.jl not available; run checks/julia/ceiling_equality.jl separately")

# ------------------------------------------------------------------------------------------------ C15.11 physical 2->4 events
# PRL (text after Eq. (13)) and Paper I (Sec. VI A): on the ceiling the six directions are +-x, +-y, +-z in some frame. For a 2 -> 4 event,
# positive energies conserve momentum only if the beams are antipodal, with equal energies (so the frame is the CM frame), and the four gluons
# then form two back-to-back pairs at right angles, with independent pair energies.
DIRS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def rank_q(M):
    """Exact rank over Q by Gaussian elimination."""
    M = [[Fr(x) for x in row] for row in M]
    r = 0
    for c in range(len(M[0])):
        piv = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c] / M[r][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        r += 1
    return r


feasible, cert_ok, sol_ok = [], True, True
for b1, b2 in itertools.combinations(range(6), 2):
    out = [k for k in range(6) if k not in (b1, b2)]
    order = [b1, b2] + out
    # columns: the beams enter with +(1, n), the outgoing gluons with -(1, n); conservation is M E = 0 with all E > 0
    M = [[(1 if k in (b1, b2) else -1) * (1 if comp == 0 else DIRS[k][comp - 1]) for k in order] for comp in range(4)]
    if all(DIRS[b1][c] == -DIRS[b2][c] for c in range(3)):
        feasible.append((b1, b2))
        pairs = [(i, j) for i, j in itertools.combinations(range(4), 2) if all(DIRS[out[i]][c] == -DIRS[out[j]][c] for c in range(3))]
        vecs = []
        for i, j in pairs:                                  # (both beams) + (one back-to-back gluon pair)
            v = [Fr(1), Fr(1), Fr(0), Fr(0), Fr(0), Fr(0)]
            v[2 + i] = v[2 + j] = Fr(1)
            vecs.append(v)
        null_ok = all(sum(M[c][k] * v[k] for k in range(6)) == 0 for v in vecs for c in range(4))
        sol_ok &= len(pairs) == 2 and rank_q(M) == 4 and rank_q(vecs) == 2 and null_ok
        ea, eb = Fr(2), Fr(5)                               # unequal pair energies; then E_beam = ea + eb
        E = [ea + eb, ea + eb, Fr(0), Fr(0), Fr(0), Fr(0)]
        for (i, j), en in zip(pairs, (ea, eb)):
            E[2 + i] = E[2 + j] = en
        sol_ok &= all(sum(M[c][k] * E[k] for k in range(6)) == 0 for c in range(4)) and all(e > 0 for e in E)
    else:
        # Stiemke certificate: the momentum component along beam 1's axis gives y^T M >= 0, y^T M != 0, so no E > 0 has M E = 0
        axis = next(c for c in range(3) if DIRS[b1][c] != 0)
        y = [0, 0, 0, 0]
        y[1 + axis] = DIRS[b1][axis]
        yM = [sum(y[c] * M[c][k] for c in range(4)) for k in range(6)]
        cert_ok &= all(v >= 0 for v in yM) and any(v > 0 for v in yM)
check("C15.11a", "2->4 events on the octahedron: positive energies conserve momentum only for antipodal beams (3 of the 15 beam "
      "placements; the other 12 excluded by an exact Stiemke certificate); the solutions are E_1 = E_2 = a + b with two back-to-back "
      "gluon pairs of energies a, b > 0 (rank 4, two-dimensional solution space)", len(feasible) == 3 and cert_ok and sol_ok)

from common import angle, spinors

ea, eb = 0.7, 1.9                                           # pair energies, deliberately unequal
Eb = ea + eb
mom = [np.array([-Eb, 0, 0, -Eb]), np.array([-Eb, 0, 0, Eb]),   # incoming beams along +z and -z (all-outgoing convention, E < 0)
       ea * np.array([1, 1, 0, 0]), ea * np.array([1, -1, 0, 0]), eb * np.array([1, 0, 1, 0]), eb * np.array([1, 0, -1, 0])]
Q, _ = np.linalg.qr(RNG.normal(size=(3, 3)))
Q *= np.sign(np.linalg.det(Q))                              # a proper rotation
beta = RNG.normal(size=3)
beta = 0.6 * beta / np.linalg.norm(beta)                   # boost velocity |beta| = 0.6 in a random direction
gam = 1 / np.sqrt(1 - beta @ beta)
LB = np.eye(4)
LB[0, 0], LB[0, 1:], LB[1:, 0] = gam, gam * beta, gam * beta
LB[1:, 1:] += (gam - 1) * np.outer(beta, beta) / (beta @ beta)
ROT = np.eye(4)
ROT[1:, 1:] = Q
mom = [LB @ ROT @ p for p in mom]                           # a generic Lorentz image of the event (no momentum along -z)
lam = [spinors(p)[0] for p in mom]
ah = np.array([1 / np.prod([angle(lam[s[k] - 1], lam[s[(k + 1) % 6] - 1]) for k in range(6)]) for s in O6])
Lh = (ah.conj() @ ah).real
Xh = sum((np.conj(ah[s]) * ah[t]).real for s, t in MXL)
r6 = (ah.conj() @ C3 @ ah).real / (3 ** 6 * Lh)
dev = max(abs(r6 - 28 / 27), abs(Xh / Lh - 0.75), float(np.max(np.abs(sum(mom)))),
          max(abs(p[0] ** 2 - p[1:] @ p[1:]) for p in mom))
check("C15.11b", "explicit event: beams +-z with E = a + b, gluon pairs along +-x (energy a) and +-y (energy b), a != b, after a random "
      "rotation and boost: momentum conserved, and from spinor brackets X_h/L = 3/4, r_MHV = 28/27 at N = 3", dev)

# ------------------------------------------------------------------------------------------------ C15.12 S6 modules
# Paper I, Eq. (56) (Sec. VI D, how the certificate was found): as functions, the generator combinations that vanish on
# all labelled octahedra form S6-modules of dimension 105 (even) and 90 (odd), with the stated isotypic decompositions.
# Exact linear algebra modulo the prime 2^31 - 1: the relations are the kernel of the evaluation at 160 random points,
# the octahedral subspace the kernel of the evaluation at the 720 labelled octahedra; the character of the quotient is
# tr(pi | octahedral subspace) - tr(pi | relations), decomposed with the character table of S6 (Murnaghan-Nakayama).
PM = 2 ** 31 - 1


def fr_mod(x):
    x = Fr(x)
    return x.numerator % PM * pow(x.denominator, -1, PM) % PM


def rref_mod(A):
    A = np.array(A, dtype=np.int64) % PM
    piv, r = [], 0
    for c in range(A.shape[1]):
        if r == A.shape[0]:
            break
        nz = np.nonzero(A[r:, c])[0]
        if not len(nz):
            continue
        k = r + nz[0]
        A[[r, k]] = A[[k, r]]
        A[r] = A[r] * pow(int(A[r, c]), -1, PM) % PM
        f = A[:, c].copy()
        f[r] = 0
        rows = np.nonzero(f)[0]
        if len(rows):
            A[rows] = (A[rows] - f[rows, None] * A[r][None, :] % PM) % PM
        piv.append(c)
        r += 1
    return A[:r], piv


def kernel_mod(M):
    """Basis (rows) of {c : M c = 0} mod PM."""
    R, piv = rref_mod(M)
    free = [c for c in range(M.shape[1]) if c not in set(piv)]
    K = np.zeros((len(free), M.shape[1]), dtype=np.int64)
    for t, f in enumerate(free):
        K[t, f] = 1
        for i, c in enumerate(piv):
            K[t, c] = -R[i, f] % PM
    return K


def trace_mod(K, act):
    """Trace of c -> apply(act, c) on the invariant row space of K."""
    B, piv = rref_mod(K)
    tr = 0
    for k in range(B.shape[0]):
        img = {}
        for i in np.nonzero(B[k])[0]:
            s, j = act[i]
            img[j] = (img.get(j, 0) + s * int(B[k, i])) % PM
        tr += img.get(piv[k], 0)
    tr %= PM
    return tr - PM if tr > PM // 2 else tr


def partitions(n, m=None):
    m = n if m is None else m
    if n == 0:
        yield ()
        return
    for k in range(min(n, m), 0, -1):
        for rest in partitions(n - k, k):
            yield (k,) + rest


def mn_char(lam, mu):
    """Murnaghan-Nakayama rule with beta-sets: the irreducible character lam of S_n at cycle type mu."""
    if not mu:
        return 1
    r, L = mu[0], len(lam)
    beta = [lam[i] + L - 1 - i for i in range(L)]
    total = 0
    for b in beta:
        if b - r >= 0 and b - r not in beta:
            sign = (-1) ** sum(1 for x in beta if b - r < x < b)
            nb = sorted((set(beta) - {b}) | {b - r}, reverse=True)
            total += sign * mn_char(tuple(x for x in (nb[i] - (L - 1 - i) for i in range(L)) if x > 0), mu[1:])
    return total


def perm_of_type(mu):
    p, start = list(range(6)), 0
    for length in mu:
        for k in range(length):
            p[start + k] = start + (k + 1) % length
        start += length
    return PERMS.index(tuple(p))


CLASSES = list(partitions(6))
size = {mu: 720 // math.prod(i ** mu.count(i) * math.factorial(mu.count(i)) for i in set(mu)) for mu in CLASSES}
table = {lam: {mu: mn_char(lam, mu) for mu in CLASSES} for lam in CLASSES}
orth = all(sum(size[mu] * table[a][mu] * table[b][mu] for mu in CLASSES) == (720 if a == b else 0)
           for a in CLASSES for b in CLASSES) and sum(size.values()) == 720

pts = []
while len(pts) < 160:
    z = [GQ(int(a), int(b)) for a, b in RNG.integers(-60, 61, size=(6, 2))]
    if len(set(z)) == 6:
        pts.append(z)
gen_pts = [gens_real(z) for z in pts]
gen_oct = [gens_real([OCT[p[q]] for q in range(6)]) for p in PERMS]
EXPECT = {0: {(6,): 2, (5, 1): 1, (4, 2): 4, (3, 2, 1): 2, (3, 1, 1, 1): 1, (2, 2, 2): 3, (2, 1, 1, 1, 1): 1},
          1: {(4, 2): 2, (4, 1, 1): 1, (3, 2, 1): 2, (3, 1, 1, 1): 2, (2, 2, 2): 1, (2, 1, 1, 1, 1): 1}}
found, ok12 = {}, orth
for odd in (0, 1):
    acts, n = (ACT_O, 315) if odd else (ACT_E, 130)
    E = np.array([[fr_mod(g[odd][k]) for k in range(n)] for g in gen_pts], dtype=np.int64)
    H = np.array([[fr_mod(g[odd][k]) for k in range(n)] for g in gen_oct], dtype=np.int64)
    Rel, Woct = kernel_mod(E), kernel_mod(H)
    chi = {mu: trace_mod(Woct, acts[perm_of_type(mu)]) - trace_mod(Rel, acts[perm_of_type(mu)]) for mu in CLASSES}
    mult = {lam: Fr(sum(size[mu] * chi[mu] * table[lam][mu] for mu in CLASSES), 720) for lam in CLASSES}
    found[odd] = (n - len(Rel), len(Woct) - len(Rel), {lam: int(m) for lam, m in mult.items() if m})
    ok12 &= all(m.denominator == 1 and m >= 0 for m in mult.values()) and found[odd][2] == EXPECT[odd]
ok12 &= found[0][:2] == (120, 105) and found[1][:2] == (105, 90)
check("C15.12", f"Eq. (56): even/odd generators span {found[0][0]}/{found[1][0]} dimensions; the combinations vanishing on all 720 "
      f"labelled octahedra form S6-modules of dimension {found[0][1]}/{found[1][1]} with the stated isotypic decompositions "
      "(Murnaghan-Nakayama characters, exact mod 2^31-1)", ok12)

summary("Part 15")
