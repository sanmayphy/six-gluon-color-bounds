"""Part 8: no-common-adjacency structure, the Mangano-Parke form, Eq. (41), Pfaffian identity, five- and seven-point top genus (tags C8.x).
C8.2a reads Paper I's Eq. (40), the permutations before it and the sentence after it from its source."""

import itertools
import re
from collections import defaultdict
from fractions import Fraction

import numpy as np

from common import (C_N_matrix, O, PT, RNG, canonical, check, compose, cycles, hat, inverse, kk_matrix, paper_display, paper_source,
                    random_punctures, rel, reverse, strip_layout, summary)

o6 = O(6)
idx6 = {s: k for k, s in enumerate(o6)}
PIS = [(1, 3, 5, 2, 6, 4), (1, 5, 3, 6, 2, 4), (1, 3, 6, 4, 2, 5)]
adj = lambda s: {frozenset((s[k], s[(k + 1) % len(s)])) for k in range(len(s))}
act = lambda s, pi: canonical(tuple(s[p - 1] for p in pi))

# C8.1
ok = True
for s in o6:
    nc = [t for t in o6 if not (adj(t) & adj(s))]
    imgs = [act(s, pi) for pi in PIS]
    ok &= len(nc) == 6 and set(nc) == set(imgs) | {reverse(t) for t in imgs} and len(set(imgs)) == 3
    ok &= all(reverse(t) not in imgs for t in imgs)
    ok &= all(cycles(compose(hat(s), inverse(hat(t)))) == 2 for t in nc)
    for t in nc:
        rest = set(map(frozenset, itertools.combinations(range(1, 7), 2))) - adj(s) - adj(t)
        ok &= len(rest) == 3 and len(set().union(*rest)) == 6
# prism argument for sigma = (123456): Hamiltonian cycles of the 9-edge complement
E = set(map(frozenset, itertools.combinations(range(1, 7), 2))) - adj((1, 2, 3, 4, 5, 6))
ham = {frozenset(adj((1,) + p)) for p in itertools.permutations(range(2, 7)) if adj((1,) + p) <= E}
rungs = {frozenset(x) for x in ((1, 4), (2, 5), (3, 6))}
ok &= len(ham) == 3 and all(len(h & rungs) == 2 for h in ham)
check("C8.1", "6 orderings share no adjacent pair (3 cycles x 2 orientations = sigma pi_i and reverses); genus 2; "
      "leftover pairs form a perfect matching; prism has 3 Hamiltonian cycles, each with 2 rungs", ok)

# C8.2
z = random_punctures(6)
v = np.array([PT(s, z) for s in o6])
Xa = sum(np.conj(v[idx6[s]]) * v[idx6[act(s, pi)]] for s in o6 for pi in PIS)
Xb = 0.5 * sum(np.conj(v[idx6[s]]) * v[idx6[t]] for s in o6 for t in o6 if not (adj(t) & adj(s)))
check("C8.2", "X_h with the pi_i equals half the sum over all six no-common-adjacency orderings", rel(Xa, Xb))

# C8.2a: Paper I's Eq. (40), the pi_i before it, the sentence after it and the unconjugated analog, as printed
SRC = paper_source()
TXT = re.sub(r"\s+", " ", SRC)
FACTOR = r"\\overline\{\\PT_(?:\\sigma|\{\\sigma\\pi_i\})\}|\\PT_(?:\\sigma|\{\\sigma\\pi_i\})"


def printed_sum(formula, perms, v):
    """A printed sum over sigma in O_6 and i = 1..top of two Parke-Taylor factors, each conjugated or not; also its factors."""
    m = re.fullmatch(r"\\sum_\{\\sigma\\in\\mathcalO_6\}\\sum_\{i=1\}\^(?:(\d)|\{(\d)\})(.*)", formula)
    top, summand = int(m.group(1) or m.group(2)), m.group(3)
    factors = re.findall(FACTOR, summand)
    assert "".join(factors) == summand and len(factors) == 2, summand
    kinds = [(x.startswith("\\overline"), "\\pi_i" in x) for x in factors]
    total = 0
    for s_ in o6:
        for pi in perms[:top]:
            term = 1
            for conj, shifted in kinds:
                val = v[idx6[act(s_, pi)]] if shifted else v[idx6[s_]]
                term *= np.conj(val) if conj else val
            total += term
    return total, kinds


def c82a():
    m = re.search(r"\$\\pi_1=\((\d{6})\)\$, \$\\pi_2=\((\d{6})\)\$ and \$\\pi_3=\((\d{6})\)\$ acting on positions, \$\(\\sigma\\pi\)_k=\\sigma_\{\\pi_k\}\$; "
                  r"another cyclic form of \$\\sigma\$ gives the same (\w+) orderings, up to order and reversal\. We collect their interference in", TXT)
    perms = [tuple(int(c) for c in g) for g in m.groups()[:3]]
    # the clause (since 6 December 2026): every cyclic form w of sigma gives the same orderings w pi_i, up to order and reversal
    flip = lambda t: min(t, reverse(t))
    forms_of = lambda s_: [s_[r:] + s_[:r] for r in range(6)]
    clause = all(sorted(flip(canonical(tuple(w[p - 1] for p in pi))) for pi in perms) == sorted(flip(act(s_, pi)) for pi in perms)
                 for s_ in o6 for w in forms_of(s_))
    clause &= all(len({flip(act(s_, pi)) for pi in perms}) == {"three": 3}.get(m.group(4), 0) for s_ in o6)
    eq40 = paper_display("eq:Xh").replace("\\begin{equation}", "", 1)
    assert eq40.startswith("X_h=") and eq40.endswith("."), eq40
    i = SRC.index("\\label{eq:Xh}")
    after = re.sub(r"\s+", " ", SRC[SRC.index("\\end{equation}", i) + len("\\end{equation}"):][:300]).strip()
    # since 6 December 2026 the sentence names the display it drops the bar from (the old opening left a stretched first line)
    lab_x, analog = re.search(r"Without the complex conjugation, Eq\.~\\eqref\{(eq:\w+)\} becomes the unconjugated analog \$X=(.*?)\$\. By the "
                              r"Mangano-Parke form it equals \$\\Gamma_1\^\{\\rm hol\}/2\$, and it therefore vanishes by Eq\.~\\eqref\{eq:holo\}\.", TXT).groups()
    assert lab_x == "eq:Xh"
    analog = strip_layout(analog)
    ok = clause and perms == PIS and after.startswith("The subscript $h$ stands for Hermitian, since the first factor is complex conjugated. That there are exactly three is a small exercise")
    ok &= TXT.count("The subscript $h$") == 1 and TXT.count("stands for Hermitian") == 1
    canon = lambda t: re.sub(r"\^\{(\w)\}", r"^\1", t)                                         # X is Eq. (40) without the bar
    ok &= canon(analog) == canon(re.sub(r"\\overline\{(\\PT_(?:\\sigma|\{\\sigma\\pi_i\}))\}", r"\1", eq40[4:-1]))
    for _ in range(6):
        z = random_punctures(6)
        v = np.array([PT(s_, z) for s_ in o6])
        L = float((v.conj() @ v).real)
        Xh, kinds_h = printed_sum(eq40[4:-1], perms, v)
        X, kinds = printed_sum(analog, perms, v)
        ref = sum(np.conj(v[idx6[s_]]) * v[idx6[act(s_, pi)]] for s_ in o6 for pi in PIS)
        rot = sum(np.conj(v[idx6[s_]]) * v[idx6[canonical(tuple(w[p - 1] for p in pi))]]                     # each sigma in a random cyclic form
                  for s_ in o6 for w in [forms_of(s_)[int(RNG.integers(6))]] for pi in PIS)
        ok &= abs(rot - ref) <= 1e-10 * L
        ok &= kinds_h == [(True, False), (False, True)] and kinds == [(False, False), (False, True)]       # only the first factor of Eq. (40) is conjugated
        ok &= abs(Xh - ref) <= 1e-10 * L and abs(Xh.imag) <= 1e-10 * L and Xh.real >= 1e-6 * L and abs(X) <= 1e-10 * L
    return ok


try:
    ok82a = c82a()
except (AssertionError, AttributeError, IndexError, KeyError, TypeError, ValueError):
    ok82a = False
check("C8.2a", "Paper I's Eq. (40), its pi_i and the sentence after it, as printed: h stands for Hermitian, only the first factor is conjugated; "
      "X_h agrees with C8.2, is real and nonzero, while the printed unconjugated analog X vanishes (6 random configurations); every cyclic form of every "
      "sigma gives the same three orderings sigma pi_i up to order and reversal, and the same X_h", ok82a)

# C8.3
K, _ = kk_matrix(6)
K = np.array(K, dtype=np.int64)
gm = np.array([[cycles(compose(hat(s), inverse(hat(t)))) for t in o6] for s in o6])
MG = np.isin(gm, (6, 4)).astype(np.int64)
MX = np.zeros((120, 120), dtype=np.int64)
for s in o6:
    for pi in PIS:
        MX[idx6[s], idx6[act(s, pi)]] += 1
G = K.T @ (MG - 2 * MX) @ K
A = RNG.normal(size=120) + 1j * RNG.normal(size=120)
A -= A.mean()
gen = abs(np.conj(A) @ MG @ A - 2 * np.conj(A) @ MX @ A) / abs(np.conj(A) @ MG @ A)
KXK = K.T @ MX @ K
check("C8.3", "K^T (M_Gamma1 - 2 M_X) K = 0 exactly; K^T M_X K symmetric; M_Gamma1 - 2 M_X != 0; fails on zero-sum non-KK vectors",
      bool(np.all(G == 0)) and bool(np.all(KXK == KXK.T)) and bool(np.any(MG - 2 * MX)) and gen > 1e-3)

# C8.4
dev = 0
for N in (2, 3, 5):
    C = C_N_matrix(6, N).astype(float)
    for _ in range(20):
        z = random_punctures(6)
        v = np.array([PT(s, z) for s in o6])
        L = (v.conj() @ v).real
        Xh = (v.conj() @ MX @ v)
        r = (v.conj() @ C @ v).real / (N ** 6 * L)
        dev = max(dev, abs(Xh.imag) / abs(Xh), abs(r - (1 - N ** -2) * (1 + 2 * Xh.real / (N ** 2 * L))))
check("C8.4", "X_h real on PT vectors and r_MHV = (1 - N^-2)(1 + 2 X_h/(N^2 L)), N = 2, 3, 5", dev)

# C8.5 formal Pfaffian identity
pairs = list(itertools.combinations(range(1, 7), 2))
coef = defaultdict(int)
for s in o6:
    for pi in PIS:
        t = act(s, pi)
        sign, den = 1, set()
        for seq in (s, t):
            for k in range(6):
                a, b = seq[k], seq[(k + 1) % 6]
                sign *= 1 if a < b else -1
                den.add((min(a, b), max(a, b)))
        coef[tuple(sorted(set(pairs) - den))] += sign


def pfsign(M):
    perm = [x for e in M for x in e]
    return (-1) ** sum(perm[a] > perm[b] for a in range(6) for b in range(a + 1, 6))


check("C8.5", "V sum PT_s PT_(s pi) = 24 Pf(u) as a polynomial in formal u_ij (all 15 matchings, coefficient 24 sgn M)",
      len(coef) == 15 and all(coef[M] == 24 * pfsign(M) for M in coef))

# C8.6 bilinear identity at independent w, z and the span of one-entry neighbours at six points
dev = 0
for _ in range(10):
    w, z = random_punctures(6), random_punctures(6)
    pw = np.array([PT(s, w) for s in o6]); pz = np.array([PT(s, z) for s in o6])
    dev = max(dev, abs(pw @ (MG - 2 * MX) @ pz) / (np.abs(pw) @ (MG + 2 * MX) @ np.abs(pz)))
w = random_punctures(6)
vecs = [np.array([PT(s, w) for s in o6])]
for j in range(1, 7):
    for _ in range(6):
        zz = dict(w); zz[j] = complex(RNG.normal(), RNG.normal())
        vecs.append(np.array([PT(s, zz) for s in o6]))
sv = np.linalg.svd(np.array(vecs), compute_uv=False)
rk = int((sv > 1e-9 * sv[0]).sum())
check("C8.6", f"PT(w)^T (M_Gamma1 - 2 M_X) PT(z) = 0 for independent w, z; span of one-entry neighbours = {rk} < 24",
      dev < 1e-12 and rk == 15)

# C8.7 five points
o5 = O(5)
gm5 = np.array([[cycles(compose(hat(s), inverse(hat(t)))) for t in o5] for s in o5])
MH2 = (gm5 == 1).astype(np.int64)
dev = 0
for _ in range(20):
    w = random_punctures(5)
    z = dict(w); z[int(RNG.integers(1, 6))] = complex(RNG.normal(), RNG.normal())
    pw = np.array([PT(s, w) for s in o5]); pz = np.array([PT(s, z) for s in o5])
    dev = max(dev, abs(pw @ MH2 @ pz) / (np.abs(pw) @ MH2 @ np.abs(pz)))
w = {1: Fraction(0), 2: Fraction(1), 3: Fraction(3), 4: Fraction(7), 5: Fraction(12)}
vals = [Fraction(20), Fraction(-5), Fraction(1, 2)]
rows = []
for j in range(1, 6):
    for x in vals:
        z = dict(w); z[j] = x
        rows.append([PT(s, z) for s in o5])
# exact rank by Gaussian elimination over Q
M = [r[:] for r in rows]
rank, col = 0, 0
for col in range(len(o5)):
    piv = next((i for i in range(rank, len(M)) if M[i][col] != 0), None)
    if piv is None:
        continue
    M[rank], M[piv] = M[piv], M[rank]
    for i in range(len(M)):
        if i != rank and M[i][col] != 0:
            f = M[i][col] / M[rank][col]
            M[i] = [a - f * b for a, b in zip(M[i], M[rank])]
    rank += 1
K5, _ = kk_matrix(5)
K5 = np.array(K5, dtype=np.int64)
check("C8.7", f"n=5: H_2(w,z) = 0 for one-entry neighbours (Thm 5); exact rank of 15 neighbour PT vectors = {rank} = 6; "
      "K^T M_H2 K = 0", dev < 1e-12 and rank == 6 and bool(np.all(K5.T @ MH2 @ K5 == 0)))

# C8.8 seven points: the top-genus form vanishes on the KK subspace, exactly (Paper I, Sec. IV C; 20 November 2026)
o7 = O(7)
h7 = [hat(s) for s in o7]
i7 = [inverse(h) for h in h7]
gm7 = np.array([[cycles(compose(a, b)) for b in i7] for a in h7])
K7, _ = kk_matrix(7)
K7 = np.array(K7, dtype=np.int64)
top7 = K7.T @ (gm7 == 1).astype(np.int64) @ K7
ranks7 = [int(np.linalg.matrix_rank((K7.T @ (gm7 == c).astype(np.int64) @ K7).astype(float))) for c in (7, 5, 3)]
check("C8.8", f"n=7: K^T M_H3 K = 0 exactly (120 x 120 integer matrix, top genus c = 1); genera 0, 1, 2 have rank {ranks7} "
      "on the KK subspace", bool(np.all(top7 == 0)) and ranks7 == [120, 120, 120])

# ----------------------------------------------------------------------------------------------- the Schur proof (since 5 Dec. 2026)
K6 = np.array(kk_matrix(6)[0], dtype=object)
Kf = K6.astype(float)
cyc6 = np.array([[cycles(compose(hat(s), inverse(hat(t)))) for t in o6] for s in o6])
MG = ((cyc6 == 6) | (cyc6 == 4)).astype(int)
MXi = np.zeros((120, 120), dtype=int)
for s in o6:
    for pi in PIS:
        MXi[idx6[s], idx6[act(s, pi)]] += 1
G1 = lambda A: int(A @ MG @ A)
XH = lambda A: int(A @ MXi @ A)
Ln = lambda A: int(A @ A)
basis6 = kk_matrix(6)[1]
sgn = lambda w: (-1) ** sum(1 for i in range(len(w)) for j in range(i + 1, len(w)) if w[i] > w[j])
vvec = np.array(K6 @ np.ones(24, dtype=object), dtype=int)
avec = np.array(K6 @ np.array([sgn(b[1:5]) for b in basis6], dtype=object), dtype=int)


def expand(expr):
    """Trace words of a nested commutator: expr is a leg (int) or ('c', X, Y)."""
    if isinstance(expr, int):
        return {(expr,): 1}
    out = {}
    for wx, cx in expand(expr[1]).items():
        for wy, cy in expand(expr[2]).items():
            out[wx + wy] = out.get(wx + wy, 0) + cx * cy
            out[wy + wx] = out.get(wy + wx, 0) - cx * cy
    return out


def snowflake(i, j):
    """Tr([[T_i', T_i''], [T_i, T_j]] [T_j', T_j'']) of Paper I's Eq. (20), as a vector over O_6."""
    ip, ipp = {1: (2, 3), 2: (3, 1), 3: (1, 2)}[i]
    jp, jpp = {4: (5, 6), 5: (6, 4), 6: (4, 5)}[j]
    A = np.zeros(120, dtype=int)
    for wp, cp in expand(("c", ("c", ip, ipp), ("c", i, j))).items():
        for wq, cq in expand(("c", jp, jpp)).items():
            A[idx6[canonical(wp + wq)]] += cp * cq
    return A


snow = {(i, j): snowflake(i, j) for i in (1, 2, 3) for j in (4, 5, 6)}
uvec = sum(snow.values())
Svec = snow[(1, 4)]

# C8.9: the structure of Step 2 (exact eigenspaces of the pencil, X_h = Gamma_1/2 on each, the four vectors)
import sympy as sp
Bm = sp.Matrix(K6.T @ K6)
Gm = sp.Matrix(K6.T @ MG @ K6)
Xm = sp.Matrix(K6.T @ MXi @ K6)
Xs = (Xm + Xm.T) / 2
spaces, ok = {}, True
for lam, mult in ((sp.Rational(12, 7), 9), (sp.Integer(4), 5), (sp.Integer(-4), 10)):
    ns = (Gm - lam * Bm).nullspace()
    spaces[lam] = sp.Matrix.hstack(*ns)
    ok &= len(ns) == mult and (Xs * spaces[lam] - (lam / 2) * Bm * spaces[lam]).is_zero_matrix
ok &= Xm == Xm.T and sum(s.shape[1] for s in spaces.values()) == 24
ddm = [idx6[b] for b in basis6]
coef = lambda A: sp.Matrix([int(x) for x in np.array(A)[ddm]])          # DDM coordinates: A = K A_DDM
in_space = lambda A, lam: sp.Matrix.hstack(spaces[lam], coef(A)).rank() == spaces[lam].shape[1]
ok &= in_space(vvec, sp.Rational(12, 7)) and in_space(avec, sp.Integer(-4)) and in_space(uvec, sp.Integer(4))
ok &= all(np.array_equal(Kf @ np.array(coef(A), dtype=float).ravel(), A) for A in (vvec, avec, uvec, Svec))
# the (2^3) component of S: project with the B-orthogonal projector onto the lambda = 4 eigenspace
W = spaces[sp.Integer(4)]
S_ddm = coef(Svec)
proj = W * (W.T * Bm * W).inv() * W.T * Bm * S_ddm
ok &= bool((proj.T * Bm * proj)[0] > 0)
check("C8.9", "Schur structure on the KK subspace: pencil eigenvalues 12/7, 4, -4 with multiplicities 9, 5, 10; K^T M_X K symmetric and equal to "
      "(1/2) K^T M_Gamma1 K on each eigenspace; v, a, u in one eigenspace each; S has a nonzero (2^3) component (exact)", ok)

# C8.10: the numbers of Statement st:mp-schur, from the entries
inv = [{pi[m]: m + 1 for m in range(6)} for pi in PIS]
vq = {q: (-1) ** (6 - q) * comb for q, comb in zip(range(2, 7), (1, 4, 6, 4, 1))}
ok = all(vvec[idx6[s]] == vq[s.index(6) + 1] for s in o6)
table = [tuple(inv[i][q] for i in range(3)) for q in range(2, 7)]
ok &= table == [(4, 5, 5), (2, 3, 2), (6, 6, 4), (3, 2, 6), (5, 4, 3)]
inner = [sum(vq[x] for x in row) for row in table]
ok &= inner == [-2, -2, 8, -2, -2] and 24 * sum(vq[q] * s_ for q, s_ in zip(range(2, 7), inner)) == XH(vvec) == 1440
ok &= Ln(vvec) == 1680 and G1(vvec) == 2880 and 7 * G1(vvec) == 12 * Ln(vvec)
cq = {2: 1, 3: 0, 4: 2, 5: 0, 6: 1}
P = {2: (6, 5, 4, 3), 3: (2, 6, 5, 4), 4: (2, 3, 6, 5), 5: (2, 3, 4, 6), 6: (2, 3, 4, 5)}
for s in o6:
    q = s.index(6) + 1
    word = tuple(s[m - 1] for m in P[q])
    ok &= avec[idx6[s]] == cq[q] * sgn(word)
pairs_, lists_, terms = [], [], []
for q in (2, 4, 6):
    for i in range(3):
        qq = inv[i][q]
        if cq[qq]:
            new = tuple(PIS[i][m - 1] for m in P[qq])
            pairs_.append((q, i + 1)); lists_.append(new)
            terms.append(cq[q] * cq[qq] * sgn([P[q].index(x) for x in new]))
ok &= pairs_ == [(2, 1), (4, 1), (4, 2), (4, 3), (6, 2)] and lists_ == [(3, 5, 4, 6), (3, 5, 2, 6), (5, 3, 6, 2), (3, 6, 5, 2), (5, 3, 4, 2)]
ok &= terms == [-2, -2, -2, -4, -2] and 24 * sum(terms) == XH(avec) == -288 and Ln(avec) == 144 and G1(avec) == -576
# Gaussian binomials at q = -1 from the shuffles: slots of the letters of beta^R among the four, crossings = pairs (beta^R letter, alpha letter after it)
gb = [sum((-1) ** sum(1 for b in pos for a_ in range(4) if a_ not in pos and a_ > b) for pos in itertools.combinations(range(4), k)) for k in range(5)]
ok &= gb == [1, 0, 2, 0, 1]
ok &= XH(Svec) == 0 and G1(Svec) == 0 and Ln(Svec) == 16 and int(Svec @ uvec) == 24
ok &= sorted(int(snow[(1, 4)] @ D) for D in snow.values()) == [0, 0, 0, 0, 2, 2, 2, 2, 16]
ok &= (XH(uvec), G1(uvec), Ln(uvec)) == (432, 864, 216)
ok &= all(XH(h) == 0 and G1(h) == 0 for h in (np.array(K6[:, k], dtype=int) for k in range(24)))
check("C8.10", "Statement st:mp-schur from the entries: v_q = 1,-4,6,-4,1, the positions pi_i^-1(q), inner sums, X_h(v) = 1440 = Gamma_1(v)/2; "
      "a_sigma = c_q sgn(alpha beta^R), Gaussian binomials 1,0,2,0,1, L(a) = 144, five odd pairs, X_h(a) = -288 = Gamma_1(a)/2; snowflake S: "
      "X_h = Gamma_1 = 0, S.u = 24; u: 432, 864, 216; every half-ladder: X_h = Gamma_1 = 0 (exact)", ok)

# C8.11: Paper I's Sec. V A and App. E as printed
problems = []
appE = TXT[TXT.index("\\section{The Mangano-Parke form from Schur's lemma}"):TXT.index("\\section{Real solutions of the scattering equations}")]
secVA = TXT[TXT.index("\\subsection{Reduction to one interference term}"):TXT.index("The Mangano-Parke form is less trivial")]
for claim in ("The representations of Sec.~\\ref{sec:kkderivation} prove it with three numbers.",
              "A relabeling of the gluons permutes the orderings and maps two orderings that share no adjacent pair to two others with the same property, so it leaves both forms unchanged.",
              "On KK vectors $A_{\\rho^R}=A_\\rho$ at six points, so both forms are Hermitian there.",
              "each once (Table~\\ref{tab:spectra}), and by Schur's lemma the form $\\Gamma_1-2X_h$ is a multiple of $L$ on each of them.",
              "the sum $v$ of the half-ladders of Sec.~\\ref{sec:kkderivation}, which belongs to $(4,2)$;",
              "the half-ladders antisymmetrized in the gluons $2,\\dots,5$, which belong to $(3,1^3)$ because their SU(2) function $\\mathcal E$ vanishes;",
              "and a single cubic diagram, which has a component in $(2^3)$. On a single diagram both forms vanish. For $\\Gamma_1$ this is Eq.~\\eqref{eq:onediagram}.",
              "vanishes identically (App.~\\ref{app:schur})."):
    if claim not in secVA:
        problems.append(("Sec. V A", claim[:50]))
disp = lambda lab: strip_layout(paper_display(lab).split("\\begin{equation}", 1)[-1])
if ("\\mathcalQ(A)=\\sum_{R\\in\\{(4,2),(2^3),(3,1^3)\\}}" not in disp("eq:schurQ")      # Q -> \mathcal Q, lambda -> R (7 Dec 2026)
        or "q_R\\,L(A_R)".replace("\\,", "") not in disp("eq:schurQ")):
    problems.append("(E1)")
e2 = re.findall(r"\((\d),(\d),(\d)\)", disp("eq:positions"))
if [tuple(map(int, x)) for x in e2] != table:
    problems.append("(E2)")
e3 = disp("eq:Xhv")
if "1\\cdot(-2)+(-4)(-2)+6\\cdot8" not in e3 or "+(-4)(-2)+1\\cdot(-2)" not in e3 or "=1440=\\tfrac12\\Gamma_1(v)" not in e3:
    problems.append("(E3)")
if "c_q=1,0,2,0,1" not in disp("eq:aentries") or "a_\\sigma=c_q{\\rmsgn}(\\alpha\\beta^R)" not in disp("eq:aentries"):
    problems.append("(E4)")
if "X_h(a)=-24(2+2+2+4+2)=-288=\\tfrac12\\Gamma_1(a)" not in disp("eq:Xha"):
    problems.append("(E5)")
for claim in ("$\\Gamma_1(v)=\\frac{12}{7}L(v)=2880$", "that is $1,-4,6,-4,1$ for $q=2,\\dots,6$", "Each position occurs for $4!=24$ orderings",
              "For $k=2$ the six shuffles have 0, 1, 2, 2, 3 and 4 crossings, and the signs add up to 2.", "In particular $L(a)=24\\,(1+4+1)=144$.",
              "$P_2=(6,5,4,3)$, $P_4=(2,3,6,5)$ and $P_6=(2,3,4,5)$", "$(q,i)=(2,1)$, $(4,1)$, $(4,2)$, $(4,3)$ and $(6,2)$",
              "$\\pi_i(P_{q'})=(3,5,4,6)$, $(3,5,2,6)$, $(5,3,6,2)$, $(3,6,5,2)$ and $(5,3,4,2)$", "so $\\sum_{\\sigma\\in\\mathcal O_6}S_\\sigma u_\\sigma=24$",
              "$X_h=1440$, $-288$, $0$ and $432$, and $\\Gamma_1=2880$, $-576$, $0$ and $864$.",
              "the $24\\times24$ integer matrix $K^T(M_{\\Gamma_1}-2M_X)K$ vanishes. We evaluated it in exact integer arithmetic, and it vanishes identically."):
    if claim not in appE:
        problems.append(("App. E", claim[:50]))
check("C8.11", "Paper I's Sec. V A and App. E as printed: the Schur argument and its three vectors, Eqs. (E1)-(E5), the numbers of the sentences, "
      "the cross-check", not problems)
for p_ in problems:
    print("   ", p_)

summary("check_08_mangano_parke")
