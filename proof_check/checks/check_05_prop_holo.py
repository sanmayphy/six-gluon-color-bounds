"""Part 5: the holomorphic colour sum (Paper I Eq. (29)), its proof steps, planar events, the u/v split (tags C5.x).
C5.9a reads Paper I's definition of the superscript hol and the genus form of Eq. (29) from its source."""

import re
from fractions import Fraction

import numpy as np
import sympy as sp

from common import (C_N_matrix, O, PT, RNG, adjoint_generators, apply_colour_op, check, compose, cycles, dressed, hat,
                    inverse, paper_display, paper_source, random_punctures, rel, strip_layout, structure_constants, summary,
                    un_generators, unconj)

lam = lambda n, N: N ** n - N ** (n - 2)
Ns = sp.Symbol("N")
check("C5.0", "lambda_n = N lambda_(n-1) (SymPy)", sp.expand(lam(7, Ns) - Ns * lam(6, Ns)) == 0)

# ------------------------------------------------------------------------------- C5.1 numerically, many n and N
dev = 0
for n in range(3, 8):
    z = random_punctures(n)
    v = np.array([PT(s, z) for s in O(n)])
    for N in (2, 3, 5):
        C = C_N_matrix(n, N).astype(float)
        dev = max(dev, rel(v @ C @ v, lam(n, N) * (v @ v)))
check("C5.1", "sum PT C_N PT = lambda_n sum PT^2, n = 3..7, N = 2, 3, 5 (complex punctures)", dev)

# ------------------------------------------------------------------------------- exact, N symbolic: C5.1 and C5.9
ok = True
for n in range(4, 8):
    zq = {i + 1: Fraction(int(a), int(b)) for i, (a, b) in enumerate(zip(RNG.integers(-30, 30, n), RNG.integers(1, 9, n)))}
    while len(set(zq.values())) < n:
        zq = {i + 1: Fraction(int(RNG.integers(-50, 50)), int(RNG.integers(1, 9))) for i in range(n)}
    orders = O(n)
    pts = [PT(s, zq) for s in orders]
    hats = [hat(s) for s in orders]
    G = (n - 1) // 2
    H = [Fraction(0)] * (G + 1)
    for i, hs in enumerate(hats):
        for j, ht in enumerate(hats):
            H[(n - cycles(compose(hs, inverse(ht)))) // 2] += pts[i] * pts[j]
    Pi = sum(p * p for p in pts)
    ok &= H[0] == Pi and H[1] == -Pi and all(h == 0 for h in H[2:])
    lhs = sum(Ns ** (n - 2 * g) * sp.Rational(h.numerator, h.denominator) for g, h in enumerate(H))
    ok &= sp.expand(lhs - lam(n, Ns) * sp.Rational(Pi.numerator, Pi.denominator)) == 0
check("C5.9", "exact rationals, N symbolic: H0_hol = Pi, H1_hol = -Pi, H_(g>=2)_hol = 0, hence C5.1 for all N (n = 4..7)", ok)

# ------------------------------------------------------------------------------- C5.9a: Paper I's definition of the superscript hol, as printed
SRC = paper_source()
TXT = re.sub(r"\s+", " ", SRC)
DEF = "Let $H_g^{\\rm hol}$ be the genus forms of Eq.~\\eqref{eq:Hg} with $\\PT_\\sigma\\PT_\\tau$ in place of $\\overline{A_\\sigma}A_\\tau$."
MEANING = "The superscript stands for holomorphic: like the color sum in Eq.~\\eqref{eq:holo}, these forms contain no complex conjugation."


def holomorphic_forms(n, z):
    """H_g^hol of the definition: Eq. (9) with PT_sigma PT_tau in place of conj(A_sigma) A_tau, at complex z."""
    orders = O(n)
    pts = [PT(s_, z) for s_ in orders]
    hats = [hat(s_) for s_ in orders]
    H = [0j] * ((n - 1) // 2 + 1)
    for i, hs in enumerate(hats):
        for j, ht in enumerate(hats):
            H[(n - cycles(compose(hs, inverse(ht)))) // 2] += pts[i] * pts[j]
    return H, sum(p * p for p in pts)


def c59a():
    i = TXT.index("In the language of Sec.~\\ref{sec:expansion}, Eq.~\\eqref{eq:holo} constrains every genus at once. ")
    par = TXT[i:TXT.index("only by complex conjugation.", i)]
    ok = par.find(DEF) > 0 and par.find(MEANING) == par.find(DEF) + len(DEF) + 1
    ok &= TXT.index("^{\\rm hol}") == TXT.index(DEF) + len("Let $H_g")           # the first use of the superscript is its definition
    ok &= TXT.count("The superscript stands for holomorphic") == 1
    eq9, eq29 = paper_display("eq:Hg"), paper_display("eq:holo")
    ok &= "c(\\hat\\sigma\\hat\\tau^{-1})=n-2g}}\\overline{A_\\sigma}A_\\tau" in eq9 and "\\Gamma_k=\\sum_{g=0}^kH_g" in eq9 and "\\overline" not in eq29
    m = re.search(r"so comparing powers of \$N\$ gives \$(.*?)\$ and \$H_\{g\\ge(\d)\}\^\{\\rm hol\}=0\$\. Every unconjugated partial sum "
                  r"\$\\Gamma_k\^\{\\rm hol\}=\\sum_\{g=(\d)\}\^\{k\}H_g\^\{\\rm hol\}\$ with \$k\\ge(\d)\$ therefore vanishes", par)
    chain, g0, low, k0 = m.group(1).split("="), int(m.group(2)), int(m.group(3)), int(m.group(4))
    for n in (4, 5, 6):
        for _ in range(2):
            H, Pi = holomorphic_forms(n, random_punctures(n))
            def term(t):
                if t == "\\Pi_n":
                    return Pi
                mm = re.fullmatch(r"(-?)H_(\d)\^\{\\rm hol\}", t)
                return (-1 if mm.group(1) else 1) * H[int(mm.group(2))]
            vals = [term(t) for t in chain]
            ok &= len(vals) == 3 and all(abs(x - vals[0]) <= 1e-10 * abs(Pi) for x in vals) and abs(Pi) > 1e-12
            ok &= all(abs(H[g]) <= 1e-10 * abs(Pi) for g in range(g0, len(H)))
            ok &= all(abs(sum(H[low:k + 1])) <= 1e-10 * abs(Pi) for k in range(k0, len(H)))
    return ok


try:
    ok59a = c59a()
except (AssertionError, AttributeError, IndexError, KeyError, TypeError, ValueError):
    ok59a = False
check("C5.9a", "Paper I's definition of H_g^hol before its first use, the meaning of the superscript, and the genus form of Eq. (29) as printed: "
      "H_0^hol = -H_1^hol = Pi_n, H_(g>=2)^hol = 0, Gamma_k^hol = 0 for k >= 1 (complex z, n = 4, 5, 6)", ok59a)

# ------------------------------------------------------------------------------- C5.2 base case
P = sp.Symbol("P")
C3 = sp.Matrix([[Ns ** 3, Ns], [Ns, Ns ** 3]])
vec = sp.Matrix([P, -P])
C3num = C_N_matrix(3, 7)
check("C5.2", "n = 3: C_N = [[N^3, N], [N, N^3]], PT_(132) = -PT_(123), both sides 2(N^3 - N) P^2",
      bool(np.all(C3num == np.array([[343, 7], [7, 343]]))) and sp.expand((vec.T * C3 * vec)[0] - lam(3, Ns) * 2 * P ** 2) == 0)

# ------------------------------------------------------------------------------- proof steps with explicit generators
for N, n in ((2, 4), (2, 5), (3, 4)):
    T = un_generators(N); d = N * N
    TA = adjoint_generators(structure_constants(T))
    z = random_punctures(n)
    zp = {k: z[k] for k in range(1, n)}
    u = z[n]
    e = {j: 1 / (u - z[j]) for j in range(1, n)}
    Pn = dressed(T, n, {s: PT(s, z) for s in O(n)})
    Pp = dressed(T, n - 1, {s: PT(s, zp) for s in O(n - 1)})
    TjP = {j: [apply_colour_op(TA, c, j, Pp) for c in range(d)] for j in range(1, n)}
    br = lambda j, l: sum(unconj(TjP[j][c], TjP[l][c]) for c in range(d))
    rhs = sum(e[j] * e[l] * br(j, l) for j in range(1, n) for l in range(1, n))
    check("C5.3", f"U({N}) n={n}: <P_n,P_n> = sum_jl e_j e_l <T_j P', T_l P'>", rel(rhs, unconj(Pn, Pn)))
    # Pi_jl from the c_j[sigma] coefficients
    Pin = sum(PT(s, z) ** 2 for s in O(n))
    Pijl = {}
    for s in O(n):
        k = s.index(n)
        before, after = s[(k + 1) % n], s[k - 1]          # n immediately precedes `before`, follows `after`
        sp_ = tuple(x for x in s if x != n)
        cvec = {j: (1 if j == before else 0) - (1 if j == after else 0) for j in range(1, n)}
        for j in range(1, n):
            for l in range(1, n):
                Pijl[j, l] = Pijl.get((j, l), 0) + cvec[j] * cvec[l] * PT(sp_, zp) ** 2
    check("C5.4", f"U({N}) n={n}: Pi_n = sum_jl e_j e_l Pi_jl with c_j[sigma] = +1/-1/0",
          rel(sum(e[j] * e[l] * Pijl[j, l] for j in range(1, n) for l in range(1, n)), Pin))
    Pin1 = sum(PT(s, zp) ** 2 for s in O(n - 1))
    check("C5.5", f"U({N}) n={n}: <T_j P', T_j P'> = -2N <P', P'> for every j",
          max(rel(br(j, j), -2 * N * unconj(Pp, Pp)) for j in range(1, n)))
    check("C5.6", f"U({N}) n={n}: Pi_jj = 2 Pi_(n-1) for every j", max(rel(Pijl[j, j], 2 * Pin1) for j in range(1, n)))
    if n == 4 and N == 2:
        tab = {}
        for sg in [(1, 4, 2, 3), (1, 2, 4, 3), (1, 2, 3, 4)]:
            k = sg.index(4)
            tab[sg] = tuple((1 if sg[(k + 1) % 4] == j else 0) - (1 if sg[k - 1] == j else 0) for j in (1, 2, 3))
        check("C5.4a", "n=4, sigma minus 4 = (123): c-table rows (-1,1,0), (0,-1,1), (1,0,-1)",
              tab == {(1, 4, 2, 3): (-1, 1, 0), (1, 2, 4, 3): (0, -1, 1), (1, 2, 3, 4): (1, 0, -1)})
    # C5.7a Laurent form, separately for the colour and the planar piece (nonzero), and R_j = 0 for Phi
    js = range(1, n)
    lau = lambda Bm: sum(Bm(j, j) * e[j] ** 2 for j in js) + sum(
        2 * sum(Bm(j, l) / (z[j] - z[l]) for l in js if l != j) * e[j] for j in js)
    Bphi = lambda j, l: br(j, l) - (-1) ** n * lam(n, N) * Pijl[j, l]
    Rphi = [2 * sum(Bphi(j, l) / (z[j] - z[l]) for l in js if l != j) for j in js]
    Rcol = [2 * sum(br(j, l) / (z[j] - z[l]) for l in js if l != j) for j in js]
    check("C5.7a", f"U({N}) n={n}: <P,P> and Pi_n equal their Laurent forms sum B_jj e_j^2 + sum R_j e_j; R_j(Phi) = 0",
          max(rel(lau(br), unconj(Pn, Pn)), rel(lau(lambda j, l: Pijl[j, l]), Pin),
              max(abs(x) for x in Rphi) / max(abs(x) for x in Rcol)))
    DP = [br(j, j) - (-1) ** n * lam(n, N) * Pijl[j, j] for j in range(1, n)]
    check("C5.7", f"U({N}) n={n}: double-pole coefficients DP_j = -2N Phi_(n-1) = 0",
          max(abs(x) for x in DP) / abs(br(1, 1)))

# relabelling invariance of the two pieces, and their double poles at u -> z_j (C5.8 ingredients)
N, n = 3, 5
T = un_generators(N)
z = random_punctures(n)
PP = lambda zz: unconj(*(2 * [dressed(T, n, {s: PT(s, zz) for s in O(n)})]))
PI = lambda zz: sum(PT(s, zz) ** 2 for s in O(n))
perm = {1: 3, 2: 5, 3: 1, 4: 2, 5: 4}
zperm = {i: z[perm[i]] for i in z}
dev = max(rel(PP(zperm), PP(z)), rel(PI(zperm), PI(z)))
zs = dict(z); zs[5], zs[2] = z[2], z[5]                               # the transposition used in the proof
dev = max(dev, rel(PP(zs), PP(z)), rel(PI(zs), PI(z)))
# double pole of each piece at u -> z_2 is nonzero, and they cancel in Phi
eps = 1e-5
zc = dict(z); zc[5] = z[2] + eps
a, b = eps ** 2 * PP(zc), eps ** 2 * (-1) ** n * lam(n, N) * PI(zc)
check("C5.8", "relabelling invariance of <P,P> and Pi_n; their double poles at z_n -> z_j are equal and nonzero",
      dev < 1e-10 and abs(a) > 1e-3 and abs(a - b) / abs(a) < 1e-3)

# ------------------------------------------------------------------------------- C5.10a Moebius preserves circles
xw, yw = sp.symbols("x_w y_w", real=True)
al_, de_, b1, b2 = sp.symbols("alpha delta b1 b2", real=True)
w = xw + sp.I * yw
B = b1 + sp.I * b2
zinv = 1 / w
circ_z = de_ * zinv * sp.conjugate(zinv) + sp.re(sp.conjugate(B) * zinv) + al_
circ_w = al_ * w * sp.conjugate(w) + sp.re(B * w) + de_
ok = sp.simplify(sp.expand(circ_z * (xw**2 + yw**2)) - sp.expand(circ_w)) == 0
k = sp.symbols("k1:4")
zz_ = sp.Symbol("z")
Mmu = sp.Matrix([[k[1] - k[2], -k[0] * (k[1] - k[2])], [k[1] - k[0], -k[2] * (k[1] - k[0])]])
ok &= sp.expand(Mmu.det() - (k[1] - k[2]) * (k[1] - k[0]) * (k[0] - k[2])) == 0
c0, R = 0.4 + 0.7j, 1.3
k1, k2, k3 = [c0 + R * np.exp(1j * t) for t in (0.11, 1.9, 4.4)]
mu = lambda q: (q - k1) * (k2 - k3) / ((q - k3) * (k2 - k1))
pts = c0 + R * np.exp(1j * RNG.uniform(0, 2 * np.pi, 50))
ok &= max(abs(mu(q).imag) for q in pts) < 1e-12 and abs(mu(k1)) < 1e-15 and abs(mu(k2) - 1) < 1e-14
check("C5.10a", "inversion maps |z|-circle equations to circle equations (SymPy); det of mu; mu(K) real, mu(k1)=0, mu(k2)=1", ok)

# ------------------------------------------------------------------------------- planar events
N = 3
dev_real = dev_circ = 0
gen_dev = []
for n in range(4, 8):
    C = C_N_matrix(n, N).astype(float)
    r = lambda vv: (vv.conj() @ C @ vv).real / (N ** n * (vv.conj() @ vv).real)
    zr = random_punctures(n, complex_=False)
    dev_real = max(dev_real, abs(r(np.array([PT(s, zr) for s in O(n)])) - (1 - N ** -2)))
    c0, R = 0.4 + 0.7j, 1.3
    zc = {i + 1: c0 + R * np.exp(1j * t) for i, t in enumerate(RNG.uniform(0, 2 * np.pi, n))}
    k1, k2, k3 = [c0 + R * np.exp(1j * t) for t in (0.11, 1.9, 4.4)]
    mu = lambda w: (w - k1) * (k2 - k3) / ((w - k3) * (k2 - k1))
    zm = {i: mu(w) for i, w in zc.items()}
    dev_circ = max(dev_circ, max(abs(w.imag) for w in zm.values()) / max(abs(w) for w in zm.values()),
                   abs(r(np.array([PT(s, zc) for s in O(n)])) - (1 - N ** -2)),
                   abs(r(np.array([PT(s, zm) for s in O(n)])) - (1 - N ** -2)))
    zg = random_punctures(n)
    gen_dev.append(abs(r(np.array([PT(s, zg) for s in O(n)])) - (1 - N ** -2)))
check("C5.10", "r = 1 - 1/N^2 for real and for concyclic punctures (Moebius image real); not for generic ones (n = 4..7)",
      dev_real < 1e-12 and dev_circ < 1e-12 and min(gen_dev[2:]) > 1e-6)   # n = 4, 5: r = 8/9 for every PT vector

# ------------------------------------------------------------------------------- u/v split
dev = 0
for n in (6, 7):                                  # at n <= 5 both sides vanish identically
    C = C_N_matrix(n, N).astype(float)
    D = C / N ** n - (1 - N ** -2) * np.eye(C.shape[0])
    z = random_punctures(n)
    v = np.array([PT(s, z) for s in O(n)])
    uu, vv = v.real, v.imag
    scale = abs(D).max() * (uu @ uu + vv @ vv)
    dev = max(dev, abs(uu @ D @ uu - vv @ D @ vv) / scale, abs(uu @ D @ vv) / scale)
    r = (v.conj() @ C @ v).real / (N ** n * (v.conj() @ v).real)
    dev2 = abs((r - (1 - N ** -2)) - 2 * (uu @ D @ uu) / (uu @ uu + vv @ vv)) / abs(r - (1 - N ** -2))
    dev = max(dev, dev2)
check("C5.11", "u^T D u = v^T D v and u^T D v = 0 (n = 6, 7); C5.12: r - (1 - N^-2) = 2 u^T D u/(|u|^2+|v|^2)", dev)
check("C5.12", "deviation formula (same evaluation as C5.11)", dev)

summary("check_05_prop_holo")
