"""Part 10: the six-point sum of squares, Eqs. (47)-(49) (tags C10.x). Independent of crosscheck/."""

import itertools
import time
from fractions import Fraction

import numpy as np
import sympy as sp

from common import RNG, check, massless, rel, spinors, summary

IDX = range(6)
ORD = [(0,) + p for p in itertools.permutations(range(1, 6))]
PIS = [(0, 2, 4, 1, 5, 3), (0, 4, 2, 5, 1, 3), (0, 2, 5, 3, 1, 4)]          # pi_1..pi_3 of Paper I, 0-based
PAIRS_X = [(s, tuple(s[k] for k in pi)) for s in ORD for pi in PIS]       # (sigma, sigma pi_i)
DUADS = list(itertools.combinations(IDX, 2))
MATCH = []
for p in itertools.permutations(IDX):
    M = frozenset(frozenset(p[2 * k:2 * k + 2]) for k in range(3))
    if M not in MATCH:
        MATCH.append(M)
MATCH = [[tuple(sorted(e)) for e in M] for M in MATCH]


def det(rows):
    if len(rows) == 1:
        return rows[0][0]
    return sum((-1) ** j * rows[0][j] * det([r[:j] + r[j + 1:] for r in rows[1:]]) for j in range(len(rows)))


def vpt(o, x, exact_int=False):
    """V(x) * PT_o(x) = V(x) / prod_k (x_{o_k} - x_{o_{k+1}})."""
    V = 1
    for i, j in DUADS:
        V *= x[i] - x[j]
    c = 1
    for k in range(6):
        c *= x[o[k]] - x[o[(k + 1) % 6]]
    if exact_int:
        q, rmd = divmod(V, c)
        assert rmd == 0
        return q
    return V / c if not isinstance(V, int) else Fraction(V, c)


def sides(z, w, rowfun=None, dfun=None, detf=det, exact_int=False):
    """(V(z)V(w) X(z,w) W', -3 sum T'^2 + sum Y'^2) for the complexified identity (49)."""
    rowfun = rowfun or (lambda q: [1, z[q], w[q], z[q] * w[q]])
    dfun = dfun or (lambda i, j: (z[i] - z[j]) * (w[i] - w[j]))
    uz = {o: vpt(o, z, exact_int) for o in ORD}
    uw = {o: vpt(o, w, exact_int) for o in ORD}
    lhs = sum(uw[a] * uz[b] for a, b in PAIRS_X)
    W = sum(dfun(*M[0]) * dfun(*M[1]) * dfun(*M[2]) for M in MATCH)
    rows = [rowfun(q) for q in IDX]
    br = {e: detf([rows[q] for q in IDX if q not in e]) for e in DUADS}
    B = lambda i, j: (-1) ** (i + j + 1) * br[(i, j)] if i < j else -((-1) ** (i + j + 1)) * br[(j, i)]
    T2 = Y2 = 0
    for M in MATCH:
        T2 += (B(*M[0]) * B(*M[1]) * B(*M[2])) ** 2
        for e in M:
            (a1, a2), (b1, b2) = [x for x in M if x != e]
            Y = B(a1, a2) * B(b1, b2) * (dfun(a1, b1) * dfun(a2, b2) - dfun(a1, b2) * dfun(a2, b1)) \
                - dfun(a1, a2) * dfun(b1, b2) * (B(a1, b1) * B(a2, b2) + B(a1, b2) * B(a2, b1))
            Y2 += Y * Y
    return lhs * W, T2, Y2


npdet = lambda r: np.linalg.det(np.array(r, complex))

# C10.1 polynomial form of |V|^2 X_h
z = list(RNG.normal(size=6) + 1j * RNG.normal(size=6))
PT = lambda o, x: 1 / np.prod([x[o[k]] - x[o[(k + 1) % 6]] for k in range(6)])
V = np.prod([z[i] - z[j] for i, j in DUADS])
Xh = sum(np.conj(PT(a, z)) * PT(b, z) for a, b in PAIRS_X)
check("C10.1", "|V|^2 X_h = sum conj(V PT_s) V PT_(s pi)", rel(abs(V) ** 2 * Xh, sum(np.conj(vpt(a, z)) * vpt(b, z) for a, b in PAIRS_X)))

# C10.2 complexification factor and (48) <-> (49) on the physical slice
zs, ws = sp.symbols("z w")
Lam = sp.Matrix([[1, 0, 0, 0], [0, sp.Rational(1, 2), sp.Rational(1, 2), 0], [0, 1 / (2 * sp.I), -1 / (2 * sp.I), 0], [0, 0, 0, 1]])
x_, y_ = (zs + ws) / 2, (zs - ws) / (2 * sp.I)
ok = sp.simplify(Lam.det() - 1 / (-2 * sp.I)) == 0 and sp.simplify(x_ ** 2 + y_ ** 2 - zs * ws) == 0 \
    and sp.simplify(Lam * sp.Matrix([1, zs, ws, zs * ws]) - sp.Matrix([1, x_, y_, zs * ws])) == sp.zeros(4, 1)
dev = 0
for _ in range(10):
    z = list(RNG.normal(size=6) + 1j * RNG.normal(size=6))
    w = [np.conj(q) for q in z]
    L28, T28, Y28 = sides(z, w, detf=npdet)
    L27, T27, Y27 = sides(z, w, rowfun=lambda q: [1, z[q].real, z[q].imag, abs(z[q]) ** 2],
                          dfun=lambda i, j: abs(z[i] - z[j]) ** 2, detf=npdet)
    dev = max(dev, rel(L27, L28), rel(192 * T27 + 16 * Y27, -3 * T28 + Y28), rel(L27, 192 * T27 + 16 * Y27))
check("C10.2", "det Lambda = (-2i)^-1, x^2+y^2 = zw; on w = conj z: LHS(48) = LHS(49), RHS(48) = RHS(49), and (48) holds", dev if ok else 1.0)

# C10.3 independent Moebius covariance, term by term
def sl2():
    g = RNG.normal(size=4) + 1j * RNG.normal(size=4)
    m = np.array([[g[0], g[1]], [g[2], g[3]]])
    return m / np.sqrt(np.linalg.det(m))


dev = 0
for _ in range(5):
    z = list(RNG.normal(size=6) + 1j * RNG.normal(size=6))
    w = list(RNG.normal(size=6) + 1j * RNG.normal(size=6))
    g, h = sl2(), sl2()
    mob = lambda m, x: (m[0, 0] * x + m[0, 1]) / (m[1, 0] * x + m[1, 1])
    zg, wh = [mob(g, x) for x in z], [mob(h, x) for x in w]
    fac = np.prod([(g[1, 0] * a + g[1, 1]) ** -4 * (h[1, 0] * b + h[1, 1]) ** -4 for a, b in zip(z, w)])
    a0, b0, c0 = sides(z, w, detf=npdet)
    a1, b1, c1 = sides(zg, wh, detf=npdet)
    dev = max(dev, rel(a1, fac * a0), rel(b1, fac * b0), rel(c1, fac * c0))
check("C10.3", "each of V(z)V(w)X W', sum T'^2, sum Y'^2 scales by prod (j_q j'_q)^-4 under independent SL2 maps", dev, tol=1e-8)

# C10.4 exact grid on the slice
t0 = time.time()
grids = [range(2 + 5 * k, 7 + 5 * k) for k in range(6)]
bad = 0
for z4, z5, z6, w4, w5, w6 in itertools.product(*grids):
    lhs, T2, Y2 = sides([0, 1, -1, z4, z5, z6], [0, 1, -1, w4, w5, w6], exact_int=True)
    bad += lhs != -3 * T2 + Y2
check("C10.4", f"exact identity (49) at all 15625 slice grid points ({time.time() - t0:.0f} s)", bad == 0)

# C10.5 exact random rational points, no gauge fixing
ok = True
for _ in range(5):
    z = [Fraction(int(RNG.integers(-40, 40)), int(RNG.integers(1, 7))) for _ in IDX]
    w = [Fraction(int(RNG.integers(-40, 40)), int(RNG.integers(1, 7))) for _ in IDX]
    if len(set(z)) < 6 or len(set(w)) < 6:
        continue
    lhs, T2, Y2 = sides(z, w)
    ok &= lhs == -3 * T2 + Y2
check("C10.5", "exact identity (49) at random rational (z, w) without gauge fixing", ok)

# C10.6 momentum form, Eq. (47), directly from momenta
dev = 0
for _ in range(10):
    mom = massless(4, incoming=2)
    sp_ = [spinors(p) for p in mom]
    ang = lambda i, j: sp_[i][0][0] * sp_[j][0][1] - sp_[i][0][1] * sp_[j][0][0]
    Ahat = {o: 1 / np.prod([ang(o[k], o[(k + 1) % 6]) for k in range(6)]) for o in ORD}
    XhA = sum(np.conj(Ahat[a]) * Ahat[b] for a, b in PAIRS_X)
    s = lambda i, j: abs(2 * (mom[i][0] * mom[j][0] - mom[i][1:] @ mom[j][1:]))
    _, T2, Y2 = sides([1., 2., 3., 4., 5., 6.], [1., 2., 3., 4., 5., 6.], rowfun=lambda q: list(mom[q]), dfun=s, detf=lambda r: np.linalg.det(np.array(r).T))
    # rows = momenta (det of the transpose = det of the columns); the dummy punctures only feed the unused LHS
    W = sum(s(*M[0]) * s(*M[1]) * s(*M[2]) for M in MATCH)
    prod_s = np.prod([s(i, j) for i, j in DUADS])
    dev = max(dev, abs(XhA.imag) / abs(XhA), rel(prod_s * XhA.real * W, 256 * (48 * T2 + Y2)))
check("C10.6", "Eq. (47): prod|s_ij| X_h(A-hat) W = 256 [48 sum T^2 + sum Y^2] from real momenta of both energy signs", dev, tol=1e-8)


# C10.0 The opening of Paper I's Sec. V C and the two sentences that relate the method to familiar ones (since 3 Dec.
# 2026), read from the source, and the claims they make: X_h is a sum of real interference terms of either sign; scans
# give X_h >= 0; the floor is reached on a circle and approached in the collinear limit (X_h/L -> 0); the factor of X_h in
# Eq. (47) is positive by construction; the finite-field sentence follows the finite check and the bootstrap sentence the
# semidefinite search, and the works they cite are what they say (titles in references.bib). Own random generator.
def opening_VC():
    import re
    from common import PAPER_DIR, paper_source
    text = re.sub(r"\s+", " ", paper_source())
    why = []
    head = "\\subsection{The certificate} "
    k = text.find(head)
    first = text[k + len(head):text.find("The six-point subleading term is a sum of squares.", k)] if k >= 0 else ""
    claims = ["positivity is usually manifest.",
              "It is a sum of interference terms between different orderings, which can have either sign.",
              "Scans over phase space give $X_h\\ge0$",
              "near the planar and collinear configurations, where the floor is reached or approached.",
              "We multiply $X_h$ by a factor that is positive by construction and write the product as a sum of squares of "
              "polynomials in the Mandelstam and parity-odd invariants.",
              "Such an identity is called a sum-of-squares certificate.",
              "it can be checked by expanding both sides, and how it was found plays no role in the proof.",
              "since their sum vanishes only where every square does."]
    if not re.match(r"[^.]*positivity is usually manifest\.", first) or any(c not in first for c in claims):
        why.append("Sec. V C does not open with the motivation as expected")
    # the factor of X_h in Eq. (47) is positive by construction: |s_ij| and W built from s_a = |s_{a1 a2}|
    if not all(s in text for s in ("$s_a=|s_{a_1a_2}|$", "let $W=\\sum_{M\\in\\mathfrak M}s_as_bs_e$",
                                   "&\\Big(\\prod_{1\\le i<j\\le6}|s_{ij}|\\Big)\\,X_h(\\hat A)\\,W")):
        why.append("the factor of X_h in Eq. (47) is not positive by construction")
    # the two sentences, their places and what the cited works are
    fin = re.search(r"found them equal at every point\. Multi-loop amplitude calculations rely on the same fact, that a "
                    r"function of bounded degree is fixed by finitely many exact values, when they reconstruct rational "
                    r"functions from evaluations over finite fields~\\cite\{([^}]*)\}\.", text)
    sdp = re.search(r"modulo the Gram relations among them\. The same convex optimization excludes spectra in the numerical "
                    r"conformal bootstrap~\\cite\{([^}]*)\} and bounds effective field theories by positivity~\\cite\{([^}]*)\}\.",
                    text)
    bib = (PAPER_DIR / "references.bib").read_text()
    title = {m.group(1): m.group(2) for m in re.finditer(r"^@\w+\{([^,]+),\n(?:.*\n)*?\s*title = \"\{(.*)\}\",", bib, re.M)}
    keys = lambda g: [x.strip() for x in g.split(",")]
    if not fin or "A polynomial of degree at most four in each of six variables that vanishes on a product" not in text \
            or not all("finite fields" in title.get(x, "") for x in keys(fin.group(1))):
        why.append("the finite-field sentence is missing, misplaced or cites other work")
    if not sdp or not all("Conformal Bootstrap" in title.get(x, "") for x in keys(sdp.group(1))) \
            or not any("Semidefinite" in title.get(x, "") for x in keys(sdp.group(1))) \
            or not all("Effective Field Theories" in title.get(x, "") for x in keys(sdp.group(2))):
        why.append("the bootstrap sentence is missing, misplaced or cites other work")
    # the claims about X_h
    rng = np.random.default_rng(20261204)
    pt = lambda o, x: 1 / np.prod([x[o[j]] - x[o[(j + 1) % 6]] for j in range(6)])
    xl = lambda x: (sum(np.conj(pt(a, x)) * pt(b, x) for a, b in PAIRS_X), sum(abs(pt(o, x)) ** 2 for o in ORD))
    signs, ok = set(), True
    for _ in range(20):
        x = list(rng.normal(size=6) + 1j * rng.normal(size=6))
        terms = [(np.conj(pt(a, x)) * pt(b, x)).real for a, b in PAIRS_X]
        signs |= {np.sign(t) for t in terms}
        X, L = xl(x)
        ok &= X.real > 0 and abs(X.imag) < 1e-10 * L
        circle = [np.exp(1j * t) for t in rng.uniform(0, 2 * np.pi, 6)]
        Xc, Lc = xl(circle)
        ok &= abs(Xc) < 1e-10 * Lc
        ratios = []
        for eps in (1e-2, 1e-3, 1e-4):
            y = x[:5] + [x[0] + eps * np.exp(1j * rng.uniform(0, 2 * np.pi))]
            Xe, Le = xl(y)
            ratios.append(Xe.real / Le)
        ok &= min(ratios) >= -1e-12 and ratios[0] > ratios[1] > ratios[2] and ratios[2] < 1e-3
    if not (ok and {-1.0, 1.0} <= signs):
        why.append("X_h does not behave as the paragraph says")
    return not why, "; ".join(why)


ok0, why0 = opening_VC()
check("C10.0", "Sec. V C opens with why a certificate (interference terms of either sign, floor reached or approached at planar "
      "and collinear points, positive factor in Eq. (47)); finite-field and bootstrap sentences in place with matching references"
      + (f"  [{why0}]" if why0 else ""), ok0)

summary("check_10_sos")
