"""Part 16: the structure of the six-point bounds, Paper I Sec. VI E (since 5 December 2026), tags C16.x.

C16.1 Eq. (57): X_h/L = (6/7) alpha + 2 beta - 2 gamma for the weights of a KK vector in (4,2), (2^3), (3,1^3), and the two bounds as
      linear inequalities among the weights.
C16.2 Eq. (58): |E|^2 = 3L + (3/2) X_h from Eq. (16) and the Mangano-Parke form, so 3L <= |E|^2 <= (33/8) L, and 33/8 = 3 * 11/8.
C16.3 the octahedral weights (105, 101, 50)/256 and X_h/L = 192/256 = 3/4, in exact arithmetic over Q(i).
C16.4 symmetric criticality: the deformations of the octahedron that are not Lorentz transformations carry two copies of the
      three-dimensional representation of its rotations with trace -1 for 90 degrees, without invariant vectors; parity separates the
      shears (even) from the bendings (odd); the gradient of X_h/L vanishes.
C16.5 the Hessian of X_h/L at the octahedron with respect to the angles, in exact arithmetic: characteristic polynomial
      x^6 (x + 165/64)^3 (x + 75/32)^3, -165/64 on the shears, -75/32 on the bendings, 0 on rotations and boosts.
C16.6 Eq. (59): the radiation pattern of gluon 6 off the other five, with explicit U(2) and U(3) generators, as printed.
C16.7 no induction in the number of gluons: the subleading five-point form vanishes on every unit vector and is indefinite; on general
      vectors Gamma_1/L is negative for every sampled configuration and above 3/2 for about one in twenty.
C16.8 Eq. (60) on the octahedral family, as printed, and the facts that fix its form (modes, collinear limit, conjugation, concyclic zero,
      cos(theta) as a parity-odd invariant, the m = +-1 value 3/4).
C16.9 the text of Sec. VI E as printed.
C16.10 Eq. (61): the pair coefficients of the two five-point forms at the square pyramid, exact over Q(i) (apex 0, neighbours b = -3,
      opposite -2b; planar 7/8, 17/16, 1/2), from the colour correlators with U(2) and U(3) generators, the path counting, the eight symmetries
      of the square, the collinear row sums, the modes and b = -3 from 3/4; as printed (since 5 December 2026).
C16.11 Eq. (62): the tilted-axis family; u^3 V PT_sigma of degree <= 6 (symbolic), u^6|V|^2 X_h and u^6|V|^2 L by exact evaluation at 13 rational
      u, held-out points, the ratio in cos t, floor and ceiling; as printed.
C16.12 the Hessian from the two families: every single-gluon unit displacement has squared components 1/4 on rotations, boosts, shears and
      bendings and exact second derivative -315/256; the tilt has squared length 2 (1 rotation, 1 shear) and second derivative -165/64; the
      expansions of Eqs. (60) and (62); the Hessian annihilates rotations and boosts; as printed.
"""

import itertools
import re
from fractions import Fraction as Fr

import numpy as np
import sympy as sp

from common import (C_N_matrix, O, PT, RNG, adjoint_generators, apply_colour_op, canonical, check, compose, cycles, hat, inverse,
                    kk_matrix, paper_display, paper_source, strip_layout, structure_constants, summary, trace_tensor, un_generators)

O5, O6 = O(5), O(6)
IDX6 = {s: k for k, s in enumerate(O6)}
PIS = [(1, 3, 5, 2, 6, 4), (1, 5, 3, 6, 2, 4), (1, 3, 6, 4, 2, 5)]
PART = np.array([[IDX6[canonical(tuple(s[p - 1] for p in pi))] for pi in PIS] for s in O6])
CYC = np.array([[cycles(compose(hat(s), inverse(hat(t)))) for t in O6] for s in O6])
MG = ((CYC == 6) | (CYC == 4)).astype(float)
K6, BASIS = kk_matrix(6)
K6 = np.array(K6, dtype=float)
DDM = [IDX6[b] for b in BASIS]
TEXT = re.sub(r"\s+", " ", paper_source())
SEC = TEXT[TEXT.index("\\subsection{The structure of the bounds}"):TEXT.index("\\subsection{Consequences for event generation}")]


def pt6(z):
    return np.array([1 / np.prod([z[s[k] - 1] - z[s[(k + 1) % 6] - 1] for k in range(6)]) for s in O6])


def xh(p):
    return float(np.sum(np.conj(p)[:, None] * p[PART]).real)


def disp(label):
    return strip_layout(paper_display(label).split("\\begin{equation}", 1)[-1])


# irreducible components of the KK space: the pencil of Gamma_1 (eigenvalues 12/7, 4, -4)
from scipy.linalg import eigh
Bm, Gm = K6.T @ K6, K6.T @ MG @ K6
wv, V = eigh(Gm, Bm)
IRR = {"(4,2)": np.isclose(wv, 12 / 7), "(2^3)": np.isclose(wv, 4), "(3,1^3)": np.isclose(wv, -4)}


def weights(p):
    y = V.T @ Bm @ p[DDM]
    L = np.vdot(p, p).real
    return [float(np.sum(np.abs(y[m]) ** 2) / L) for m in IRR.values()]


# ---------------------------------------------------------------------------------------------------- C16.1
m57 = re.fullmatch(r"\\frac\{X_h\}\{L\}=\\frac(\d)(\d)\\alpha\+(\d)\\beta-(\d)\\gamma\.?", disp("eq:weights"))
ok = bool(m57) and [int(x) for x in m57.groups()] == [6, 7, 2, 2]
dev = 0.0
for _ in range(300):
    z = RNG.normal(size=6) + 1j * RNG.normal(size=6)
    p = pt6(z)
    a, b, c = weights(p)
    dev = max(dev, abs(a + b + c - 1), abs(xh(p) / np.vdot(p, p).real - (6 / 7 * a + 2 * b - 2 * c)))
ineq = re.search(r"linear inequalities among the weights, \$(\d+)\\gamma\\le(\d+)\\alpha\+(\d+)\\beta\$ and \$(\d+)\\gamma\\ge(\d+)\\alpha\+(\d+)\\beta\$", SEC)
al, be = sp.symbols("alpha beta")
ga = 1 - al - be
X = sp.Rational(6, 7) * al + 2 * be - 2 * ga
if ineq:
    f1 = [int(x) for x in ineq.groups()]
    ok &= sp.simplify((f1[1] * al + f1[2] * be - f1[0] * ga) - sp.Rational(7, 2) * X) == 0          # floor: X >= 0
    ok &= sp.simplify((f1[3] * ga - f1[4] * al - f1[5] * be) - 28 * (sp.Rational(3, 4) - X)) == 0       # ceiling: X <= 3/4
else:
    ok = False
check("C16.1", f"Eq. (57) X_h/L = (6/7)alpha + 2beta - 2gamma on 300 random Parke-Taylor vectors (weights sum to 1), and the floor and "
      f"ceiling as 7gamma <= 3alpha + 7beta and 77gamma >= 3alpha + 35beta, as printed", ok and dev < 1e-9)

# ---------------------------------------------------------------------------------------------------- C16.2
C2 = np.array(C_N_matrix(6, 2), dtype=float)
m58 = re.fullmatch(r"3L\\le\|\\mathcalE\|\^2\\le\\tfrac\{(\d+)\}\{(\d)\}L\.?", disp("eq:su2band"))
rel58 = re.search(r"By Eq\.~\\eqref\{eq:su2\}, \$\|\\mathcal E\|\^2=3L\+\\frac32X_h\$, so the two bounds also read", SEC)
ok = bool(m58) and Fr(int(m58.group(1)), int(m58.group(2))) == Fr(33, 8) == 3 + Fr(3, 2) * Fr(3, 4) and bool(rel58)
ok &= ("The SU(2) color sum $2^4|\\mathcal E|^2$ of a six-gluon MHV amplitude thus lies between its baseline value $2^4\\cdot3L$ and "
       "$11/8$ times this value" in SEC and Fr(33, 8) / 3 == Fr(11, 8))   # 2^(n-2)|E|^2 at n = 6, Sec. III B (since 7 Dec 2026)
dev = 0.0
for _ in range(100):
    p = pt6(RNG.normal(size=6) + 1j * RNG.normal(size=6))
    L = np.vdot(p, p).real
    E2 = np.vdot(p, C2 @ p).real / 2 ** 4                            # SU(2) colour sum 2^(n-2)|E|^2 = A^dagger C_2 A
    dev = max(dev, abs(E2 - (3 * L + 1.5 * xh(p))) / L)
    ok &= 3 * L - 1e-9 * L <= E2 <= 33 / 8 * L + 1e-9 * L
check("C16.2", "Eq. (58): |E|^2 = A^dagger C_2 A/16 = 3L + (3/2)X_h on 100 Parke-Taylor vectors, inside [3L, (33/8)L]; 33/8 = 3 + (3/2)(3/4) "
      "and 11/8 of the baseline value 2^4 3L of the SU(2) color sum 2^4 |E|^2, as printed", ok and dev < 1e-9)

# ---------------------------------------------------------------------------------------------------- C16.3
mu = lambda w: (w + 2) / (w + 3)
zoct = [mu(sp.Integer(0)), sp.Integer(1), mu(sp.Integer(1)), mu(sp.Integer(-1)), mu(sp.I), mu(-sp.I)]   # mu(infinity) = 1


def pt_exact(z):
    out = []
    for s in O6:
        v = sp.Integer(1)
        for k in range(6):
            v = v / (z[s[k] - 1] - z[s[(k + 1) % 6] - 1])
        out.append(sp.nsimplify(sp.expand(v)))
    return out


p_ex = pt_exact(zoct)
Be = sp.Matrix(np.array(kk_matrix(6)[0], dtype=object).T @ np.array(kk_matrix(6)[0], dtype=object))
Ge = sp.Matrix(np.array(kk_matrix(6)[0], dtype=object).T @ MG.astype(int).astype(object) @ np.array(kk_matrix(6)[0], dtype=object))
a_dd = sp.Matrix([p_ex[i] for i in DDM])
L_ex = sp.nsimplify(sp.expand(sum(sp.expand(x * sp.conjugate(x)) for x in p_ex)))
ws = []
for lam in (sp.Rational(12, 7), sp.Integer(4), sp.Integer(-4)):
    W = sp.Matrix.hstack(*(Ge - lam * Be).nullspace())
    Pr = W * (W.T * Be * W).inv() * W.T * Be
    y = Pr * a_dd
    ws.append(sp.nsimplify(sp.expand((y.H * Be * y)[0]) / L_ex))
X_ex = sp.nsimplify(sp.expand(sum(sp.conjugate(p_ex[i]) * p_ex[j] for i in range(120) for j in PART[i]) / L_ex))
ok = ws == [sp.Rational(105, 256), sp.Rational(101, 256), sp.Rational(50, 256)] and X_ex == sp.Rational(3, 4)
ok &= sp.Rational(6, 7) * ws[0] + 2 * ws[1] - 2 * ws[2] == sp.Rational(192, 256)
ok &= "exact arithmetic gives $(\\alpha,\\beta,\\gamma)=(105,101,50)/256$, and Eq.~\\eqref{eq:weights} gives $X_h/L=192/256=\\frac34$" in SEC
check("C16.3", f"octahedron mu(0, inf, 1, -1, i, -i), exact over Q(i): weights {ws} and X_h/L = {X_ex} = 192/256, as printed", ok)

# ---------------------------------------------------------------------------------------------------- C16.4 and C16.5
EYE = np.eye(3, dtype=int)
VERTS = [EYE[0], -EYE[0], EYE[1], -EYE[1], EYE[2], -EYE[2]]
ROTS = [M for M in (np.array([[s[i] * (perm[i] == j) for j in range(3)] for i in range(3)]) for perm in itertools.permutations(range(3))
                    for s in itertools.product((1, -1), repeat=3)) if round(np.linalg.det(M)) == 1]
FRAME = [[EYE[(k + 1) % 3], EYE[(k + 2) % 3]] for k in (0, 0, 1, 1, 2, 2)]          # orthonormal tangent vectors at each vertex


def vertex_of(v):
    return [k for k, w in enumerate(VERTS) if np.array_equal(w, v)][0]


def act(M):
    """12 x 12 matrix of the rotation M on displacements (two tangent coordinates per vertex)."""
    R = np.zeros((12, 12))
    for i, v in enumerate(VERTS):
        j = vertex_of(M @ v)
        R[2 * j:2 * j + 2, 2 * i:2 * i + 2] = np.array(FRAME[j]) @ M @ np.array(FRAME[i]).T
    return R


def field(vectors):
    """A displacement field (one 3-vector per vertex) in the tangent coordinates."""
    return np.concatenate([np.array(FRAME[i]) @ d for i, d in enumerate(vectors)])


x_, y_, z_ = EYE
LOR = [field([np.cross(w, v) for v in VERTS]) for w in EYE] + [field([w - np.dot(w, v) * v for v in VERTS]) for w in EYE]
SHEAR = field([y_, -y_, x_, -x_, 0 * x_, 0 * x_])
BEND = field([z_, z_, -z_, -z_, 0 * x_, 0 * x_])
Lq = np.linalg.qr(np.array(LOR, dtype=float).T)[0]
Pc = np.eye(12) - Lq @ Lq.T


def cls(M):
    t = int(np.trace(M))
    if t == 3:
        return "e"
    if t == 0:
        return "C3"
    if t == 1:
        return "C4"
    return "C2(vertex)" if np.array_equal(np.abs(M), EYE) else "C2(edge)"


chars = {}
for M in ROTS:
    chars.setdefault(cls(M), set()).add(round(float(np.trace(Pc @ act(M) @ Pc)), 9))
PAR = np.zeros((12, 12))
for i, v in enumerate(VERTS):
    j = vertex_of(-v)
    PAR[2 * j:2 * j + 2, 2 * i:2 * i + 2] = np.array(FRAME[j]) @ (-np.eye(3)) @ np.array(FRAME[i]).T
ok = len(ROTS) == 24 and chars == {"e": {6.0}, "C2(vertex)": {-2.0}, "C3": {0.0}, "C4": {-2.0}, "C2(edge)": {2.0}}
ok &= np.allclose(PAR @ SHEAR, SHEAR) and np.allclose(PAR @ BEND, -BEND) and np.allclose(Lq.T @ SHEAR, 0) and np.allclose(Lq.T @ BEND, 0)
ok &= all(np.linalg.matrix_rank(np.array([act(M) @ f for M in ROTS]), 1e-9) == 3 for f in (SHEAR, BEND))
ok &= abs(sum(np.trace(Pc @ act(M) @ Pc) for M in ROTS)) < 1e-9                       # no invariant vector (trivial multiplicity 0)
ok &= ("The shears and the bendings each carry the three-dimensional representation of these rotations in which a rotation by $90^\\circ$ has "
       "trace $-1$, and neither contains an invariant direction." in SEC)


# exact second derivatives: the octahedron rotated by a rational rotation, so that every celestial coordinate is a Gaussian rational
class G:
    """Gaussian rational a + b i."""
    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a, self.b = Fr(a), Fr(b)

    def __add__(s, o):
        o = o if isinstance(o, G) else G(o)
        return G(s.a + o.a, s.b + o.b)

    __radd__ = __add__

    def __sub__(s, o):
        o = o if isinstance(o, G) else G(o)
        return G(s.a - o.a, s.b - o.b)

    def __neg__(s):
        return G(-s.a, -s.b)

    def __mul__(s, o):
        o = o if isinstance(o, G) else G(o)
        return G(s.a * o.a - s.b * o.b, s.a * o.b + s.b * o.a)

    __rmul__ = __mul__

    def __truediv__(s, o):
        o = o if isinstance(o, G) else G(o)
        d = o.a * o.a + o.b * o.b
        return G((s.a * o.a + s.b * o.b) / d, (s.b * o.a - s.a * o.b) / d)

    def conj(s):
        return G(s.a, -s.b)


qa, qb, qc, qd = 1, 2, 3, 4                                               # integer quaternion -> rational rotation
n2 = qa * qa + qb * qb + qc * qc + qd * qd
ROT = [[Fr(qa * qa + qb * qb - qc * qc - qd * qd, n2), Fr(2 * (qb * qc - qa * qd), n2), Fr(2 * (qb * qd + qa * qc), n2)],
       [Fr(2 * (qb * qc + qa * qd), n2), Fr(qa * qa - qb * qb + qc * qc - qd * qd, n2), Fr(2 * (qc * qd - qa * qb), n2)],
       [Fr(2 * (qb * qd - qa * qc), n2), Fr(2 * (qc * qd + qa * qb), n2), Fr(qa * qa - qb * qb - qc * qc + qd * qd, n2)]]
rot = lambda v: [sum(ROT[i][j] * int(v[j]) for j in range(3)) for i in range(3)]
NV = [rot(v) for v in VERTS]
Z0 = [G(n[0] / (1 + n[2]), n[1] / (1 + n[2])) for n in NV]
TAN = [[rot(t) for t in FRAME[i]] for i in range(6)]


def dz(i, t):
    """Derivative of z = (n1 + i n2)/(1 + n3) at vertex i in the direction t (a unit tangent vector)."""
    n = NV[i]
    return G(t[0] / (1 + n[2]), t[1] / (1 + n[2])) - G(n[0], n[1]) * G(t[2] / (1 + n[2]) ** 2)


DZ = [[dz(i, t) for t in TAN[i]] for i in range(6)]
P0 = []
for s in O6:
    v = G(1)
    for k in range(6):
        v = v / (Z0[s[k] - 1] - Z0[s[(k + 1) % 6] - 1])
    P0.append(v)
L0 = sum(((x * x.conj()).a for x in P0), Fr(0))
X0 = sum(((P0[i].conj() * P0[j]).a for i in range(120) for j in PART[i]), Fr(0))
f0 = X0 / L0


def second(delta):
    """d^2/dt^2 of (X - f0 L)(z0 + t w) at t = 0, w_i = sum_c delta_(i,c) dz_i(t_c); exact."""
    w = [sum((DZ[i][c] * delta[2 * i + c] for c in range(2)), G(0)) for i in range(6)]
    d1, d2 = [], []
    for s in O6:
        a = [(w[s[k] - 1] - w[s[(k + 1) % 6] - 1]) / (Z0[s[k] - 1] - Z0[s[(k + 1) % 6] - 1]) for k in range(6)]
        dl = -sum(a, G(0))
        ddl = sum((x * x for x in a), G(0))
        d1.append(dl)
        d2.append(dl * dl + ddl)
    pp = [P0[k] * d1[k] for k in range(120)]
    ppp = [P0[k] * d2[k] for k in range(120)]
    form = lambda i, j: (ppp[i].conj() * P0[j] + 2 * (pp[i].conj() * pp[j]) + P0[i].conj() * ppp[j]).a
    Xpp = sum((form(i, j) for i in range(120) for j in PART[i]), Fr(0))
    Lpp = sum((form(i, i) for i in range(120)), Fr(0))
    return (Xpp - f0 * Lpp) / L0


units = [[1 if k == m else 0 for k in range(12)] for m in range(12)]
diag = [second(u) for u in units]
H = sp.zeros(12, 12)
for i in range(12):
    H[i, i] = diag[i]
    for j in range(i + 1, 12):
        H[i, j] = H[j, i] = (second([a + b for a, b in zip(units[i], units[j])]) - diag[i] - diag[j]) / 2
xs = sp.Symbol("x")
cp = sp.factor(H.charpoly(xs).as_expr())
want = sp.expand(xs ** 6 * (xs + sp.Rational(165, 64)) ** 3 * (xs + sp.Rational(75, 32)) ** 3)
ok5 = f0 == Fr(3, 4) and sp.expand(cp - want) == 0
q = lambda v: (sp.Matrix(v).T * H * sp.Matrix(v))[0] / (sp.Matrix(v).T * sp.Matrix(v))[0]
ok5 &= q([int(x) for x in SHEAR]) == sp.Rational(-165, 64) and q([int(x) for x in BEND]) == sp.Rational(-75, 32)
ok5 &= all(q([int(round(x)) for x in vec]) == 0 for vec in LOR)
ok5 &= ("By Schur's lemma it is therefore a multiple $\\mu_s$ of the identity on the shears and a multiple $\\mu_b$ on the bendings, with "
        "respect to the angles." in SEC and "so that $\\mu_s=-\\frac{165}{64}$. Hence $\\mu_b=-\\frac{75}{32}$." in SEC)
# the gradient vanishes (first derivative, exact): d/dt (X - f0 L) at t = 0 for every unit direction


def first(delta):
    w = [sum((DZ[i][c] * delta[2 * i + c] for c in range(2)), G(0)) for i in range(6)]
    pp = []
    for k, s in enumerate(O6):
        dl = -sum(((w[s[m] - 1] - w[s[(m + 1) % 6] - 1]) / (Z0[s[m] - 1] - Z0[s[(m + 1) % 6] - 1]) for m in range(6)), G(0))
        pp.append(P0[k] * dl)
    form = lambda i, j: (pp[i].conj() * P0[j] + P0[i].conj() * pp[j]).a
    return (sum((form(i, j) for i in range(120) for j in PART[i]), Fr(0)) - f0 * sum((form(i, i) for i in range(120)), Fr(0))) / L0


ok &= all(first(u) == 0 for u in units)
check("C16.4", "symmetric criticality: on the 6 non-Lorentz deformations the 24 rotations have characters 6, -2 (180 deg, vertex axis), 0 (120), "
      "-2 (90), 2 (180, edge axis) = two copies of the 3-dim irrep with trace -1 at 90 deg, no invariant vector; parity: shears even, bendings "
      "odd; exact gradient of X_h/L zero in all 12 directions; text as printed", ok)
check("C16.5", "exact Hessian of X_h/L at a rationally rotated octahedron (round metric): characteristic polynomial x^6 (x + 165/64)^3 "
      "(x + 75/32)^3; -165/64 on shears, -75/32 on bendings, 0 on rotations and boosts; text as printed", ok5)

# ---------------------------------------------------------------------------------------------------- C16.6
d59 = disp("eq:antenna")
ok = ("r_{\\rmMHV}=\\frac{-\\sum_{1\\lej<l\\le5}\\ang{\\mathbfT_j\\cdot\\mathbfT_l}w_{jl}}{N^6\\sum_{1\\lej<l\\le5}L_{jl}w_{jl}}" in d59
      and "w_{jl}=\\frac{|s_{jl}|}{|s_{j6}||s_{l6}|}" in d59)
ok &= ("where $\\ang{\\mathbf T_j\\cdot\\mathbf T_l}=\\sum_{c=1}^{N^2-1}\\ang{\\overline{\\mathbf T^c_j\\mathcal P_5},\\mathbf T^c_l\\mathcal P_5}$ are the "
       "color correlators of the dressed Parke-Taylor factor $\\mathcal P_5$ of gluons $1,\\dots,5$" in SEC
       and "$L_{jl}=\\sum_{\\sigma\\in\\mathcal O_5:\\,j,l\\ \\text{adjacent}}|\\PT_\\sigma|^2$" in SEC)
mdot = lambda a, b: a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]
worst = 0.0
for N in (2, 3):
    T = un_generators(N)
    TA = adjoint_generators(structure_constants(T))
    tt5 = {s: trace_tensor(T, s) for s in O5}
    CN6 = np.array(C_N_matrix(6, N), dtype=float)
    for _ in range(3):
        # real massless momenta with two incoming gluons (momentum conservation is not needed for the identity)
        mom = []
        for i in range(6):
            v = RNG.normal(size=3)
            mom.append((-1 if i < 2 else 1) * np.array([np.linalg.norm(v), *v]))
        zs = np.array([(q_[1] + 1j * q_[2]) / (q_[0] + q_[3]) for q_ in mom])    # celestial coordinate of p and of -p
        z5 = {k + 1: zs[k] for k in range(5)}
        pt5 = {s: PT(s, z5) for s in O5}
        P5 = sum(pt5[s] * tt5[s] for s in O5)
        TP = {(c, j): apply_colour_op(TA, c, j, P5) for c in range(1, N * N) for j in range(1, 6)}
        Cjl = np.array([[sum(np.vdot(TP[(c, j)], TP[(c, l)]) for c in range(1, N * N)) for l in range(1, 6)] for j in range(1, 6)])
        Ljl = np.zeros((5, 5))
        for s in O5:
            for k in range(5):
                a_, b_ = s[k] - 1, s[(k + 1) % 5] - 1
                Ljl[a_, b_] += abs(pt5[s]) ** 2
                Ljl[b_, a_] += abs(pt5[s]) ** 2
        s_ = np.array([[2 * mdot(mom[i], mom[j]) for j in range(6)] for i in range(6)])
        w = np.abs(s_[:5, :5]) / np.outer(np.abs(s_[:5, 5]), np.abs(s_[:5, 5]))
        iu = np.triu_indices(5, 1)
        r_pattern = -np.sum(Cjl.real[iu] * w[iu]) / (N ** 6 * np.sum(Ljl[iu] * w[iu]))
        A = np.array([PT(s, {k + 1: zs[k] for k in range(6)}) for s in O6])
        r_true = np.vdot(A, CN6 @ A).real / (N ** 6 * np.vdot(A, A).real)
        worst = max(worst, abs(r_pattern / r_true - 1), np.abs(Cjl.imag).max() / np.abs(Cjl).max(),
                    np.abs(Cjl.sum(1)).max() / np.abs(Cjl).max())
check("C16.6", f"Eq. (59) as printed: the radiation pattern of gluon 6 off gluons 1-5 with explicit U(2) and U(3) generators equals r_MHV of the "
      f"six gluons (real momenta, two incoming); the correlators are real with zero row sums (colour conservation)", ok and worst < 1e-12)

# ---------------------------------------------------------------------------------------------------- C16.7
IDX5 = {s: k for k, s in enumerate(O5)}


def insert(cp, e):
    c = np.zeros(120, complex)
    for k, s in enumerate(O6):
        p = s.index(6)
        c[k] = cp[IDX5[tuple(x for x in s if x != 6)]] * (e[s[p - 1] - 1] - e[s[(p + 1) % 6] - 1])
    return c


rng = np.random.default_rng(20261205)
Qb = np.linalg.qr(np.column_stack([np.ones(5), rng.normal(size=(5, 4))]))[0][:, 1:]
lo, hi, okd = [], [], True
for _ in range(1000):
    z5 = rng.normal(size=5) + 1j * rng.normal(size=5)
    cp = np.array([PT(s, {k + 1: z5[k] for k in range(5)}) for s in O5])
    Vb = np.column_stack([insert(cp, q_) for q_ in Qb.T])
    Gm5 = (Vb.conj().T @ MG @ Vb).real
    Lm5 = (Vb.conj().T @ Vb).real
    g = eigh(Gm5, Lm5, eigvals_only=True)
    lo.append(g.min())
    hi.append(g.max())
    for k in range(5):
        ek = np.eye(5)[k]
        c = insert(cp, ek)
        okd &= abs(np.vdot(c, MG @ c).real) <= 1e-10 * np.vdot(c, c).real
lo, hi = np.array(lo), np.array(hi)
frac = float(np.mean(hi > 1.5))
ok = okd and np.all(lo < 0) and np.all(hi > 0) and 0.03 <= frac <= 0.08
ok &= ("$\\Gamma_1/L$ indeed takes negative values in every case we sampled, and values above $\\frac32$ in about one in twenty." in SEC
       and "A semidefinite Hermitian form that vanishes on vectors that span its space is zero." in SEC)
check("C16.7", f"no induction in n: Gamma_1 of the inserted vector vanishes on every unit vector e_k (collinear limit) for 1000 five-point "
      f"configurations; the form is indefinite in every one; on general vectors Gamma_1/L < 0 in all of them and > 3/2 in {frac:.1%} "
      f"(range {lo.min():.2f} to {hi.max():.2f}), as printed", ok)

# ---------------------------------------------------------------------------------------------------- C16.8
d60 = re.sub(r"\\(?:begin|end)\{aligned\}", "", disp("eq:slice"))
c_ = sp.Symbol("c")
m60 = re.fullmatch(r"\\frac\{X_h\}\{L\}=\\frac\{(.*?)\}\{(.*?)\},\\frac34-\\frac\{X_h\}\{L\}=\\frac\{(.*?)\}\{(.*?)\}\.?", d60)
ok = bool(m60)


def tex2sym(t):
    t = t.replace("\\cos^2\\theta", "c**2").replace("\\cos^3\\theta", "c**3").replace("\\cos\\theta", "c").replace("\\,", "")
    t = re.sub(r"(\d)c", r"\1*c", t)
    t = re.sub(r"(\d)\(", r"\1*(", t).replace(")(", ")*(").replace("c(", "c*(")
    return sp.sympify(t, locals={"c": c_})


if ok:
    num1, den1, num2, den2 = (tex2sym(x) for x in m60.groups())
    f1 = sp.lambdify(c_, num1 / den1)
    f2 = sp.lambdify(c_, num2 / den2)
    ok &= bool(sp.simplify(num1 / den1 + num2 / den2 - sp.Rational(3, 4)) == 0)
    ok &= bool(sp.Poly(4 - 7 * c_ + 4 * c_ ** 2, c_).discriminant() < 0)
    ok &= all(bool(den1.subs(c_, sp.Rational(k, 20)) > 0) for k in range(-20, 21))
    dev = 0.0
    zs5 = [0, 1, 1j, -1, -1j]
    for _ in range(60):
        th, ph = rng.uniform(0.01, np.pi - 0.01), rng.uniform(0, 2 * np.pi)
        n6 = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        z6 = (n6[0] + 1j * n6[1]) / (1 + n6[2])
        p = pt6(np.array(zs5 + [z6]))
        val = xh(p) / np.vdot(p, p).real
        dev = max(dev, abs(val - f1(np.cos(th))), abs(0.75 - val - f2(np.cos(th))))
        rs = []
        for N in (2, 3, 5):
            CN = np.array(C_N_matrix(6, N), dtype=float)
            r = np.vdot(p, CN @ p).real / (N ** 6 * np.vdot(p, p).real)
            rs.append((r / (1 - N ** -2) - 1) * N ** 2 / 2)             # X_h/L from r for each N
        dev = max(dev, max(rs) - min(rs), abs(rs[0] - val))
        E = rng.uniform(0.5, 2, size=6)
        Mm = np.array([E[1] * np.array([1, 1, 0, 0]), E[2] * np.array([1, 0, 1, 0]), E[3] * np.array([1, -1, 0, 0]), E[5] * np.array([1, *n6])])
        dev = max(dev, abs(np.linalg.det(Mm) - 2 * E[1] * E[2] * E[3] * E[5] * np.cos(th)))
    ok &= bool(dev < 1e-12)
    # the modes: rotation by 90 degrees about z permutes gluons 2..5; both forms are diagonal in (m1, m2, m3, apex)
    cp = np.array([PT(s, {k + 1: zs5[k] for k in range(5)}) for s in O5])
    modes = [np.array([0] + [1j ** (m * k) for k in range(4)]) for m in (1, 2, 3)] + [np.array([1, 0, 0, 0, 0], complex)]
    Vm = np.column_stack([insert(cp, mvec) for mvec in modes])
    Gmm, Lmm = Vm.conj().T @ MG @ Vm, Vm.conj().T @ Vm
    off = lambda M: np.abs(M - np.diag(np.diag(M))).max() / np.abs(M).max()
    ok &= off(Gmm) < 1e-12 and off(Lmm) < 1e-12
    gdiag, ldiag = np.diag(Gmm).real, np.diag(Lmm).real
    ok &= np.allclose(ldiag, [16, 20.5, 16, 3.5]) and np.allclose(gdiag, [24, -48, 24, 0], atol=1e-9)
    ok &= np.allclose(gdiag[[0, 2]] / ldiag[[0, 2]] / 2, 0.75)                 # X_h/L = 3/4 on m = 1 and m = 3
    for _ in range(5):                                                         # components of the eikonal vector: rho^3, rho^2, rho, 1
        wq = complex(*rng.normal(size=2))
        e = 1 / (np.array(zs5) - wq)
        coef = np.linalg.lstsq(np.column_stack(modes + [np.ones(5)]), e, rcond=None)[0][:4]
        rho = abs(wq)
        ok &= np.allclose(np.abs(coef) / np.abs(coef[3]), [rho ** 3, rho ** 2, rho, 1])
check("C16.8", "Eq. (60) as printed: both lines against X_h/L on the family (60 random theta, phi; N = 2, 3, 5 agree), they add up to 3/4, "
      "4 - 7c + 4c^2 > 0 and the denominator > 0; cos(theta) = eps(p2,p3,p4,p6)/(2E2E3E4E6); the Fourier modes diagonalize both forms, planar "
      "norms 16, 41/2, 16, 7/2, Gamma_1 = 24, -48, 24, 0 (X_h/L = 3/4 on m = 1, 3, none on the mode of gluon 1); components rho^3, rho^2, rho, 1", ok)

# ---------------------------------------------------------------------------------------------------- C16.10
# Eq. (61): the two five-point forms at the square pyramid z = (0, 1, i, -1, -i), exact over Q(i)
ZP = [G(0), G(1), G(0, 1), G(-1), G(0, -1)]
CP = []
for s in O5:
    v = G(1)
    for k in range(5):
        v = v / (ZP[s[k] - 1] - ZP[s[(k + 1) % 5] - 1])
    CP.append(v)
# the six-point vector PT_(sigma\6)(e_a - e_b) as 5 columns (one per unit vector e)
VCOL = [[G(0)] * 5 for _ in range(120)]
for k, s in enumerate(O6):
    q = s.index(6)
    a_, b_ = s[q - 1] - 1, s[(q + 1) % 6] - 1
    VCOL[k][a_] = VCOL[k][a_] + CP[IDX5[tuple(x for x in s if x != 6)]]
    VCOL[k][b_] = VCOL[k][b_] - CP[IDX5[tuple(x for x in s if x != 6)]]
NBR = [np.nonzero(MG[k])[0] for k in range(120)]
MGAM = [[sum(((VCOL[k][j].conj() * VCOL[k2][l]).a for k in range(120) for k2 in NBR[k]), Fr(0)) for l in range(5)] for j in range(5)]
MLL = [[sum(((VCOL[k][j].conj() * VCOL[k][l]).a for k in range(120)), Fr(0)) for l in range(5)] for j in range(5)]
gco = {(j, l): -MGAM[j][l] for j in range(5) for l in range(5) if j != l}
Lco = {(j, l): -MLL[j][l] for j in range(5) for l in range(5) if j != l}
kind = lambda j, l: "apex" if 0 in (j, l) else ("opposite" if abs(j - l) == 2 else "neighbours")
vals_g = {kd: {gco[(j, l)] for (j, l) in gco if kind(j, l) == kd} for kd in ("apex", "neighbours", "opposite")}
vals_L = {kd: {Lco[(j, l)] for (j, l) in Lco if kind(j, l) == kd} for kd in ("apex", "neighbours", "opposite")}
ok = vals_g == {"apex": {Fr(0)}, "neighbours": {Fr(-3)}, "opposite": {Fr(6)}}
ok &= vals_L == {"apex": {Fr(7, 8)}, "neighbours": {Fr(17, 16)}, "opposite": {Fr(1, 2)}}
ok &= all(sum(M[j]) == 0 for M in (MGAM, MLL) for j in range(5))                              # only differences of the e_j enter
ok &= all(sum(gco[(k, l)] for l in range(5) if l != k) == 0 for k in range(5))               # collinear limits
ok &= all(MGAM[j][l] == MGAM[l][j] and MLL[j][l] == MLL[l][j] for j in range(5) for l in range(5))   # real symmetric
# invariance under the eight symmetries of the square (cyclic shift of 2..5 and the exchange 3 <-> 5)
SQ = [[0, 2, 3, 4, 1], [0, 1, 4, 3, 2]]
for perm in SQ:
    ok &= all(gco[(perm[j], perm[l])] == gco[(j, l)] and Lco[(perm[j], perm[l])] == Lco[(j, l)] for (j, l) in gco)
# the six-point forms of any e are the pair sums (the form determines its coefficients)
for _ in range(3):
    e = [G(Fr(int(x), 7), Fr(int(y), 5)) for x, y in RNG.integers(-9, 10, size=(5, 2))]
    vec = [sum((VCOL[k][j] * e[j] for j in range(5)), G(0)) for k in range(120)]
    G1 = sum(((vec[k].conj() * vec[k2]).a for k in range(120) for k2 in NBR[k]), Fr(0))
    L1 = sum(((x * x.conj()).a for x in vec), Fr(0))
    d2 = {(j, l): ((e[j] - e[l]) * (e[j] - e[l]).conj()).a for j in range(5) for l in range(j + 1, 5)}
    ok &= G1 == sum(gco[jl] * d2[jl] for jl in d2) and L1 == sum(Lco[jl] * d2[jl] for jl in d2)
# g_jl from the colour correlators, g_jl = -N^2 [<T_j.T_l>/(N^6 - N^4) + L_jl], with U(2) and U(3) generators
zsq = {k + 1: complex(x.a, x.b) for k, x in enumerate(ZP)}
pt5sq = {s: PT(s, zsq) for s in O5}
dev_corr = 0.0
for N in (2, 3):
    T = un_generators(N)
    TA = adjoint_generators(structure_constants(T))
    P5 = sum(pt5sq[s] * trace_tensor(T, s) for s in O5)
    TP = {(c, j): apply_colour_op(TA, c, j, P5) for c in range(1, N * N) for j in range(1, 6)}
    for (j, l) in gco:
        corr = sum(np.vdot(TP[(c, j + 1)], TP[(c, l + 1)]) for c in range(1, N * N))
        dev_corr = max(dev_corr, abs(-N ** 2 * (corr / (N ** 6 - N ** 4) + float(Lco[(j, l)])) - float(gco[(j, l)])))
ok &= dev_corr < 1e-10
# path counting: |PT_sigma|^2 = 1/8, 1/16, 1/32 for 0, 1, 2 diagonals, eight orderings each; endpoints and edge uses
isdiag = lambda a, b: abs(a - b) == 2
cnt, ends, uses = {}, {}, {}
for k, s in enumerate(O5):
    path = s[1:]
    nd = sum(isdiag(path[m] - 2, path[m + 1] - 2) for m in range(3))
    sq = (CP[k] * CP[k].conj()).a
    cnt.setdefault(nd, []).append(sq)
    for g_ in (path[0], path[-1]):
        ends[(g_, nd)] = ends.get((g_, nd), 0) + 1
    for m in range(3):
        pr = frozenset((path[m], path[m + 1]))
        uses[(pr, nd)] = uses.get((pr, nd), 0) + 1
ok &= {nd: (len(v), set(v)) for nd, v in cnt.items()} == {0: (8, {Fr(1, 8)}), 1: (8, {Fr(1, 16)}), 2: (8, {Fr(1, 32)})}
ok &= set(ends.values()) == {4} and len(ends) == 12
nb_pairs = [frozenset(x) for x in ((2, 3), (3, 4), (4, 5), (5, 2))]
op_pairs = [frozenset(x) for x in ((2, 4), (3, 5))]
ok &= all([uses.get((pr, nd), 0) for nd in (0, 1, 2)] == [6, 4, 2] for pr in nb_pairs)
ok &= all([uses.get((pr, nd), 0) for nd in (0, 1, 2)] == [0, 4, 8] for pr in op_pairs)
ok &= 4 * (Fr(1, 8) + Fr(1, 16) + Fr(1, 32)) == Fr(7, 8) and Fr(6, 8) + Fr(4, 16) + Fr(2, 32) == Fr(17, 16) and Fr(4, 16) + Fr(8, 32) == Fr(1, 2)
# modes: e_j - w^3/(w^4 - 1), times w(w^4 - 1), is w^3 psi_1 + w^2 psi_2 + w psi_3 - delta_1 (symbolic)
wS, bS, rS, cS = sp.symbols("w b rho c")
zsym = [0, 1, sp.I, -1, -sp.I]
evec = [1 / (wS - zj) for zj in zsym]
mode_vec = [sp.simplify((ej - wS ** 3 / (wS ** 4 - 1)) * wS * (wS ** 4 - 1)) for ej in evec]
want_vec = [-1] + [wS ** 3 * zj + wS ** 2 * zj ** 2 + wS * zj ** 3 for zj in zsym[1:]]
ok &= all(sp.simplify(a_ - b_) == 0 for a_, b_ in zip(mode_vec, want_vec))
psi = {m: [0] + [sp.I ** (m * k) for k in range(4)] for m in (1, 2, 3)}
psi[0] = [1, 0, 0, 0, 0]


def form61(vec, coeff):
    return sp.nsimplify(sum(coeff(j, l) * sp.expand((vec[j] - vec[l]) * sp.conjugate(vec[j] - vec[l])) for j in range(5) for l in range(j + 1, 5)))


gsym = lambda j, l: 0 if kind(j, l) == "apex" else (bS if kind(j, l) == "neighbours" else -2 * bS)
Lsym = lambda j, l: sp.Rational(Lco[(j, l)].numerator, Lco[(j, l)].denominator)
Gm_ = {m: sp.expand(form61(psi[m], gsym)) for m in psi}
Lm_ = {m: form61(psi[m], Lsym) for m in psi}
ok &= Gm_ == {1: -8 * bS, 2: 16 * bS, 3: -8 * bS, 0: 0} and Lm_ == {1: 16, 2: sp.Rational(41, 2), 3: 16, 0: sp.Rational(7, 2)}
ok &= all(form61([psi[m][k] + psi[m2][k] for k in range(5)], Lsym) == Lm_[m] + Lm_[m2] for m in psi for m2 in psi if m < m2)  # orthogonal
Gam_r = -8 * bS * rS ** 6 + 16 * bS * rS ** 4 - 8 * bS * rS ** 2
L_r = 16 * rS ** 6 + sp.Rational(41, 2) * rS ** 4 + 16 * rS ** 2 + sp.Rational(7, 2)
ok &= sp.factor(Gam_r - (-8 * bS * rS ** 2 * (rS ** 2 - 1) ** 2)) == 0
ratio60 = sp.simplify((Gam_r / (2 * L_r)).subs(bS, -3).subs(rS, sp.sqrt((1 - cS) / (1 + cS))))
ok &= sp.simplify(ratio60 - 24 * cS ** 2 * (1 - cS) / (28 - 21 * cS + 11 * cS ** 2 - 4 * cS ** 3)) == 0
ok &= sp.limit(Gam_r / (2 * L_r), rS, sp.oo) == -bS / 4 and sp.solve(sp.Eq(-bS / 4, sp.Rational(3, 4)), bS) == [-3]
ok &= Gam_r.subs(rS, 1) == 0
d61 = disp("eq:pyramidforms")
ok &= d61 == ("\\begin{aligned}\\Gamma_1=b\\Big(\\sum_\\square|e_j-e_l|^2-2\\sum_\\times|e_j-e_l|^2\\Big),L=\\frac78\\sum_{j=2}^{5}|e_1-e_j|^2+"
              "\\frac{17}{16}\\sum_\\square|e_j-e_l|^2+\\frac12\\sum_\\times|e_j-e_l|^2.\\end{aligned}")
claims10 = [
    "Equation~\\eqref{eq:slice} follows from Eq.~\\eqref{eq:antenna}, symmetry and the collinear limit, up to one number.",
    "$g_{jl}=-N^2[\\ang{\\mathbf T_j\\cdot\\mathbf T_l}/(N^6-N^4)+L_{jl}]$, which depend only on gluons $1,\\dots,5$.",
    "A form $\\sum_{1\\le j<l\\le5}c_{jl}|e_j-e_l|^2$ determines its coefficients, since its matrix has the entry $-c_{jl}$ in row $j$ and column $l$.",
    "that is, under the eight symmetries of the square.",
    "Hence $\\sum_{l=1,\\,l\\ne k}^{5}g_{kl}=0$ for every $k$.",
    "Of the 24 orderings, eight paths go around the square, with $|\\PT_\\sigma|^2=1/8$, eight cross it once, with $1/16$, and eight cross it twice, with $1/32$.",
    "so $L_{jl}=\\frac68+\\frac4{16}+\\frac2{32}=\\frac{17}{16}$",
    "the vector is $w^3\\psi_1+w^2\\psi_2+w\\psi_3-\\delta_1$.",
    "$\\Gamma_1\\propto-8b\\rho^6+16b\\rho^4-8b\\rho^2=-8b\\rho^2(\\rho^2-1)^2$ and $L\\propto16\\rho^6+\\frac{41}2\\rho^4+16\\rho^2+\\frac72$",
    "it gives $X_h/L=\\Gamma_1/(2L)=-b/4$, so the octahedral value $\\frac34$ of Eq.~\\eqref{eq:band}, which Sec.~\\ref{sec:attainment} "
    "obtains by hand, fixes $b=-3$.",
]
miss10 = [c[:60] for c in claims10 if c not in SEC]
# the definition of b (since 6 December 2026, instead of a sentence in words): its equations, read from the text and evaluated on the
# exact pair coefficients gco (indices 0..4 for gluons 1..5)
mb = re.search(r"At \$k=1\$ this gives \$g_\{1j\}=0\$ for \$j=2,\\dots,5\$, and at \$k=2\$ it gives \$2g_\{23\}\+g_\{24\}=0\$\. "
               r"With \$b\\equiv g_\{(\d)(\d)\}\$, every pair of neighbors on the square has \$g_\{jl\}=b\$ and every pair of opposite "
               r"gluons \$g_\{jl\}=(-?\d*)b\$\.", SEC)
if mb is None:
    miss10.append("the definition of b as g_23")
else:
    bj, bl = int(mb.group(1)) - 1, int(mb.group(2)) - 1
    fac = {"": 1, "-": -1}.get(mb.group(3), None) or int(mb.group(3))
    bval = gco[(bj, bl)]
    ok &= kind(bj, bl) == "neighbours" and bval == -3
    ok &= all(gco[(0, j)] == 0 for j in range(1, 5)) and 2 * gco[(1, 2)] + gco[(1, 3)] == 0
    ok &= all(gco[(j, l)] == (bval if kind(j, l) == "neighbours" else fac * bval) for (j, l) in gco if kind(j, l) != "apex")
ok &= "which we call $b$" not in SEC
check("C16.10", f"Eq. (61), exact over Q(i): pair coefficients of Gamma_1 apex 0, neighbours -3 = b, opposite 6 = -2b, of L 7/8, 17/16, 1/2; "
      f"real symmetric, zero row sums, invariant under the 8 symmetries of the square, determine the forms on any e; equal to "
      f"-N^2[<T.T>/(N^6-N^4) + L] for U(2), U(3) ({dev_corr:.0e}); paths 8/8/8 with 1/8, 1/16, 1/32, endpoints 4, edge uses 6,4,2 and 0,4,8; "
      f"the modes, -8b rho^2 (rho^2-1)^2, b = -3 from 3/4, zero at rho = 1; b defined as g_23 with g_1j = 0, 2 g_23 + g_24 = 0, "
      f"neighbours b and opposite -2b, as printed; display and {len(claims10) - len(miss10)}/{len(claims10)} "
      f"statements as printed", ok and not miss10)
for m_ in miss10:
    print("    missing:", m_)

# ---------------------------------------------------------------------------------------------------- C16.11
uS, tS = sp.symbols("u t", real=True)
ztilt = [sp.Integer(1), sp.Integer(-1), sp.I, -sp.I, uS, -1 / uS]
# celestial coordinates of +-x, +-y, +-(sin t, 0, cos t)
cel = lambda n: (n[0] + sp.I * n[1]) / (1 + n[2])
dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (sp.sin(tS), 0, sp.cos(tS)), (-sp.sin(tS), 0, -sp.cos(tS))]
ok = all(sp.simplify((cel(n) - z.subs(uS, sp.tan(tS / 2))).rewrite(sp.tan)) == 0 for n, z in zip(dirs, ztilt))
Vt = sp.prod([ztilt[i] - ztilt[j] for i in range(6) for j in range(i + 1, 6)])
degs = set()
for s in O6:
    q = sp.cancel(uS ** 3 * Vt * sp.prod([1 / (ztilt[s[k] - 1] - ztilt[s[(k + 1) % 6] - 1]) for k in range(6)]))
    num, den = sp.fraction(q)
    ok &= sp.Poly(den, uS).degree() == 0
    degs.add(sp.Poly(num, uS).degree())
ok &= max(degs) <= 6


def tilt_exact(uv):
    zz = [G(1), G(-1), G(0, 1), G(0, -1), G(uv), G(-1 / Fr(uv))]
    Vv = G(1)
    for i in range(6):
        for j in range(i + 1, 6):
            Vv = Vv * (zz[i] - zz[j])
    pts = []
    for s in O6:
        v = G(1)
        for k in range(6):
            v = v / (zz[s[k] - 1] - zz[s[(k + 1) % 6] - 1])
        pts.append(v)
    V2 = (Vv * Vv.conj()).a
    Lv = sum(((x * x.conj()).a for x in pts), Fr(0))
    Xv = sum(((pts[i].conj() * pts[j]).a for i in range(120) for j in PART[i]), Fr(0))
    return Fr(uv) ** 6 * V2 * Xv, Fr(uv) ** 6 * V2 * Lv


def lagrange(xs_, ys_):
    poly = sp.Integer(0)
    for i, (xi, yi) in enumerate(zip(xs_, ys_)):
        term = sp.Rational(yi.numerator, yi.denominator)
        for j, xj in enumerate(xs_):
            if j != i:
                term *= (uS - sp.Rational(xj.numerator, xj.denominator)) / sp.Rational((xi - xj).numerator, (xi - xj).denominator)
        poly += term
    return sp.expand(poly)


us13 = [Fr(k, 3) for k in (1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19)]
ev = [tilt_exact(x) for x in us13]
PX = lagrange(us13, [e_[0] for e_ in ev])
PL = lagrange(us13, [e_[1] for e_ in ev])
ok &= sp.expand(PX - 3072 * (1 - uS ** 2) ** 4 * (1 + uS ** 2) ** 2) == 0
ok &= sp.expand(PL - 512 * (1 + uS ** 2) ** 2 * (8 * uS ** 8 + 23 * uS ** 6 + 34 * uS ** 4 + 23 * uS ** 2 + 8)) == 0
for x in (Fr(3, 7), Fr(-5, 2), Fr(11, 13)):                                 # held-out points
    Xh_, Lh_ = tilt_exact(x)
    ok &= Xh_ == PX.subs(uS, sp.Rational(x.numerator, x.denominator)) and Lh_ == PL.subs(uS, sp.Rational(x.numerator, x.denominator))
cT = sp.Symbol("c")
ratio62 = sp.simplify((PX / PL).subs(uS, sp.sqrt((1 - cT) / (1 + cT))))
ok &= sp.simplify(ratio62 - 24 * cT ** 4 / (cT ** 4 + 7 * cT ** 2 + 24)) == 0
d62 = disp("eq:tilt")
ok &= d62 == ("\\begin{aligned}\\frac{X_h}{L}=\\frac{24\\cos^4t}{\\cos^4t+7\\cos^2t+24},\\frac34-\\frac{X_h}{L}=\\frac{3\\sin^2t(24+31\\cos^2t)}"
              "{4(\\cos^4t+7\\cos^2t+24)}.\\end{aligned}")
first62 = 24 * sp.cos(tS) ** 4 / (sp.cos(tS) ** 4 + 7 * sp.cos(tS) ** 2 + 24)
second62 = 3 * sp.sin(tS) ** 2 * (24 + 31 * sp.cos(tS) ** 2) / (4 * (sp.cos(tS) ** 4 + 7 * sp.cos(tS) ** 2 + 24))
ok &= sp.simplify(first62 + second62 - sp.Rational(3, 4)) == 0
ok &= sp.solve(24 * cT ** 4, cT) == [0] and sp.solveset(24 + 31 * cT ** 2, cT, sp.S.Reals) == sp.S.EmptySet
claims11 = [
    "Let gluons 1 and 2 move along $\\pm\\hat x$, gluons 3 and 4 along $\\pm\\hat y$ and gluons 5 and 6 along $\\pm(\\sin t,0,\\cos t)$",
    "In celestial coordinates the family is $z=(1,-1,i,-i,u,-1/u)$ with $u=\\tan(t/2)$ real.",
    "Three of them contain gluon 6 and have the form $-(1+z_ju)/u$, or $(1+u^2)/u$ for the pair of gluons 5 and 6, and the others that contain "
    "gluon 5 are linear in $u$.",
    "Hence $u^3V\\PT_\\sigma$ is a polynomial in $u$ of degree at most six, and $u^6|V|^2X_h$ and $u^6|V|^2L$ are polynomials of degree at most twelve.",
    "$u^6|V|^2X_h=3072\\,(1-u^2)^4(1+u^2)^2$ and $u^6|V|^2L=512\\,(1+u^2)^2(8u^8+23u^6+34u^4+23u^2+8)$, whose ratio is Eq.~\\eqref{eq:tilt}.",
    "and the ceiling only at $t=0$ and $t=\\pi$, where the six directions form the octahedron.",
]
miss11 = [c[:60] for c in claims11 if c not in SEC]
check("C16.11", f"Eq. (62): celestial coordinates of the tilted family; u^3 V PT_sigma is a polynomial of degree <= {max(degs)} for all 120 "
      f"orderings; exact evaluation at 13 rational u gives u^6|V|^2 X_h = 3072(1-u^2)^4(1+u^2)^2 and u^6|V|^2 L = 512(1+u^2)^2(8u^8+...+8), "
      f"confirmed at 3 held-out points; ratio = 24c^4/(c^4+7c^2+24); both lines add to 3/4; display and {len(claims11) - len(miss11)}/"
      f"{len(claims11)} statements as printed", ok and not miss11)
for m_ in miss11:
    print("    missing:", m_)

# ---------------------------------------------------------------------------------------------------- C16.12
# the four kinds of deformation at the (unrotated) octahedron, as orthonormal bases in the 12 tangent coordinates
def onb(vectors):
    u_, s_, _ = np.linalg.svd(np.array(vectors, dtype=float).T, full_matrices=False)
    return u_[:, s_ > 1e-9 * s_.max()]


KINDS = {"rotations": onb(LOR[:3]), "boosts": onb(LOR[3:]),
         "shears": onb([act(M) @ SHEAR for M in ROTS]), "bendings": onb([act(M) @ BEND for M in ROTS])}
ok = all(B_.shape[1] == 3 for B_ in KINDS.values())
names_ = list(KINDS)
ok &= all(np.allclose(KINDS[a].T @ KINDS[b], 0) for i, a in enumerate(names_) for b in names_[i + 1:])
comp = np.array([[np.sum((KINDS[k].T @ np.eye(12)[m]) ** 2) for k in names_] for m in range(12)])
ok &= np.allclose(comp, 0.25)
# the tilt: gluon at +z toward +x, gluon at -z toward -x (VERTS = x, -x, y, -y, z, -z)
TILT = field([0 * x_, 0 * x_, 0 * x_, 0 * x_, x_, -x_])
ctilt = {k: float(np.sum((KINDS[k].T @ TILT) ** 2)) for k in names_}
ok &= np.isclose(TILT @ TILT, 2) and np.allclose([ctilt[k] for k in names_], [1, 0, 1, 0])
roty = field([np.cross(y_, v) for v in VERTS])
ok &= np.isclose(np.dot(TILT, roty) ** 2 / np.dot(roty, roty), 1)
# exact second derivatives at the rationally rotated octahedron (same tangent coordinates): every unit displacement and the tilt
ok &= set(diag) == {Fr(-315, 256)} and second([int(round(x)) for x in TILT]) == Fr(-165, 64)
ok &= all(sp.simplify(H * sp.Matrix([int(round(x)) for x in vec])) == sp.zeros(12, 1) for vec in LOR)    # H annihilates rotations, boosts
# the expansions of Eqs. (60) and (62)
thS = sp.Symbol("theta")
f60 = 24 * sp.cos(thS) ** 2 * (1 - sp.cos(thS)) / (28 - 21 * sp.cos(thS) + 11 * sp.cos(thS) ** 2 - 4 * sp.cos(thS) ** 3)
ser60 = sp.series(f60.subs(thS, sp.pi - tS), tS, 0, 4).removeO()
ser62 = sp.series(first62, tS, 0, 4).removeO()
ok &= sp.expand(ser60 - (sp.Rational(3, 4) - sp.Rational(315, 512) * tS ** 2)) == 0
ok &= sp.expand(ser62 - (sp.Rational(3, 4) - sp.Rational(165, 128) * tS ** 2)) == 0
lam_s = 2 * sp.Rational(-165, 128)
lam_sb = 4 * 2 * sp.Rational(-315, 512)
ok &= lam_s == sp.Rational(-165, 64) and lam_sb - lam_s == sp.Rational(-75, 32)
claims12 = [
    "rotations preserve lengths and map each kind of deformation to itself, so the squared length of the component of a displacement on each "
    "kind does not change when the displacement is rotated.",
    "On the tangent plane of one gluon it is a quadratic form that is invariant under the rotation by $90^\\circ$ about the axis of that gluon, "
    "and hence a multiple of the squared length of the displacement.",
    "Each component therefore has squared length $\\frac14$, and the Hessian of $X_h/L$ on the displacement is $\\frac14(\\mu_s+\\mu_b)$.",
    "$X_h/L=\\frac34-\\frac{315}{512}(\\pi-\\theta)^2+O((\\pi-\\theta)^4)$, so that $\\frac14(\\mu_s+\\mu_b)=-\\frac{315}{256}$.",
    "This displacement has squared length 2, of which 1 belongs to the rotation about $\\hat y$ and 1 to a shear, and "
    "$X_h/L=\\frac34-\\frac{165}{128}t^2+O(t^4)$, so that $\\mu_s=-\\frac{165}{64}$.",
    "Differentiating this once more at the octahedron, where all first derivatives vanish, shows that the Hessian of $X_h/L$ there vanishes "
    "whenever one of its two arguments is a rotation or a boost.",
]
miss12 = [c[:60] for c in claims12 if c not in SEC]
check("C16.12", "Hessian from the two families: rotations, boosts, shears, bendings orthonormal, 3 dimensions each; every single-gluon unit "
      "displacement has squared component 1/4 on each and exact second derivative -315/256; the tilt has squared length 2 (1 rotation about y, "
      "1 shear) and exact second derivative -165/64; H annihilates rotations and boosts; Eq. (60) gives 3/4 - (315/512)(pi-theta)^2, Eq. (62) "
      f"3/4 - (165/128)t^2, so mu_s = -165/64 and mu_b = -75/32; {len(claims12) - len(miss12)}/{len(claims12)} statements as printed",
      ok and not miss12)
for m_ in miss12:
    print("    missing:", m_)

# ---------------------------------------------------------------------------------------------------- C16.9
claims = [
    "The certificates prove the two bounds, but they do not say where the values $0$ and $\\frac34$ of $X_h/L$ come from, or why the octahedron is special. "
    "Three exact observations go some way toward an answer. None of them is needed for the proofs.",
    "The KK subspace at six points is the sum of the representations $(4,2)$, $(2^3)$ and $(3,1^3)$ of $S_6$, which are orthogonal to each other, and "
    "$\\Gamma_1/L$ takes the values $12/7$, $4$ and $-4$ on them (Table~\\ref{tab:spectra}).",
    "The representation $(3,1^3)$ is carried by the KK vectors whose SU(2) color factor $\\mathcal E$ vanishes",
    "The 24 rotations of the octahedron are Lorentz transformations that permute its six directions",
    "This is an instance of the principle of symmetric criticality~\\cite{Palais:1979rca}.",
    "Parity, which reverses every direction and also leaves $r_{\\rm MHV}$ unchanged, maps each shear to itself and each bending to its negative, "
    "so the Hessian does not couple the two kinds.",
    "Both are negative, and the octahedron is a strict local maximum, up to Lorentz transformations.",
    "for any momentum of gluon 6 and not only in the soft limit.",
    "as in soft-gluon emission~\\cite{Bassetto:1983mvz,Catani:1996vz}.",
    "and the floor says that the full-color radiation pattern never falls below $1-1/N^2$ times its leading-color part.",
    "the subleading part $\\Gamma_1$ of the forms vanishes on the unit vector of $k$.",
    "Let gluon 1 move along $+\\hat z$ and gluons $2,\\dots,5$ along $\\hat x$, $\\hat y$, $-\\hat x$ and $-\\hat y$, five vertices of the octahedron,",
    "Then, for every azimuth of gluon 6 and every $N$,",
    "The azimuth of gluon 6 has dropped out, and with $\\rho^2=(1-\\cos\\theta)/(1+\\cos\\theta)$ the ratio is Eq.~\\eqref{eq:slice} for $b=-3$.",
    "The zero at $\\rho=1$, where gluons $2,\\dots,6$ are concyclic, then comes out automatically, as the equality locus of Sec.~\\ref{sec:pairing} "
    "requires, and $\\frac34$ is the value of $X_h/L$ on the modes with $m=\\pm1$, the vector of the antipode of gluon 1.",
    "The ceiling is reached only at $\\theta=\\pi$, the octahedron.",
    "None of this proves the ceiling away from the two families, which rests on the certificate~\\eqref{eq:ceilcert}, but it shows where the value "
    "$\\frac34$ and the octahedron come from.",
]
missing = [c[:70] for c in claims if c not in SEC]
check("C16.9", f"Paper I's Sec. VI E as printed: {len(claims) - len(missing)}/{len(claims)} statements", not missing)
for m_ in missing:
    print("    missing:", m_)

summary("check_16_structure")
