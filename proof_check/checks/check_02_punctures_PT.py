"""Part 2: dictionary, Mandelstams, epsilon, concyclicity, Moebius, PT, eikonal, r_MHV (tags C2.x)."""

import itertools
import re

import numpy as np
import sympy as sp

from common import (C_N_matrix, O, PT, RNG, angle, check, latex_expr, massless, mdot, paper_text, random_punctures, rel,
                    reverse, spinors, square, summary)

# ------------------------------------------------------------------------------------------ dictionary
mom = massless(6, incoming=2)
L = [spinors(p) for p in mom]
t = [l[0][0] for l in L]
z = [l[0][1] / l[0][0] for l in L]
s = [np.sign(p[0]) for p in mom]
P = lambda zz: np.array([1 + abs(zz) ** 2, 2 * zz.real, 2 * zz.imag, 1 - abs(zz) ** 2])
check("C2.1", "p = (1/2) s |t|^2 (1+|z|^2, 2Re z, 2Im z, 1-|z|^2), both energy signs",
      max(rel(0.5 * s[i] * abs(t[i]) ** 2 * P(z[i]), mom[i]) for i in range(len(mom))))
zi_, zj_ = sp.symbols("z_i z_j")
xi_, yi_, xj_, yj_ = sp.symbols("x_i y_i x_j y_j", real=True)
Ps = lambda xx, yy: sp.Matrix([1 + xx**2 + yy**2, 2 * xx, 2 * yy, 1 - xx**2 - yy**2])
mink = lambda u, v: u[0] * v[0] - u[1] * v[1] - u[2] * v[2] - u[3] * v[3]
check("C2.2a", "P_i.P_j = 2|z_i - z_j|^2 and P_i.P_i = 0 (SymPy, real coordinates)",
      sp.expand(mink(Ps(xi_, yi_), Ps(xj_, yj_)) - 2 * ((xi_ - xj_)**2 + (yi_ - yj_)**2)) == 0
      and sp.expand(mink(Ps(xi_, yi_), Ps(xi_, yi_))) == 0)
dev = 0
for i, j in itertools.combinations(range(len(mom)), 2):
    sij = 2 * mdot(mom[i], mom[j])
    dev = max(dev, rel(s[i] * s[j] * abs(t[i] * t[j]) ** 2 * abs(z[i] - z[j]) ** 2, sij),
              rel(abs(z[i] - z[j]) ** 2, abs(sij) / abs(t[i] * t[j]) ** 2))
check("C2.2", "s_ij = s_i s_j |t_i t_j|^2 |z_ij|^2 and d_ij = |s_ij|/|t_i t_j|^2", dev)
M0 = sp.Matrix([[1, 0, 0, 1], [0, 2, 0, 0], [0, 0, 2, 0], [1, 0, 0, -1]])
x, y = sp.symbols("x y", real=True)
check("C2.3", "det M0 = -8 and M0 (1,x,y,x^2+y^2) = (1+|z|^2, 2x, 2y, 1-|z|^2) (SymPy)",
      M0.det() == -8 and sp.simplify(M0 * sp.Matrix([1, x, y, x**2 + y**2]) - sp.Matrix([1 + x**2 + y**2, 2 * x, 2 * y, 1 - x**2 - y**2])) == sp.zeros(4, 1))
Z = lambda zz: np.array([1, zz.real, zz.imag, abs(zz) ** 2])
dev = 0
for q in itertools.combinations(range(len(mom)), 4):
    eps = np.linalg.det(np.column_stack([mom[k] for k in q]))
    detZ = np.linalg.det(np.column_stack([Z(z[k]) for k in q]))
    dev = max(dev, rel(detZ, -2 * eps / np.prod([s[k] * abs(t[k]) ** 2 for k in q])))
check("C2.4", "det(Z_a..Z_d) = -2 eps(p_a..p_d) / prod s|t|^2 (all 15 quadruples)", dev)

# concyclic quadruples <-> dependent momenta; six momenta in a 3D subspace <-> all concyclic
def momentum(zz, tt, sg):
    return 0.5 * sg * abs(tt) ** 2 * P(zz)
c0, R = 0.3 - 0.2j, 1.7
circ = [c0 + R * np.exp(1j * a) for a in RNG.uniform(0, 2 * np.pi, 6)]
line = [0.4 + 1.1j + (0.8 - 0.3j) * u for u in RNG.normal(size=6)]
gen = list(RNG.normal(size=4) + 1j * RNG.normal(size=4))
dets = lambda pts: abs(np.linalg.det(np.column_stack([momentum(p_, 1.3, 1) for p_ in pts[:4]])))
sv = lambda pts: np.linalg.svd(np.column_stack([momentum(p_, 0.7 + k, (-1) ** k) for k, p_ in enumerate(pts)]), compute_uv=False)
check("C2.5", "concyclic/collinear quadruples dependent, generic ones not; 6 concyclic momenta span 3D",
      dets(circ) < 1e-12 and dets(line) < 1e-12 and dets(gen) > 1e-3 and sv(circ)[3] / sv(circ)[0] < 1e-12)

# C2.5a: plane u.n = d on the sphere <-> alpha + beta x + gamma y + delta |z|^2 = 0, and the plane test on directions
u1, u2, u3, dd = sp.symbols("u1 u2 u3 d", real=True)
nh = sp.Matrix([2 * x, 2 * y, 1 - x**2 - y**2]) / (1 + x**2 + y**2)
lhs = sp.expand((u1 * nh[0] + u2 * nh[1] + u3 * nh[2] - dd) * (1 + x**2 + y**2))
al_, be_, ga_, de_ = u3 - dd, 2 * u1, 2 * u2, -(u3 + dd)
ok = sp.simplify(lhs - (al_ + be_ * x + ga_ * y + de_ * (x**2 + y**2))) == 0
ok &= sp.simplify(sp.Matrix([be_ / 2, ga_ / 2, (al_ - de_) / 2, -(al_ + de_) / 2]) - sp.Matrix([u1, u2, u3, dd])) == sp.zeros(4, 1)
ok &= sp.simplify(sp.expand(nh.dot(nh)) - 1) == 0
dirs = lambda pts: np.array([[2 * p_.real, 2 * p_.imag, 1 - abs(p_) ** 2] for p_ in pts]) / (1 + np.abs(np.array(pts)) ** 2)[:, None]
aff = lambda pts: np.linalg.svd(np.column_stack([np.ones(len(pts)), dirs(pts)]), compute_uv=False)
ok &= aff(circ)[3] / aff(circ)[0] < 1e-12 and aff(line)[3] / aff(line)[0] < 1e-12 and aff(gen)[3] / aff(gen)[0] > 1e-3
check("C2.5a", "u.n = d  <->  (u3-d) + 2u1 x + 2u2 y - (u3+d)|z|^2 = 0 (SymPy, invertible); concyclic directions coplanar", ok)

# C2.5b-C2.5f: the examples after Statement 2.2 (own generator, so the later checks see the same RNG stream)
rx = np.random.default_rng(20261101)
iu = sp.I
zdir = lambda v: (v[0] + iu * v[1]) / (1 + v[2])                                                  # Sec. 0.6
ndir = lambda w: sp.Matrix([2 * sp.re(w), 2 * sp.im(w), 1 - sp.Abs(w) ** 2]) / (1 + sp.Abs(w) ** 2)    # (2.6)
pint = lambda w: sp.Matrix([1 + sp.Abs(w) ** 2, 2 * sp.re(w), 2 * sp.im(w), 1 - sp.Abs(w) ** 2])     # (2.1), s = +1, |t|^2 = 2
Zint = lambda w: sp.Matrix([1, sp.re(w), sp.im(w), sp.Abs(w) ** 2])
abgd = lambda d_, u_: (u_[2] - d_, 2 * u_[0], 2 * u_[1], -(u_[2] + d_))                              # (2.7)

pts = (0, 1, iu, 1 + iu, 2)
pe = {w: pint(w) for w in pts}
ok = [zdir(e) for e in ([1, 0, 0], [0, 1, 0], [0, 0, 1])] == [1, iu, 0]
ok &= list(ndir(1 + iu)) == [sp.Rational(2, 3), sp.Rational(2, 3), sp.Rational(-1, 3)]
ok &= list(ndir(2)) == [sp.Rational(4, 5), 0, sp.Rational(-3, 5)]
ok &= [sum(ndir(w)) for w in pts] == [1, 1, 1, 1, sp.Rational(1, 5)]
ok &= abgd(1, (1, 1, 1)) == (0, 2, 2, -2)
ok &= [sp.simplify(sp.Abs(w - (1 + iu) / 2) ** 2) for w in pts] == [sp.Rational(1, 2)] * 4 + [sp.Rational(5, 2)]
ok &= [list(pe[w]) for w in pts] == [[1, 0, 0, 1], [2, 2, 0, 0], [2, 0, 2, 0], [3, 2, 2, -1], [5, 4, 0, -3]]
ok &= [pe[w][0] - pe[w][1] - pe[w][2] - pe[w][3] for w in pts] == [0, 0, 0, 0, 4]
ok &= pe[0] + pe[1 + iu] == pe[1] + pe[iu] == sp.Matrix([4, 2, 2, 0])
Mex = sp.Matrix.hstack(pe[0], pe[1], pe[iu], pe[2])
ok &= Mex.row(2) == sp.Matrix([[0, 0, 2, 0]]) and Mex.extract([0, 1, 3], [0, 1, 3]).det() == -8 and Mex.det() == -16
ok &= sp.Matrix.hstack(*[Zint(w) for w in (0, 1, iu, 2)]).det() == 2 and sp.Rational(-1, 2) * 2 ** 4 * 2 == -16
ok &= sp.Matrix.hstack(*[Zint(w) for w in (0, 1, iu, 1 + iu)]).det() == 0
ev22 = [-np.array(pe[0], float).ravel(), -np.array(pe[1 + iu], float).ravel(),
        np.array(pe[1], float).ravel(), np.array(pe[iu], float).ravel()]                         # all outgoing
zev = [spinors(q)[0][1] / spinors(q)[0][0] for q in ev22]
ok &= not np.any(sum(ev22)) and max(abs(a - b) for a, b in zip(zev, (0, 1 + 1j, 1, 1j))) < 1e-12
check("C2.5b", "Example 1: axes on n1+n2+n3 = 1 <-> |z-(1+i)/2|^2 = 1/2; p(0)+p(1+i) = p(1)+p(i); det = -16 = -1/2 2^4 det Z", ok)

th, ph, ah = sp.symbols("theta phi a", real=True)
n3v = sp.Matrix([sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)])
z3s, z4s = zdir(n3v), zdir(-n3v)
half = lambda e: sp.simplify(sp.expand_trig(e.subs(th, 2 * ah)))                                  # theta = 2a
ok = half(z3s - sp.tan(th / 2) * sp.exp(iu * ph)) == 0 and half(z4s + sp.cot(th / 2) * sp.exp(iu * ph)) == 0
ok &= sp.simplify(z4s + 1 / sp.conjugate(z3s)) == 0
ok &= sp.simplify(sp.im(sp.expand_complex(sp.exp(-iu * ph) * z3s))) == 0
uv = (-sp.sin(ph), sp.cos(ph), 0)
ok &= sp.simplify(sp.Matrix(uv).dot(n3v)) == 0 and abgd(0, uv) == (0, -2 * sp.sin(ph), 2 * sp.cos(ph), 0)
dev = abs(spinors(-np.array([1, 0, 0, 1.]))[0][1])                                               # beam 1 at z = 0
for _ in range(5):                       # the outgoing pair from spinors (beam 2 sits at z = infinity, outside the chart)
    tt, pp, EE = rx.uniform(0.1, 3.0), rx.uniform(0, 2 * np.pi), rx.uniform(0.5, 2.0)
    nn = np.array([np.sin(tt) * np.cos(pp), np.sin(tt) * np.sin(pp), np.cos(tt)])
    w3, w4 = [spinors(EE * np.array([1, *v]))[0] for v in (nn, -nn)]
    z3n, z4n = w3[1] / w3[0], w4[1] / w4[0]
    dev = max(dev, abs(z3n - np.tan(tt / 2) * np.exp(1j * pp)), abs(z4n + 1 / np.conj(z3n)),
              abs((np.exp(-1j * pp) * z3n).imag), abs((np.exp(-1j * pp) * z4n).imag))
check("C2.5c", "Example 2: z3 = tan(th/2) e^{i ph}, z4 = -cot(th/2) e^{i ph} = -1/conj(z3), on Im(e^{-i ph} z) = 0; delta = 0",
      dev if ok else float("inf"))

yv, pTv = sp.symbols("y p_T", positive=True)
pr = sp.Matrix([pTv * sp.cosh(yv), pTv * sp.cos(ph), pTv * sp.sin(ph), pTv * sp.sinh(yv)])
ok = sp.simplify(sp.expand_complex((pr[1] + iu * pr[2]) / (pr[0] + pr[3]) - sp.exp(-yv + iu * ph)).rewrite(sp.exp)) == 0
ok &= sp.simplify((pr[0] + pr[3] - pTv * sp.exp(yv)).rewrite(sp.exp)) == 0 and sp.simplify(pr[3] - sp.tanh(yv) * pr[0]) == 0
a3, b3, g3, d3 = abgd(sp.tanh(yv), (0, 0, 1))
ok &= (b3, g3) == (0, 0) and sp.simplify((-a3 / d3 - sp.exp(-2 * yv)).rewrite(sp.exp)) == 0
y0 = 0.7
ring = []
for k, phi in enumerate(rx.uniform(0, 2 * np.pi, 6)):                                         # both energy signs
    q = rx.uniform(0.5, 2.0) * np.array([np.cosh(y0), np.cos(phi), np.sin(phi), np.sinh(y0)])
    ring.append((q if k % 2 else -q, phi))
dev = 0
for q, phi in ring:
    l_ = spinors(q)[0]
    dev = max(dev, abs(l_[1] / l_[0] - np.exp(-y0 + 1j * phi)), abs(abs(l_[0]) ** 2 - np.hypot(q[1], q[2]) * np.exp(y0)))
Rg = np.column_stack([q for q, _ in ring])
svr = np.linalg.svd(Rg, compute_uv=False)
svo = np.linalg.svd(np.column_stack([Rg, 1.3 * np.array([np.cosh(-0.4), np.cos(1.0), np.sin(1.0), np.sinh(-0.4)])]),
                    compute_uv=False)
ok &= svr[3] / svr[0] < 1e-12 and svr[2] / svr[0] > 1e-3 and svo[3] / svo[0] > 1e-3
Dl = -y0                                                                                           # boost along e3, rapidity Delta
Bz = np.array([[np.cosh(Dl), 0, 0, np.sinh(Dl)], [0, 1, 0, 0], [0, 0, 1, 0], [np.sinh(Dl), 0, 0, np.cosh(Dl)]])
Mb = np.diag([np.exp(Dl / 2), np.exp(-Dl / 2)])
for q, _ in ring:
    l_, lb = spinors(q)[0], spinors(Bz @ q)[0]
    dev = max(dev, abs(lb[1] / lb[0] - np.exp(-Dl) * l_[1] / l_[0]), abs(abs(lb[0]) ** 2 - np.exp(Dl) * abs(l_[0]) ** 2),
              np.abs(Mb @ l_ - lb).max(), abs((Bz @ q)[3]) / abs(q[0]))
check("C2.5d", "Example 3: z = e^{-y+i phi}, |t|^2 = pT e^y (both signs); ring p3 = tanh(y) p0 <-> |z| = e^{-y}, rank 3 "
      "(+ one off the ring: 4); boost z -> e^{-D} z, M = diag(e^{D/2}, e^{-D/2})", dev if ok else float("inf"))


def three_body(rng, planar):
    """2 -> 3 in the centre-of-mass frame, beams along +-e3, all momenta outgoing; planar: jets in the (x, z) plane."""
    E = 3.0
    Pcm = np.array([2 * E, 0, 0, 0])
    while True:
        if planar:
            a1, a2 = rng.uniform(0, 2 * np.pi, 2)
            n1, n2 = np.array([np.sin(a1), 0, np.cos(a1)]), np.array([np.sin(a2), 0, np.cos(a2)])
        else:
            n1, n2 = [v / np.linalg.norm(v) for v in rng.normal(size=(2, 3))]
        k1 = rng.uniform(0.5, 2.5) * np.array([1, *n1])
        e2 = np.array([1, *n2])
        E2 = mdot(Pcm - k1, Pcm - k1) / (2 * mdot(Pcm - k1, e2))                                  # (Pcm - k1 - E2 e2)^2 = 0
        k3 = Pcm - k1 - E2 * e2
        if E2 > 0 and k3[0] > 0:
            return [-E * np.array([1, 0, 0, 1.]), -E * np.array([1, 0, 0, -1.]), k1, E2 * e2, k3]


def boost_to(v):
    """Lorentz transformation to the frame that moves with velocity v."""
    v = np.asarray(v, float)
    g = 1 / np.sqrt(1 - v @ v)
    L = np.eye(4)
    L[0, 0], L[0, 1:], L[1:, 0] = g, -g * v, -g * v
    L[1:, 1:] += (g - 1) * np.outer(v, v) / (v @ v)
    return L


minors = lambda ev: [np.linalg.det(np.column_stack([ev[j] for j in range(5) if j != k - 1])) for k in range(1, 6)]
Znorm = lambda w: (lambda c: c / np.linalg.norm(c))(np.array([1, w.real, w.imag, abs(w) ** 2]))
dev, ok = 0, True
for _ in range(5):
    ev = three_body(rx, planar=False)
    Dk = minors(ev)
    dev = max(dev, max(abs(Dk[k - 1] - (-1) ** (k + 1) * Dk[4]) for k in range(1, 6)) / abs(Dk[4]),
              np.abs(sum(ev)).max(), max(abs(mdot(p_, p_)) for p_ in ev))
    ok &= np.linalg.svd(np.column_stack(ev), compute_uv=False)[3] > 1e-3 * np.abs(ev).max()        # D_5 != 0: rank 4
evp = three_body(rx, planar=True)
ok &= all(abs((spinors(p_)[0][1] / spinors(p_)[0][0]).imag) < 1e-12 for p_ in evp[2:])              # c.m. jets: real z
evb = [boost_to([0.3, -0.2, 0.25]) @ p_ for p_ in evp]
svb = np.linalg.svd(np.column_stack(evb), compute_uv=False)
zb = [spinors(p_)[0][1] / spinors(p_)[0][0] for p_ in evb]
dev = max(dev, max(abs(d_) for d_ in minors(evb)) / np.abs(evb).max() ** 4, svb[3] / svb[0],
          max(abs(np.linalg.det(np.column_stack([Znorm(zb[j]) for j in qd]))) for qd in itertools.combinations(range(5), 4)))
ok &= svb[2] / svb[0] > 1e-3
check("C2.5e", "Example 4: D_k = (-1)^{k+1} D_5 on random 2->3 events (rank 4); a boosted planar event has all D_k = 0, "
      "rank 3, concyclic z", dev if ok else float("inf"))

wv = np.diag([1., -1, -1, -1]) @ np.linalg.svd(np.column_stack(evb).T)[2][-1]                     # w.p = 0 for all five
dw, uw = wv[0], wv[1:]
Lw = boost_to(dw * uw / (uw @ uw))
w1, mom1 = Lw @ wv, [Lw @ p_ for p_ in evb]
Ptot = -(evb[0] + evb[1])
w_ex1, p_ex1 = np.array([1., 1, 1, 1]), [np.array(pe[w], float).ravel() for w in (0, 1, iu, 1 + iu)]
dev = max(max(abs(mdot(wv, p_)) for p_ in evb) / np.abs(evb).max(), abs(w1[0]),
          max(abs(w1[1:] @ p_[1:]) for p_ in mom1) / np.abs(mom1).max(), abs((boost_to(Ptot[1:] / Ptot[0]) @ wv)[0]),
          max(abs(mdot(w_ex1, p_)) for p_ in p_ex1), abs((boost_to([1 / 3, 1 / 3, 1 / 3]) @ w_ex1)[0]))
ok = mdot(wv, wv) < 0 and np.linalg.norm(dw * uw / (uw @ uw)) < 1 and mdot(w_ex1, w_ex1) == -2
check("C2.5f", "planar frame: w spacelike, v = d u/|u|^2 gives w' = (0, u') and momenta orthogonal to u'; w^0 = 0 in the c.m. "
      "frame; Example 1: w = (1,1,1,1), v = (1,1,1)/3", dev if ok else float("inf"))

# ------------------------------------------------------------------------------------------ Moebius (SymPy)
al, be, ga, de, zi, zj, tsym = sp.symbols("alpha beta gamma delta z_i z_j t")
Msp = sp.Matrix([[de, ga], [be, al]])
lam_ = tsym * sp.Matrix([1, zi])
lp = Msp * lam_
mob = lambda w: (al * w + be) / (ga * w + de)
check("C2.6", "M lambda = t(gz+d) (1, (az+b)/(gz+d)) (SymPy)",
      sp.simplify(lp[0] - tsym * (ga * zi + de)) == 0 and sp.simplify(lp[1] / lp[0] - mob(zi)) == 0)
# C2.6a: the sentence of Paper I, Sec. II B, as printed. Its matrix and its map are read from the source and evaluated; the map
# must be the action of the matrix on lambda = t(1, z), and the matrix must act on momenta as a Lorentz transformation.
txt = paper_text()
entries = re.search(r"acts on undotted spinors as \$\\lambda\\mapsto M\\lambda\$, with \$M=\\big\(\\begin\{smallmatrix\}(.*?)&(.*?)"
                    r"\\\\(.*?)&(.*?)\\end\{smallmatrix\}\\big\) ?\\in\{\\rm SL\}\(2,\\mathbb C\)\$", txt).groups()
numr, denr = re.search(r"M\\\"obius transformations \$z\\mapsto\((.*?)\)/\((.*?)\)\$", txt).groups()
Mpr = sp.Matrix(2, 2, [latex_expr(e) for e in entries])
z_ = sp.Symbol("z")
lpr = Mpr * sp.Matrix([1, z_])
ok = sp.simplify(lpr[1] / lpr[0] - latex_expr(numr) / latex_expr(denr)) == 0 and sp.expand(lpr[0] - latex_expr(denr)) == 0
ok &= sp.expand(Mpr.det() - (al * de - be * ga)) == 0
eta4, dev = np.diag([1., -1, -1, -1]), 0.0
four = lambda lt, l: np.array([lt[0] * l[0] + lt[1] * l[1], lt[1] * l[0] + lt[0] * l[1], 1j * (lt[1] * l[0] - lt[0] * l[1]),
                               lt[0] * l[0] - lt[1] * l[1]]) / 2                                  # Eq. (A2) of Paper I
for _ in range(20):
    a_, b_, c_ = RNG.normal(size=3) + 1j * RNG.normal(size=3)
    sub_ = {al: a_, be: b_, ga: c_, de: (1 + b_ * c_) / a_}
    Mn = np.array(Mpr.subs(sub_), dtype=complex)
    moved = [four(Mn.conj() @ lt, Mn @ l) for l, lt in L]
    Lam = np.column_stack(moved[:4]) @ np.linalg.inv(np.column_stack(mom[:4]))
    scale = np.abs(Lam).max()
    dev = max(dev, np.abs(np.imag(Lam)).max() / scale, np.abs(Lam.T @ eta4 @ Lam - eta4).max() / scale ** 2,
              abs(np.linalg.det(Lam) - 1) / scale ** 2, max(rel(Lam @ mom[i], moved[i]) for i in range(len(mom))))
    ok &= Lam[0, 0].real >= 1 - 1e-9
    for i in range(len(mom)):
        ln = Mn @ L[i][0]
        val = complex((latex_expr(numr) / latex_expr(denr)).subs(sub_).subs(z_, z[i]))
        dev = max(dev, abs(ln[1] / ln[0] - val) / abs(val))
check("C2.6a", "Paper I, Sec. II B, as printed: the matrix M (det = ad - bc) gives the printed Moebius map and a proper "
      "orthochronous Lorentz transformation of the momenta, both energy signs", dev if ok else float("inf"), tol=1e-9)
diff = sp.simplify(sp.together(mob(zi) - mob(zj) - (al * de - be * ga) * (zi - zj) / ((ga * zi + de) * (ga * zj + de))))
check("C2.7", "z'_i - z'_j = (ad-bc)(z_i - z_j)/((g z_i+d)(g z_j+d)) (SymPy)", diff == 0)
check("C2.8", "PT_(sigma^R) = (-1)^n PT_sigma, n = 3..7",
      max(rel(PT(reverse(sg), zz), (-1) ** n * PT(sg, zz)) for n in range(3, 8) for zz in [random_punctures(n)] for sg in O(n)))
n = 5
zs = sp.symbols("z1:6")
zmap = {k + 1: zs[k] for k in range(n)}
sl = {al: sp.Rational(2), be: sp.Rational(3), ga: sp.Rational(5), de: sp.Rational(8)}   # ad - bc = 1
zp = {k: mob(v).subs(sl) for k, v in zmap.items()}
fac = sp.prod([((ga * v + de) ** 2).subs(sl) for v in zmap.values()])
okw = all(sp.simplify(PT(sg, zp) - fac * PT(sg, zmap)) == 0 for sg in O(n)[:6])
check("C2.9", "PT_sigma(z') = prod (g z_i + d)^2 PT_sigma(z) (SymPy, n=5, exact SL(2,Q) map)", okw)

# eikonal identity (SymPy, m = 3..6) and soft factor
ok = True
for m in range(3, 7):
    xs = sp.symbols(f"x1:{m + 1}")
    xm = {k + 1: xs[k] for k in range(m)}
    pleg = m
    for sg in O(m):
        k = sg.index(pleg)
        a_, b_ = sg[k - 1], sg[(k + 1) % m]
        sgp = tuple(l for l in sg if l != pleg)
        e = lambda j: 1 / (xm[pleg] - xm[j])
        ok &= sp.simplify(PT(sg, xm) - PT(sgp, xm) * (e(b_) - e(a_))) == 0
xs4 = sp.symbols("x1:5"); x4m = {k + 1: xs4[k] for k in range(4)}
check("C2.10a", "PT_(1243) = PT_(123) [1/(x4-x3) - 1/(x4-x2)] (SymPy)",
      sp.simplify(PT((1, 2, 4, 3), x4m) - PT((1, 2, 3), x4m) * (1 / (xs4[3] - xs4[2]) - 1 / (xs4[3] - xs4[1]))) == 0)
check("C2.12a", "PT_(1423) + PT_(1243) + PT_(1234) = 0 (SymPy)",
      sp.simplify(PT((1, 4, 2, 3), x4m) + PT((1, 2, 4, 3), x4m) + PT((1, 2, 3, 4), x4m)) == 0)
check("C2.10", "PT_sigma = PT_(sigma minus p) [e_b(x_p) - e_a(x_p)] for every insertion, m = 3..6 (SymPy)", ok)
ta, tb, tp, za, zb, zp_ = sp.symbols("t_a t_b t_p z_a z_b z_p")
ang = lambda ti, tj, zi_, zj_: ti * tj * (zj_ - zi_)
soft = ang(ta, tb, za, zb) / (ang(ta, tp, za, zp_) * ang(tp, tb, zp_, zb))
check("C2.11", "<ab>/(<ap><pb>) = -t_p^-2 [e_b(z_p) - e_a(z_p)] (SymPy)",
      sp.simplify(soft + tp ** -2 * (1 / (zp_ - zb) - 1 / (zp_ - za))) == 0)
dev = 0
for m in range(3, 8):
    zz = random_punctures(m)
    for sgp in O(m - 1):
        tot = 0
        for k in range(m - 1):
            sg = list(sgp); sg.insert(k + 1, m)
            tot += PT(tuple(sg), zz)
        dev = max(dev, abs(tot) / max(abs(PT(tuple(list(sgp) + [m]), zz)), 1e-300))
check("C2.12", "sum over the m-1 insertions of a leg: sum PT = 0, m = 3..7", dev)

# ------------------------------------------------------------------------------------------ MHV, r_MHV
n = 6
mom = massless(4, incoming=2)
L = [spinors(p) for p in mom]
t = np.array([l[0][0] for l in L]); z = {i + 1: L[i][0][1] / L[i][0][0] for i in range(n)}
den = lambda sg, br: np.prod([br(sg[k], sg[(k + 1) % n]) for k in range(n)])
ab = lambda i, j: angle(L[i - 1][0], L[j - 1][0])
sq = lambda i, j: square(L[i - 1][1], L[j - 1][1])
orders = O(n)
PTv = np.array([PT(sg, z) for sg in orders])
pref = np.prod(t ** -2.0)
dev = 0
for a, b in itertools.combinations(range(1, n + 1), 2):
    A = np.array([1j * ab(a, b) ** 4 / den(sg, ab) for sg in orders])
    dev = max(dev, rel(A, (-1) ** n * 1j * ab(a, b) ** 4 * pref * PTv))
gc = complex(RNG.normal(), RNG.normal())                              # a random complex coupling g_s
dev_g = 0
for a, b in itertools.combinations(range(1, n + 1), 2):
    Ag = np.array([1j * gc ** (n - 2) * ab(a, b) ** 4 / den(sg, ab) for sg in orders])
    dev_g = max(dev_g, rel(Ag, (-1) ** n * 1j * gc ** (n - 2) * ab(a, b) ** 4 * pref * PTv))
check("C2.13", "A^MHV_sigma = (-1)^n i g_s^(n-2) <ab>^4 prod t^-2 PT_sigma(z), all 15 helicity pairs, g_s = 1 and a random complex g_s",
      max(dev, dev_g))
C = C_N_matrix(n, 3).astype(float)
r = lambda v: (v.conj() @ C @ v).real / (3 ** n * (v.conj() @ v).real)
rPT = r(PTv)
dev = 0
for a, b in itertools.combinations(range(1, n + 1), 2):
    A = np.array([1j * ab(a, b) ** 4 / den(sg, ab) for sg in orders])
    Abar = np.array([(-1) ** n * 1j * sq(a, b) ** 4 / den(sg, sq) for sg in orders])
    dev = max(dev, abs(r(A) - rPT), abs(r(Abar) - rPT), abs(r(gc ** (n - 2) * A) - rPT),
              rel(Abar, 1j * sq(a, b) ** 4 * np.conj(np.array([1 / den(sg, ab) for sg in orders]))))
check("C2.15", "anti-MHV = i [ab]^4 conj(A-hat); r(MHV) = r(anti-MHV) = r(PT), all pairs; r unchanged by the coupling factor g_s^(n-2)",
      dev)
g = RNG.normal(size=4) + 1j * RNG.normal(size=4)
Mg = np.array([[g[0], g[1]], [g[2], g[3]]]); Mg /= np.sqrt(np.linalg.det(Mg))
de_, ga_, be_, al_ = Mg[0, 0], Mg[0, 1], Mg[1, 0], Mg[1, 1]
zprime = {k: (al_ * v + be_) / (ga_ * v + de_) for k, v in z.items()}
check("C2.14", "r_MHV = PT^dag C_N PT/(N^n PT^dag PT) is invariant under a random SL(2,C) map",
      abs(r(np.array([PT(sg, zprime) for sg in orders])) - rPT))

summary("check_02_punctures_PT")
