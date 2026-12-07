"""Part 0 (spinor-helicity conventions): sigma matrices, index order of (1.94)/(1.98), bracket identities, polarizations,
and an independent Berends-Giele recursion with BHPZ's colour-ordered Feynman rules (tags C0.15 - C0.29, C0.26a).

Independent of amplab/ and crosscheck/: spinors from common.spinors (BHPZ (1.98) + (1.113)), everything else built here."""

import itertools
import re

import numpy as np
import sympy as sy

from common import O, RNG, canonical, check, paper_display, paper_source, rel, summary
from common import spinors as lam_of

SIG = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)   # Sigma^mu = (1, sigma)
ETA = np.diag([1.0, -1, -1, -1])
EPS = np.array([[0, 1], [-1, 0]])                                                                       # eps_{alpha beta}, eps_12 = +1
ang = lambda a, b: a[0] * b[1] - a[1] * b[0]
sqb = lambda a, b: -(a[0] * b[1] - a[1] * b[0])
dot = lambda a, b: a @ ETA @ b


def vec(V, literal=False):
    """Four-vector of a bispinor V[alpha, alphadot] (Statement 0.x); literal=True uses the transpose (literal reading of (1.94))."""
    V = V.T if literal else V
    return 0.5 * np.array([np.trace(SIG[m] @ V) for m in range(4)])


def pols(l, lt, mu, mut, literal=False):
    """(eps-, eps+) of BHPZ (1.124) as four-vectors."""
    ep = -np.sqrt(2) * np.outer(mu, lt) / ang(l, mu)
    em = np.sqrt(2) * np.outer(l, mut) / sqb(lt, mut)
    return vec(em, literal), vec(ep, literal)


def V3(p1, p2, p3):
    """Colour-ordered three-gluon vertex (1.149), g = 1, all momenta outgoing, upper indices."""
    E = np.linalg.inv(ETA)
    return 1j / np.sqrt(2) * (np.einsum("c,ab->abc", p1 - p2, E) + np.einsum("a,bc->abc", p2 - p3, E)
                              + np.einsum("b,ca->abc", p3 - p1, E))


E_ = np.linalg.inv(ETA)
V4 = 0.5j * (2 * np.einsum("ac,bd->abcd", E_, E_) - np.einsum("ab,cd->abcd", E_, E_) - np.einsum("ad,bc->abcd", E_, E_))
low = lambda v: ETA @ v


def amp(moms, epss, v3=V3, v4=V4, prop=-1j):
    """Berends-Giele: A(1..n) = eps_n . J-hat(1..n-1), propagator -i eta/P^2 (1.148); other vertices and propagator on request."""
    n = len(moms)
    J = {(i, i + 1): epss[i] for i in range(n - 1)}
    for L in range(2, n):
        for i in range(0, n - L):
            k = i + L
            Pk = sum(moms[i:k])
            cur = np.zeros(4, complex)
            for j in range(i + 1, k):
                cur += np.einsum("abc,a,b->c", v3(sum(moms[i:j]), sum(moms[j:k]), -Pk), low(J[(i, j)]), low(J[(j, k)]))
            for j in range(i + 1, k):
                for l in range(j + 1, k):
                    cur += np.einsum("abcd,a,b,c->d", v4, low(J[(i, j)]), low(J[(j, l)]), low(J[(l, k)]))
            J[(i, k)] = cur if k - i == n - 1 else prop * cur / dot(Pk, Pk)
    return low(epss[n - 1]) @ J[(0, n - 1)]


def event(nout, rng=RNG):
    """Real massless 2 -> nout momenta, all outgoing (legs 1, 2 incoming), exact momentum conservation."""
    out = []
    for _ in range(nout):
        v = rng.normal(size=3)
        out.append(np.concatenate([[np.linalg.norm(v)], v]))
    P = sum(out)
    M = np.sqrt(P[0] ** 2 - P[1:] @ P[1:])
    u = rng.normal(size=3); u /= np.linalg.norm(u)
    b = P[1:] / P[0]; g = 1 / np.sqrt(1 - b @ b)

    def boost(k):
        bp = b @ k[1:]
        return np.concatenate([[g * (k[0] + bp)], k[1:] + ((g - 1) * bp / (b @ b) + g * k[0]) * b])
    return [-boost(np.array([M / 2, *(M / 2 * u)])), -boost(np.array([M / 2, *(-M / 2 * u)]))] + out


REF = lam_of(np.array([1.0, 0.36, -0.48, 0.8]))


def amps_for(mom, order, h, ref=REF, lt_scale=None):
    sp = [lam_of(p) for p in mom]
    E = [pols(sp[i][0], sp[i][1], *ref) for i in range(len(mom))]
    return amp([mom[k - 1] for k in order], [E[k - 1][h[k - 1]] for k in order]), sp


def pt(sp, order, a, b):
    n = len(order)
    return 1j * ang(sp[a - 1][0], sp[b - 1][0]) ** 4 / np.prod([ang(sp[order[k] - 1][0], sp[order[(k + 1) % n] - 1][0]) for k in range(n)])


def antipt(sp, order, a, b):
    n = len(order)
    return (-1) ** n * 1j * sqb(sp[a - 1][1], sp[b - 1][1]) ** 4 / np.prod(
        [sqb(sp[order[k] - 1][1], sp[order[(k + 1) % n] - 1][1]) for k in range(n)])


# C0.15 sigma matrices
sbar = np.array([SIG[0], -SIG[1], -SIG[2], -SIG[3]])
sig = np.array([EPS @ s.T @ EPS.T for s in sbar])
check("C0.15", "(sigma^mu)_{a adot} = eps eps sbar = (1, sigma); Tr(sigma^mu sbar^nu) = 2 eta; eps^{ab} eps_{bc} = delta",
      max(np.abs(sig - SIG).max(), np.abs(np.einsum("mab,nba->mn", sig, sbar) - 2 * ETA).max(),
          np.abs(np.array([[0, -1], [1, 0]]) @ EPS - np.eye(2)).max()))

# C0.16 index order: our reading reproduces p; the literal one gives (p0, p1, -p2, p3); (1.112) with (sigma^mu)_{a adot}
mom = event(4)
dev_ours = dev_lit = dev_112 = 0
for p in mom:
    l, lt = lam_of(p)
    dev_ours = max(dev_ours, np.abs(vec(np.outer(l, lt)) - p).max())
    dev_lit = max(dev_lit, np.abs(vec(np.outer(l, lt), literal=True) - p * np.array([1, 1, -1, 1])).max())
    sandwich = np.array([l @ SIG[m] @ lt for m in range(4)])
    dev_112 = max(dev_112, np.abs(sandwich - 2 * p * np.array([1, 1, -1, 1])).max())
sp = [lam_of(p) for p in mom]
El = [pols(*sp[i], *REF, literal=True) for i in range(6)]
trans_lit = max(abs(dot(El[i][h], mom[i])) for i in range(6) for h in (0, 1))
A_lit = amp(mom, [El[i][x] for i, x in enumerate((0, 0, 1, 1, 1, 1))])
ratio_lit = A_lit / pt(sp, (1, 2, 3, 4, 5, 6), 1, 2)
check("C0.16", f"P = lam lam~^T = p0 + p.sigma (ours); literal (1.94) gives (p0,p1,-p2,p3), as does (1.112); literal polarizations "
      f"not transverse ({trans_lit:.1f}) and BG/PT = {ratio_lit:.2f} != 1",
      max(dev_ours, dev_lit, dev_112) < 1e-12 and trans_lit > 1e-3 and abs(ratio_lit - 1) > 1e-3)

# C0.18 - C0.20 bracket identities
dev = 0
for i, j in itertools.combinations(range(6), 2):
    dev = max(dev, rel(ang(sp[i][0], sp[j][0]) * sqb(sp[j][1], sp[i][1]), 2 * dot(mom[i], mom[j])),
              rel(np.linalg.det(np.outer(*sp[i]) + np.outer(*sp[j])), 2 * dot(mom[i], mom[j])))
check("C0.18", "s_ij = <ij>[ji] = det(P_i + P_j)", dev)
c = [RNG.normal(size=2) + 1j * RNG.normal(size=2) for _ in range(4)]
schout = ang(c[0], c[1]) * c[2] + ang(c[1], c[2]) * c[0] + ang(c[2], c[0]) * c[1]
schout2 = ang(c[0], c[1]) * ang(c[2], c[3]) + ang(c[1], c[2]) * ang(c[0], c[3]) + ang(c[2], c[0]) * ang(c[1], c[3])
check("C0.19", "Schouten: <12>l3 + <23>l1 + <31>l2 = 0 and its scalar form", max(np.abs(schout).max(), abs(schout2)))
mc = max(abs(sum(ang(sp[a][0], sp[i][0]) * sqb(sp[i][1], sp[b][1]) for i in range(6))) for a in range(6) for b in range(6))
check("C0.20", "momentum conservation: sum_i <ai>[ib] = 0 for all a, b (outgoing convention)", mc)

# C0.21 little group
order = (1, 2, 3, 4, 5, 6)
h = (0, 1, 0, 1, 1, 1)
A0, _ = amps_for(mom, order, h)
dev = 0
for leg, hel in ((0, -1), (1, +1)):
    t = 0.7 + 0.4j
    sp2 = [list(x) for x in sp]
    sp2[leg][0] = sp2[leg][0] * t; sp2[leg][1] = sp2[leg][1] / t
    E2 = [pols(sp2[i][0], sp2[i][1], *REF) for i in range(6)]
    A2 = amp(mom, [E2[i][h[i]] for i in range(6)])
    dev = max(dev, rel(A2, t ** (-2 * hel) * A0))
check("C0.21", "little group: A(t lam_i, lam~_i/t) = t^(-2h_i) A (BG, legs of both helicities)", dev)

# C0.22 polarization properties (both energy signs)
E = [pols(*sp[i], *REF) for i in range(6)]
r = vec(np.outer(*REF))
dev = 0
for i in range(6):
    em, ep = E[i]
    dev = max(dev, abs(dot(ep, mom[i])), abs(dot(em, mom[i])), abs(dot(ep, em) + 1), abs(dot(ep, ep)), abs(dot(em, em)),
              abs(dot(r, ep)), abs(dot(r, em)), np.abs(np.conj(ep) - em).max())
check("C0.22", "eps.p = 0, eps+.eps- = -1, eps^2 = 0, r.eps = 0, conj(eps+) = eps- (legs of both energy signs)", dev)

# C0.23 three-point amplitudes on complex kinematics
lt0 = RNG.normal(size=2) + 1j * RNG.normal(size=2)
L = [RNG.normal(size=2) + 1j * RNG.normal(size=2) for _ in range(2)]
cc = [1.0, 0.7 + 0.2j]
L.append(-(cc[0] * L[0] + cc[1] * L[1]))
Lt = [cc[0] * lt0, cc[1] * lt0, lt0]
m3 = [vec(np.outer(L[i], Lt[i])) for i in range(3)]
mu = (RNG.normal(size=2) + 1j * RNG.normal(size=2), RNG.normal(size=2) + 1j * RNG.normal(size=2))
E3 = [pols(L[i], Lt[i], *mu) for i in range(3)]
A3m = amp(m3, [E3[0][0], E3[1][0], E3[2][1]])
# anti-MHV_3: angle brackets parallel
l0 = RNG.normal(size=2) + 1j * RNG.normal(size=2)
LT = [RNG.normal(size=2) + 1j * RNG.normal(size=2) for _ in range(2)]
LT.append(-(cc[0] * LT[0] + cc[1] * LT[1]))
LL = [cc[0] * l0, cc[1] * l0, l0]
m3b = [vec(np.outer(LL[i], LT[i])) for i in range(3)]
E3b = [pols(LL[i], LT[i], *mu) for i in range(3)]
A3p = amp(m3b, [E3b[0][1], E3b[1][1], E3b[2][0]])
check("C0.23", "A3(1-2-3+) = i<12>^3/(<23><31>) (1.170); A3(1+2+3-) = -i[12]^3/([23][31]) (1.171); complex momenta",
      max(rel(A3m, 1j * ang(L[0], L[1]) ** 3 / (ang(L[1], L[2]) * ang(L[2], L[0]))),
          rel(A3p, -1j * sqb(LT[0], LT[1]) ** 3 / (sqb(LT[1], LT[2]) * sqb(LT[2], LT[0]))),
          np.abs(sum(m3)).max(), np.abs(sum(m3b)).max()))

# C0.24 Parke-Taylor (1.192) and anti-MHV (1.193), n = 4..7
dev = 0
for n in (4, 5, 6, 7):
    mm = event(n - 2)
    orders = [tuple(range(1, n + 1)), canonical(tuple(int(x) for x in RNG.permutation(np.arange(1, n + 1))))]
    for od in orders:
        for a, b in itertools.combinations(range(1, n + 1), 2):
            if n == 7 and (a, b) not in ((1, 2), (2, 5), (4, 7)):
                continue
            hm = tuple(0 if k in (a, b) else 1 for k in range(1, n + 1))
            Am, spn = amps_for(mm, od, hm)
            Ap, _ = amps_for(mm, od, tuple(1 - x for x in hm))
            dev = max(dev, rel(Am, pt(spn, od, a, b)), rel(Ap, antipt(spn, od, a, b)))
check("C0.24", "BG = (1.192) and (1.193) for n = 4..7, all helicity pairs (n <= 6), two orderings, two incoming legs", dev, tol=1e-9)

# C0.25 relations of input (I3) on BG amplitudes, six points, an NMHV configuration
hN = (0, 1, 0, 1, 0, 1)
Aord = {s: amps_for(mom, s, hN)[0] for s in O(6)}
scale = np.mean([abs(v) for v in Aord.values()])
rev = max(abs(Aord[canonical(tuple(reversed(s)))] - Aord[s]) for s in O(6)) / scale
u1 = max(abs(sum(Aord[canonical(tuple(sp_[:k + 1]) + (6,) + tuple(sp_[k + 1:]))] for k in range(5))) for sp_ in O(5)) / scale
s_ = lambda i, j: 2 * dot(mom[i - 1], mom[j - 1])
bcj = abs(sum(sum(s_(2, j) for j in range(3, i + 1)) * Aord[canonical(tuple([1] + list(range(3, i + 1)) + [2] + list(range(i + 1, 7))))]
              for i in range(3, 7))) / scale
from common import kk_matrix   # noqa: E402
K, basis = kk_matrix(6)
vecA = np.array([Aord[s] for s in O(6)])
kk = np.abs(K.astype(float) @ np.array([Aord[canonical(b)] for b in basis]) - vecA).max() / scale
cyc = abs(amps_for(mom, (2, 3, 4, 5, 6, 1), hN)[0] - Aord[(1, 2, 3, 4, 5, 6)]) / scale
check("C0.25", "BG NMHV (1-3-5-) at n=6: cyclicity, reflection (-1)^n, U(1) decoupling, KK, fundamental BCJ",
      max(rev, u1, bcj, kk, cyc), tol=1e-9)

# C0.26 Ward identity and reference independence
Ew = [list(e) for e in E]
Ew[2][0] = mom[2]
ward = abs(amp(mom, [Ew[i][hN[i]] for i in range(6)])) / abs(Aord[(1, 2, 3, 4, 5, 6)])
Aref = amps_for(mom, (1, 2, 3, 4, 5, 6), hN, ref=lam_of(np.array([1.0, -0.2, 0.7, 0.3])))[0]
check("C0.26", "Ward identity eps_3 -> p_3 gives 0; amplitude independent of the reference spinors",
      max(ward, rel(Aref, Aord[(1, 2, 3, 4, 5, 6)])), tol=1e-9)

# C0.26a reference shift of eps+ (BHPZ (1.127)): the shift is pure gauge, with the sign opposite to the printed one.
# Finite shift mu -> mu' = mu + dmu, exactly: eps+(mu') - eps+(mu) = -sqrt2 <dmu mu> / (<l mu><l mu'>) * P, P = l lt^T (rows undotted).
l1, l2, t1, t2, m1, m2, d1, d2, h = sy.symbols("l1 l2 t1 t2 m1 m2 d1 d2 h")
Ls, Ts, Ms, Ds = sy.Matrix([l1, l2]), sy.Matrix([t1, t2]), sy.Matrix([m1, m2]), sy.Matrix([d1, d2])
br = lambda a, b: a[0] * b[1] - a[1] * b[0]
epsS = lambda m: -sy.sqrt(2) * m * Ts.T / br(Ls, m)
Mp = Ms + Ds
fin = sy.simplify(epsS(Mp) - epsS(Ms) + sy.sqrt(2) * br(Ds, Ms) / (br(Ls, Ms) * br(Ls, Mp)) * Ls * Ts.T)
lin = sy.simplify(sy.diff(epsS(Ms + h * Ds), h).subs(h, 0) + sy.sqrt(2) * br(Ds, Ms) / br(Ls, Ms) ** 2 * Ls * Ts.T)
book = sy.simplify(sy.diff(epsS(Ms + h * Ds), h).subs(h, 0) - sy.sqrt(2) * br(Ds, Ms) / br(Ls, Ms) ** 2 * Ls * Ts.T)
schout = sy.simplify(Ds * br(Ls, Ms) - Ms * br(Ls, Ds) - br(Ds, Ms) * Ls)
ok = fin == sy.zeros(2, 2) and lin == sy.zeros(2, 2) and schout == sy.zeros(2, 1) and book != sy.zeros(2, 2)
check("C0.26a", "reference shift: d eps+ = p * (-sqrt2 <dmu mu>/<l mu>^2) exactly (SymPy, also finite shift); BHPZ (1.127) "
      "as printed (+sqrt2) is off by a sign; Schouten step: dmu<l mu> - mu<l dmu> = <dmu mu> l", 0.0 if ok else 1.0)

# C0.27 soft factor (2.24) on BG amplitudes: A_6(1-,2-,3+,q+,4-,5+) / [<3 4>/(<3q><q 4>) A_5(1-,2-,3+,4-,5+)] -> 1
def event_from(out):
    P = sum(out)
    M = np.sqrt(P[0] ** 2 - P[1:] @ P[1:])
    u = np.array([0.3, -0.2, 0.9]); u /= np.linalg.norm(u)
    b = P[1:] / P[0]; g = 1 / np.sqrt(1 - b @ b)

    def boost(k):
        bp = b @ k[1:]
        return np.concatenate([[g * (k[0] + bp)], k[1:] + ((g - 1) * bp / (b @ b) + g * k[0]) * b])
    return [-boost(np.array([M / 2, *(M / 2 * u)])), -boost(np.array([M / 2, *(-M / 2 * u)]))] + out


hard = [np.concatenate([[np.linalg.norm(v)], v]) for v in RNG.normal(size=(3, 3))]
kdir = np.array([1.0, 0.3, -0.5, 0.2]); kdir[1:] /= np.linalg.norm(kdir[1:])
m5 = event_from(hard)
A5 = amps_for(m5, (1, 2, 3, 4, 5), (0, 0, 1, 0, 1))[0]
devs = []
for d in (1e-3, 1e-4, 1e-5):
    q = d * kdir
    m6 = event_from([hard[0], q, hard[1], hard[2]])            # legs: 1, 2 incoming; 3 = hard0; 4 = q; 5, 6 = hard1, hard2
    A6, sp6 = amps_for(m6, (1, 2, 3, 4, 5, 6), (0, 0, 1, 1, 0, 1))
    S = ang(sp6[2][0], sp6[4][0]) / (ang(sp6[2][0], sp6[3][0]) * ang(sp6[3][0], sp6[4][0]))
    devs.append(abs(A6 / (S * A5) - 1))
check("C0.27", f"soft factor (2.24) on BG NMHV/anti-MHV amplitudes: deviations {devs[0]:.1e}, {devs[1]:.1e}, {devs[2]:.1e} ~ delta",
      devs[2] < devs[1] < devs[0] and devs[2] < 1e-3 and 5 < devs[1] / devs[2] < 20)

# C0.28 parity relation between MHV and anti-MHV amplitudes (BG, real momenta, two incoming legs)
dev = 0
for a, b in ((1, 2), (2, 5), (3, 6)):
    hm = tuple(0 if k in (a, b) else 1 for k in range(1, 7))
    Am = amps_for(mom, (1, 2, 3, 4, 5, 6), hm)[0]
    Ap = amps_for(mom, (1, 2, 3, 4, 5, 6), tuple(1 - x for x in hm))[0]
    dev = max(dev, rel(Ap, -np.conj(Am)))
check("C0.28", "A^anti-MHV(a,b) = -conj A^MHV(a,b) for real momenta (BG)", dev, tol=1e-9)

# C0.29 Paper I's Eqs. (A1)-(A3) and the propagator before (A3), as printed. They are parsed from Paper I's source and evaluated:
# nothing below knows the formulas, so a wrong sign, index, factor, bracket or map changes the amplitudes.
NUM = {"\\sqrt2": np.sqrt(2)}
number = lambda t: NUM[t] if t in NUM else float(t)


def printed_polarizations():
    """(A1): h -> function of (lam, lam~, mu, mu~) that returns the bispinor V[alpha, alphadot]."""
    sp_ = r"(\\tilde\\lambda|\\tilde\\mu|\\lambda|\\mu)_i"
    pat = (r"\\epsilon_\{([+-]),i\}\^\{\\dot\\alpha\\alpha\}=(-?)(\\sqrt2)\\frac\{" + sp_ + r"\^\{\\dot\\alpha\}" + sp_ +
           r"\^\\alpha\}\{(?:\\ang\{|(\[))" + sp_ + sp_ + r"[\]\}]\}")
    out = {}
    for h, sgn, root, dotted, undotted, square, a, b in re.findall(pat, paper_display("eq:polarizations")):
        def build(val, sgn=sgn, root=root, dotted=dotted, undotted=undotted, square=square, a=a, b=b):
            den = sqb(val[a], val[b]) if square else ang(val[a], val[b])
            return (-1 if sgn else 1) * NUM[root] * np.outer(val[undotted], val[dotted]) / den
        out[h] = lambda l, lt, mu, mut, build=build: build({"\\lambda": l, "\\tilde\\lambda": lt, "\\mu": mu, "\\tilde\\mu": mut})
    return out


def printed_map():
    """(A2): function that turns a bispinor V[alpha, alphadot], v^{dot a b} = V[b, a], into a four-vector."""
    text = paper_display("eq:bispinormap")
    half, body = re.search(r"v\^\\nu=\\tfrac1(\d)\\big\((.*)\\big\)", text).groups()
    comps = re.split(r",(?![^(]*\))", body)

    def apply(V):
        v = []
        for c in comps:
            fac = 1j if c.startswith("i(") else 1
            v.append(fac * sum((-1 if s_ == "-" else 1) * V[int(b) - 1, int(a) - 1]
                               for s_, a, b in re.findall(r"([+\-]?)v\^\{\\dot(\d)(\d)\}", c)))
        return np.array(v) / float(half)
    return len(comps), apply


def printed_rules():
    """(A3) at g_s = 1 and the propagator in the sentence before it: V_3 as a function, V_4 as an array, the factor of eta/k^2."""
    text = paper_display("eq:feynrules")
    t3, t4 = text.split("V_4", 1)
    d3 = re.search(r"V_3\^\{\\nu_1\\nu_2\\nu_3\}=\\frac\{ig_s\}\{([^}]*)\}\\big\[(.*)\\big\]", t3)
    d4 = re.search(r"\^\{\\nu_1\\nu_2\\nu_3\\nu_4\}=\\frac\{ig_s\^2\}\{([^}]*)\}\\big\[(.*)\\big\]", t4)
    terms3 = re.findall(r"([+\-]?)\(p_(\d)-p_(\d)\)\^\{\\nu_(\d)\}\\eta\^\{\\nu_(\d)\\nu_(\d)\}", d3.group(2))
    terms4 = re.findall(r"([+\-]?)(\d*)\\eta\^\{\\nu_(\d)\\nu_(\d)\}\\eta\^\{\\nu_(\d)\\nu_(\d)\}", d4.group(2))

    def v3(*p):
        out = np.zeros((4, 4, 4), complex)
        for s_, x, y, c, d, e in terms3:
            T = np.einsum("a,bc->abc", p[int(x) - 1] - p[int(y) - 1], E_)
            out += (-1 if s_ == "-" else 1) * np.moveaxis(T, [0, 1, 2], [int(c) - 1, int(d) - 1, int(e) - 1])
        return 1j / number(d3.group(1)) * out
    v4 = np.zeros((4, 4, 4, 4), complex)
    for s_, k, a, b, c, d in terms4:
        T = np.einsum("ab,cd->abcd", E_, E_)
        v4 += (-1 if s_ == "-" else 1) * float(k or 1) * np.moveaxis(T, [0, 1, 2, 3], [int(a) - 1, int(b) - 1, int(c) - 1, int(d) - 1])
    src = re.sub(r"\s+", "", paper_source())
    prop = re.search(r"\{?(-?)i\\eta_\{\\nu_1\\nu_2\}/\(k\^2\+i0\)", src)
    return len(terms3), len(terms4), v3, 1j / number(d4.group(1)) * v4, (-1j if prop.group(1) else 1j)


polP, (ncomp, mapP), (n3, n4, v3P, v4P, propP) = printed_polarizations(), printed_map(), printed_rules()
dev_map = dev_amp = 0
for n in (4, 5, 6):
    mm = event(n - 2)
    spn = [lam_of(p) for p in mm]
    dev_map = max(dev_map, max(np.abs(mapP(np.outer(*spn[i])) - mm[i]).max() for i in range(n)))      # Eq. (5) for both energy signs
    for sgn in ("MHV", "anti-MHV"):
        ref = [RNG.normal(size=2) + 1j * RNG.normal(size=2) for _ in range(2 * n)]                    # complex reference spinors, per leg
        for a, b in ((1, 2), (2, 4)):
            hel = ["-" if (k in (a, b)) == (sgn == "MHV") else "+" for k in range(1, n + 1)]
            E_P = [mapP(polP[hel[i]](*spn[i], ref[2 * i], ref[2 * i + 1])) for i in range(n)]
            od = tuple(range(1, n + 1))
            dev_amp = max(dev_amp, rel(amp(mm, E_P, v3P, v4P, propP), (pt if sgn == "MHV" else antipt)(spn, od, a, b)))
pp = [RNG.normal(size=4) + 1j * RNG.normal(size=4) for _ in range(3)]
dev_v = max(np.abs(v3P(*pp) - V3(*pp)).max(), np.abs(v4P - V4).max())
check("C0.29", "Paper I, Eqs. (A1)-(A3) and the propagator as printed (parsed and evaluated): (A2) maps lam~ lam to the momentum; the vertices are "
      "(1.149); amplitudes from the printed formulas alone = (1.192), (1.193) for n = 4, 5, 6, complex reference spinors",
      max(dev_map, dev_amp, dev_v) if set(polP) == {"+", "-"} and (ncomp, n3, n4) == (4, 3, 3) else 1.0, tol=1e-9)

summary("check_00b_spinors")
