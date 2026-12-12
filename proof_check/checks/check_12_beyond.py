"""Part 12: collinear limits, parity, NMHV, BCJ subspace, real scattering-equation solutions, Sec. VII statements, the failure of
the partial-sum form of the all-n conjecture at n = 10, and a seven-gluon NMHV event far below the floor (tags C12.x)."""

import itertools
import os
import sys

import numpy as np

from common import C_N_matrix, O, PT, RNG, canonical, check, compose, cycles, hat, inverse, kk_matrix, random_punctures, summary


def r_of(v, C, N, n):
    return (v.conj() @ C @ v).real / (N ** n * (v.conj() @ v).real)


# C12.1 collinear limit r_n -> r_(n-1)
dev = 0
for n in (5, 6, 7):
    for N in (2, 3):
        Cn, Cm = C_N_matrix(n, N).astype(float), C_N_matrix(n - 1, N).astype(float)
        zp = random_punctures(n - 1)
        rm = r_of(np.array([PT(s, zp) for s in O(n - 1)]), Cm, N, n - 1)
        j = int(RNG.integers(1, n))
        z = dict(zp); z[n] = zp[j] + 1e-7 * np.exp(1j * RNG.uniform(0, 6.3))
        rn = r_of(np.array([PT(s, z) for s in O(n)]), Cn, N, n)
        dev = max(dev, abs(rn - rm))
check("C12.1", "r_n(z', z_n -> z_j) -> r_(n-1)(z') at distance 1e-7 (n = 5, 6, 7; N = 2, 3)", dev, tol=1e-5)

# C12.2 parity
C6 = C_N_matrix(6, 3).astype(float)
dev = 0
for _ in range(20):
    z = random_punctures(6)
    zb = {k: np.conj(v) for k, v in z.items()}
    za = {k: -1 / np.conj(v) for k, v in z.items()}
    r0 = r_of(np.array([PT(s, z) for s in O(6)]), C6, 3, 6)
    dev = max(dev, abs(r_of(np.array([PT(s, zb) for s in O(6)]), C6, 3, 6) - r0),
              abs(r_of(np.array([PT(s, za) for s in O(6)]), C6, 3, 6) - r0))
check("C12.2", "parity: r(conj z) = r(-1/conj z) = r(z)", dev)

# C12.3 NMHV violation of the holomorphic colour sum (exact generator, amplab)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from amplab.fastgen import NMHV, ORDERS, amplitudes   # noqa: E402
from amplab.kinematics import two_to_n                 # noqa: E402
ords = [tuple(x + 1 for x in o) for o in ORDERS]
Cg = np.array([[3 ** cycles(compose(hat(s), inverse(hat(t)))) for t in ords] for s in ords], float)
lam6 = 3 ** 6 - 3 ** 4
mom = np.array([two_to_n(4, 1.0, np.random.default_rng(1)) for _ in range(20)])
A = amplitudes(mom)
devs = [abs(A[p, h] @ Cg @ A[p, h] / (lam6 * (A[p, h] @ A[p, h])) - 1) for p in range(20) for h in NMHV[:6]]
check("C12.3", f"NMHV: max |A^T C A/(lambda A^T A) - 1| = {max(devs):.2f} (the holomorphic colour sum is MHV-specific)", max(devs) > 0.1)


# C12.4 BCJ subspace
def momenta(D, n=6):
    out = []
    for _ in range(n - 2):
        v = RNG.normal(size=D - 1)
        out.append(np.concatenate([[np.linalg.norm(v)], v]))
    P = sum(out)
    M = np.sqrt(P[0] ** 2 - P[1:] @ P[1:])
    u = RNG.normal(size=D - 1); u /= np.linalg.norm(u)
    beta = P[1:] / P[0]; g = 1 / np.sqrt(1 - beta @ beta)

    def boost(k):
        bp = beta @ k[1:]
        return np.concatenate([[g * (k[0] + bp)], k[1:] + ((g - 1) * bp / (beta @ beta) + g * k[0]) * beta])
    return [-boost(np.concatenate([[M / 2], M / 2 * u])), -boost(np.concatenate([[M / 2], -M / 2 * u]))] + out


dot = lambda p, q: p[0] * q[0] - p[1:] @ q[1:]
o6 = O(6); idx = {s: k for k, s in enumerate(o6)}
K6, _ = kk_matrix(6); K6 = K6.astype(float)
ok, mins = True, []
for D in (4, 10):
    for _ in range(4):
        p = momenta(D)
        s = lambda i, j: 2 * dot(p[i - 1], p[j - 1])
        rows = []
        for perm in itertools.permutations(range(1, 7)):
            Lb = lambda k: perm[k - 1]
            row = np.zeros(120)
            for i in range(3, 7):
                coef = sum(s(Lb(2), Lb(j)) for j in range(3, i + 1))
                seq = [1] + list(range(3, i + 1)) + [2] + list(range(i + 1, 7))
                row[idx[canonical(tuple(Lb(x) for x in seq))]] += coef
            rows.append(row)
        R = np.array(rows)
        null = np.linalg.svd(R @ K6)[2]
        sv = np.linalg.svd(R @ K6, compute_uv=False)
        rank = int((sv > 1e-9 * sv[0]).sum())
        ok &= rank == 18
        Bv = K6 @ null[rank:].T                   # 120 x 6 basis of the BCJ subspace
        Qb, _ = np.linalg.qr(Bv)
        mins.append(np.linalg.eigvalsh(Qb.T @ (C6 / 3 ** 6) @ Qb).min())
        if D == 4:                                # MHV Parke-Taylor vector of these momenta lies in it
            from common import spinors
            lam = [spinors(q)[0] for q in p]
            z = {k + 1: lam[k][1] / lam[k][0] for k in range(6)}
            v = np.array([PT(s_, z) for s_ in o6])
            ok &= np.linalg.norm(R @ v) < 1e-8 * np.linalg.norm(np.abs(R) @ np.abs(v))
check("C12.4", f"BCJ subspace dim 6 (D = 4, 10); PT vectors inside (D = 4); min eigenvalue of C_N/N^6 = {min(mins):.12f} >= 8/9",
      ok and min(mins) >= 8 / 9 - 1e-10)

# C12.5 quadratic vanishing (n = 6, 7), Gamma_1 >= 0 at n = 7 on PT vectors, < 0 on generic KK vectors
ok = True
for n in (6, 7):
    o = O(n)
    c = np.array([[cycles(compose(hat(s), inverse(hat(t)))) for t in o] for s in o])
    MG1 = np.isin(c, (n, n - 2)).astype(float)
    base = {k + 1: x for k, x in enumerate(RNG.normal(size=n - 1))}       # n-1 real punctures
    base[n] = complex(RNG.normal(), RNG.normal())
    xi = RNG.normal(size=n - 1)
    g = []
    for e in (1e-3, 5e-4, 2.5e-4):
        z = dict(base)
        for k in range(1, n):
            z[k] = base[k] + 1j * e * xi[k - 1]
        v = np.array([PT(s, z) for s in o])
        g.append((v.conj() @ MG1 @ v).real / (v.conj() @ v).real)
    slopes = np.diff(np.log(g)) / np.diff(np.log([1e-3, 5e-4, 2.5e-4]))
    ok &= bool(np.all(np.abs(slopes - 2) < 0.05))
    if n == 7:
        vals = []
        for _ in range(30):
            z = random_punctures(7)
            v = np.array([PT(s, z) for s in o])
            vals.append((v.conj() @ MG1 @ v).real / (v.conj() @ v).real)
        K7, _ = kk_matrix(7); K7 = K7.astype(float)
        neg = []
        for _ in range(30):
            v = K7 @ (RNG.normal(size=120) + 1j * RNG.normal(size=120))
            neg.append((v.conj() @ MG1 @ v).real / (v.conj() @ v).real)
        ok &= min(vals) > 0 and min(neg) < 0
check("C12.5", "Gamma_1/L ~ eps^2 near the locus (n = 6, 7); Gamma_1 >= 0 on MHV at n = 7; Gamma_1 < 0 on some KK vectors", ok)


# C12.6-C12.8: the BCJ floor depends on the scattering channel (2 -> 4 versus 3 -> 3); 6 November 2026
def kinematics(D, incoming, rng):
    """Six real massless momenta in R^{1,D-1} summing to zero, with E < 0 exactly on the legs in `incoming` (1-based)."""
    met = np.array([1.0] + [-1.0] * (D - 1))
    mdotD = lambda a, b: np.sum(a * b * met)
    sign = np.array([-1.0 if i + 1 in incoming else 1.0 for i in range(6)])

    def null():
        v = rng.normal(size=D - 1)
        return np.concatenate([[1.0], v / np.linalg.norm(v)])
    while True:
        ps = [sign[i] * rng.exponential() * null() for i in range(4)]
        P = sum(ps); n5 = null()
        if abs(mdotD(P, n5)) < 1e-6:
            continue
        p5 = -mdotD(P, P) / (2 * mdotD(P, n5)) * n5
        mom = np.array(ps + [p5, -P - p5])
        if np.all(np.sign(mom[:, 0]) == sign):
            return mom, met


def bcj_basis(mom, met):
    """Orthonormal 120 x 6 basis of the BCJ subspace (as in C12.4), from the Mandelstam invariants of mom."""
    s = lambda i, j: 2 * np.sum(mom[i - 1] * mom[j - 1] * met)
    rows = []
    for perm in itertools.permutations(range(1, 7)):
        row = np.zeros(120)
        for i in range(3, 7):
            coef = sum(s(perm[1], perm[j - 1]) for j in range(3, i + 1))
            seq = [1] + list(range(3, i + 1)) + [2] + list(range(i + 1, 7))
            row[idx[canonical(tuple(perm[x - 1] for x in seq))]] += coef
        rows.append(row)
    M = np.array(rows) @ K6
    sv, null = np.linalg.svd(M)[1:]
    return np.linalg.qr(K6 @ null[int((sv > 1e-9 * sv[0]).sum()):].T)[0]


c6 = np.array([[cycles(compose(hat(s_), inverse(hat(t_)))) for t_ in o6] for s_ in o6])
GAM6 = np.isin(c6, (6, 4)).astype(float)                    # 1 + G_1: Gamma_1 = A^dag GAM6 A
rng6 = np.random.default_rng(20261106)

# C12.6 N drops out at six points: lambda_min(C_N/N^6 on BCJ) = (1 - N^-2)(1 + N^-2 gamma_min), gamma = Gamma_1/L
dev = 0
for D in (4, 10):
    for _ in range(3):
        Q = bcj_basis(*kinematics(D, (1, 2), rng6))
        gmin = np.linalg.eigvalsh(Q.T @ GAM6 @ Q).min()
        for N in (2, 3, 5):
            lam = np.linalg.eigvalsh(Q.T @ C_N_matrix(6, N).astype(float) @ Q / N ** 6).min()
            dev = max(dev, abs(lam - (1 - N ** -2) * (1 + N ** -2 * gmin)))
check("C12.6", "six points: min r on the BCJ subspace = (1-N^-2)(1+N^-2 min Gamma_1/L), N = 2, 3, 5 (floor N-independent)", dev)

# C12.7 channel dependence of the floor; a 3 -> 3 NMHV helicity amplitude below it (Berends-Giele, amplab)
from amplab.run_checks import amps                         # noqa: E402
g24, g33 = [], []
for D in (4, 10):
    for _ in range(12):
        Q = bcj_basis(*kinematics(D, (1, 2), rng6)); g24.append(np.linalg.eigvalsh(Q.T @ GAM6 @ Q).min())
        Q = bcj_basis(*kinematics(D, (1, 2, 3), rng6)); g33.append(np.linalg.eigvalsh(Q.T @ GAM6 @ Q).min())
perm6 = [idx[canonical(tuple(x + 1 for x in o))] for o in ORDERS]  # amplab ordering k -> position in O(6)
r_nmhv = []
for _ in range(20):
    mom, _ = kinematics(4, (1, 2, 3), rng6)
    A = amps(mom)
    for h in range(64):
        if 6 - bin(h).count("1") == 3:
            a = np.zeros(120, complex); a[perm6] = A[:, h]
            r_nmhv.append((a.conj() @ C6 @ a).real / (3 ** 6 * (a.conj() @ a).real))
check("C12.7", f"BCJ floor: min Gamma_1/L = {min(g24):+.1e} at 24 points 2->4 (D = 4, 10); < 0 at {sum(g < -1e-6 for g in g33)}/24 "
      f"points 3->3; NMHV at 3->3: min r = {min(r_nmhv):.3f} < 8/9",
      min(g24) > -1e-10 and sum(g < -1e-6 for g in g33) >= 12 and min(r_nmhv) < 8 / 9 - 1e-6)

# C12.8 reality: no real scattering-equation solution at 2 -> 4; on 3 -> 3 real solutions in and out alternate
from amplab.chy import _equations, _polish, _roots, _sextic  # noqa: E402


def real_solutions(mom, met):
    s = 2 * np.einsum("im,jm,m->ij", mom, mom, met); np.fill_diagonal(s, 0); S = (s / np.abs(s).max())[None]
    with np.errstate(all="ignore"):
        a, back = _sextic(S)                                  # amplab gauge: legs 1, 2, 6 at 0, 1, infinity
        zf = _polish(back(_roots(a)), S, 10)
        E, _, scale = _equations(zf, S)
    assert np.max(np.abs(E) / scale) < 1e-9
    return [z.real for z in zf[0] if np.abs(z.imag).max() < 1e-8 * (1 + np.abs(z).max())]


n24 = alt = nreal = 0
for D in (4, 10):
    for _ in range(12):
        n24 += len(real_solutions(*kinematics(D, (1, 2), rng6)))
        mom, met = kinematics(D, (1, 2, 3), rng6)
        for zr in real_solutions(mom, met):
            order = list(np.argsort(np.concatenate([[0.0, 1.0], zr]))) + [5]     # cyclic order on RP^1
            sg = np.sign(mom[order, 0]); nreal += 1; alt += bool(np.all(sg != np.roll(sg, 1)))
check("C12.8", f"real solutions: {n24} at 24 points 2->4; at 3->3, {alt}/{nreal} real solutions alternate in/out around the circle",
      n24 == 0 and nreal > 0 and alt == nreal)


# C12.9 a real solution forces a violation of the floor (3 -> 3), and the 2 -> 4 region of Cachazo-Mizera-Zhang with
# s_aA = s_aB (outgoing momenta orthogonal to the beam axis) has no real solution; Paper I App. F, 20 November 2026
def pt_at_real_solution(zr):
    """PT vector at the real solution x = (0, 1, z_3, z_4, z_5, infinity), moved to finite points by u -> 1/(u - c), c real.
    The real Moebius map multiplies every PT_sigma by the same factor, which drops out after normalization."""
    x = np.concatenate([[0.0, 1.0], np.asarray(zr, dtype=float)])
    c = x.min() - 1.0
    pts = {k + 1: 1.0 / (x[k] - c) for k in range(5)}
    pts[6] = 0.0
    v = np.array([PT(s_, pts) for s_ in o6], dtype=float)
    return v / np.linalg.norm(v)


def beam_orthogonal_kinematics(D, rng):
    """2 -> 4 in R^{1,D-1}: beams along the last axis with equal energies, all four outgoing momenta orthogonal to it,
    so that s_aA = s_aB for every outgoing a (the Minkowski region of Cachazo, Mizera and Zhang, arXiv:1609.00008, Sec. 5.4)."""
    met = np.array([1.0] + [-1.0] * (D - 1))
    mdotD = lambda a, b: np.sum(a * b * met)

    def null():
        v = rng.normal(size=D - 2)
        return np.concatenate([[1.0], v / np.linalg.norm(v), [0.0]])
    E = 1.0 + rng.exponential()
    beam = np.zeros(D); beam[0] = 1.0; beam[-1] = 1.0
    pA, pB = -E * beam, -E * (2 * np.eye(D)[0] - beam)                 # incoming: negative energy
    while True:
        ps = [pA, pB] + [rng.exponential() * null() for _ in range(2)]
        P = sum(ps); n5 = null()
        if abs(mdotD(P, n5)) < 1e-6:
            continue
        p5 = -mdotD(P, P) / (2 * mdotD(P, n5)) * n5
        mom = np.array(ps + [p5, -P - p5])
        if np.all(mom[2:, 0] > 0):
            return mom, met


def solve_real(mom, met, iters=40):
    """As real_solutions, with more Newton steps; returns None if the six solutions are not converged to 1e-9."""
    s = 2 * np.einsum("im,jm,m->ij", mom, mom, met); np.fill_diagonal(s, 0); S = (s / np.abs(s).max())[None]
    with np.errstate(all="ignore"):
        a, back = _sextic(S)
        zf = _polish(back(_roots(a)), S, iters)
        E, _, scale = _equations(zf, S)
    if not np.max(np.abs(E) / scale) < 1e-9:
        return None
    return [z.real for z in zf[0] if np.abs(z.imag).max() < 1e-8 * (1 + np.abs(z).max())]


rng9 = np.random.default_rng(20261120)
pts_real = viol = nsol = skipped = pts_noreal = viol_noreal = 0
dev_in = dev_hol = 0.0
kern = np.inf
for D in (4, 5, 10):
    for _ in range(10):
        mom, met = kinematics(D, (1, 2, 3), rng9)
        sols = solve_real(mom, met)
        if sols is None:
            skipped += 1
            continue
        Q = bcj_basis(mom, met)
        violated = np.linalg.eigvalsh(Q.T @ GAM6 @ Q).min() < -1e-8
        if not sols:                                              # no real solution: the floor may still fail
            pts_noreal += 1
            viol_noreal += violated
            continue
        pts_real += 1
        viol += violated
        for zr in sols:
            v = pt_at_real_solution(zr); nsol += 1
            dev_in = max(dev_in, np.linalg.norm(v - Q @ (Q.T @ v)))     # PT(x) lies in the BCJ subspace
            dev_hol = max(dev_hol, abs(v @ GAM6 @ v))                   # Gamma_1 = 0 on it (holomorphic colour sum)
            kern = min(kern, np.linalg.norm(Q.T @ GAM6 @ v))           # but it is not in the kernel of Gamma_1
ncmz = sAB = cmz_pts = 0
for D in (5, 10):
    for _ in range(10):
        mom, met = beam_orthogonal_kinematics(D, rng9)
        s = 2 * np.einsum("im,jm,m->ij", mom, mom, met)
        sAB = max(sAB, np.abs(s[0, 2:] - s[1, 2:]).max() / np.abs(s).max())
        sols = solve_real(mom, met)
        if sols is None:
            skipped += 1
            continue
        cmz_pts += 1; ncmz += len(sols)
check("C12.9", f"3->3: floor violated at {viol}/{pts_real} points with a real solution; on all {nsol} real solutions PT(x) is in the BCJ "
      f"subspace ({dev_in:.0e}) with Gamma_1 = 0 ({dev_hol:.0e}) and |Q^T Gamma_1 PT| >= {kern:.1e} (not in the kernel); also violated at "
      f"{viol_noreal}/{pts_noreal} points without one; 2->4 with s_aA = s_aB (D = 5, 10): {ncmz} real solutions at {cmz_pts} points; "
      f"{skipped} unconverged points skipped",
      pts_real >= 10 and viol == pts_real and dev_in < 1e-6 and dev_hol < 1e-8 and kern > 1e-4 and viol_noreal >= 1 and ncmz == 0
      and cmz_pts >= 15 and sAB < 1e-12 and skipped <= 3)

# C12.10 the plane of a complex-conjugate pair of solutions (2 -> 4): Gamma_1(a PT(x) + b conj PT(x)) = (|a|^2 + |b|^2) Gamma_1(PT(x))
# >= 0, with Gamma_1^hol(PT(x)) = 0 (Paper I, Eq. (F4); 20 November 2026)
def solve_all(mom, met, iters=40):
    """All six solutions (legs 3, 4, 5; legs 1, 2, 6 at 0, 1, infinity), or None if not converged to 1e-9."""
    s = 2 * np.einsum("im,jm,m->ij", mom, mom, met); np.fill_diagonal(s, 0); S = (s / np.abs(s).max())[None]
    with np.errstate(all="ignore"):
        a, back = _sextic(S)
        zf = _polish(back(_roots(a)), S, iters)
        E, _, scale = _equations(zf, S)
    return zf[0] if np.max(np.abs(E) / scale) < 1e-9 else None


def pt_at_solution(z3):
    """Normalized PT vector at x = (0, 1, z_3, z_4, z_5, infinity), after u -> 1/(u - c) with c real and far from all x_i."""
    x = np.concatenate([[0.0, 1.0], np.asarray(z3, dtype=complex)])
    c = -1.0 - np.abs(x).max()
    pts = {k + 1: 1.0 / (x[k] - c) for k in range(5)}
    pts[6] = 0.0
    v = np.array([PT(s_, pts) for s_ in o6], dtype=complex)
    return v / np.linalg.norm(v)


dev_pair = dev_h = 0.0
g_min = np.inf
npair = 0
for D in (4, 10):
    for _ in range(8):
        sols = solve_all(*kinematics(D, (1, 2), rng9))
        if sols is None:
            continue
        for z3 in sols:
            v = pt_at_solution(z3); npair += 1
            g = (v.conj() @ GAM6 @ v).real
            g_min = min(g_min, g)
            dev_h = max(dev_h, abs(v @ GAM6 @ v))
            for _ in range(3):
                a, b = rng9.normal(size=2) + 1j * rng9.normal(size=2)
                w = a * v + b * v.conj()
                dev_pair = max(dev_pair, abs((w.conj() @ GAM6 @ w).real - (abs(a) ** 2 + abs(b) ** 2) * g) / (abs(a) ** 2 + abs(b) ** 2))
check("C12.10", f"2->4 (D = 4, 10), {npair} complex solutions: Gamma_1^hol(PT(x)) = 0 ({dev_h:.0e}); on the plane of PT(x) and its conjugate "
      f"Gamma_1 = (|a|^2+|b|^2) Gamma_1(PT(x)) ({dev_pair:.0e}), with Gamma_1(PT(x)) >= {g_min:.1e} >= 0",
      npair >= 60 and dev_h < 1e-9 and dev_pair < 1e-9 and g_min > -1e-12)


# C12.11 the degree-two pairing identity (Statement 12.3, Paper I Eq. (G1)), by exact evaluation; written independently of
# crosscheck/degree_two_pairing.py (22 November 2026)
G1x = (c6 >= 4).astype(np.int64)                            # H_0 + H_1
G2x = (c6 == 2).astype(np.int64)                            # H_2
ord6 = np.array(o6) - 1                                     # legs 1..6 -> columns 0..5


def term_degrees(s, t):
    """Linear forms w_a - w_b, w_a + w_b left in D(w) PT_s(w^2) PT_t(w): total, and the most containing one w_a."""
    Es = {frozenset((s[k], s[(k + 1) % 6])) for k in range(6)}
    Et = {frozenset((t[k], t[(k + 1) % 6])) for k in range(6)}
    tot, per, ok = 0, dict.fromkeys(range(1, 7), 0), True
    for a, b in itertools.combinations(range(1, 7), 2):
        e = frozenset((a, b))
        em, ep = 2 - (e in Es) - (e in Et), 1 - (e in Es)
        ok &= em >= 0 and ep >= 0
        tot += em + ep
        per[a] += em + ep
        per[b] += em + ep
    return ok, tot, max(per.values())


deg_ok = True
for i, j in zip(*np.nonzero(G1x)):
    ok_, tot_, most_ = term_degrees(o6[i], o6[j])
    deg_ok &= ok_ and tot_ == 27 and most_ <= 9


def modinv_vec(a, p):
    r, b, e = np.ones_like(a), a % p, p - 2
    while e:
        if e & 1:
            r = (r * b) % p
        b = (b * b) % p
        e >>= 1
    return r


def pt_vec_mod(x, p):
    den = np.ones((x.shape[0], len(ord6)), dtype=np.int64)
    for k in range(6):
        den = (den * ((x[:, ord6[:, k]] - x[:, ord6[:, (k + 1) % 6]]) % p)) % p
    return modinv_vec(den, p)


def grid_points(m):
    axes = [a + 5 * np.arange(m) for a in range(2, 7)]
    W = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 5).astype(np.int64)
    return np.concatenate([np.ones((len(W), 1), dtype=np.int64), W], 1)


def forms_on_grid(W, power, p, G):
    bad = 0
    for s0 in range(0, len(W), 25000):
        w = W[s0:s0 + 25000] % p
        z = w.copy()
        for _ in range(power - 1):
            z = (z * w) % p
        u, v = pt_vec_mod(z, p), pt_vec_mod(w, p)
        bad += int(np.count_nonzero((((u * ((v @ G.T) % p)) % p).sum(1)) % p))
    return bad


P1, P2 = 1_000_000_007, 998_244_353
W10 = grid_points(10)
bad = [forms_on_grid(W10, 2, p, G) for p in (P1, P2) for G in (G1x, G2x)]
bound = max(int(G1x.sum()), int(G2x.sum())) * 2 ** 27
check("C12.11", f"Eq. (G1): every one of the {int(G1x.sum())} terms of N(w) is +- a product of 27 forms w_a +- w_b, at most 9 per w_a "
      f"({deg_ok}); Gamma_1^hol(PT(w^2), PT(w)) and H_2 vanish on all {len(W10)} points of the grid w_1 = 1, w_a in "
      f"{{a, a+5, ..., a+45}} mod {P1} and {P2} (nonzero at {bad}); coefficient sums <= {bound:.2e} < p1 p2 / 2",
      deg_ok and bad == [0, 0, 0, 0] and P1 * P2 > 2 * bound)


# C12.12 where the identity stops: degree three (exact), and random maps of degree 1..4 at n = 5, 6, 7 (numerical)
bad3 = forms_on_grid(grid_points(3), 3, P1, G1x)


def genus_one_matrix(n):
    on = O(n)
    cn = np.array([[cycles(compose(hat(s_), inverse(hat(t_)))) for t_ in on] for s_ in on])
    return np.array(on) - 1, (cn >= n - 2).astype(float)


rng12 = np.random.default_rng(20261122)
holds = {}
for n in (5, 6, 7):
    ordn, Gn = genus_one_matrix(n)
    for deg in (1, 2, 3, 4):
        worst = 0.0
        for _ in range(12):
            w = rng12.normal(size=n) + 1j * rng12.normal(size=n)
            a, b = rng12.normal(size=(2, deg + 1)) + 1j * rng12.normal(size=(2, deg + 1))
            z = np.polyval(a, w) / np.polyval(b, w)
            u = 1 / np.prod([z[ordn[:, k]] - z[ordn[:, (k + 1) % n]] for k in range(n)], axis=0)
            v = 1 / np.prod([w[ordn[:, k]] - w[ordn[:, (k + 1) % n]] for k in range(n)], axis=0)
            worst = max(worst, abs((u / np.linalg.norm(u)) @ Gn @ (v / np.linalg.norm(v))))
        holds[(n, deg)] = worst < 1e-10
expected = {(n, d): n == 5 or (n == 6 and d <= 2) or d == 1 for n in (5, 6, 7) for d in (1, 2, 3, 4)}
check("C12.12", f"w -> w^3: Gamma_1^hol(PT(w^3), PT(w)) != 0 at {bad3} of {len(grid_points(3))} grid points (exact); random complex maps: "
      f"Eq. (G1) holds for every degree at n = 5, for degree <= 2 at n = 6, for degree 1 only at n = 7",
      bad3 == len(grid_points(3)) and holds == expected)


# C12.13 four dimensions (Statement 12.4, Paper I Eqs. (G6)-(G8), (G3)-(G5) before 5 December 2026): the sector maps have degree two;
# the selection rule; Gamma_1 splits by sector; the NMHV block of a 2 -> 4 point has the form (G8)
from amplab import chy                                       # noqa: E402
from amplab.fastgen import ANTI, MHV                         # noqa: E402

rng13 = np.random.default_rng(20261123)


def deg2_ratio(z, w):
    M = np.stack([w ** 2, w, np.ones_like(w), -z * w ** 2, -z * w, -z], 1)
    sv = np.linalg.svd(M / np.linalg.norm(M, axis=1, keepdims=True), compute_uv=False)
    return sv[-1] / sv[0]


related, unrelated, rule_in, rule_out, conj_cross, blk_dev, blk_sign = 0.0, np.inf, 0.0, np.inf, 0.0, 0.0, True
kneg = {h: 6 - bin(h).count("1") for h in range(64)}
HEL = MHV + NMHV + ANTI
pts13 = 0
while pts13 < 8:
    mom13, _ = kinematics(4, (1, 2), rng13)
    sig, dg = chy.solve(mom13[None])
    if not dg["ok"][0]:
        continue
    pts13 += 1
    zc = chy.finite_chart(sig[0])[..., 1]                    # rows: MHV, NMHV x 4, anti-MHV
    for w in zc[1:5]:
        related = max(related, deg2_ratio(zc[0], w), deg2_ratio(zc[5], w))
    unrelated = min(unrelated, deg2_ratio(zc[5], zc[0]), deg2_ratio(zc[2], zc[1]))
    A13 = amplitudes(mom13[None])[0]                         # (64, 120)
    nrm = np.linalg.norm(A13, axis=1)
    for h in HEL:
        for h2 in HEL:
            un = abs(A13[h] @ GAM6 @ A13[h2]) / (nrm[h] * nrm[h2])
            if kneg[h] + kneg[h2] != 6:
                rule_in = max(rule_in, un)
            else:
                rule_out = min(rule_out, un) if h <= h2 else rule_out
            if kneg[h] != kneg[h2]:
                conj_cross = max(conj_cross, abs(A13[h].conj() @ GAM6 @ A13[h2]) / (nrm[h] * nrm[h2]))
    U = chy.pt_vectors(sig[0], ORDERS)[1:5]
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    part = chy.conjugate_partner(chy.finite_chart(sig[0])[None, 1:5, :, 1])[0][0]
    x, xb = 0, int(part[0])
    y = [k for k in range(4) if k not in (x, xb)][0]
    yb = int(part[y])
    conj_ok = min(abs(np.vdot(U[x], U[xb].conj())), abs(np.vdot(U[y], U[yb].conj())))   # PT(xbar) ~ conj PT(x)
    Up = np.array([U[x], U[x].conj(), U[y], U[y].conj()])                               # basis PT(x), PT(xbar), PT(y), PT(ybar)
    Mp = Up.conj() @ GAM6 @ Up.T
    g_x, g_y, al, be = Mp[0, 0].real, Mp[2, 2].real, Mp[0, 2], Mp[0, 3]
    form = np.array([[g_x, 0, al, be], [0, g_x, np.conj(be), np.conj(al)],
                     [np.conj(al), be, g_y, 0], [np.conj(be), al, 0, g_y]])
    blk_dev = max(blk_dev, np.abs(Mp - form).max(), 1 - conj_ok)
    blk_sign &= (np.linalg.eigvalsh(Mp).min() >= -1e-12) == (abs(al) + abs(be) <= np.sqrt(g_x * g_y) + 1e-12)
check("C12.13", f"D = 4, 2->4, {pts13} points: MHV and anti-MHV solutions related to every NMHV solution by a map of degree two "
      f"(singular-value ratio <= {related:.0e}), MHV-anti and NMHV-NMHV not (>= {unrelated:.0e}); unconjugated Gamma_1 between "
      f"amplitudes with k + k' != 6 <= {rule_in:.0e}, with k + k' = 6 >= {rule_out:.0e} (diagonal pairs included); conjugated "
      f"Gamma_1 between different sectors <= {conj_cross:.0e}; NMHV block = Eq. (G8) ({blk_dev:.0e}), PSD iff |a|+|b| <= sqrt(g_x g_y)",
      related < 1e-12 and unrelated > 1e-6 and rule_in < 1e-9 and rule_out > 1e-9 and conj_cross < 1e-9 and blk_dev < 1e-9 and blk_sign)

# C12.14 the SU(2) form of the BCJ floor (Paper I, Sec. III C, with Eq. (16)): Gamma_1 = 4(|E|^2/3 - L) on the BCJ subspace, so the floor at
# six points is |E|^2 >= 3L; at seven points the lowest BCJ vectors have a small SU(2) colour factor
EPS3 = np.zeros((3, 3, 3))
for a, b, c in itertools.permutations(range(3)):
    EPS3[a, b, c] = np.linalg.det(np.eye(3)[[a, b, c]])


def half_ladders(n):
    """3^n x (n-2)!: coefficients of x_1.(x_w2 x (... x (x_w(n-1) x x_n))), columns in the order of kk_matrix"""
    cols = []
    for w in itertools.permutations(range(2, n)):
        t, legs = np.eye(3), [n]                               # axes: component, then the gluons in legs
        for x in reversed(w):
            t, legs = np.einsum("oab,b...->oa...", EPS3, t), [x] + legs
        cols.append(np.transpose(t, np.argsort([1] + legs)).ravel())
    return np.array(cols).T


def bcj_basis_n(n, mom, rng):
    """Orthonormal basis of the BCJ subspace at n points (all relabellings of the fundamental relation at n = 6, 900 of them at n = 7)"""
    s = lambda i, j: 2 * dot(mom[i - 1], mom[j - 1])
    o, K = O(n), KN[n]
    ix = {t: k for k, t in enumerate(o)}
    perms = list(itertools.permutations(range(1, n + 1)))
    rows = []
    for k in (range(len(perms)) if n == 6 else rng.choice(len(perms), 900, replace=False)):
        perm, row, acc = perms[k], np.zeros(K.shape[1]), 0.0
        for i in range(2, n):
            acc += s(perm[1], perm[i])
            row += acc * K[ix[canonical((perm[0],) + perm[2:i + 1] + (perm[1],) + perm[i + 1:])]]
        rows.append(row)
    sv, null = np.linalg.svd(np.array(rows))[1:]
    return np.linalg.qr(K @ null[int((sv > 1e-9 * sv[0]).sum()):].T)[0]


rng14 = np.random.default_rng(20261129)
KN = {6: K6, 7: kk_matrix(7)[0].astype(float)}
GN, EN, DDM = {6: GAM6}, {n: half_ladders(n) for n in (6, 7)}, {}
c7 = np.array([[cycles(compose(hat(s_), inverse(hat(t_)))) for t_ in O(7)] for s_ in O(7)])
GN[7] = np.isin(c7, (7, 5)).astype(float)
for n in (6, 7):
    ix = {t: k for k, t in enumerate(O(n))}
    DDM[n] = [ix[(1,) + w + (n,)] for w in itertools.permutations(range(2, n))]
dev14, floor24, below33, low7, e7, dim7 = 0.0, np.inf, 0, [], [], set()
for D in (4, 10):
    for _ in range(12):
        for inc in ((1, 2), (1, 2, 3)):
            Q = bcj_basis_n(6, list(kinematics(D, inc, rng14)[0]), rng14)
            E2 = EN[6] @ Q[DDM[6]]                             # SU(2) colour factors of the basis vectors (K = 1 on the DDM rows)
            dev14 = max(dev14, np.abs(Q.T @ GN[6] @ Q - 4 * (E2.T @ E2 / 3 - np.eye(Q.shape[1]))).max())
            low = np.linalg.eigvalsh(E2.T @ E2).min() / 3      # smallest |E|^2/(3L)
            floor24 = min(floor24, low) if len(inc) == 2 else floor24
            below33 += len(inc) == 3 and low < 1 - 1e-6
    for _ in range(8):
        Q = bcj_basis_n(7, momenta(D, 7), rng14)
        dim7.add(Q.shape[1])
        E2 = EN[7] @ Q[DDM[7]]
        dev14 = max(dev14, np.abs(Q.T @ GN[7] @ Q - 4 * (E2.T @ E2 / 3 - np.eye(Q.shape[1]))).max())
        g, vec = np.linalg.eigh(Q.T @ GN[7] @ Q)
        low7.append(8 / 9 * (1 + g[0] / 9))
        e7.append(np.linalg.norm(E2 @ vec[:, 0]) ** 2 / 3)
check("C12.14", f"BCJ subspace: Gamma_1 = 4(|E|^2/3 - L) at six and seven points (deviation {dev14:.0e}); six points: |E|^2/(3L) >= {floor24:.4f} at 24 points "
      f"2->4, below 1 at {below33}/24 points 3->3; seven points 2->5 (16 points, D = 4, 10): dimension {sorted(dim7)}, smallest eigenvalue of C_N/N^7 in "
      f"[{min(low7):.4f}, {max(low7):.4f}] (40/81 = {40 / 81:.4f}), with |E|^2/(3L) in [{min(e7):.4f}, {max(e7):.4f}]",
      dev14 < 1e-8 and floor24 > 1 - 1e-10 and below33 >= 12 and dim7 == {24} and 40 / 81 - 1e-9 < min(low7) and max(low7) < 0.53 and max(e7) < 0.06)

# ---------------------------------------------------------------------------------------------------------- C12.15, C12.16
# The hand proof of the degree-two pairing identity (Paper I, App. G, Eqs. (G2)-(G4), since 5 December 2026) and what it
# explains: the seven-point defect has the form c / prod_k (w_7 + w_k); for w -> w^3 the defect is a quadratic over prod (x^2 + x w_k + w_k^2).
from common import adjoint_generators, apply_colour_op, paper_source, structure_constants, trace_tensor, un_generators, unconj
import re


def pt_vec(z, orders):
    return np.array([PT(s, {k + 1: z[k] for k in range(len(z))}) for s in orders])


def dressed5(T, z):
    return sum(PT(s, {k + 1: z[k] for k in range(5)}) * trace_tensor(T, s) for s in O(5))


rng15 = np.random.default_rng(1505)
ok15, worst = True, 0.0
O5, O6 = O(5), O(6)
for N in (2, 3):
    T = un_generators(N)
    TA = adjoint_generators(structure_constants(T))
    C5, C6 = np.array(C_N_matrix(5, N), dtype=float), np.array(C_N_matrix(6, N), dtype=float)
    calN5, calN6 = N ** 5 - N ** 3, N ** 6 - N ** 4
    for _ in range(2):
        w = rng15.normal(size=5) + 1j * rng15.normal(size=5)
        a5, b5 = pt_vec(w ** 2, O5), pt_vec(w, O5)
        # five-point bilinear identity for two different configurations
        worst = max(worst, abs(a5 @ C5 @ b5 - calN5 * (a5 @ b5)) / abs(calN5 * (a5 @ b5)))
        Pa, Pb = dressed5(T, w ** 2), dressed5(T, w)
        Pi5 = a5 @ b5
        # B_jl = -<P5(w^2), T_j.T_l P5(w)> - N6 Pi_jl
        TPb = {(c, l): apply_colour_op(TA, c, l, Pb) for c in range(1, N * N) for l in range(1, 6)}
        TTb = {(j, l): sum(apply_colour_op(TA, c, j, TPb[(c, l)]) for c in range(1, N * N)) for j in range(1, 6) for l in range(1, 6)}
        corr = np.array([[unconj(Pa, TTb[(j, l)]) for l in range(1, 6)] for j in range(1, 6)])
        Pi = np.zeros((5, 5), complex)
        for s in O6:
            p6 = s.index(6)
            a_, b_ = s[p6 - 1], s[(p6 + 1) % 6]                      # neighbours of gluon 6
            rest = tuple(x for x in s if x != 6)
            k5 = O5.index(rest) if rest in O5 else O5.index(canonical(rest))
            prod = a5[k5] * b5[k5]
            cvec = np.zeros(5); cvec[b_ - 1] += 1; cvec[a_ - 1] -= 1   # PT_sigma = PT_(sigma\6)(e_b - e_a), e_j = (x - x_j)^-1
            Pi += np.outer(cvec, cvec) * prod
        B = -corr - calN6 * Pi
        ok15 &= np.allclose(np.diag(Pi), 2 * Pi5) and abs(np.trace(B)) / np.abs(B).max() < 1e-9
        Bkk_formula = -2 * N * (unconj(Pa, Pb) + calN5 * Pi5)
        worst = max(worst, np.abs(np.diag(B)).max() / np.abs(B).max(), abs(Bkk_formula) / np.abs(B).max())
        # the expansion (G2) against the two sides of (G1), at random x, side by side
        for x in rng15.normal(size=3) + 1j * rng15.normal(size=3):
            z6 = np.append(w, x)
            A2, A1 = pt_vec(z6 ** 2, O6), pt_vec(z6, O6)
            e2, e1 = 1 / (x ** 2 - w ** 2), 1 / (x - w)
            lhs_exp = e2 @ (-corr) @ e1
            rhs_exp = calN6 * (e2 @ Pi @ e1)
            worst = max(worst, abs(lhs_exp - A2 @ C6 @ A1) / abs(A2 @ C6 @ A1), abs(rhs_exp - calN6 * (A2 @ A1)) / abs(calN6 * (A2 @ A1)))
        # residues at x = w_k (simple part) and x = -w_k vanish
        for k in range(5):
            res_minus = sum(B[k, l] / (2 * (-w[k])) / (-w[k] - w[l]) for l in range(5))      # e2_k ~ 1/((x+w_k)(-2w_k)), e_l(-w_k)
            worst = max(worst, abs(res_minus) / np.abs(B).max())
        # decay: each side of (G1) is O(x^-6): x^6 times the left side converges to a nonzero constant
        vals = []
        for X in (1e2, 2e2, 4e2):
            z6 = np.append(w, X)
            A2, A1 = pt_vec(z6 ** 2, O6), pt_vec(z6, O6)
            vals.append((A2 @ C6 @ A1) * X ** 6)
        d1, d2 = abs(vals[1] - vals[0]), abs(vals[2] - vals[1])
        decay_ok = d2 < 0.6 * d1 and d1 < 0.05 * abs(vals[2]) and abs(vals[2]) > 0
        ok15 &= bool(decay_ok)
ok15 &= worst < 1e-8
# seven points: Phi(w_7) prod_k (w_7 + w_k) is constant and nonzero
C7 = np.array(C_N_matrix(7, 3), dtype=float)
O7 = O(7)
w6 = rng15.normal(size=6) + 1j * rng15.normal(size=6)
consts = []
for x in rng15.normal(size=4) + 1j * rng15.normal(size=4):
    z7 = np.append(w6, x)
    A2, A1 = pt_vec(z7 ** 2, O7), pt_vec(z7, O7)
    consts.append((A2 @ C7 @ A1 - (3 ** 7 - 3 ** 5) * (A2 @ A1)) * np.prod(x + w6))
spread7 = max(abs(c - consts[0]) for c in consts) / abs(consts[0])
# degree three at six points: Phi(x) prod_k (x^2 + x w_k + w_k^2) is a polynomial of degree at most two in x (ten poles, O(x^-8))
C63 = np.array(C_N_matrix(6, 3), dtype=float)
w5 = rng15.normal(size=5) + 1j * rng15.normal(size=5)
xs = rng15.normal(size=6) + 1j * rng15.normal(size=6)
ys = []
for x in xs:
    z6 = np.append(w5, x)
    A3, A1 = pt_vec(z6 ** 3, O6), pt_vec(z6, O6)
    ys.append((A3 @ C63 @ A1 - (3 ** 6 - 3 ** 4) * (A3 @ A1)) * np.prod(x ** 2 + x * w5 + w5 ** 2))
coef = np.polyfit(xs[:3], ys[:3], 2)
quad_dev = max(abs(np.polyval(coef, x) - y) / max(abs(y), 1e-300) for x, y in zip(xs[3:], ys[3:]))
check("C12.15", f"the hand proof of Eq. (G1): five-point bilinear identity for two configurations, expansion (G2) of both sides of (G1) "
      f"(U(2), U(3) generators), B_kk = -2N[...] = 0 (G3), no residue at -w_k, O(x^-6) (worst {worst:.0e}); seven points: "
      f"Phi(w_7) prod(w_7 + w_k) constant to {spread7:.0e} and nonzero; w^3: Phi prod(x^2 + x w_k + w_k^2) quadratic to {quad_dev:.0e}",
      ok15 and spread7 < 1e-9 and abs(consts[0]) > 1e-6 and quad_dev < 1e-8)

# C12.16: App. G as printed
SRCG = re.sub(r"\s+", " ", paper_source())
SRCG = SRCG[SRCG.index("\\section{Helicity sectors in four dimensions}"):SRCG.index("\\section{Color loops and the genus at six points}")]
claims = [
    "For $R(w)=w^2$ we follow the proof of the holomorphic color sum in Sec.~\\ref{sec:holo} and let the last gluon move.",
    "$\\Phi=\\ang{\\mathcal P_6(w^2),\\mathcal P_6(w)}-\\mathcal N_6\\,\\Pi_6(w^2,w)$",
    "with the eikonal factors $e^{(2)}_j=(x^2-w_j^2)^{-1}$ and $e_l=(x-w_l)^{-1}$ of the two configurations",
    "\\Phi(x)=\\sum_{j,l=1}^{5}e^{(2)}_j\\,e_l\\,B_{jl},\\\\ B_{jl}=-\\ang{\\mathcal P_5(\\hat w^2),\\mathbf T_j\\cdot\\mathbf T_l\\,\\mathcal P_5(\\hat w)}-\\mathcal N_6\\,\\Pi_{jl},",
    "where $\\Pi_{jj}=2\\Pi_5(\\hat w^2,\\hat w)$ and, for $j\\ne l$, $\\Pi_{jl}=-\\sum_{\\sigma\\in\\mathcal O_5:\\,j,l\\ \\text{adjacent}}\\PT_\\sigma(\\hat w^2)\\PT_\\sigma(\\hat w)$",
    "The ten points $\\pm w_k$ are distinct, because the $w_k$ are nonzero and have distinct squares.",
    "Every term on either side of Eq.~\\eqref{eq:degtwo} is therefore $O(x^{-6})$, and so is $\\Phi$.",
    "The coefficient of $(x-w_k)^{-2}$ is $B_{kk}/(2w_k)$.",
    "B_{kk}=-2N\\big[\\ang{\\mathcal P_5(\\hat w^2),\\mathcal P_5(\\hat w)}+\\mathcal N_5\\,\\Pi_5(\\hat w^2,\\hat w)\\big]=0 .",
    "because the top-genus form vanishes between any two vectors of the KK subspace (App.~\\ref{app:interference})",
    "Since the double pole is gone, $(x-w_k)\\Phi$ is regular near $x=w_k$. It is odd under the exchange of $x$ and $w_k$, so it vanishes at $x=w_k$",
    "\\sum_{k=1}^{5}(-w_k)^m\\,R_k=0,\\qquad m=0,1,\\dots,4 .",
    "their matrix is the Vandermonde matrix of the distinct numbers $-w_1,\\dots,-w_5$, which is invertible.",
    "As a check that does not use this argument, we also evaluated the identity directly.",
    "For $w\\mapsto w^3$, $\\PT_\\sigma(w^3)$ also has poles at $x=e^{\\pm2\\pi i/3}w_k$, ten unknown residues, while every term is only $O(x^{-8})$, which gives seven conditions.",
    "Their solutions form a line, so that $\\Phi(w_7)=c/\\prod_{k=1}^{6}(w_7+w_k)$, with $c$ independent of $w_7$.",
]
missing = [c[:60] for c in claims if c not in SRCG]
check("C12.16", f"Paper I's App. G as printed: the hand proof (G2)-(G4), the check (G5) and the counting for degree three and seven points, "
      f"{len(claims) - len(missing)}/{len(claims)} statements", not missing)
for m_ in missing:
    print("    missing:", m_)

# C12.17 the all-n conjecture as the revised paper states it, and the failure of its partial-sum form at ten points, in exact
# arithmetic at two physical 2 -> 8 events close to a planar one (crosscheck/ten_gluon_partial_sums.py). Its functions are first
# tested at seven points against the definition: the sum over all pairs of orderings, with the cycle numbers c7 of common.py.
from fractions import Fraction                           # noqa: E402
from crosscheck import ten_gluon_partial_sums as tens    # noqa: E402

SRC17 = " ".join(paper_source().split())
claims17 = [
    "We conjecture that for MHV amplitudes $r_{\\rm MHV}\\ge1-N^{-2}$ for all $n$ and $N$.",
    "It would follow if every partial genus sum satisfied $\\Gamma_k\\ge0$, but this stronger statement fails at ten points: near planar "
    "events the partial sum $\\Gamma_3=-H_4$ takes negative values, while $r_{\\rm MHV}$ stays above the floor there.",
    "Beyond six points the floor would follow from the positivity of a family of partial genus sums",
    "and at ten points one of the partial sums becomes negative near planar events.",
    "its partial-sum formula relates the question of a floor to the signs of partial genus sums.",
    "and the floor holds whenever these are non-negative.",
    "This positivity holds in every test we could devise at seven and eight points, but not at ten points, so we conjecture the floor "
    "for $r_{\\rm MHV}$ itself.",
]
missing17 = [c[:60] for c in claims17 if c not in SRC17]
old17 = "every partial genus sum satisfies $\\Gamma_k\\ge0$, so that" in SRC17

z7 = [(-5, 2), (-3, -1), (-1, 3), (0, -2), (2, 1), (4, -3), (7, 1)]
pt7 = []
for s_ in O(7):                                           # PT on all 720 orderings, exact: 1/(x + i y) = (x - i y)/(x^2 + y^2)
    re_, im_ = Fraction(1), Fraction(0)
    for k_ in range(7):
        (x1, y1), (x2, y2) = z7[s_[k_] - 1], z7[s_[(k_ + 1) % 7] - 1]
        d_ = (x1 - x2) ** 2 + (y1 - y2) ** 2
        re_, im_ = (re_ * (x1 - x2) + im_ * (y1 - y2)) / d_, (im_ * (x1 - x2) - re_ * (y1 - y2)) / d_
    pt7.append((re_, im_))
re7, im7 = (np.array(v_, dtype=object) for v_ in zip(*pt7))
H7 = [sum(v_ @ ((c7 == 7 - 2 * g).astype(int).astype(object) @ v_) for v_ in (re7, im7)) for g in range(4)]
same7 = tens.partial_sums([z7])[0] == [sum(H7[:k_ + 1]) / H7[0] for k_ in (1, 2, 3)]

ok17, shown17 = True, []
for eps17, gam17 in zip(tens.EPS, tens.partial_sums([tens.celestial(e_) for e_ in tens.EPS])):
    k17 = tens.momenta(eps17)                             # exact: massless, two incoming gluons, momentum conserved, Eq. (5)
    ok17 &= (all(sum(k_[mu] for k_ in k17) == 0 for mu in range(4)) and all(k_[0] ** 2 == k_[1] ** 2 + k_[2] ** 2 + k_[3] ** 2 for k_ in k17)
             and [j_ for j_, k_ in enumerate(k17, 1) if k_[0] < 0] == list(tens.INCOMING)
             and all((k_[1] / (k_[0] + k_[3]), k_[2] / (k_[0] + k_[3])) == (p_, eps17 * y_) for k_, p_, y_ in zip(k17, tens.P, tens.Y)))
    ok17 &= gam17[0] > 0 and gam17[1] > 0 and gam17[2] < 0 and gam17[3] == 0 and tens.floor_holds(gam17)
    shown17.append(f"eps = {eps17}: Gamma_3/L = {float(gam17[2]):.3e} with Gamma_1/L = {float(gam17[0]):.3e}, Gamma_2/L = {float(gam17[1]):.3e}")
check("C12.17", f"Paper I's all-n conjecture is stated for r_MHV ({len(claims17) - len(missing17)}/{len(claims17)} statements as printed; "
      f"the partial-sum form is gone: {not old17}); ten points, exact, physical 2 -> 8 events z = p + i eps y: {'; '.join(shown17)}; "
      f"r > 1 - 1/N^2 for every N; at seven points the same code equals the sum over all pairs of orderings: {same7}",
      not missing17 and not old17 and same7 and ok17)
for m_ in missing17:
    print("    missing:", m_)

# C12.18 the two statements of the revised paper on seven-gluon NMHV amplitudes (Secs. III C and VIII), with an explicit
# physical 2 -> 5 event far below the sampled r = 0.844. The outgoing three-momenta are decimals whose transverse parts add up to
# zero, and the beams run along the z axis. The reference value was computed once at 60 digits with a separate recursion.
from amplab.gluon_bg import canonical_orders  # noqa: E402

claims18 = [
    "At a given kinematic point physical amplitudes are again more constrained than the subspace they live in.",
    "at the 24 points we sampled the NMHV and N$^2$MHV amplitudes dip to $r\\approx0.844$, and a minimization over the kinematics goes "
    "much lower.",
    "Physical NMHV amplitudes do fall below $8/9$ at seven points. How close they can come to the Kleiss-Kuijf bound $40/81$ will be "
    "the subject of a later paper.",
]
missing18 = [c[:60] for c in claims18 if c not in SRC17]
old18 = any(c in SRC17 for c in ("set by the helicity sectors", "it remains to be found"))
P18 = np.array([[-181.83, 263.70, 3109.46], [-52.00, 225.70, 1821.72], [-0.73, 0.80, 5.99], [-5619.69, -154.75, 39447.24],
                [5854.25, -335.45, -30049.31]])
h18, ref18 = (0, 0, 0, 1, 1, 1, 1), 0.742373108258         # helicities, all outgoing with 1 = plus; r at 60 digits
pos7 = {t: k for k, t in enumerate(O(7))}
perm18 = [pos7[canonical(tuple(x + 1 for x in o_))] for o_ in canonical_orders(7)]
E18 = np.linalg.norm(P18, axis=1)
Ea18, Eb18 = (E18.sum() + P18[:, 2].sum()) / 2, (E18.sum() - P18[:, 2].sum()) / 2
mom18 = np.vstack([[-Ea18, 0, 0, -Ea18], [-Eb18, 0, 0, Eb18], np.column_stack([E18, P18])])
A18 = amps(mom18); V18 = np.empty_like(A18); V18[perm18] = A18              # 720 orderings x 128 helicities, in the order of O(7)
col18 = lambda h: V18[:, sum(b << (6 - k) for k, b in enumerate(h))]
r18 = lambda v: (np.vdot(v, 3.0 ** (c7 - 7) @ v) / np.vdot(v, v)).real
v18 = col18(h18)
kk18 = np.linalg.norm(v18 - KN[7] @ v18[DDM[7]]) / np.linalg.norm(v18)      # numerical accuracy, from the Kleiss-Kuijf relations
su2_18 = 8 / 9 * (1 + (np.vdot(v18, GN[7] @ v18) / np.vdot(v18, v18)).real / 9)
bar18, w18 = r18(col18(tuple(1 - b for b in h18))), np.vdot(v18, v18).real / np.sum(np.abs(V18) ** 2, axis=0).max()
ok18 = (np.abs(mom18.sum(axis=0)).max() < 1e-9 * E18.sum() and min(Ea18, Eb18) > 0 and kk18 < 1e-5 and abs(r18(v18) - ref18) < 1e-5
        and abs(su2_18 - ref18) < 1e-5 and abs(bar18 - ref18) < 1e-5 and w18 > 0.2)
check("C12.18", f"seven-gluon NMHV: {len(claims18) - len(missing18)}/{len(claims18)} statements as printed, the old claim gone: {not old18}; a "
      f"physical 2 -> 5 event with r = {r18(v18):.6f} (planar weight {w18:.2f} of the largest helicity), against 0.844 at 24 sampled points; "
      f"the parity conjugate agrees; KK deviation {kk18:.0e}", not missing18 and not old18 and ok18)
for m_ in missing18:
    print("    missing:", m_)

summary("check_12_beyond")
