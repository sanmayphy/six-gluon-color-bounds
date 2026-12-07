"""Part 6: colour-correlated identity (Eq. (35)), pairing identity (Eq. (37)), equality locus, planarity (tags C6.x)."""

import itertools

import numpy as np

from common import (C_N_matrix, O, PT, RNG, adjoint_generators, apply_colour_op, check, dressed, random_punctures, rel,
                    structure_constants, summary, un_generators, unconj)

lam = lambda n, N: N ** n - N ** (n - 2)


def TT(TA, k, l, X):
    """T_k . T_l X = sum_d T^d_k T^d_l X."""
    return sum(apply_colour_op(TA, d, k, apply_colour_op(TA, d, l, X)) for d in range(TA.shape[0]))


def adjacent(s, k, l):
    i, j = s.index(k), s.index(l)
    return (i - j) % len(s) in (1, len(s) - 1)


def A_kl(x, m, k, l):
    return sum(PT(s, x) ** 2 for s in O(m) if adjacent(s, k, l))


for N, ms in ((2, (3, 4, 5)), (3, (3, 4))):
    T = un_generators(N); d = N * N
    TA = adjoint_generators(structure_constants(T))
    for m in ms:
        x = random_punctures(m)
        P = dressed(T, m, {s: PT(s, x) for s in O(m)})
        dev = max(rel(unconj(P, TT(TA, k, l, P)), -(-1) ** m * N * lam(m, N) * A_kl(x, m, k, l))
                  for k, l in itertools.permutations(range(1, m + 1), 2))
        check("C6.1", f"U({N}) m={m}: <P, T_k.T_l P> = -(-1)^m N lambda_m A_kl, all ordered pairs", dev)
        if m == 3:
            f_ = structure_constants(T)
            lhs2a = np.einsum("cae,cbg,egd->abd", TA, TA, f_)
            check("C6.2a", f"U({N}): sum (T^c)_(a1 e) (T^c)_(a2 e') f^(e e' a3) = -N f^(a1 a2 a3)", rel(lhs2a, -N * f_))
            check("C6.2", f"U({N}): 2 T_1.T_2 P_3 = -2N P_3 (tensor identity)", rel(2 * TT(TA, 1, 2, P), -2 * N * P))

    # induction ingredients at m = 4 (U(2), U(3)) and m = 5 (U(2)): p = m, k = 1, l = 2
    for m in ((4, 5) if N == 2 else (4,)):
        x = random_punctures(m)
        p, k, l = m, 1, 2
        xh = {q: x[q] for q in range(1, m)}
        Pp = dressed(T, m - 1, {s: PT(s, xh) for s in O(m - 1)})
        P = dressed(T, m, {s: PT(s, x) for s in O(m)})
        e = {q: 1 / (x[p] - x[q]) for q in range(1, m)}
        TqP = {q: [apply_colour_op(TA, c, q, Pp) for c in range(d)] for q in range(1, m)}
        coef = lambda q, qq: -sum(unconj(Pp, apply_colour_op(TA, c, q, TT(TA, k, l, TqP[qq][c]))) for c in range(d))
        lhs = sum(e[q] * e[qq] * coef(q, qq) for q in range(1, m) for qq in range(1, m))
        check("C6.3", f"U({N}) m={m}: <P_m, T_k.T_l P_m> = -sum e_q e_q' sum_c <P', T^c_q T_k.T_l T^c_q' P'>",
              rel(lhs, unconj(P, TT(TA, k, l, P))))
        # C6.3a: symmetric g_qq' and the Laurent form of G_kl (colour and planar pieces separately)
        qs = list(range(1, m))
        def planar_g(q, qq):
            tot = 0
            for s_ in O(m):
                if not adjacent(s_, k, l):
                    continue
                i = s_.index(p)
                cv = lambda j: (s_[(i + 1) % m] == j) - (s_[i - 1] == j)
                tot += cv(q) * cv(qq) * PT(tuple(y for y in s_ if y != p), xh) ** 2
            return tot
        gcol = {(q, qq): coef(q, qq) for q in qs for qq in qs}
        gpl = {(q, qq): planar_g(q, qq) for q in qs for qq in qs}
        lau = lambda g: sum(g[q, q] * e[q] ** 2 for q in qs) + sum(
            2 * sum(g[q, qq] / (x[q] - x[qq]) for qq in qs if qq != q) * e[q] for q in qs)
        symdev = max(max(abs(g[q, qq] - g[qq, q]) for q in qs for qq in qs) / max(abs(v) for v in g.values())
                     for g in (gcol, gpl))
        check("C6.3a", f"U({N}) m={m}: g_qq' symmetric; colour and planar parts of G_kl equal their Laurent forms",
              max(symdev, rel(lau(gcol), unconj(P, TT(TA, k, l, P))), rel(lau(gpl), A_kl(x, m, k, l))))
        base = unconj(Pp, TT(TA, k, l, Pp))
        Ap = A_kl(xh, m - 1, k, l)
        # planar double-pole coefficients from the insertion structure
        def planar_coef(q):
            tot = 0
            for s in O(m):
                if not adjacent(s, k, l):
                    continue
                i = s.index(p)
                if q in (s[i - 1], s[(i + 1) % m]):
                    tot += PT(tuple(y for y in s if y != p), xh) ** 2
            return tot
        dq = [q for q in range(1, m) if q not in (k, l)]
        dev5 = max(max(rel(coef(q, q), -2 * N * base), rel(planar_coef(q), 2 * Ap)) for q in dq)
        check("C6.5", f"U({N}) m={m}: q not in (k,l): colour coeff -2N <P',T_k.T_l P'>, planar coeff 2 A'_kl", dev5)
        dev6 = max(max(rel(coef(q, q), -N * base), rel(planar_coef(q), Ap)) for q in (k, l))
        check("C6.6", f"U({N}) m={m}: q in (k,l): colour coeff -N <P',T_k.T_l P'>, planar coeff A'_kl", dev6)
        if N == 2 and m == 4:
            vals = []
            for big in (1e2, 1e3):
                xb = dict(x); xb[p] = big * (1 + 0.3j)
                Pb = dressed(T, m, {s: PT(s, xb) for s in O(m)})
                vals.append(abs(unconj(Pb, TT(TA, k, l, Pb))))
            check("C6.4", "colour term of G_kl decays like x_p^-4 (ratio over one decade = 10^4)",
                  abs(np.log10(vals[0] / vals[1]) - 4) < 0.05)

# ------------------------------------------------------------------------------- pairing identity and Pi_kl
dev, fails = 0, []
for n in range(3, 8):
    for N in (2, 3, 5):
        C = C_N_matrix(n, N).astype(float)
        z = random_punctures(n)
        w = dict(z); w[RNG.integers(1, n + 1)] = complex(RNG.normal(), RNG.normal())
        vz = np.array([PT(s, z) for s in O(n)]); vw = np.array([PT(s, w) for s in O(n)])
        dev = max(dev, rel(vw @ C @ vz, lam(n, N) * (vw @ vz)))
        if n >= 6:                     # at n <= 5 the identity holds for any two KK vectors (single eigenvalue)
            w2 = dict(w); w2[1 if w2[1] == z[1] else 2] = complex(RNG.normal(), RNG.normal())
            vw2 = np.array([PT(s, w2) for s in O(n)])
            fails.append(abs(vw2 @ C @ vz - lam(n, N) * (vw2 @ vz)) / abs(lam(n, N) * (vw2 @ vz)))
check("C6.7", "sum PT(w) C_N PT(z) = lambda_n sum PT(w)PT(z) for w, z differing in one puncture (n=3..7, N=2,3,5); "
      "fails when two differ (n = 6, 7)", dev < 1e-12 and min(fails) > 1e-6)
dev = 0
for m in (3, 4, 5, 6):
    n = m + 1
    x = random_punctures(n)
    xm = {q: x[q] for q in range(1, n)}
    Pi = {}
    for s in O(n):
        i = s.index(n)
        before, after = s[(i + 1) % n], s[i - 1]
        cv = {j: (j == before) - (j == after) for j in range(1, n)}
        sp_ = tuple(y for y in s if y != n)
        for k, l in itertools.product(range(1, n), repeat=2):
            Pi[k, l] = Pi.get((k, l), 0) + cv[k] * cv[l] * PT(sp_, xm) ** 2
    Pim = sum(PT(s, xm) ** 2 for s in O(m))
    for k, l in itertools.product(range(1, n), repeat=2):
        dev = max(dev, rel(Pi[k, l], 2 * Pim if k == l else -A_kl(xm, m, k, l)))
check("C6.8", "Pi_kk = 2 Pi_m and Pi_kl = -A_kl (k != l), m = 3..6", dev)

# C6.6a: insertion facts, enumerated: inserting p never creates adjacency; next to q not in {k,l} it never separates k,l;
# for sigma' with k,l adjacent exactly one of the two insertions next to k keeps them adjacent
ok = True
for m in (4, 5, 6):
    p = m
    for sgp in O(m - 1):
        for k, l in itertools.permutations(range(1, m), 2):
            ins = []
            for pos in range(m - 1):
                s_ = list(sgp); s_.insert(pos + 1, p); ins.append(tuple(s_))
            adj0 = adjacent(sgp, k, l)
            for s_ in ins:
                ok &= not (adjacent(s_, k, l) and not adj0)
                i = s_.index(p)
                nb = {s_[i - 1], s_[(i + 1) % m]}
                if adj0 and not (nb & {k, l}):
                    ok &= adjacent(s_, k, l)
            nextk = [s_ for s_ in ins if k in (s_[s_.index(p) - 1], s_[(s_.index(p) + 1) % m])]
            ok &= len(nextk) == 2 and sum(adjacent(s_, k, l) for s_ in nextk) == (1 if adj0 else 0)
check("C6.6a", "insertion facts for adjacency of k, l (all sigma', k, l; m = 4, 5, 6)", ok)

# C6.8a: m = 3 example, Pi_12 = -(PT_123^2 + PT_132^2)
x4 = random_punctures(4); x3 = {q: x4[q] for q in (1, 2, 3)}
Pi12 = 0
for s_ in O(4):
    i = s_.index(4)
    cv = lambda j: (s_[(i + 1) % 4] == j) - (s_[i - 1] == j)
    Pi12 += cv(1) * cv(2) * PT(tuple(y for y in s_ if y != 4), x3) ** 2
check("C6.8a", "m=3: Pi_12 = -(PT_123^2 + PT_132^2)", rel(Pi12, -(PT((1, 2, 3), x3) ** 2 + PT((1, 3, 2), x3) ** 2)))

# ------------------------------------------------------------------------------- equality locus, sharpness
N = 3
dev, sharp = 0, []
for n in (5, 6, 7):
    C = C_N_matrix(n, N).astype(float)
    r = lambda v: (v.conj() @ C @ v).real / (N ** n * (v.conj() @ v).real)
    c0, R = 0.2 - 0.5j, 0.9
    for n_on in (n - 1, n - 2):
        z = {i + 1: c0 + R * np.exp(1j * t) for i, t in enumerate(RNG.uniform(0, 2 * np.pi, n))}
        for i in range(n_on + 1, n + 1):
            z[i] = complex(RNG.normal(), RNG.normal())
        val = abs(r(np.array([PT(s, z) for s in O(n)])) - (1 - N ** -2))
        if n_on == n - 1:
            dev = max(dev, val)
        elif n >= 6:
            sharp.append(val)
check("C6.9", "n-1 concyclic punctures: r_MHV = 1 - 1/N^2 (n = 5, 6, 7)", dev)
check("C6.10", "n-2 concyclic punctures: r_MHV != 1 - 1/N^2 generically (n = 6, 7; float noise ~1e-15)", min(sharp) > 1e-10)

# ------------------------------------------------------------------- sharpness for every n >= 6 by the collinear limit (5 Dec. 2026)
# Paper I (theory paper, Sec. IV C): from n gluons with n-2 concyclic directions and r != 1 - 1/N^2, a gluon added on the circle
# next to gluon 1 gives n+1 gluons with n-1 concyclic directions and r -> r_n (Eq. (51)). The colour sum is computed in
# fundamental indices, sum_{i,j} |sum_sigma PT_sigma prod_m delta(i_m, j_(sigma-hat(m)))|^2 = PT^dag C_N PT, which reaches n = 8.


def colour_sum_fund(pt, orders, N, n):
    I = np.array(list(itertools.product(range(N), repeat=n)))
    base = N ** np.arange(n)[::-1]
    iidx = I @ base
    idx, wts = [], []
    for k, s in enumerate(orders):
        succ = np.empty(n, int)
        for m in range(n):
            succ[s[m] - 1] = s[(m + 1) % n] - 1          # sigma-hat: s_m -> s_(m+1)
        J = np.empty_like(I)
        J[:, succ] = I                                    # j_(sigma-hat(m)) = i_m
        idx.append(iidx * N ** n + J @ base)
        wts.append(np.full(len(I), pt[k]))
    idx, wts = np.concatenate(idx), np.concatenate(wts)
    re_ = np.bincount(idx, weights=wts.real, minlength=N ** (2 * n))
    im_ = np.bincount(idx, weights=wts.imag, minlength=N ** (2 * n))
    return float((re_ ** 2 + im_ ** 2).sum())


def r_fund(z, N):
    n = len(z)
    orders = O(n)
    pt = np.array([PT(s, {k + 1: z[k] for k in range(n)}) for s in orders])
    return colour_sum_fund(pt, orders, N, n) / (N ** n * float((abs(pt) ** 2).sum()))


rngS = np.random.default_rng(610)
zt = [complex(*rngS.normal(size=2)) for _ in range(6)]
ptt = np.array([PT(s, {k + 1: zt[k] for k in range(6)}) for s in O(6)])
fund_dev = max(abs(colour_sum_fund(ptt, O(6), N_, 6) / (ptt.conj() @ C_N_matrix(6, N_).astype(float) @ ptt).real - 1) for N_ in (2, 3))
c0, R0 = 0.3 + 0.2j, 1.1
ang = rngS.uniform(0, 2 * np.pi, 4)
z6 = [c0 + R0 * np.exp(1j * a_) for a_ in ang] + [c0 + 0.25 * R0 * np.exp(1j * ang[1]), c0 + 2.5 * R0 * np.exp(1j * ang[2])]   # 1-4 on the circle
chain_ok, steps = fund_dev < 1e-12, []
for N_ in (2, 3):
    floor_ = 1 - N_ ** -2
    r6 = r_fund(z6, N_)
    chain_ok &= abs(r6 - floor_) > 1e-6                                    # base case: four concyclic, no five
    gaps = [abs(r_fund(z6 + [c0 + R0 * np.exp(1j * (ang[0] + d))], N_) - r6) for d in (1e-2, 1e-3, 1e-4)]
    chain_ok &= gaps[2] < gaps[1] < gaps[0] and gaps[2] < 1e-2 * abs(r6 - floor_) and 5 < gaps[0] / gaps[1] < 20
    z7 = z6 + [c0 + R0 * np.exp(1j * (ang[0] + 1e-2))]                    # five of seven concyclic
    r7 = r_fund(z7, N_)
    chain_ok &= abs(r7 - floor_) > 1e-6
    steps.append((N_, r6 - floor_, r7 - floor_))
    if N_ == 2:                                                            # n = 8 in fundamental indices (65536 entries)
        gaps8 = [abs(r_fund(z7 + [c0 + R0 * np.exp(1j * (ang[0] - d))], N_) - r7) for d in (1e-2, 1e-3)]
        r8 = r_fund(z7 + [c0 + R0 * np.exp(1j * (ang[0] - 1e-3))], N_)
        chain_ok &= gaps8[1] < 1e-2 * abs(r7 - floor_) and abs(r8 - floor_) > 1e-6 and 5 < gaps8[0] / gaps8[1] < 20
        steps.append((N_, r7 - floor_, r8 - floor_))
check("C6.10a", "sharpness for every n >= 6 by the collinear limit: the fundamental-index colour sum equals PT^dag C_N PT (n = 6, N = 2, 3); "
      "six gluons with four concyclic directions have r != 1 - 1/N^2, a seventh gluon on the circle next to gluon 1 gives r_7 -> r_6 "
      "linearly and r_7 != 1 - 1/N^2 (N = 2, 3), an eighth gives r_8 -> r_7 (N = 2); " +
      "excess over the floor " + ", ".join(f"N = {s[0]}: {s[1]:.2e} -> {s[2]:.2e}" for s in steps), bool(chain_ok))

from common import paper_source  # noqa: E402
import re  # noqa: E402
SRC6 = re.sub(r"\s+", " ", paper_source())
claims6 = [
    "The condition cannot be weakened: for every $n\\ge6$, $n-2$ concyclic directions do not suffice.",
    "At six points this follows from the equality case of the floor in Sec.~\\ref{sec:floor}, which requires five concyclic directions, so that every "
    "configuration with four concyclic directions and no five has $r_{\\rm MHV}\\ne1-N^{-2}$.",
    "The collinear limit proved at the end of Sec.~\\ref{sec:floor}, Eq.~\\eqref{eq:collinear}, carries this to every $n$ by induction.",
    "We add a gluon whose direction $z_{n+1}$ lies on $\\mathcal C$. As $z_{n+1}\\to z_1$, $r^{(n+1)}_{\\rm MHV}\\to r^{(n)}_{\\rm MHV}$.",
    "No $n$ of their directions are concyclic, since the pairing identity~\\eqref{eq:polarized} would then give $r^{(n+1)}_{\\rm MHV}=1-N^{-2}$.",
    "Whether $n-1$ concyclic directions are also necessary for $r_{\\rm MHV}=1-N^{-2}$ at $n\\ge7$ is the equality case of the all-$n$ floor "
    "conjectured in Sec.~\\ref{sec:beyond}.",
]
missing6 = [c[:60] for c in claims6 if c not in SRC6]
check("C6.10b", f"Paper I's sharpness paragraph (Sec. IV C) as printed: {len(claims6) - len(missing6)}/{len(claims6)} statements, and the old "
      "wording (numerical at seven points, open for n >= 8) is gone", not missing6 and "the question is open" not in SRC6)
for m_ in missing6:
    print("    missing:", m_)

# ------------------------------------------------------------------------------- planarity ingredients
c = 0.7 + 0.4j
circ = [c + abs(c) * np.exp(1j * t) for t in RNG.uniform(0.01, 2 * np.pi - 0.01, 50)]
u = np.exp(0.3j); dd = 0.8
line = [u * (dd + 1j * s) for s in RNG.normal(size=50)]
ok = all(abs((zz * np.conj(c)).real - abs(zz) ** 2 / 2) < 1e-12 for zz in circ) and \
     all((zz * np.conj(c)).real > 0 for zz in circ) and all(abs((zz * np.conj(u)).real - dd) < 1e-12 for zz in line)


def two_to_four(planar):
    """Random massless 2 -> 4 event in the CM frame (sum of jet p_T = 0, energy and p_z balanced by the beams)."""
    while True:
        phis = [0.4, 0.4 + np.pi, 0.4, 0.4 + np.pi] if planar else RNG.uniform(0, 2 * np.pi, 4)
        pts = RNG.uniform(5, 50, 3)
        pt = [pts[0] * np.exp(1j * phis[0]), pts[1] * np.exp(1j * phis[1]), pts[2] * np.exp(1j * phis[2])]
        pt.append(-sum(pt))
        if planar and abs(np.angle(pt[3] * np.exp(-0.4j))) % np.pi > 1e-9:
            pass
        eta = RNG.uniform(-2, 2, 4)
        jets = [np.array([abs(q) * np.cosh(h), q.real, q.imag, abs(q) * np.sinh(h)]) for q, h in zip(pt, eta)]
        P = sum(jets)
        E, pz = P[0], P[3]
        b1 = np.array([-(E + pz) / 2, 0, 0, -(E + pz) / 2]); b2 = np.array([-(E - pz) / 2, 0, 0, (E - pz) / 2])
        return [b1, b2] + jets


def n_minus_one_span_3d(mom):
    best = 0
    for drop in range(len(mom)):
        M = np.column_stack([q for i, q in enumerate(mom) if i != drop])
        s = np.linalg.svd(M, compute_uv=False)
        best = max(best, s[3] / s[0] < 1e-10)
    return best


planar_ok = all(n_minus_one_span_3d(two_to_four(True)) for _ in range(20))
nonplanar_ok = not any(n_minus_one_span_3d(two_to_four(False)) for _ in range(200))
check("C6.11", "half-plane facts (a), (b); planar 2->4 events have 5 momenta in 3D, random non-planar ones never",
      bool(ok and planar_ok and nonplanar_ok))

summary("check_06_pairing")
