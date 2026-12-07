"""Scattering equations (CHY) at six points and their four-dimensional helicity sectors.

    E_a = sum_{b != a} s_ab / (z_a - z_b) = 0,   s_ab = 2 p_a.p_b,   (n-3)! = 6 solutions modulo SL(2,C).

Points on CP^1 are kept in homogeneous coordinates sigma_a = (sigma_a^0, sigma_a^1), z_a = sigma_a^1/sigma_a^0,
with brackets (ab) = sigma_a^0 sigma_b^1 - sigma_a^1 sigma_b^0. Gauge: legs 0, 1, 5 at z = 0, 1, infinity.

Solver: Dolan-Goddard polynomial form. With leg 5 at infinity and leg 0 at zero,
    h_m = sum_{S in {1,2,3,4}, |S| = m} s_{S u {5}} prod_{a in S} z_a = 0,   m = 1, 2, 3,   z_1 = 1,
has exactly 6 = 1*2*3 solutions. h_1 is linear; the resultant of h_2 and h_3 in z_3 is a sextic in z_2.

Four-dimensional sectors (1 + 4 + 1 at n = 6): the MHV solution is sigma_a = lambda_a, the anti-MHV one
sigma_a = lambda~_a (both exact). Deflating their two roots leaves a quartic whose roots (companion-matrix
eigenvalues, then Newton polishing of the E_a) are the NMHV sector. On an NMHV solution the 6x6 matrix
L[(m, alpha), b] = (sigma_b^0)^(2-m) (sigma_b^1)^m lambda~_b^alpha is singular; its null vector t_b gives the
link variables of the degree-2 twistor-string map lambda_b = t_b rho(sigma_b) (Roiban-Spradlin-Volovich), in
which the helicity dependence enters only through D(h) = det[t_I (sigma_I^0)^(2-m) (sigma_I^1)^m], I over the
negative legs, and the remaining coefficient is the inverse RSV Jacobian (nmhv_amplitudes: exact, see T8).
"""

import itertools

import numpy as np

N = 6
GAUGE = (0, 1, 5)  # legs at z = 0, 1, infinity
FREE = (2, 3, 4)
METRIC = np.array([1.0, -1.0, -1.0, -1.0])


def mandelstam(mom):
    return 2 * np.einsum("...im,...jm,m->...ij", mom, mom, METRIC)


def spinors_batch(mom):
    """(lambda, lambda~), each (..., n, 2), with the conventions of amplab.spinors.spinors (BHPZ)."""
    q = np.where(mom[..., :1] > 0, mom, -mom)
    e, px, py, pz = np.moveaxis(q, -1, 0)
    up = pz >= 0
    rp, rm = np.sqrt(np.clip(e + pz, 0, None)), np.sqrt(np.clip(e - pz, 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        a0 = np.where(up, rp, (px - 1j * py) / rm)
        a1 = np.where(up, (px + 1j * py) / rp, rm)
    la = np.stack([a0, a1], -1).astype(complex)
    phase = np.where(mom[..., 0] > 0, 1.0, 1j)[..., None]   # BHPZ (1.113): |-p> = i|p>, |-p] = i|p]
    return phase * la, phase * np.conj(la)


def bracket(x):
    """(ab) = x_a^0 x_b^1 - x_a^1 x_b^0 for x of shape (..., n, 2)."""
    return x[..., :, None, 0] * x[..., None, :, 1] - x[..., :, None, 1] * x[..., None, :, 0]


def gauge_coordinates(x):
    """z_b, b in FREE, of the configuration x (..., n, 2) after the Mobius map GAUGE -> (0, 1, inf)."""
    br = bracket(x)
    g0, g1, gi = GAUGE
    return np.stack([br[..., b, g0] * br[..., g1, gi] / (br[..., b, gi] * br[..., g1, g0]) for b in FREE], -1)


def homogeneous(zf):
    """Homogeneous coordinates (..., n, 2) from the free coordinates zf (..., 3) in the standard gauge."""
    out = np.zeros(zf.shape[:-1] + (N, 2), complex)
    out[..., 0, :] = (1, 0)
    out[..., 1, :] = (1, 1)
    out[..., 5, :] = (0, 1)
    out[..., FREE, 0] = 1
    out[..., FREE, 1] = zf
    return out


def _sextic(s):
    """Dolan-Goddard sextic in w = z_2: coefficients a_0..a_6 (P, 7) and the map w -> (z_2, z_3, z_4)."""
    def c(*S):
        return sum(s[:, a, b] for a, b in itertools.combinations(S + (5,), 2))[:, None]

    c1, c2, c3, c4 = c(1), c(2), c(3), c(4)
    c12, c13, c14, c23, c24, c34 = c(1, 2), c(1, 3), c(1, 4), c(2, 3), c(2, 4), c(3, 4)
    c123, c124, c134, c234 = c(1, 2, 3), c(1, 2, 4), c(1, 3, 4), c(2, 3, 4)
    beta = -c3 / c4  # h_1: z_4 = alpha + beta z_3

    def quadratics(w):  # h_2, h_3 as quadratics in z_3 at z_2 = w
        alpha = -(c1 + c2 * w) / c4
        p = (c12 * w + c14 * alpha + c24 * w * alpha,
             c13 + c14 * beta + c23 * w + c24 * w * beta + c34 * alpha,
             c34 * beta + 0 * w)
        q = (c124 * w * alpha,
             c123 * w + c124 * w * beta + c134 * alpha + c234 * w * alpha,
             (c134 + c234 * w) * beta)
        return alpha, p, q

    def back(w):  # the common root z_3 of h_2, h_3 at z_2 = w, then z_4 from h_1
        alpha, (p0, p1, p2), (q0, q1, q2) = quadratics(w)
        disc = np.sqrt(p1 ** 2 - 4 * p2 * p0)
        u = np.stack([(-p1 + disc) / (2 * p2), (-p1 - disc) / (2 * p2)])
        qv = np.abs(q0 + q1 * u + q2 * u ** 2) / (np.abs(q0) + np.abs(q1 * u) + np.abs(q2 * u ** 2))
        u = np.where(qv[0] <= qv[1], u[0], u[1])
        return np.stack([w, u, alpha + beta * u], -1)

    M = 8
    wj = np.exp(2j * np.pi * np.arange(M) / M)[None, :]
    _, (p0, p1, p2), (q0, q1, q2) = quadratics(wj)
    res = (p2 * q0 - p0 * q2) ** 2 - (p2 * q1 - p1 * q2) * (p1 * q0 - p0 * q1)
    return np.fft.fft(res, axis=-1)[:, :7] / M, back


def _deflate(a, r):
    """a(w) = (w - r) b(w) + rem for coefficient arrays a (P, m+1), lowest degree first."""
    m = a.shape[1] - 1
    b = np.zeros((a.shape[0], m), complex)
    b[:, m - 1] = a[:, m]
    for k in range(m - 1, 0, -1):
        b[:, k - 1] = a[:, k] + r * b[:, k]
    scale = (np.abs(a) * np.abs(r[:, None]) ** np.arange(m + 1)).sum(-1)
    return b, np.abs(a[:, 0] + r * b[:, 0]) / scale


def _roots(a):
    """Roots of the polynomials a (P, m+1), lowest degree first, as companion-matrix eigenvalues."""
    m = a.shape[1] - 1
    comp = np.zeros((len(a), m, m), complex)
    comp[:, 1:, :-1] = np.eye(m - 1)
    comp[:, :, -1] = -a[:, :m] / a[:, m:]
    return np.linalg.eigvals(comp)


def _equations(zf, s):
    """E_a for a in FREE, its Jacobian, and the size scale sum_b |s_ab/(z_a - z_b)| (leg 5 at infinity drops out)."""
    z = np.concatenate([np.zeros(zf.shape[:-1] + (1,)), np.ones(zf.shape[:-1] + (1,)), zf], -1)  # legs 0..4
    eye = np.eye(5, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(eye, 0, 1 / np.where(eye, 1, z[..., :, None] - z[..., None, :]))
    ss = s[:, None, :5, :5]
    E = (ss * inv).sum(-1)[..., 2:]
    J = (ss * inv ** 2)[..., 2:, 2:]
    i = np.arange(3)
    J[..., i, i] = -(ss * inv ** 2).sum(-1)[..., 2:]
    return E, J, np.abs(ss * inv).sum(-1)[..., 2:]


def _polish(zf, s, iters):
    for _ in range(iters):
        E, J, _ = _equations(zf, s)
        with np.errstate(all="ignore"):
            step = np.linalg.solve(J, E[..., None])[..., 0]
        zf = np.where(np.isfinite(step), zf - step, zf)
    return zf


def _nmhv_in_gauge(mom, polish):
    """The four NMHV solutions (P, 4, 3) in the gauge GAUGE of the given leg labels, with diagnostics."""
    s = mandelstam(mom)
    s = s / np.abs(s).reshape(len(s), -1).max(-1)[:, None, None]
    la, lt = spinors_batch(mom)
    z_mhv, z_anti = gauge_coordinates(la), gauge_coordinates(lt)
    a, back = _sextic(s)
    quartic, rem1 = _deflate(a, z_mhv[:, 0])
    quartic, rem2 = _deflate(quartic, z_anti[:, 0])
    zf = _polish(back(_roots(quartic)), s, polish)
    E, _, scale = _equations(zf, s)
    residual = np.max(np.abs(E) / scale, axis=(-1, -2))
    allz = np.concatenate([z_mhv[:, None], zf, z_anti[:, None]], 1)  # (P, 6, 3)
    size = 1 + np.abs(allz).max(-1)
    pair = np.abs(allz[:, :, None] - allz[:, None, :]).max(-1) / np.maximum(size[:, :, None], size[:, None, :])
    pair[:, np.arange(6), np.arange(6)] = np.inf
    pair[:, 0, 5] = pair[:, 5, 0] = np.inf  # MHV vs anti-MHV is irrelevant here
    return zf, dict(residual=residual, sep=pair.min((-1, -2)), deflation=np.maximum(rem1, rem2))


def solve(mom, polish=8, retries=8, seed=0):
    """All six solutions for momenta (P, 6, 4) in homogeneous coordinates sig (P, 6, n, 2).

    Order: [MHV, NMHV x 4, anti-MHV]. The MHV and anti-MHV solutions are exact (sigma = lambda, lambda~);
    the NMHV ones are the roots of the Dolan-Goddard sextic after deflating the two known roots.
    Diagnostics (for the NMHV solutions): residual max_a |E_a| / sum_b |s_ab / z_ab|; sep the minimum
    relative distance to any other solution; deflation the relative remainders of the two divisions;
    ok = residual < 1e-10, sep > 1e-7 and finite. Failing points are re-solved in relabeled gauges.
    """
    mom = np.asarray(mom, float)
    P = len(mom)
    la, lt = spinors_batch(mom)
    rng = np.random.default_rng(seed)
    nmhv = np.zeros((P, 4, N, 2), complex)
    diag = dict(residual=np.full(P, np.inf), sep=np.zeros(P), deflation=np.full(P, np.inf), ok=np.zeros(P, bool))
    todo = np.arange(P)
    for attempt in range(retries + 1):
        perm = np.arange(N) if attempt == 0 else rng.permutation(N)
        with np.errstate(all="ignore"):
            zf, dg = _nmhv_in_gauge(mom[todo][:, perm], polish)
        x = homogeneous(zf)[:, :, np.argsort(perm)]  # back to the original leg labels
        ok = (dg["residual"] < 1e-10) & (dg["sep"] > 1e-7) & np.isfinite(x).all((1, 2, 3))
        better = ok | (dg["residual"] < diag["residual"][todo])
        upd = todo[better]
        nmhv[upd] = x[better]
        for k in ("residual", "sep", "deflation"):
            diag[k][upd] = dg[k][better]
        diag["ok"][upd] = ok[better]
        todo = todo[~ok]
        if len(todo) == 0:
            break
    sig = np.concatenate([la[:, None], nmhv, lt[:, None]], 1)
    return sig, diag


def pt_vectors(sig, orders):
    """PT(o; sigma) = 1 / prod_k (o_k o_{k+1}) for each ordering o; sig (..., n, 2) -> (..., len(orders))."""
    br = bracket(sig)
    O = np.asarray(orders)
    return 1.0 / np.prod(br[..., O, np.roll(O, -1, axis=1)], axis=-1)


def link_matrix(sig, lt):
    """L[(m, alpha), b] = (sigma_b^0)^(2-m) (sigma_b^1)^m lambda~_b^alpha, shape (..., 6, n)."""
    s0, s1 = sig[..., 0], sig[..., 1]
    mono = np.stack([s0 ** 2, s0 * s1, s1 ** 2], -2)  # (..., 3, n)
    L = mono[..., :, None, :] * np.swapaxes(lt, -1, -2)[..., None, :, :]
    return L.reshape(L.shape[:-3] + (6, L.shape[-1]))


def link_variables(sig, lt):
    """Null vector t (..., n) of L and the singular-value ratio s_min/s_max (vanishes on NMHV solutions)."""
    _, S, Vh = np.linalg.svd(link_matrix(sig, lt))
    return Vh[..., -1, :].conj(), S[..., -1] / S[..., 0]


def vandermonde(sig, t, neg):
    """D = det[t_I (sigma_I^0)^(2-m) (sigma_I^1)^m], I over the three negative-helicity legs `neg`."""
    s0, s1, tt = sig[..., neg, 0], sig[..., neg, 1], t[..., neg]
    return np.linalg.det(np.stack([tt * s0 ** 2, tt * s0 * s1, tt * s1 ** 2], -1))


# ---------------------------------------------------------------------------------------------------
# Exact CHY-4D frame for NMHV amplitudes at six points
#
#   A_h(o) = sum_{a in NMHV} kappa_a b_a(o; h),
#   b_a(o; h) = det'Phi(sigma_a) / det'A(sigma_a) * prod_b t_ab^-2 * D_a(h)^4 * PT(o; sigma_a),
#
# b_a is invariant under SL(2) and point rescalings, little-group covariant, and carries the ordering
# dependence (U(1)/KK/BCJ on the solution), all helicity dependence, and the 3-particle pole of the
# solution that pinches. kappa_a is invariant; kappa_{a'} = -conj(kappa_a) for conjugate partners.
# ---------------------------------------------------------------------------------------------------

CHART = np.array([[1.0, 0.37], [-0.61, 1.0]])  # fixed real GL(2) map to a finite chart


def finite_chart(sig):
    """(1, z_b) for the configuration sig (..., n, 2) after the fixed real map CHART."""
    x = sig @ CHART.T
    return x / x[..., :1]


def _matrices(z, s):
    zz = z[..., :, None] - z[..., None, :]
    eye = np.eye(z.shape[-1], dtype=bool)
    inv = np.where(eye, 0, 1 / np.where(eye, 1, zz))
    A = s * inv
    Phi = s * inv ** 2
    Phi[..., range(N), range(N)] = -Phi.sum(-1)
    return zz, A, Phi


def reduced_dets(z, s):
    """det'A = det A^{01}_{01} / z_01^2 and det'Phi = det Phi^{012}_{012} / (z_01 z_12 z_20)^2 (finite chart)."""
    zz, A, Phi = _matrices(z, s)
    k2, k3 = [2, 3, 4, 5], [3, 4, 5]
    dA = np.linalg.det(A[..., k2, :][..., :, k2]) / zz[..., 0, 1] ** 2
    dP = np.linalg.det(Phi[..., k3, :][..., :, k3]) / (zz[..., 0, 1] * zz[..., 1, 2] * zz[..., 2, 0]) ** 2
    return dA, dP


def conjugate_partner(z):
    """Index a' with sigma_a' = conj(sigma_a) mod SL(2,R), from cross ratios; z (P, 4, n) finite chart (real map)."""
    q = [(0, 1, 2, 3), (0, 2, 4, 5), (1, 3, 4, 5), (0, 3, 1, 4)]
    cr = np.stack([(z[..., a] - z[..., b]) * (z[..., c] - z[..., d]) / ((z[..., a] - z[..., c]) * (z[..., b] - z[..., d]))
                   for a, b, c, d in q], -1)
    dist = np.abs(cr[:, :, None] - np.conj(cr[:, None, :])).max(-1)
    return dist.argmin(-1), dist.min(-1)


def nmhv_frame(mom, sig, orders, helicities):
    """Exact basis for NMHV amplitudes: A_h(o) = sum_a kappa_a W[a, h] U[a, o].

    mom (P, n, 4) normalized momenta, sig from solve(); helicities: integers with 3 plus bits (bit l = leg l,
    leg 0 most significant). Returns U (P, 4, O) unit PT vectors, W (P, 4, H), partner (P, 4), and the
    invariant pair features tau_bc = Phi_bc^2 / (Phi_bb Phi_cc) (P, 4, n, n) for the kappa network.
    """
    s = mandelstam(mom)[:, None]
    x = finite_chart(sig[:, 1:5])
    z = x[..., 1]
    _, lt = spinors_batch(mom)
    t, _ = link_variables(x, lt[:, None])
    pt = pt_vectors(x, orders)
    norm = np.linalg.norm(pt, axis=-1)
    dA, dP = reduced_dets(z, s)
    scalar = norm * dP / dA * np.prod(t, -1) ** -2.0
    negs = [[l for l in range(N) if not (h >> (N - 1 - l)) & 1] for h in helicities]
    W = np.stack([scalar * vandermonde(x, t, neg) ** 4 for neg in negs], -1)
    _, _, Phi = _matrices(z, s)
    dg = np.diagonal(Phi, axis1=-2, axis2=-1)
    tau = Phi ** 2 / (dg[..., :, None] * dg[..., None, :])
    partner, pdist = conjugate_partner(z)
    return dict(U=pt / norm[..., None], W=W, partner=partner, partner_dist=pdist, tau=tau, nu=dP / dA ** 2)


# ---------------------------------------------------------------------------------------------------
# Roiban-Spradlin-Volovich (connected twistor-string) coefficients: the NMHV amplitude in closed form
#
#   A_h(o) = sum_{a in NMHV} K_a D_a(h)^4 prod_b t_ab^-2 PT(o; sigma_a),
#   K_a = C_RSV [pq]^2 (z_i - z_j)(z_j - z_k)(z_k - z_i) t_l prod_b t_b / det J'_a,
#
# J' is the Jacobian of F1_{b,al} = lambda_b^al - t_b rho^al(z_b), F2_{m,ad} = sum_b t_b z_b^m lambda~_b^ad
# (rho a quadratic map) with the rows F1 of legs p, q (momentum conservation) and the columns
# z_i, z_j, z_k, t_l (GL(2) gauge) removed.
# ---------------------------------------------------------------------------------------------------

RSV_ROWS_DROP = (0, 1)   # legs p, q
RSV_GAUGE = (0, 1, 2, 3)  # z_i, z_j, z_k fixed and t_l fixed
C_RSV = 1j               # fixed by comparison with Berends-Giele (run_checks T8): exact, all points


def rsv_jacobian(z, t, la, lt):
    """Jacobians (..., 18, 18) of the degree-2 RSV system at solutions z, t (..., 6); la, lt broadcast (..., 6, 2)."""
    mono = np.stack([np.ones_like(z), z, z ** 2], -1)                     # (..., 6, 3)
    B = t[..., None] * mono
    rho = np.linalg.pinv(B) @ la                                           # (..., 3, 2)
    drho = rho[..., 1:2, :] + 2 * rho[..., 2:3, :] * z[..., None]          # (..., 6, 2)
    rho_at = mono @ rho                                                    # (..., 6, 2)
    J = np.zeros(z.shape[:-1] + (18, 18), complex)
    a = np.arange(6)
    for al in range(2):
        r = 2 * a + al
        J[..., r, a] = -t * drho[..., al]
        J[..., r, 6 + a] = -rho_at[..., al]
        for m in range(3):
            J[..., r, 12 + 2 * m + al] = -t * z ** m
    for m in range(3):
        for ad in range(2):
            r = 12 + 2 * m + ad
            if m > 0:
                J[..., r, a] = t * m * z ** (m - 1) * lt[..., ad]
            J[..., r, 6 + a] = z ** m * lt[..., ad]
    return J, np.abs(B @ rho - la).max((-1, -2))


def rsv_coefficients(x, t, la, lt, const=1.0):
    """K_a for NMHV solutions in a finite chart x (P, 4, 6, 2) with link variables t (P, 4, 6)."""
    z = x[..., 1]
    J, _ = rsv_jacobian(z, t, la[:, None], lt[:, None])
    p, q = RSV_ROWS_DROP
    i, j, k, l = RSV_GAUGE
    rows = [r for r in range(18) if r not in (2 * p, 2 * p + 1, 2 * q, 2 * q + 1)]
    cols = [c for c in range(18) if c not in (i, j, k, 6 + l)]
    det = np.linalg.det(J[..., rows, :][..., :, cols])
    sq = -(lt[:, p, 0] * lt[:, q, 1] - lt[:, p, 1] * lt[:, q, 0])[:, None]
    fp = (z[..., i] - z[..., j]) * (z[..., j] - z[..., k]) * (z[..., k] - z[..., i]) * t[..., l]
    return const * sq ** 2 * fp * np.prod(t, -1) / det


def nmhv_amplitudes(mom, orders, helicities, sig=None, const=None):
    """Exact NMHV color-ordered amplitudes (P, H, O) from the RSV formula on the CHY NMHV sector."""
    const = C_RSV if const is None else const
    if sig is None:
        sig, _ = solve(mom)
    la, lt = spinors_batch(mom)
    x = finite_chart(sig[:, 1:5])
    t, _ = link_variables(x, lt[:, None])
    K = rsv_coefficients(x, t, la, lt, const)
    pt = pt_vectors(x, orders)
    negs = [[l for l in range(N) if not (h >> (N - 1 - l)) & 1] for h in helicities]
    W = np.stack([vandermonde(x, t, neg) ** 4 for neg in negs], -1) * (K * np.prod(t, -1) ** -2.0)[..., None]
    return np.einsum("pah,pao->pho", W, pt)
