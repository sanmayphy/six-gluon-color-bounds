"""Factorization targets built only from lower-point objects (Berends-Giele currents + lower-point amplitudes).

All three limits are leading-power statements about 6-gluon color-ordered amplitudes:
  collinear  i||j : A_6(.., i, j, ..) -> A_5(.., P, ..) with eps_P replaced by the 2-leg current J(i, j)
  soft       s    : A_6(.., a, s, b, ..) -> kappa [eps_s.p_a/p_s.p_a - eps_s.p_b/p_s.p_b] A_5(.., a, b, ..)
  pole  s_c -> 0  : s_c A_6(.., c1, c2, c3, ..) -> -i A_4(P, ..) with eps_P replaced by the amputated
                    3-leg current K(c1, c2, c3)
Amplitudes use the amplab conventions (spinor polarizations, leg 0 first in canonical orderings).
"""

import numpy as np

from amplab.gluon_bg import _v3, _v4, canonical_orders, ordered_amplitude
from amplab.kinematics import cs_ff_map, mdot, rambo, two_to_n
from amplab.spinors import all_pol_vectors_spinor, all_spinors

KAPPA_SOFT = -1.0 / np.sqrt(2.0)


def current2(p, eps, a, b):
    """BG current J(a, b) with propagator, helicity axis (h_a, h_b) -> 4 combos."""
    K = _v3(eps[a], p[a], eps[b], p[b])
    P = p[a] + p[b]
    return (-1j / mdot(P, P)) * K


def amputated_current3(p, eps, c1, c2, c3):
    """Amputated BG current K(c1, c2, c3) (no final propagator), helicity axis over 8 combos."""
    J12 = current2(p, eps, c1, c2)
    J23 = current2(p, eps, c2, c3)
    K = _v3(eps[c1], p[c1], J23, p[c2] + p[c3])
    K = K + _v3(J12, p[c1] + p[c2], eps[c3], p[c3])
    return K + _v4(eps[c1], eps[c2], eps[c3])


def amp_with_custom_leg(p, eps, order, leg, vectors):
    """Ordered amplitude with the polarization of `leg` replaced by each row of `vectors`.

    Returns array (len(vectors), 2^(n-1)) with the remaining legs' helicities in label order.
    """
    n = len(order)
    out = []
    for v in vectors:
        e = eps.copy()
        e[leg] = np.stack([v, v])
        A = ordered_amplitude(p, e, order)  # (2,)*n, axes = leg labels
        out.append(np.take(A, 0, axis=leg).reshape(-1))
    return np.array(out)


def _insert_after(order, a, new):
    k = order.index(a)
    return order[:k + 1] + (new,) + order[k + 1:]


def collinear_point(rng, m, k, y, z, v, sqrt_s=1000.0):
    """6-point momenta near i||j from a 2->3 point: leg m splits into (m, 5), spectator k recoils."""
    prev = two_to_n(3, sqrt_s, rng)
    pi, pj, pkp = cs_ff_map(prev[m], prev[k], y, z, v=v)
    mom = prev.copy()
    mom[m], mom[k] = pi, pkp
    return prev, np.vstack([mom, pj])


def collinear_targets(prev, mom, m):
    """Leading collinear targets for all canonical 6-point orderings where legs m and 5 are adjacent.

    Returns (mask[120], target[120, 64]) with helicity index over legs 0..5 (leg 0 most significant).
    """
    orders6 = canonical_orders(6)
    la, lt = all_spinors(mom)
    eps6 = all_pol_vectors_spinor(la, lt)
    la5, lt5 = all_spinors(prev)
    eps5 = all_pol_vectors_spinor(la5, lt5)
    target = np.zeros((len(orders6), 64), complex)
    mask = np.zeros(len(orders6), bool)
    for s, o in enumerate(orders6):
        pos_m, pos_5 = o.index(m), o.index(5)
        if (pos_5 - pos_m) % 6 == 1:
            J = current2(mom, eps6, m, 5)          # combos (h_m, h_5)
        elif (pos_m - pos_5) % 6 == 1:
            J = current2(mom, eps6, 5, m)          # combos (h_5, h_m)
            J = J.reshape(2, 2, 4).transpose(1, 0, 2).reshape(4, 4)
        else:
            continue
        mask[s] = True
        red = tuple(l for l in o if l != 5)
        A5 = amp_with_custom_leg(prev, eps5, red, m, J)  # (4 combos (h_m,h_5), 16 other helicities)
        # assemble 6-point helicity index: bits over legs 0..5
        others = [l for l in range(5) if l != m]
        for c in range(4):
            hm, h5 = c >> 1, c & 1
            for idx in range(16):
                bits = {l: (idx >> (3 - q)) & 1 for q, l in enumerate(others)}
                bits[m], bits[5] = hm, h5
                h6 = sum(bits[l] << (5 - l) for l in range(6))
                target[s, h6] = A5[c, idx]
    return mask, target


def soft_point(rng, m, k, lam, a=0.6, b=0.8, v=(0.0, 0.3, -0.7, 0.2), sqrt_s=1000.0):
    prev = two_to_n(3, sqrt_s, rng)
    pi, pj, pkp = cs_ff_map(prev[m], prev[k], b * lam, 1 - a * lam, v=v)
    mom = prev.copy()
    mom[m], mom[k] = pi, pkp
    return prev, np.vstack([mom, pj])


def soft_targets(prev, mom):
    """Eikonal targets for every canonical 6-point ordering (soft leg 5)."""
    orders6 = canonical_orders(6)
    orders5 = {o: i for i, o in enumerate(canonical_orders(5))}
    la, lt = all_spinors(mom)
    eps6 = all_pol_vectors_spinor(la, lt)
    la5, lt5 = all_spinors(prev)
    eps5 = all_pol_vectors_spinor(la5, lt5)
    A5 = np.stack([ordered_amplitude(prev, eps5, o).reshape(-1) for o in orders5])  # (24, 32)
    target = np.zeros((len(orders6), 64), complex)
    for s, o in enumerate(orders6):
        pos = o.index(5)
        a, b = o[pos - 1], o[(pos + 1) % 6]
        S = (mdot(eps6[5], mom[a]) / mdot(mom[5], mom[a]) - mdot(eps6[5], mom[b]) / mdot(mom[5], mom[b]))
        red = tuple(l for l in o if l != 5)
        target[s] = (KAPPA_SOFT * A5[orders5[red]][:, None] * S[None, :]).reshape(-1)
    return target


def on_pole_point(rng, mass=0.0, e_left=600.0, e_right=500.0):
    """Real 3->3 kinematics with channel c = {0, 1, 2} on (or near, if mass>0) its pole.

    Legs 0,1 (incoming) + 2 (outgoing) form the left 2->2 scattering 0 1 -> 2 Q; the exchanged Q
    (mass^2 = s_c) scatters with incoming leg 3 into outgoing 4, 5. All-outgoing convention.
    """
    def two_body(M, m1, m2):
        pmag = np.sqrt(max(0.0, (M**2 - (m1 + m2) ** 2) * (M**2 - (m1 - m2) ** 2))) / (2 * M)
        c = 2 * rng.random() - 1
        ph = 2 * np.pi * rng.random()
        sv = np.sqrt(1 - c**2)
        d = np.array([sv * np.cos(ph), sv * np.sin(ph), c])
        return np.concatenate([[np.sqrt(pmag**2 + m1**2)], pmag * d]), np.concatenate([[np.sqrt(pmag**2 + m2**2)], -pmag * d])

    def boost_to(p, P):
        M = np.sqrt(mdot(P, P))
        b = P[1:] / P[0]
        g = P[0] / M
        bp = b @ p[1:]
        b2 = b @ b
        e = g * (p[0] + bp)
        v = p[1:] + ((g - 1) * bp / b2 + g * p[0]) * b if b2 > 0 else p[1:]
        return np.concatenate([[e], v])

    # left: incoming P0, P1 back to back along z in the left c.m. frame
    P0 = 0.5 * e_left * np.array([1.0, 0, 0, 1.0])
    P1 = 0.5 * e_left * np.array([1.0, 0, 0, -1.0])
    p2, Q = two_body(e_left, 0.0, mass)
    # right: incoming P3 with random direction, energy e_right; Q + P3 -> p4 + p5
    c = 2 * rng.random() - 1
    ph = 2 * np.pi * rng.random()
    sv = np.sqrt(1 - c**2)
    P3 = e_right * np.array([1.0, sv * np.cos(ph), sv * np.sin(ph), c])
    K = Q + P3
    MK = np.sqrt(mdot(K, K))
    p4r, p5r = two_body(MK, 0.0, 0.0)
    p4, p5 = boost_to(p4r, K), boost_to(p5r, K)
    return np.vstack([-P0, -P1, p2, -P3, p4, p5])


def residue_targets(mom, chan=(0, 1, 2)):
    """Residue of every canonical 6-point ordering on the pole of channel `chan` (0 if not planar)."""
    orders6 = canonical_orders(6)
    la, lt = all_spinors(mom)
    eps6 = all_pol_vectors_spinor(la, lt)
    rest = [l for l in range(6) if l not in chan]
    target = np.zeros((len(orders6), 64), complex)
    mask = np.zeros(len(orders6), bool)
    for s, o in enumerate(orders6):
        pos = [o.index(c) for c in chan]
        # is chan a contiguous arc? find its starting position
        start = None
        for st in range(6):
            if {o[(st + q) % 6] for q in range(3)} == set(chan):
                start = st
        if start is None:
            continue
        mask[s] = True
        arc = [o[(start + q) % 6] for q in range(3)]
        tail = [o[(start + 3 + q) % 6] for q in range(3)]
        K = amputated_current3(mom, eps6, *arc)            # 8 combos over (arc0, arc1, arc2)
        P = mom[arc[0]] + mom[arc[1]] + mom[arc[2]]
        # 4-point amplitude (P, tail...) with P's polarization replaced by K; leg label 'P' -> slot 0
        p4 = np.vstack([P, mom[tail[0]], mom[tail[1]], mom[tail[2]]])
        e4 = np.concatenate([np.zeros((1, 2, 4), complex), eps6[tail]], axis=0)
        A4 = amp_with_custom_leg(p4, e4, (0, 1, 2, 3), 0, K)  # (8, 8): arc combos x tail helicities
        for ca in range(8):
            for ct in range(8):
                bits = {arc[q]: (ca >> (2 - q)) & 1 for q in range(3)}
                bits.update({tail[q]: (ct >> (2 - q)) & 1 for q in range(3)})
                h6 = sum(bits[l] << (5 - l) for l in range(6))
                target[s, h6] = -1j * A4[ca, ct]
    return mask, target
