"""Massless kinematics in the all-outgoing convention, metric (+,-,-,-) (BHPZ conventions, see amplab.spinors)."""

import numpy as np


def mdot(p, q):
    """Minkowski product over the last axis (bilinear, no conjugation)."""
    return p[..., 0] * q[..., 0] - p[..., 1] * q[..., 1] - p[..., 2] * q[..., 2] - p[..., 3] * q[..., 3]


def rambo(n, sqrt_s, rng):
    """n massless momenta summing to (sqrt_s, 0, 0, 0) (Kleiss, Stirling, Ellis)."""
    r = rng.random((n, 4))
    c = 2 * r[:, 0] - 1
    phi = 2 * np.pi * r[:, 1]
    q0 = -np.log(r[:, 2] * r[:, 3])
    st = np.sqrt(1 - c**2)
    q = np.stack([q0, q0 * st * np.cos(phi), q0 * st * np.sin(phi), q0 * c], axis=1)
    Q = q.sum(axis=0)
    M = np.sqrt(mdot(Q, Q))
    b = -Q[1:] / M
    gamma = Q[0] / M
    a = 1 / (1 + gamma)
    x = sqrt_s / M
    bq = q[:, 1:] @ b
    p0 = x * (gamma * q[:, 0] + bq)
    pv = x * (q[:, 1:] + np.outer(q[:, 0], b) + a * np.outer(bq, b))
    return np.column_stack([p0, pv])


def two_to_n(n_final, sqrt_s, rng):
    """All-outgoing momenta for 2 -> n_final: legs 0 and 1 are the incoming beams."""
    pa = 0.5 * sqrt_s * np.array([1.0, 0.0, 0.0, 1.0])
    pb = 0.5 * sqrt_s * np.array([1.0, 0.0, 0.0, -1.0])
    return np.vstack([-pa, -pb, rambo(n_final, sqrt_s, rng)])


def pol_vectors(p):
    """Polarization vectors (index 0: h=-1, 1: h=+1) for one all-outgoing massless leg.

    Built from the positive-energy momentum K = +-p as conj(eps^h(K)) with
    eps^+-(K) = (-+eps_1 - i eps_2)/sqrt2. Per-leg phase conventions cancel in r.
    This basis differs from BHPZ (1.124) by little-group phases; use it only for phase-insensitive quantities
    (|A|^2, colour sums, r). Amplitudes with BHPZ phases: amplab.spinors.all_pol_vectors_spinor.
    """
    K = p if p[0] > 0 else -p
    kv = K[1:]
    kabs = np.linalg.norm(kv)
    cth = kv[2] / kabs
    sth = np.sqrt(max(0.0, 1.0 - cth**2))
    if sth < 1e-14:
        cph, sph = 1.0, 0.0
    else:
        cph, sph = kv[0] / (kabs * sth), kv[1] / (kabs * sth)
    e1 = np.array([0.0, cth * cph, cth * sph, -sth])
    e2 = np.array([0.0, -sph, cph, 0.0])
    em = (e1 - 1j * e2) / np.sqrt(2)
    ep = (-e1 - 1j * e2) / np.sqrt(2)
    return np.conj(np.stack([em, ep]))


def all_pol_vectors(mom):
    return np.stack([pol_vectors(p) for p in mom])  # (n, 2, 4)


def boost(mom, beta):
    """Apply the Lorentz boost with velocity vector beta to every momentum."""
    b = np.asarray(beta, float)
    b2 = b @ b
    g = 1.0 / np.sqrt(1.0 - b2)
    L = np.eye(4)
    L[0, 0] = g
    L[0, 1:] = g * b
    L[1:, 0] = g * b
    L[1:, 1:] += (g - 1.0) * np.outer(b, b) / b2
    return mom @ L.T


def parity(mom):
    return mom * np.array([1.0, -1.0, -1.0, -1.0])


def cs_ff_map(Pt, pk, y, z, v=(0.0, 0.3, -0.7, 0.2)):
    """Catani-Seymour final-final map: massless emitter Pt and spectator pk ->
    massless (pi, pj, pk') with pi + pj + pk' = Pt + pk.

    y -> 0 at fixed z: pi || pj (collinear). (1-z) ~ y -> 0: pj soft.
    v fixes the azimuth of k_perp.
    """
    v = np.asarray(v, float)
    Ppk = mdot(Pt, pk)
    n = v - (mdot(v, pk) / Ppk) * Pt - (mdot(v, Pt) / Ppk) * pk
    n = n / np.sqrt(-mdot(n, n))
    kperp = np.sqrt(z * (1 - z) * y * 2 * Ppk) * n
    pi = z * Pt + (1 - z) * y * pk + kperp
    pj = (1 - z) * Pt + z * y * pk - kperp
    return pi, pj, (1 - y) * pk
