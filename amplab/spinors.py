"""Spinor-helicity variables for real massless momenta (either energy sign).

Conventions are those of Badger, Henn, Plefka, Zoia, "Scattering Amplitudes in Quantum Field Theory",
Lect. Notes Phys. 1021 (2024) [BHPZ], Sec. 1.8-1.9 and App. A; equation numbers below refer to that book.
  metric (+,-,-,-), all momenta outgoing;
  P^{a adot} = p^0 1 + p.sigma = lambda lambda~^T                                       (1.94), (1.97)
  <ij> = det[lambda_i, lambda_j], [ij] = -det[lambda~_i, lambda~_j], <ij>[ji] = s_ij = 2 p_i.p_j  (1.100), (1.101)
  for p^0 > 0: lambda as in (1.98) (other branch for p^3 < 0, a little-group phase), lambda~ = conj(lambda)
  for p^0 < 0: |-p> = i|p>, |-p] = i|p], i.e. lambda(p) = i lambda(-p), lambda~(p) = i lambda~(-p)  (1.113)
Polarizations (reference spinors of the null momentum q), BHPZ (1.124):
  eps+ <-> sqrt2 lambda_q lambda~_k^T / <qk>  ( = -sqrt2 lambda~_k mu / <k mu> ),
  eps- <-> sqrt2 lambda_k lambda~_q^T / [kq]  ( =  sqrt2 mu~ lambda_k / [k mu] ).
"""

import numpy as np

SIGMA = np.array([
    [[1, 0], [0, 1]],
    [[0, 1], [1, 0]],
    [[0, -1j], [1j, 0]],
    [[1, 0], [0, -1]],
], dtype=complex)


def spinors(p):
    """(lambda, lambda~) for one massless momentum p."""
    q = p if p[0] > 0 else -p
    e, px, py, pz = q
    if pz >= 0:
        lam = np.array([np.sqrt(e + pz), (px + 1j * py) / np.sqrt(e + pz)])
    else:
        lam = np.array([(px - 1j * py) / np.sqrt(e - pz), np.sqrt(e - pz)])
    phase = 1.0 if p[0] > 0 else 1j                     # BHPZ (1.113) for negative energy
    return phase * lam, phase * np.conj(lam)


def all_spinors(mom):
    lam, lamt = zip(*(spinors(p) for p in mom))
    return np.array(lam), np.array(lamt)


def angle(la):
    """Matrix of <ij> for spinors la with shape (n, 2)."""
    return la[:, None, 0] * la[None, :, 1] - la[:, None, 1] * la[None, :, 0]


def square(lt):
    """Matrix of [ij] for spinors lt with shape (n, 2)."""
    return -(lt[:, None, 0] * lt[None, :, 1] - lt[:, None, 1] * lt[None, :, 0])


def matrix_to_vector(V):
    """4-vector v^mu from V = v^0 1 + v.sigma."""
    return 0.5 * np.array([np.trace(V), np.trace(SIGMA[1] @ V), np.trace(SIGMA[2] @ V), np.trace(SIGMA[3] @ V)])


def pol_vectors_spinor(la, lt, q_la, q_lt):
    """eps[h] for one leg (index 0: '-', 1: '+') from its spinors and reference spinors."""
    ang_qk = q_la[0] * la[1] - q_la[1] * la[0]
    sq_kq = -(lt[0] * q_lt[1] - lt[1] * q_lt[0])
    ep = matrix_to_vector(np.sqrt(2) * np.outer(q_la, lt) / ang_qk)
    em = matrix_to_vector(np.sqrt(2) * np.outer(la, q_lt) / sq_kq)
    return np.stack([em, ep])


def all_pol_vectors_spinor(la, lt, qref=(1.0, 0.36, -0.48, 0.8)):
    q_la, q_lt = spinors(np.asarray(qref, float))
    return np.stack([pol_vectors_spinor(la[i], lt[i], q_la, q_lt) for i in range(len(la))])


def parke_taylor(ang, order):
    """1 / (<s1 s2> <s2 s3> ... <sn s1>) for an ordering."""
    n = len(order)
    return 1.0 / np.prod([ang[order[k], order[(k + 1) % n]] for k in range(n)])


def helicity_prefactor(ang, h_bits):
    """Phi_h = prod_{i<j in negatives} <ij>^(4/(k-1)), k = number of negative-helicity legs (k = 2, 3)."""
    neg = [i for i, b in enumerate(h_bits) if b == 0]
    k = len(neg)
    power = {2: 4, 3: 2}[k]
    out = 1.0 + 0j
    for a in range(k):
        for b in range(a + 1, k):
            out *= ang[neg[a], neg[b]] ** power
    return out
