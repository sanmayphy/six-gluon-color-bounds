"""Color-ordered tree-level gluon amplitudes via Berends-Giele recursion.

Color-ordered Feynman rules of BHPZ (Badger, Henn, Plefka, Zoia, Lect. Notes Phys. 1021), Eq. (1.149), with g = 1
(Feynman gauge, all momenta outgoing, legs in cyclic order):
  V3^{mu nu rho}(k, p, q) = i/sqrt2 [g^{nu rho}(p-q)^mu + g^{rho mu}(q-k)^nu + g^{mu nu}(k-p)^rho]
  V4^{mu nu rho sigma}    = i [g^{mu rho} g^{nu sigma} - (g^{mu nu} g^{rho sigma} + g^{mu sigma} g^{nu rho})/2]
  propagator              = -i g_{mu nu} / P^2
All 2^n helicity configurations are propagated at once: a current over legs i..j carries
a helicity axis of length 2^(j-i+1) (leftmost leg = most significant bit, 0 = '-', 1 = '+').
Overall normalization is common to all orderings, so it cancels in r = FC/LC.
"""

import itertools

import numpy as np

from .kinematics import mdot

SQ2 = np.sqrt(2.0)


def _v3(J1, P1, J2, P2):
    """V3 contracted with currents J1 (momentum P1) and J2 (P2); off-shell leg first."""
    J1J2 = mdot(J1[:, None, :], J2[None, :, :])
    a = mdot((P1 + 2 * P2)[None, :], J1)
    b = mdot((2 * P1 + P2)[None, :], J2)
    K = (
        J1J2[..., None] * (P1 - P2)
        + a[:, None, None] * J2[None, :, :]
        - b[None, :, None] * J1[:, None, :]
    )
    return (1j / SQ2) * K.reshape(-1, 4)


def _v4(J1, J2, J3):
    J1J3 = mdot(J1[:, None, :], J3[None, :, :])
    J2J3 = mdot(J2[:, None, :], J3[None, :, :])
    J1J2 = mdot(J1[:, None, :], J2[None, :, :])
    K = J2[None, :, None, :] * J1J3[:, None, :, None] - 0.5 * (
        J1[:, None, None, :] * J2J3[None, :, :, None]
        + J3[None, None, :, :] * J1J2[:, :, None, None]
    )
    return 1j * K.reshape(-1, 4)


def ordered_amplitude(mom, eps, order):
    """A(order) for all helicities; returns shape (2,)*n with axes = leg labels."""
    n = len(order)
    m = n - 1
    P, J = {}, {}
    for i in range(m):
        P[i, i] = mom[order[i]]
        J[i, i] = eps[order[i]]
    Kfull = None
    for length in range(2, m + 1):
        for i in range(0, m - length + 1):
            j = i + length - 1
            Pij = P[i, j - 1] + mom[order[j]]
            P[i, j] = Pij
            K = 0.0
            for k in range(i, j):
                K = K + _v3(J[i, k], P[i, k], J[k + 1, j], P[k + 1, j])
            for k in range(i, j - 1):
                for l in range(k + 1, j):
                    K = K + _v4(J[i, k], J[k + 1, l], J[l + 1, j])
            if length == m:
                Kfull = K  # amputated: the last propagator is on shell
            else:
                J[i, j] = (-1j / mdot(Pij, Pij)) * K
    A = mdot(Kfull[:, None, :], eps[order[-1]][None, :, :])  # (2^(n-1), 2)
    A = A.reshape((2,) * n)  # axes = positions in the ordering
    return np.transpose(A, np.argsort(order))  # axes = leg labels


def canonical_orders(n):
    """All (n-1)! orderings with leg 0 first (a basis of cyclic classes)."""
    return [(0,) + p for p in itertools.permutations(range(1, n))]


def ordered_amplitudes(mom, eps, orders=None):
    """Matrix A[ordering, helicity] with helicity = binary index over leg labels."""
    orders = orders if orders is not None else canonical_orders(len(mom))
    return np.stack([ordered_amplitude(mom, eps, o).reshape(-1) for o in orders])
