"""Exact colour-ordered n-gluon tree amplitudes over a prime field F_p (Berends-Giele recursion with bispinor vectors).

Used by crosscheck/degree_two_pairing.py for the exact (finite-field) tests of the four-dimensional sector selection rule.
Vectors are 2x2 bispinors v^{a adot}, stored as (v11, v12, v21, v22); the Minkowski product is
    a.b = (a11 b22 + a22 b11 - a12 b21 - a21 b12) / 2,
so p = lambda lambdatilde^T is null. Kinematics: random spinors in F_p with momentum conservation solved exactly
(complexified kinematics; every identity tested is rational, so this suffices). Polarizations (reference mu):
    eps+ = mu lambdatilde^T / <mu lambda>,   eps- = lambda mutilde^T / [lambdatilde mutilde],
which drops a common sqrt(2). The Feynman-rule factors i/sqrt2 (three-vertex), i (four-vertex) and -i (propagator)
combine, diagram by diagram, into i (1/sqrt2)^(n-2) 2^(number of four-vertices). Replacing the three-vertex by its
kinematic part, the four-vertex by twice its kinematic part and the propagator by 1/P^2 therefore changes every
colour-ordered amplitude of one helicity configuration by the same constant, which no identity tested here can see.
Helicity index: leg 0 is the most significant bit and bit 1 = '+' (as in amplab.gluon_bg and amplab.fastgen).
"""

import itertools

import numpy as np


class Field:
    def __init__(self, p):
        self.p = p
        self.inv2 = pow(2, p - 2, p)

    def inv(self, x):
        x = int(x) % self.p
        if x == 0:
            raise ZeroDivisionError("singular point mod p")
        return pow(x, self.p - 2, self.p)

    def dot(self, a, b):
        """Minkowski product of bispinor arrays a (..., 4), b (..., 4), broadcast; mod p."""
        p = self.p
        t = (a[..., 0] * b[..., 3]) % p + (a[..., 3] * b[..., 0]) % p
        t = (t - (a[..., 1] * b[..., 2]) % p - (a[..., 2] * b[..., 1]) % p) % p
        return (t * self.inv2) % p


def kinematics(F, rng, n=6):
    """Random spinors lam, lamt in F_p^2 for n legs with sum_i lam_i lamt_i^T = 0 (exact)."""
    p = F.p
    while True:
        lam = rng.integers(1, p, size=(n, 2)).astype(np.int64)
        lamt = rng.integers(1, p, size=(n, 2)).astype(np.int64)
        # solve lam_{n-2} lamt_{n-2}^T + lam_{n-1} lamt_{n-1}^T = -sum_{i<n-2} lam_i lamt_i^T
        R = np.zeros((2, 2), dtype=object)
        for i in range(n - 2):
            R -= np.outer(lam[i].astype(object), lamt[i].astype(object))
        a, b = lam[n - 2].astype(object), lam[n - 1].astype(object)
        det = (a[0] * b[1] - a[1] * b[0]) % p
        if det == 0:
            continue
        di = pow(int(det), p - 2, p)
        # [a b] [x; y] = R  (x, y rows = lamt_{n-2}, lamt_{n-1})
        x = [((b[1] * R[0, k] - b[0] * R[1, k]) * di) % p for k in range(2)]
        y = [((-a[1] * R[0, k] + a[0] * R[1, k]) * di) % p for k in range(2)]
        lamt[n - 2] = np.array(x, dtype=np.int64)
        lamt[n - 1] = np.array(y, dtype=np.int64)
        mom = np.array([[(lam[i, 0] * lamt[i, 0]) % p, (lam[i, 0] * lamt[i, 1]) % p,
                         (lam[i, 1] * lamt[i, 0]) % p, (lam[i, 1] * lamt[i, 1]) % p] for i in range(n)], dtype=np.int64)
        if np.any(mom.sum(0) % p):
            raise RuntimeError("momentum conservation failed")
        return lam, lamt, mom


def ang(F, x, y):
    return (int(x[0]) * int(y[1]) - int(x[1]) * int(y[0])) % F.p


def polarizations(F, lam, lamt, rng):
    """eps[leg] = array (2, 4): index 0 = '-', 1 = '+'."""
    p = F.p
    while True:
        mu, mut = rng.integers(1, p, size=2), rng.integers(1, p, size=2)
        try:
            eps = []
            for l, lt in zip(lam, lamt):
                im = F.inv(ang(F, mu, l))                  # 1/<mu lam>
                isq = F.inv(ang(F, lt, mut))               # 1/[lamt mut] (sign convention irrelevant: common per leg type)
                ep = [(int(mu[a]) * int(lt[b]) * im) % p for a in range(2) for b in range(2)]
                em = [(int(l[a]) * int(mut[b]) * isq) % p for a in range(2) for b in range(2)]
                eps.append(np.array([em, ep], dtype=np.int64))
            return np.array(eps)
        except ZeroDivisionError:
            continue


def _v3(F, J1, P1, J2, P2):
    p = F.p
    J1J2 = F.dot(J1[:, None, :], J2[None, :, :])                        # (H1, H2)
    a = F.dot(((P1 + 2 * P2) % p)[None, :], J1)                         # (H1,)
    b = F.dot(((2 * P1 + P2) % p)[None, :], J2)                         # (H2,)
    K = (J1J2[..., None] * ((P1 - P2) % p)) % p
    K = (K + (a[:, None, None] * J2[None, :, :]) % p) % p
    K = (K - (b[None, :, None] * J1[:, None, :]) % p) % p
    return K.reshape(-1, 4)


def _v4(F, J1, J2, J3):
    p = F.p
    J1J3 = F.dot(J1[:, None, :], J3[None, :, :])
    J2J3 = F.dot(J2[:, None, :], J3[None, :, :])
    J1J2 = F.dot(J1[:, None, :], J2[None, :, :])
    K = (2 * ((J2[None, :, None, :] * J1J3[:, None, :, None]) % p)) % p
    K = (K - (J1[:, None, None, :] * J2J3[None, :, :, None]) % p) % p
    K = (K - (J3[None, None, :, :] * J1J2[:, :, None, None]) % p) % p
    return K.reshape(-1, 4)


def ordered_amplitude(F, mom, eps, order):
    """A(order) mod p for all 2^n helicities, flattened with leg 0 as the most significant bit."""
    p = F.p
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
            Pij = (P[i, j - 1] + mom[order[j]]) % p
            P[i, j] = Pij
            K = 0
            for k in range(i, j):
                K = (K + _v3(F, J[i, k], P[i, k], J[k + 1, j], P[k + 1, j])) % p
            for k in range(i, j - 1):
                for l in range(k + 1, j):
                    K = (K + _v4(F, J[i, k], J[k + 1, l], J[l + 1, j])) % p
            if length == m:
                Kfull = K
            else:
                J[i, j] = (K * F.inv(F.dot(Pij, Pij))) % p
    A = F.dot(Kfull[:, None, :], eps[order[-1]][None, :, :])            # (2^(n-1), 2)
    A = A.reshape((2,) * n)                                             # axes = positions in the ordering
    return np.transpose(A, np.argsort(order)).reshape(-1)               # axes = leg labels


def canonical_orders(n):
    return [(0,) + q for q in itertools.permutations(range(1, n))]


def amplitudes(F, mom, eps, orders):
    return np.array([ordered_amplitude(F, mom, eps, o) for o in orders], dtype=np.int64)   # (n_orders, 2^n)
