"""Colour structure of r = FC/LC_planar on the gauge-invariant (KK, BCJ) subspaces of colour-ordered amplitudes.

r(A) = A^dag C A / (N^n A^dag A) is a Rayleigh quotient. Its range on a subspace S is the spectrum of the
compressed colour matrix. Two subspaces matter:
  KK  (n-2)!-dimensional, kinematics-independent (Kleiss-Kuijf), built from the explicit KK formula;
  BCJ (n-3)!-dimensional, kinematics-dependent: the null space of the U(1) and fundamental BCJ rows,
      built here from the Mandelstam matrix alone, so that any dimension D can be used.
"""

import itertools

import numpy as np

from amplab.gluon_bg import canonical_orders


def shuffles(a, b):
    if not a:
        yield tuple(b)
        return
    if not b:
        yield tuple(a)
        return
    for s in shuffles(a[1:], b):
        yield (a[0],) + s
    for s in shuffles(a, b[1:]):
        yield (b[0],) + s


def kk_matrix(n):
    """K with A = K A_DDM: rows = canonical orderings, columns = DDM basis A(0, w, n-1)."""
    orders = canonical_orders(n)
    basis = [tuple(p) for p in itertools.permutations(range(1, n - 1))]
    bidx = {b: i for i, b in enumerate(basis)}
    K = np.zeros((len(orders), len(basis)))
    for r, o in enumerate(orders):
        k = o.index(n - 1)
        alpha, beta = list(o[1:k]), list(o[k + 1:])
        for w in shuffles(alpha, beta[::-1]):
            K[r, bidx[w]] += (-1) ** len(beta)
    return K


def _canon(order):
    k = order.index(0)
    return tuple(order[k:] + order[:k])


def bcj_basis_s(s, orders):
    """Orthonormal basis of the U(1)+BCJ null space from the Mandelstam matrix s (n x n)."""
    n = len(s)
    idx = {o: i for i, o in enumerate(orders)}
    rows = []
    for b in range(n):
        for a in range(n):
            if a == b:
                continue
            others = [l for l in range(n) if l not in (a, b)]
            for R in itertools.permutations(others):
                u1 = np.zeros(len(orders))
                bcj = np.zeros(len(orders))
                for k in range(n - 1):
                    col = idx[_canon([b, *R[:k], a, *R[k:]])]
                    u1[col] += 1.0
                    bcj[col] += sum(s[a, j] for j in R[:k])
                rows += [u1, bcj]
    L = np.array(rows)
    L /= np.linalg.norm(L, axis=1, keepdims=True)
    _, sv, Vh = np.linalg.svd(L)
    null = np.concatenate([sv < 1e-9 * sv[0], np.ones(Vh.shape[0] - len(sv), bool)])
    return Vh[null].T


def r_spectrum(C, Q, nc=3):
    """Range of r on span(Q) (Q orthonormal): eigenvalues of Q^T C Q / N^n."""
    n_orders = C.shape[0]
    n = {2: 3, 6: 4, 24: 5, 120: 6, 720: 7}[n_orders]
    return np.linalg.eigvalsh(Q.T @ C.real @ Q / nc**n)


def massless_momenta(n, D, rng, sqrt_s=1.0):
    """n massless all-outgoing D-dimensional momenta summing to zero (two 'incoming' with negative energy)."""
    while True:
        k = rng.normal(size=(n - 2, D - 1))
        k = np.column_stack([np.linalg.norm(k, axis=1), k])
        P = k.sum(0)
        M2 = P[0] ** 2 - P[1:] @ P[1:]
        if M2 > 0:
            break
    b = P[1:] / P[0]
    g = 1 / np.sqrt(1 - b @ b)
    def boost(p, beta, gam):
        bp = p[1:] @ beta
        b2 = beta @ beta
        e = gam * (p[0] - bp)
        v = p[1:] + ((gam - 1) * bp / b2 - gam * p[0]) * beta if b2 > 0 else p[1:]
        return np.concatenate([[e], v])
    k = np.array([boost(p, b, g) for p in k])       # rest frame of the final state
    E = k[:, 0].sum()
    u = rng.normal(size=D - 1)
    u /= np.linalg.norm(u)
    pin = [-0.5 * E * np.concatenate([[1], u]), -0.5 * E * np.concatenate([[1], -u])]
    mom = np.vstack(pin + list(k)) * sqrt_s / E
    return mom


def mandelstam_D(mom):
    metric = np.concatenate([[1.0], -np.ones(mom.shape[1] - 1)])
    return 2 * np.einsum("im,jm,m->ij", mom, mom, metric)
