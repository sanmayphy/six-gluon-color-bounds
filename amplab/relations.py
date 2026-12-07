"""Linear relations among color-ordered gluon amplitudes (consequences of gauge invariance).

Rows of L(x) are U(1)-decoupling and fundamental BCJ relations for every choice of anchor leg b,
moving leg a and ordering R of the remaining legs:
    U(1):  sum_k            A(b, R[:k], a, R[k:]) = 0
    BCJ:   sum_k s_{a,R[:k]} A(b, R[:k], a, R[k:]) = 0,   s_{a,R[:k]} = sum_{j in R[:k]} 2 p_a.p_j
Amplitudes are indexed by canonical orderings (leg 0 first); cyclic rotations are identified.
The physical amplitude vector lies in the (n-3)!-dimensional null space of L(x).
"""

import itertools

import numpy as np

from .kinematics import mdot


def _canon(order):
    k = order.index(0)
    return tuple(order[k:] + order[:k])


def relation_matrix(mom, orders):
    n = len(mom)
    idx = {o: i for i, o in enumerate(orders)}
    s = 2 * mdot(mom[:, None, :], mom[None, :, :])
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
    return np.array(rows)


def bcj_basis(mom, orders, tol=1e-9):
    """Orthonormal basis Q (orderings x dim) of the subspace allowed by U(1)+BCJ relations."""
    L = relation_matrix(mom, orders)
    L = L / np.linalg.norm(L, axis=1, keepdims=True)
    _, sv, Vh = np.linalg.svd(L)
    null = sv < tol * sv[0]
    null = np.concatenate([null, np.ones(Vh.shape[0] - len(sv), bool)])
    return Vh[null].conj().T


def bcj_projector(mom, orders):
    Q = bcj_basis(mom, orders)
    return Q @ Q.conj().T
