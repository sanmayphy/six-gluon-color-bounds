"""SU(N) trace-basis color algebra for n-gluon amplitudes.

M(a) = sum_sigma Tr(T^{a_sigma(0)} ... T^{a_sigma(n-1)}) A(sigma), with Tr(T^a T^b) = delta^{ab}.
FC(h) = A^dagger C A, LC(h) = A^dagger diag(C) A, with C_{st} = sum_a Tr_s(a) Tr_t(a)^*.
"""

import numpy as np


def sun_generators(N):
    """Generalized Gell-Mann matrices / sqrt2, so that Tr(T^a T^b) = delta^{ab}."""
    mats = []
    for j in range(N):
        for k in range(j + 1, N):
            m = np.zeros((N, N), complex)
            m[j, k] = m[k, j] = 1
            mats.append(m)
            m = np.zeros((N, N), complex)
            m[j, k], m[k, j] = -1j, 1j
            mats.append(m)
    for l in range(1, N):
        m = np.zeros((N, N), complex)
        m[np.arange(l), np.arange(l)] = 1
        m[l, l] = -l
        mats.append(m * np.sqrt(2.0 / (l * (l + 1))))
    return np.array(mats) / np.sqrt(2)


def trace_tensor(T, n):
    """t[a_0, ..., a_{n-1}] = Tr(T^{a_0} ... T^{a_{n-1}})."""
    A, N, _ = T.shape
    X = T
    for _ in range(n - 1):
        X = np.einsum("xij,bjk->xbik", X, T).reshape(-1, N, N)
    return np.einsum("xii->x", X).reshape((A,) * n)


def color_matrix(T, n, orders):
    """C_{st} = sum_a Tr_sigma_s(a) Tr_sigma_t(a)^*.

    Uses C_{st} = <t, t o rho> with rho = sigma_s^{-1} o sigma_t, which depends only on
    the cyclic class of rho, so only (n-1)! tensor transposes are needed.
    """
    t = trace_tensor(T, n)
    cache = {}

    def f(rho):
        r = list(rho)
        k = r.index(0)
        r = tuple(r[k:] + r[:k])
        if r not in cache:
            c = np.transpose(t, np.argsort(r))
            cache[r] = np.vdot(c, t)
        return cache[r]

    inv = [np.argsort(o) for o in orders]
    C = np.empty((len(orders), len(orders)), complex)
    for s in range(len(orders)):
        for u, tau in enumerate(orders):
            C[s, u] = f(tuple(inv[s][list(tau)]))
    return C


def color_matrix_direct(T, n, orders):
    """Brute-force check of color_matrix for small n."""
    t = trace_tensor(T, n)
    cs = [np.transpose(t, np.argsort(o)) for o in orders]
    return np.array([[np.vdot(ct, cs_) for ct in cs] for cs_ in cs])


def fc_lc(A, C):
    """Full-color and leading-color squared amplitudes for every helicity column of A."""
    FC = np.real(np.einsum("sh,st,th->h", A, C, np.conj(A)))
    LC = np.real(np.diag(C)) @ (np.abs(A) ** 2)
    return FC, LC
