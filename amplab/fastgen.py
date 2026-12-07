"""Fast exact six-gluon amplitudes for all 64 helicities and 120 orderings, with colour sums.

Conventions are those of BHPZ (Lect. Notes Phys. 1021), as in amplab.gluon_bg and amplab.spinors; couplings stripped.
crosscheck/bhpz_conventions.py verifies them equation by equation.
  2 negative helicities (MHV)        A = i <ab>^4 PT(sigma), BHPZ (1.192)       (check T7: G = 1)
  3 negative helicities (NMHV)       chy.nmhv_amplitudes, the RSV closed form   (check T8; BHPZ (2.67))
  4 negative helicities (anti-MHV)   A(x, h) = -conj A(x, -h)                   (parity, eta = -1; = BHPZ (1.193)
                                                                                 for two incoming legs)
  0, 1, 5 or 6 negative helicities   A = 0
Colour sums: FC = A^T C A^*, LC_diag = C_11 sum|A|^2, LC_planar = N^6 sum|A|^2 (couplings stripped).

Near-singular fallback: the NMHV evaluator is ill-conditioned close to soft, collinear and three-particle-pole limits
(crosscheck/limit_checks.py: the error grows roughly as eps_mach (s_hat/s_c)^2, and the output is non-finite exactly on
a pole). Points with min|s_ijk| / s_hat < S3_MIN or min|s_ij| / s_hat < S2_MIN (s_hat = max|s_ij|), or with non-finite
NMHV output, take their NMHV amplitudes from Berends-Giele. MHV and anti-MHV are analytic and never need it.
"""

import numpy as np

from .chy import bracket, nmhv_amplitudes, pt_vectors, spinors_batch
from .gluon_bg import canonical_orders, ordered_amplitudes
from .spinors import all_pol_vectors_spinor, all_spinors

N_LEGS = 6
NC = 3
ORDERS = canonical_orders(N_LEGS)
N_PLUS = np.array([bin(h).count("1") for h in range(2**N_LEGS)])
MHV = [h for h in range(64) if N_PLUS[h] == 4]
NMHV = [h for h in range(64) if N_PLUS[h] == 3]
ANTI = [h for h in range(64) if N_PLUS[h] == 2]
S3_MIN = 1e-5  # at the threshold the RSV error is ~1e-8 (pole scan); physical events after cuts stay >= 1.9e-4
S2_MIN = 1e-6  # collinear / soft: the RSV error is <~1e-7 here
_PAIRS = [(i, j) for i in range(N_LEGS) for j in range(i + 1, N_LEGS)]
_TRIPLES = [(0, j, k) for j in range(1, N_LEGS) for k in range(j + 1, N_LEGS)]  # each 3-channel once


def negatives(h):
    return [l for l in range(N_LEGS) if not (h >> (N_LEGS - 1 - l)) & 1]


def near_singular(mom, s3_min=S3_MIN, s2_min=S2_MIN):
    """Boolean mask (P,) of points too close to a soft, collinear or three-particle-pole limit for the RSV evaluator."""
    mom = np.asarray(mom, float)
    msq = lambda p: p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1)
    s2 = np.abs(np.stack([msq(mom[:, i] + mom[:, j]) for i, j in _PAIRS], 1))
    s3 = np.abs(np.stack([msq(mom[:, list(c)].sum(1)) for c in _TRIPLES], 1))
    shat = s2.max(1)
    return (s3.min(1) < s3_min * shat) | (s2.min(1) < s2_min * shat)


def amplitudes(mom, fallback=True, return_fallback=False, orders=None):
    """A[p, h, sigma] for momenta (P, 6, 4) in the all-outgoing convention; zero where A vanishes.

    orders: the colour orderings to evaluate (default: all 120 canonical orderings, ORDERS).

    fallback: take NMHV amplitudes from Berends-Giele at near-singular points (see module docstring).
    return_fallback: also return the boolean mask of points that used the fallback.
    """
    mom = np.asarray(mom, float)
    P = len(mom)
    la, _ = spinors_batch(mom)
    ang = bracket(la)
    orders = ORDERS if orders is None else orders
    pt = pt_vectors(la, orders)  # angle-bracket Parke-Taylor factors (P, len(orders))
    A = np.zeros((P, 64, len(orders)), complex)
    for h in MHV:
        a, b = negatives(h)
        A[:, h] = 1j * ang[:, a, b, None] ** 4 * pt
    with np.errstate(all="ignore"):
        A[:, NMHV] = nmhv_amplitudes(mom, orders, NMHV)
    used = np.zeros(P, bool)
    if fallback:
        used = near_singular(mom) | ~np.isfinite(A[:, NMHV]).all(axis=(1, 2))
        for p in np.where(used)[0]:
            eps = all_pol_vectors_spinor(*all_spinors(mom[p]))
            A[p, NMHV] = ordered_amplitudes(mom[p], eps, orders).T[NMHV]
    for h in ANTI:
        A[:, h] = -np.conj(A[:, 63 ^ h])
    return (A, used) if return_fallback else A


def colour_sums(A, C):
    """FC, LC_diag and LC_planar per helicity, each of shape (P, 64)."""
    B = A @ C.T  # B[p, h, s] = sum_t C[s, t] A[p, h, t]
    fc = np.einsum("phs,phs->ph", B, A.conj()).real
    norm = (np.abs(A) ** 2).sum(-1)
    return fc, C[0, 0].real * norm, NC**N_LEGS * norm
