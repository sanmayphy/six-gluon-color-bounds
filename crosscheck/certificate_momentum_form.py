"""The six-point certificate in momentum variables (Paper I, Sec. V), checked on physical events.

The certificate (crosscheck/xh_certificate.py) is written in the celestial coordinates z_i = lambda_i^2/lambda_i^1,
lambda_i = t_i (1, z_i). For real momenta it can be rewritten in Lorentz invariants of the momenta:
  (a) the bracket of four lifted punctures is a parity-odd invariant:
        det(Z_q1..Z_q4) = c * eps(p_q1, .., p_q4) / prod_q (sgn_q |t_q|^2),   Z_i = (1, x_i, y_i, |z_i|^2),
      eps(a,b,c,d) = det of the 4x4 matrix of contravariant components, sgn_q = sign of the energy;
  (b) |z_i - z_j|^2 = |s_ij| / (|t_i|^2 |t_j|^2);
  (c) hence, with A^_sigma = 1/(<s1 s2> <s2 s3> ... <s6 s1>) the helicity-stripped MHV amplitude,
        prod_{i<j} |s_ij| * X_h(A^) * sum_M |s_a s_b s_e|
            = 192 c^6 sum_M (E_a E_b E_e)^2 + 16 c^4 sum_(M,e) Y_{M,e}^2   (c = -2: 12288 and 256),
      with E_ij = (-1)^(i+j+1) eps(p_k, k not in {i,j}) and Y built from E and |s| as in the z-form.
This script determines c and checks (a)-(c) on random 2 -> 4 events and on events of the LHC-like sample.

Usage: python -m crosscheck.certificate_momentum_form
"""

import itertools

import numpy as np

from amplab.kinematics import two_to_n
from amplab.spinors import all_spinors, angle
from crosscheck.xh_certificate import MATCHINGS, PAIRS

DUADS = list(itertools.combinations(range(6), 2))


def invariants(mom):
    la, _ = all_spinors(mom)
    t = la[:, 0]
    z = la[:, 1] / la[:, 0]
    sgn = np.sign(mom[:, 0])
    s = 2 * (np.outer(mom[:, 0], mom[:, 0]) - mom[:, 1:] @ mom[:, 1:].T)
    return la, t, z, sgn, s


def check(mom):
    la, t, z, sgn, s = invariants(mom)
    Z = np.column_stack([np.ones(6), z.real, z.imag, np.abs(z) ** 2])
    # (a) bracket vs eps
    ratios = []
    for Q in itertools.combinations(range(6), 4):
        br = np.linalg.det(Z[list(Q)])
        eps = np.linalg.det(mom[list(Q)])
        ratios.append(br * np.prod(sgn[list(Q)] * np.abs(t[list(Q)]) ** 2) / eps)
    # (b) d_ij vs |s_ij|
    db = max(abs(abs(z[i] - z[j]) ** 2 - abs(s[i, j]) / (abs(t[i]) ** 2 * abs(t[j]) ** 2))
             / abs(z[i] - z[j]) ** 2 for i, j in DUADS)
    # (c) momentum form of the certificate
    A = angle(la)
    orders = sorted({p[0] for p in PAIRS})
    Ahat = {o: 1 / np.prod([A[o[k], o[(k + 1) % 6]] for k in range(6)]) for o in orders}
    Xh = sum(np.conj(Ahat[a]) * Ahat[b] for a, b in PAIRS)
    E = {}
    for i, j in DUADS:
        comp = [k for k in range(6) if k not in (i, j)]
        E[(i, j)] = (-1) ** (i + j + 1) * np.linalg.det(mom[comp])
        E[(j, i)] = -E[(i, j)]
    S = np.abs(s)
    W = sum(np.prod([S[tuple(sorted(e))] for e in M]) for M in MATCHINGS)
    T2 = Y2 = 0.0
    for M in MATCHINGS:
        es = [tuple(sorted(e)) for e in M]
        T2 += (E[es[0]] * E[es[1]] * E[es[2]]) ** 2
        for e in es:
            (a1, a2), (b1, b2) = [x for x in es if x != e]
            Ec, Ed = E[(a1, b1)] * E[(a2, b2)], E[(a1, b2)] * E[(a2, b1)]
            sc, sd = S[a1, b1] * S[a2, b2], S[a1, b2] * S[a2, b1]
            Y2 += (E[(a1, a2)] * E[(b1, b2)] * (sc - sd) - S[a1, a2] * S[b1, b2] * (Ec + Ed)) ** 2
    lhs = np.prod([S[i, j] for i, j in DUADS]) * Xh * W
    return np.array(ratios), db, lhs, T2, Y2, Xh


def rotate(mom, rng):
    """Random spatial rotation: moves the beams away from the puncture z = infinity (invariants unchanged)."""
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    out = mom.copy()
    out[:, 1:] = mom[:, 1:] @ q.T
    return out


def main():
    rng = np.random.default_rng(1)
    events = [two_to_n(4, 1000.0, rng) for _ in range(200)]
    try:
        ev = np.load("crosscheck/data/lhc/lhc_events.npz")["mom"][:200]
        events += list(ev)
    except FileNotFoundError:
        pass
    events = [rotate(m, rng) for m in events]
    ratios = np.concatenate([check(m)[0] for m in events[:20]])
    c = ratios[0]
    print(f"(a) bracket * prod(sgn |t|^2) / eps: c = {c.real:.12g}{c.imag:+.1e}i, spread {np.abs(ratios / c - 1).max():.1e}")
    worst_b, worst_c, imag = 0.0, 0.0, 0.0
    for m in events:
        _, db, lhs, T2, Y2, Xh = check(m)
        rhs = 192 * c.real ** 6 * T2 + 16 * c.real ** 4 * Y2
        worst_b = max(worst_b, db)
        worst_c = max(worst_c, abs(lhs - rhs) / abs(rhs))
        imag = max(imag, abs(Xh.imag) / abs(Xh))
    print(f"(b) |z_ij|^2 = |s_ij|/(|t_i|^2 |t_j|^2): max relative deviation {worst_b:.1e}")
    print(f"(c) momentum-form certificate on {len(events)} events: max relative |LHS - RHS| = {worst_c:.1e}; "
          f"max |Im X_h|/|X_h| = {imag:.1e}")


if __name__ == "__main__":
    main()
