"""Partial genus sums of ten-gluon MHV amplitudes in exact arithmetic (Sec. VII of the paper).

The paper conjectures r_MHV >= 1 - 1/N^2 for every number of gluons. By the partial-sum formula, Eq. (11),

    r = (1 - 1/N^2) (1 + sum_{k>=1} N^(-2k) Gamma_k/L),      Gamma_k = H_0 + ... + H_k,      L = H_0,

the floor would follow if every Gamma_k were non-negative. At ten points this fails near planar events. The script shows it at
two explicit physical 2 -> 8 events. Their celestial coordinates and momenta, Eq. (5), are

    z_j = p_j + i eps y_j,      k_j = omega_j (1 + |z_j|^2, 2 Re z_j, 2 Im z_j, 1 - |z_j|^2),

with the small integers p_j, y_j, omega_j below and eps = 1/50 and 1/500. Momentum is conserved for every eps, and at eps = 0 the
event is planar. In both events the third partial sum, Gamma_3 = -H_4, is negative, while Gamma_1 and Gamma_2 are positive and
much larger, so r stays above 1 - 1/N^2 for every N.

Method. The Kleiss-Kuijf relations express the Parke-Taylor factors of all (n-1)! orderings through the (n-2)! orderings
(1, alpha, n), so H_g = x^dagger M_g x with x_alpha = PT(1, alpha, n) and M_g = K^T [genus = g] K. Relabelling the gluons
2, ..., n-1 in both orderings changes no colour factor. Hence M_g[alpha, beta] = c_g(beta^-1 alpha), and one column of M_g is
enough; it needs only the 2^(n-2) orderings whose Kleiss-Kuijf expansion contains the identity. The celestial coordinates are
Gaussian integers (up to a common scale, which cancels), so x is a vector of integers up to a common factor, and H_g is computed
modulo many primes and combined by the Chinese remainder theorem. No step is rounded.

    python -m crosscheck.ten_gluon_partial_sums      (about 2 min, 1 GB of memory)

Output: crosscheck/data/ten_gluon_partial_sums.json. The check C12.17 of proof_check uses the same functions and tests them at
seven points against the sum over all pairs of orderings.
"""

import itertools
import json
import math
import time
from fractions import Fraction

import numpy as np
import scipy.sparse as sps
from sympy import prevprime

from .paths import DATA

P = (-6, -4, -3, -2, -1, 0, 2, 3, 4, 6)
Y = (-1, 1, 2, 2, -1, 1, 1, -2, -1, 2)
OMEGA = (1, 1, 7, 3, 1, 2, 1, 2, 6, 2)
INCOMING = (3, 9)                       # gluons 3 and 9 are incoming, the other eight outgoing
EPS = (Fraction(1, 50), Fraction(1, 500))


def momenta(eps):
    """The ten momenta (E, kx, ky, kz) as exact rationals, all outgoing: the two incoming gluons carry a minus sign."""
    out = []
    for j, (p, y, w) in enumerate(zip(P, Y, OMEGA), start=1):
        im = eps * y
        s = -w if j in INCOMING else w
        out.append([s * (1 + p * p + im * im), s * 2 * Fraction(p), s * 2 * im, s * (1 - p * p - im * im)])
    return out


def words(n):
    """The orderings of the gluons 2, ..., n-1 (here 1, ..., n-2) in lexicographic order, and their codes in base n."""
    w = np.array(list(itertools.permutations(range(1, n - 1))), dtype=np.int64)
    return w, codes(w, n)


def codes(w, n):
    return w @ (n ** np.arange(w.shape[-1] - 1, -1, -1, dtype=np.int64))


def colour_columns(n):
    """c_g(pi) = M_g[pi, identity] for every genus g and every word pi: array (number of genera, (n-2)!)."""
    m = n - 2
    w, wcodes = words(n)
    orders = np.array([(0, *t) for t in itertools.permutations(range(1, n))], dtype=np.int64)   # all (n-1)! orderings
    rows, ident = np.arange(len(orders)), np.arange(n)
    succ = np.empty_like(orders)
    np.put_along_axis(succ, orders, np.roll(orders, -1, axis=1), axis=1)                        # gluon -> next gluon
    v = np.zeros(((n - 1) // 2 + 1, len(orders)), np.int64)
    for size in range(m + 1):
        for s in itertools.combinations(range(1, m + 1), size):
            tau = [0] + [k for k in range(1, m + 1) if k not in s] + [n - 1] + list(s[::-1])    # (1, A, n, reversed S)
            pred = np.empty(n, np.int64)
            for k in range(n):
                pred[tau[(k + 1) % n]] = tau[k]
            f, label = succ[:, pred], np.broadcast_to(ident, orders.shape).copy()
            for _ in range(math.ceil(math.log2(n))):                                            # smallest label on each cycle
                label = np.minimum(label, np.take_along_axis(label, f, 1))
                f = np.take_along_axis(f, f, 1)
            v[(n - (label == ident).sum(1)) // 2, rows] += (-1) ** size                         # n - 2g cycles
    at_n = np.argmax(orders == n - 1, axis=1)
    r, c, d = [], [], []
    for size in range(m + 1):                        # Kleiss-Kuijf: (1, A, n, B) = (-1)^|B| sum over shuffles of A and reversed B
        sel = np.nonzero(at_n == n - 1 - size)[0]
        a, b = orders[sel, 1:n - 1 - size], orders[sel, n - size:][:, ::-1]
        for places in itertools.combinations(range(m), size):
            mask = np.zeros(m, bool)
            mask[list(places)] = True
            merged = np.empty((len(sel), m), np.int64)
            merged[:, ~mask], merged[:, mask] = a, b
            r.append(sel), c.append(np.searchsorted(wcodes, codes(merged, n))), d.append(np.full(len(sel), (-1) ** size))
    kk = sps.csr_matrix((np.concatenate(d), (np.concatenate(r), np.concatenate(c))), shape=(len(orders), len(w)))
    return np.array([kk.T @ row for row in v])


def parke_taylor(z):
    """Integer vectors (a, b) with PT(1, alpha, n) = (a + i b)/common factor, for Gaussian integers z = [(re, im), ...]."""
    n, prods = len(z), []
    for w in itertools.permutations(range(1, n - 1)):
        o, re, im = (0, *w, n - 1), 1, 0
        for i in range(n):
            (x1, y1), (x2, y2) = z[o[i]], z[o[(i + 1) % n]]
            re, im = re * (x1 - x2) - im * (y1 - y2), re * (y1 - y2) + im * (x1 - x2)
        prods.append((re, im, re * re + im * im))
    common = math.lcm(*{q for _, _, q in prods})
    a, b = [re * (common // q) for re, _, q in prods], [-im * (common // q) for _, im, q in prods]
    g = math.gcd(*a, *b)
    return [x // g for x in a], [x // g for x in b]


def genus_sums(n, vectors, c=None):
    """The integers v^T M_g v for every genus g and every integer vector v: list of lists [vector][g]."""
    m = n - 2
    c = colour_columns(n) if c is None else c
    w, wcodes = words(n)
    inverse = np.argsort(w, axis=1) + 1
    rank = lambda u: np.searchsorted(wcodes, codes(u, n))
    # beta = gamma h with h in the permutations of the first few places: the row of beta is the row of gamma read through h
    k = min(m, 5)
    head = np.nonzero((w[:, k:] == np.arange(k + 1, m + 1)).all(1))[0]                          # the subgroup
    reps = np.nonzero((np.diff(w[:, :k], axis=1) > 0).all(1))[0]                                # one gamma per coset
    left = np.stack([rank(inverse[h][w - 1]) for h in head])                                    # rank of h^-1 x for every x
    size = max(sum(x * x for x in v) for v in vectors) * int(np.abs(c).sum(1).max())            # |v^T M_g v| <= size
    q, primes, modulus = min(2 ** 31, 2 ** 53 // int(np.abs(c).sum(1).max())), [], 1
    while modulus < 2 ** 65 * size:                  # primes small enough that the floating-point row sums below are exact
        q = prevprime(q)
        primes.append(q)
        modulus *= q
    qs = np.array(primes * len(vectors), np.int64)
    v = np.array([[x % q for x in vec] for vec in vectors for q in primes], np.int64).T          # ((n-2)!, vectors * primes)
    vf, cf, total = v.astype(np.float64), c.astype(np.float64), np.zeros((len(c), len(qs)), np.int64)
    for gamma in reps:
        table = left[:, rank(inverse[gamma][w - 1])]                                            # rank of beta^-1 alpha
        own = rank(w[gamma][w[head] - 1])                                                       # rank of beta = gamma h
        for g in range(len(c)):
            mv = (np.take(cf[g], table) @ vf).astype(np.int64) % qs
            total[g] = (total[g] + (mv * v[own] % qs).sum(0)) % qs
    out = []
    for i in range(len(vectors)):
        res = []
        for g in range(len(c)):
            x = sum(int(t) * (modulus // q) * pow(modulus // q, -1, q) for t, q in zip(total[g, i * len(primes):], primes)) % modulus
            x -= modulus if x > modulus // 2 else 0
            assert abs(x) <= size, "the remainders do not combine to a number within the bound"
            res.append(x)
        out.append(res)
    return out


def partial_sums(events, c=None):
    """For every event (n Gaussian integers z_j): [Gamma_1/L, Gamma_2/L, ...] as exact fractions, the last one over all genera."""
    sums = genus_sums(len(events[0]), [v for z in events for v in parke_taylor(z)], c)
    out = []
    for re, im in zip(sums[::2], sums[1::2]):
        h = [x + y for x, y in zip(re, im)]
        out.append([Fraction(sum(h[:k + 1]), h[0]) for k in range(1, len(h))])
    return out


def celestial(eps):
    """The celestial coordinates of the event as Gaussian integers; a common factor drops out of every Gamma_k/L."""
    return [(p * eps.denominator, y * eps.numerator) for p, y in zip(P, Y)]


def floor_holds(gammas):
    """True if r > 1 - 1/N^2 for every N >= 2, from sum_k X^k Gamma_k with X = 1/N^2 <= 1/4 at ten points."""
    g1, g2, g3, _ = gammas
    return g2 > 0 and g1 + min(g3, 0) / 16 > 0


def main():
    t0, out = time.time(), {"p": P, "y": Y, "omega": OMEGA, "incoming": INCOMING, "events": []}
    for eps, gammas in zip(EPS, partial_sums([celestial(eps) for eps in EPS])):
        conserved = all(sum(k[mu] for k in momenta(eps)) == 0 for mu in range(4))
        g1, g2, g3, g4 = gammas
        out["events"].append({"eps": str(eps), "momentum_conserved": conserved, "Gamma_k_over_L": [float(g) for g in gammas],
                              "Gamma_3_over_L_exact": str(g3), "Gamma_3_negative": g3 < 0, "sum_over_genera_is_zero": g4 == 0,
                              "floor_holds_for_every_N": floor_holds(gammas)})
        print(f"eps = {eps}: momentum conserved: {conserved}; Gamma_1/L = {float(g1):.6e}, Gamma_2/L = {float(g2):.6e}, Gamma_3/L = "
              f"{float(g3):.6e}; sum over all genera zero: {g4 == 0}; r > 1 - 1/N^2 for every N >= 2: {floor_holds(gammas)}")
    path = DATA / "ten_gluon_partial_sums.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path.name} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
