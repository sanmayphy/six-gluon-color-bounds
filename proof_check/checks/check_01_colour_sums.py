"""Part 1: colour sums, contraction rule, C_N, U(1) decoupling, r (tags C1.x)."""

import itertools

import numpy as np

from common import (C_N_matrix, O, PT, RNG, check, compose, cycles, hat, inverse, random_punctures, rel,
                    reverse, summary, trace_tensor, un_generators, unconj)


def cycle_list(p):
    """The cycles of a permutation (dict), each the orbit (m, p(m), p(p(m)), ...) of its smallest leg."""
    out, seen = [], set()
    for m in sorted(p):
        if m not in seen:
            cyc = [m]
            while p[cyc[-1]] != m:
                cyc.append(p[cyc[-1]])
            seen.update(cyc)
            out.append(tuple(cyc))
    return out


def two_line(sigma):
    """Columns (sigma_k, sigma_(k+1)) of the two-line form (1.1) of sigma-hat: the bottom row is the top row moved one place left."""
    n = len(sigma)
    return [(sigma[k], sigma[(k + 1) % n]) for k in range(n)]


def cycle_perm(entries, n):
    """The cycle (m_1 m_2 ... m_l) as a permutation of 1..n (dict): m_i -> m_(i+1), m_l -> m_1, every other leg fixed."""
    p = {m: m for m in range(1, n + 1)}
    for i, m in enumerate(entries):
        p[m] = entries[(i + 1) % len(entries)]
    return p


def product(perms, n):
    """The product p_1 p_2 ... p_k of permutations of 1..n, the rightmost applied first."""
    out = {m: m for m in range(1, n + 1)}
    for p in perms:
        out = compose(out, p)
    return out


def index_loop(hs, hr, m):
    """The closed chain r_m = u_hr(m) = r_hs(hr(m)) = ... of equal indices (deltas of the Fierz rule) from r_m back to r_m."""
    chain, k = [("r", m)], m
    while True:
        chain.append(("u", hr[k]))
        k = hs[hr[k]]
        chain.append(("r", k))
        if k == m:
            return chain


# C1.0 two-line form: for every ordering of 3..6 legs the columns (sigma_k, sigma_(k+1)) define sigma-hat, a bijection; a
# rotation of sigma only reorders the columns; exchanging the rows gives sigma-hat^-1 = hat(sigma^R); in the trace the leg
# after m is sigma-hat(m); sigma-hat is the cycle (sigma_1 ... sigma_n), one cycle of length n
dev = 0
for n in (3, 4, 5, 6):
    for s in O(n):
        cols = two_line(s)
        h = dict(cols)
        ok = (h == hat(s) and [b for _, b in cols] == list(s[1:] + s[:1]) and sorted(h.values()) == list(range(1, n + 1))
              and all(sorted(two_line(s[k:] + s[:k])) == sorted(cols) for k in range(n))
              and {b: a for a, b in cols} == inverse(hat(s)) == hat(reverse(s))
              and all(s[(s.index(m) + 1) % n] == h[m] for m in s)
              and cycle_perm(s, n) == hat(s) and cycle_list(hat(s)) == [s])
        dev = max(dev, 0 if ok else 1)
check("C1.0", "two-line form: bijection, rotation-invariant, rows exchanged = inverse = hat(sigma^R), = cycle (sigma_1 ... "
      "sigma_n); all orderings, n = 3..6", dev)

# C1.0a the example: sigma = (1,2,3,4), rho = (1,2,4,3)
hs, hr = hat((1, 2, 3, 4)), hat((1, 2, 4, 3))
check("C1.0a", "example: hat(1234), hat(1243) and its inverse (rows exchanged), two-line and cycle forms; rotation (2,4,3,1); "
      "inverse = hat(3,4,2,1)",
      hs == {1: 2, 2: 3, 3: 4, 4: 1} and hr == {1: 2, 2: 4, 3: 1, 4: 3} and inverse(hr) == {1: 3, 2: 1, 3: 4, 4: 2}
      and dict(two_line((1, 2, 4, 3))) == hr and hat((2, 4, 3, 1)) == hr and inverse(hr) == hat((3, 4, 2, 1))
      and [b for _, b in two_line((1, 2, 4, 3))] == [2, 4, 3, 1] and dict(zip((2, 4, 3, 1), (1, 2, 4, 3))) == inverse(hr)
      and cycle_perm((1, 2, 3, 4), 4) == hs and cycle_perm((1, 2, 4, 3), 4) == hr == cycle_perm((2, 4, 3, 1), 4)
      and cycle_perm((3, 4, 2, 1), 4) == inverse(hr) == cycle_perm((1, 3, 4, 2), 4))

# C1.0b every permutation is the product of its disjoint cycles, in any order of the factors; c = n only for the identity,
# c = 1 for an n-cycle, 1 < c < n otherwise; the examples of Part 0
dev = 0
for n in range(1, 7):
    for perm in itertools.permutations(range(1, n + 1)):
        pi = dict(zip(range(1, n + 1), perm))
        cl = cycle_list(pi)
        legs = sum(cl, ())
        facs = [cycle_perm(cyc, n) for cyc in cl]
        is_id = all(pi[m] == m for m in pi)
        ok = (len(legs) == len(set(legs)) == n and len(cl) == cycles(pi)
              and all(product(list(order), n) == pi for order in itertools.permutations(facs))
              and (len(cl) == n) == is_id and (is_id or len(cl) == 1 or 1 < len(cl) < n))
        dev = max(dev, 0 if ok else 1)
dev = max(dev, 0 if cycle_list({1: 3, 3: 2, 2: 1}) == [(1, 3, 2)] and cycles({1: 1, 2: 2, 3: 3}) == 3 else 1)
check("C1.0b", "every permutation of 1..6 legs = product of its disjoint cycles (any order); c = n iff id; Part 0 examples", dev)

# C1.0c the product in the example, the other order (conjugate by theta = sigma-hat^-1), and sigma-hat tau-hat^-1 of Part 3
pi = compose(hs, hr)
th = inverse(hs)
check("C1.0c", "example: hat-s hat-r = (1 3 2)(4), c = 2; hat-r hat-s = (1 4 2)(3) = theta pi theta^-1; hat-s hat-t^-1 = (1 4 3)(2)",
      [hr[m] for m in (1, 2, 3, 4)] == [2, 4, 1, 3] and [pi[m] for m in (1, 2, 3, 4)] == [3, 1, 2, 4]
      and cycle_list(pi) == [(1, 3, 2), (4,)] and cycles(pi) == 2
      and pi == product([cycle_perm((1, 3, 2), 4), cycle_perm((4,), 4)], 4)
      and compose(hr, hs) == product([cycle_perm((1, 4, 2), 4), cycle_perm((3,), 4)], 4)
      and compose(hr, hs) == compose(th, compose(pi, inverse(th)))
      and [tuple(th[x] for x in cyc) for cyc in cycle_list(pi)] == [(4, 2, 1), (3,)]
      and cycle_list(compose(hs, inverse(hat((1, 2, 4, 3))))) == [(1, 4, 3), (2,)])

# C1.0d the table: n = 3 all pairs, n = 4 sigma = (1,2,3,4) and every rho; the product is id iff rho = sigma^R (n = 3..6);
# with rho = tau^R the n = 4 rows give row (1,2,3,4) of C_N
table = {((1, 2, 3), (1, 2, 3)): [(1, 3, 2)], ((1, 2, 3), (1, 3, 2)): [(1,), (2,), (3,)],
         ((1, 3, 2), (1, 2, 3)): [(1,), (2,), (3,)], ((1, 3, 2), (1, 3, 2)): [(1, 2, 3)],
         ((1, 2, 3, 4), (1, 2, 3, 4)): [(1, 3), (2, 4)], ((1, 2, 3, 4), (1, 2, 4, 3)): [(1, 3, 2), (4,)],
         ((1, 2, 3, 4), (1, 3, 2, 4)): [(1, 4, 2), (3,)], ((1, 2, 3, 4), (1, 3, 4, 2)): [(1, 4, 3), (2,)],
         ((1, 2, 3, 4), (1, 4, 2, 3)): [(1,), (2, 4, 3)], ((1, 2, 3, 4), (1, 4, 3, 2)): [(1,), (2,), (3,), (4,)]}
ok = all(cycle_list(compose(hat(s), hat(r))) == cl and cycle_list(hat(r)) == [r] for (s, r), cl in table.items())
ok = ok and sorted(r for s, r in table if len(s) == 4) == O(4)
for n in (3, 4, 5, 6):
    for s in O(n):
        for r in O(n):
            p = compose(hat(s), hat(r))
            ok = ok and (cycles(p) == n) == (r == reverse(s)) == all(p[m] == m for m in p)
for N in (2, 3, 5):
    row = [N ** cycles(compose(hat((1, 2, 3, 4)), hat(reverse(t)))) for t in O(4)]
    ok = ok and [int(x) for x in C_N_matrix(4, N)[0]] == row
check("C1.0d", "table of hat-s hat-r (n = 3 all pairs, n = 4 first row); id iff rho = sigma^R (n = 3..6); "
      "rho = tau^R gives row 1 of C_N(n=4)", ok)


# C1.2b Step 4: r obeys r_m = r_pi(m) for all m iff r is constant on each cycle; the cycles partition the legs; count N^c(pi)
dev = 0
for N in (2, 3):
    for n in (3, 4, 5):
        for perm in itertools.permutations(range(1, n + 1)):
            pi = dict(zip(range(1, n + 1), perm))
            cl = cycle_list(pi)
            dev = max(dev, 0 if sorted(sum(cl, ())) == list(range(1, n + 1)) and len(cl) == cycles(pi) else 1)
            count = 0
            for r in itertools.product(range(N), repeat=n):
                ok = all(r[m - 1] == r[pi[m] - 1] for m in pi)
                dev = max(dev, 0 if ok == all(len({r[m - 1] for m in cyc}) == 1 for cyc in cl) else 1)
                count += ok
            dev = max(dev, abs(count - N ** cycles(pi)))
check("C1.2b", "Step 4: r_m = r_pi(m) iff r constant on cycles; cycles partition legs; count N^c(pi); all pi in S_3..S_5, N = 2, 3",
      dev)

for N, ns in ((2, (3, 4, 5)), (3, (3, 4))):
    T = un_generators(N)
    for n in ns:
        orders = O(n)
        tt = {s: trace_tensor(T, s) for s in orders}

        # C1.2 leg-indexed form of the trace, by explicit loops for one ordering
        s0 = orders[-1]
        h = hat(s0)
        a = tuple(RNG.integers(0, N * N, size=n))
        val = sum(np.prod([T[a[m - 1]][r[m - 1], r[h[m] - 1]] for m in range(1, n + 1)])
                  for r in itertools.product(range(N), repeat=n))
        check("C1.2", f"U({N}) n={n}: trace = sum_r prod_m (T^a_m)_(r_m, r_hat(m))", abs(val - tt[s0][a]))
        if n == 4:
            # Step 1 example: t_(1243) = sum_u (T^a1)_(u1 u2) (T^a2)_(u2 u4) (T^a3)_(u3 u1) (T^a4)_(u4 u3), all index tuples a
            dev = 0
            for aa in itertools.product(range(N * N), repeat=4):
                val = sum(T[aa[0]][u[0], u[1]] * T[aa[1]][u[1], u[3]] * T[aa[2]][u[2], u[0]] * T[aa[3]][u[3], u[2]]
                          for u in itertools.product(range(N), repeat=4))
                dev = max(dev, abs(val - tt[(1, 2, 4, 3)][aa]))
            check("C1.2", f"U({N}) n=4: example t_1243 = sum_u (T^a1)_u1u2 (T^a2)_u2u4 (T^a3)_u3u1 (T^a4)_u4u3, all a", dev)

        # C1.2a per-leg Fierz contraction, all index values of one leg
        if n == 3:
            hs, hr = hat(orders[0]), hat(orders[1])
            dev = 0
            for r in itertools.product(range(N), repeat=n):
                for u in itertools.product(range(N), repeat=n):
                    m = 1
                    lhs = sum(T[a][r[m - 1], r[hs[m] - 1]] * T[a][u[m - 1], u[hr[m] - 1]] for a in range(N * N))
                    rhs = float(r[m - 1] == u[hr[m] - 1]) * float(r[hs[m] - 1] == u[m - 1])
                    dev = max(dev, abs(lhs - rhs))
            check("C1.2a", f"U({N}) n=3: sum_a (T^a)_(r_m r_hat-s(m)) (T^a)_(u_m u_hat-r(m)) = delta delta", dev)
            # C1.3a worked examples via matrix rules: Tr(abc)Tr(abc) = N, Tr(abc)Tr(acb) = N^3
            check("C1.3a", f"U({N}) n=3: <t_123,t_123> = N, <t_123,t_132> = N^3",
                  max(abs(unconj(tt[(1, 2, 3)], tt[(1, 2, 3)]) - N), abs(unconj(tt[(1, 2, 3)], tt[(1, 3, 2)]) - N ** 3)))
            # C1.6a n=3 U(1) example
            z3 = random_punctures(3)
            A3 = {s_: PT(s_, z3) for s_ in orders}
            M3 = A3[(1, 2, 3)] * tt[(1, 2, 3)] + A3[(1, 3, 2)] * tt[(1, 3, 2)]
            fac = np.einsum("aij,bji->ab", T, T) / np.sqrt(N)
            check("C1.6a", f"U({N}) n=3: M^(a1 a2 0) = N^-1/2 Tr(T^a1 T^a2)(A_123 + A_132) = 0",
                  max(
                      np.abs(M3[:, :, 0] - fac * (A3[(1, 2, 3)] + A3[(1, 3, 2)])).max(),
                      np.abs(M3[:, :, 0]).max() / np.abs(M3).max()))
        if n == 4:
            # C1.3b worked example: hat(1234) hat(1243) = (1 3 2)(4), two cycles, <t_1234, t_1243> = N^2; the second deltas
            # u_m = r_hat-s(m), the first deltas r_m = u_hat-r(m) = r_pi(m), and the two index chains
            hs4, hr4 = hat((1, 2, 3, 4)), hat((1, 2, 4, 3))
            pi4 = compose(hs4, hr4)
            u_is_r = {m: hs4[m] for m in range(1, 5)}
            chains_ok = (u_is_r == {1: 2, 2: 3, 3: 4, 4: 1}
                         and [(m, hr4[m], u_is_r[hr4[m]]) for m in range(1, 5)] == [(1, 2, 3), (2, 4, 1), (3, 1, 2), (4, 3, 4)]
                         and index_loop(hs4, hr4, 1) == [("r", 1), ("u", 2), ("r", 3), ("u", 1), ("r", 2), ("u", 4), ("r", 1)]
                         and index_loop(hs4, hr4, 4) == [("r", 4), ("u", 3), ("r", 4)])
            check("C1.3b", f"U({N}) n=4: hat(1234) hat(1243) = (1 3 2)(4), c = 2, deltas and index chains, <t_1234, t_1243> = N^2",
                  max(0 if pi4 == {1: 3, 3: 2, 2: 1, 4: 4} and cycle_list(pi4) == [(1, 3, 2), (4,)] and chains_ok else 1,
                      abs(unconj(tt[(1, 2, 3, 4)], tt[(1, 2, 4, 3)]) - N ** 2)))
        dev = max(abs(unconj(tt[s], tt[r]) - N ** cycles(compose(hat(s), hat(r)))) for s in orders for r in orders)
        check("C1.3", f"U({N}) n={n}: <t_sigma, t_rho> = N^c(sigma-hat rho-hat), all pairs", dev)

        dev = max(np.abs(tt[s].conj() - tt[reverse(s)]).max() for s in orders)
        check("C1.4", f"U({N}) n={n}: conj(t_sigma) = t_(sigma^R)", dev)

        CN_brute = np.array([[np.sum(tt[s].conj() * tt[r]) for r in orders] for s in orders])
        CN_formula = C_N_matrix(n, N).astype(float)
        alt = np.array([[N ** cycles(compose(inverse(hat(s)), hat(r))) for r in orders] for s in orders])
        check("C1.5", f"U({N}) n={n}: C_N = sum conj(t) t = N^c(hat s^-1 hat t) = N^c(hat s hat t^-1); real symmetric, diag N^n",
              max(np.abs(CN_brute - CN_formula).max(), np.abs(alt - CN_formula).max(),
                  np.abs(CN_formula - CN_formula.T).max(), np.abs(np.diag(CN_formula) - N ** n).max(),
                  0 if np.all(CN_formula - np.diag(np.diag(CN_formula)) < N ** n) else 1))

        # SU(N) colour matrix: drop index 0 on every leg
        sl = (slice(1, None),) * n
        CSU = np.array([[np.sum(tt[s][sl].conj() * tt[r][sl]) for r in orders] for s in orders])
        z = random_punctures(n)
        A = np.array([PT(s, z) for s in orders])                     # obeys U(1) decoupling
        M = sum(A[k] * tt[s] for k, s in enumerate(orders))
        mask = np.zeros(M.shape, bool)
        for j in range(n):
            idx = [slice(None)] * n; idx[j] = 0; mask[tuple(idx)] = True
        check("C1.6", f"U({N}) n={n}: every component of M with some a_j = 0 vanishes (PT vector)",
              np.abs(M[mask]).max() / np.abs(M).max())
        check("C1.1", f"U({N}) n={n}: sum_a |M^a|^2 = A^dag C A (U(N) and SU(N) index ranges)",
              max(rel(np.sum(np.abs(M) ** 2), A.conj() @ CN_brute @ A), rel(np.sum(np.abs(M[sl]) ** 2), A.conj() @ CSU @ A)))
        B = RNG.normal(size=len(orders)) + 1j * RNG.normal(size=len(orders))   # generic: violates U(1)
        diff_generic = abs(B.conj() @ CSU @ B - B.conj() @ CN_brute @ B) / abs(B.conj() @ CN_brute @ B)
        check("C1.7", f"U({N}) n={n}: A^dag C_SU A = A^dag C_N A on PT vectors, but not on generic vectors",
              rel(A.conj() @ CSU @ A, A.conj() @ CN_brute @ A) if diff_generic > 1e-3 else 1.0)
        check("C1.8", f"U({N}) n={n}: SU(N) diagonal constant, not N^n; r from C_SU = r from C_N",
              max(np.abs(np.diag(CSU) - CSU[0, 0]).max(),
                  0.0 if abs(CSU[0, 0] - N ** n) > 1e-6 else 1.0,
                  rel((A.conj() @ CSU @ A) / (N ** n * A.conj() @ A), (A.conj() @ CN_brute @ A) / (N ** n * A.conj() @ A))))

# C1.5a, C1.8a: n = 4 colour matrix and its quadratic form
dev = 0
for N in (2, 3, 5, 7):
    C4 = C_N_matrix(4, N).astype(float)
    dev = max(dev, np.abs(C4 - ((N ** 4 - N ** 2) * np.eye(6) + N ** 2 * np.ones((6, 6)))).max())
check("C1.5a", "C_N(n=4) = (N^4 - N^2) 1 + N^2 J for N = 2, 3, 5, 7", dev)
dev = 0
for N in (2, 3, 5):
    C4 = C_N_matrix(4, N).astype(float)
    A = RNG.normal(size=6) + 1j * RNG.normal(size=6)
    dev = max(dev, rel(A.conj() @ C4 @ A, (N ** 4 - N ** 2) * np.vdot(A, A) + N ** 2 * abs(A.sum()) ** 2))
    A = A - A.mean()
    dev = max(dev, rel((A.conj() @ C4 @ A) / (N ** 4 * np.vdot(A, A)), 1 - N ** -2))
check("C1.8a", "n=4: A^dag C_N A = (N^4-N^2)|A|^2 + N^2|sum A|^2; r = 1 - 1/N^2 when sum A = 0", dev)

summary("check_01_colour_sums")
