"""The six-point degree-two pairing identity and the decoupling of helicity sectors in four dimensions (Paper I, App. G).

Notation: for two vectors u, v on the (n-1)! cyclic orderings, H_g(u, v) = sum over the pairs (sigma, tau) with
c(sigma-hat tau-hat^-1) = n - 2g of u_sigma v_tau (no complex conjugation), and Gamma_1^hol(u, v) = H_0(u, v) + H_1(u, v).
Paper I, Eq. (G1): for six gluons and every rational map R of degree at most two, Gamma_1^hol(PT(R(w)), PT(w)) = 0 and
H_2(PT(R(w)), PT(w)) = 0, so the unconjugated colour sum of PT(R(w)) and PT(w) is N_6 times their planar pairing.

(a) Proof of Eq. (G1) by exact evaluation. Every map of degree two is M o (w -> w^2) o M' with Moebius maps M, M', and
    PT_sigma picks up an ordering-independent factor under a Moebius map, so R(w) = w^2 suffices. Then
        N(w) = D(w) Gamma_1^hol(PT(w^2), PT(w)),   D(w) = prod_{a<b} (w_a - w_b)^2 (w_a + w_b),
    is a polynomial with integer coefficients, homogeneous of degree 27 and of degree <= 9 in each w_a, whose coefficients
    add up in absolute value to at most nnz(H_0 + H_1) * 2^27. With w_1 = 1 we evaluate it on the grid S_2 x ... x S_6,
    S_a = {a + 5k : k = 0..9} (disjoint, positive: D != 0), modulo two primes. Vanishing there makes N = 0 mod p as a
    polynomial, so both primes divide every coefficient; their product exceeds twice the bound, so N = 0.
(b) Controls: w -> w^3 fails at every point of a grid (exact mod p); random complex maps of degree 1..4 at n = 5, 6, 7
    (double precision): the identity holds for every degree at n = 5, for degree <= 2 at n = 6, for degree 1 at n = 7.
(c) Four dimensions, 2 -> 4 kinematics (amplab.chy): the MHV solution of the scattering equations (the celestial
    coordinates) and the anti-MHV solution are each related to every NMHV solution by a map of degree two, z_i = R(x_i),
    but not to each other: the 6 x 6 linear system for the coefficients of R is singular only in the first two cases.
(d) Exact selection rule (crosscheck/fp_berends_giele.py, F_p Berends-Giele): A(h)^T C_N A(h') = N_6 A(h)^T A(h') for all
    pairs of non-vanishing helicity configurations with k + k' != 6 (k, k' negative helicities), and for none with
    k + k' = 6, at random points modulo two primes. At seven points every pair from different sectors violates the
    analogous rule.
(e) D = 5, 6, 10: the genus-one pairings between Parke-Taylor vectors at different solutions do not vanish.

Usage: python -m crosscheck.degree_two_pairing
Output: crosscheck/data/degree_two_pairing.json
"""

import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from amplab import chy  # noqa: E402
from amplab.chy import homogeneous, pt_vectors  # noqa: E402
from crosscheck.bcj_floor_channels import CHANNELS, kinematics, mandelstam, solutions  # noqa: E402
from crosscheck.fp_berends_giele import Field, amplitudes, canonical_orders, polarizations  # noqa: E402
from crosscheck.fp_berends_giele import kinematics as fp_kinematics  # noqa: E402
from crosscheck.mhv_allpoint import cycle_matrix  # noqa: E402

PRIMES = (1_000_000_007, 998_244_353)
OUT = "crosscheck/data/degree_two_pairing.json"


def colour(n):
    orders, cyc = cycle_matrix(n)
    orders = np.array([tuple(o) for o in orders])
    G1 = ((cyc == n) | (cyc == n - 2)).astype(np.int64)                 # H_0 + H_1
    G2 = (cyc == n - 4).astype(np.int64)                                # H_2
    return orders, cyc, G1, G2


# ------------------------------------------------------------------------------------------------ (a) exact proof
def modpow(a, e, p):
    r = np.ones_like(a)
    b = a % p
    while e:
        if e & 1:
            r = (r * b) % p
        b = (b * b) % p
        e >>= 1
    return r


def pt_mod(x, orders, p):
    """x: (P, n) residues -> (P, (n-1)!) Parke-Taylor factors mod p."""
    n = orders.shape[1]
    den = np.ones((x.shape[0], len(orders)), dtype=np.int64)
    for k in range(n):
        a, b = orders[:, k], orders[:, (k + 1) % n]
        den = (den * ((x[:, a] - x[:, b]) % p)) % p
    return modpow(den, p - 2, p)


def forms_mod(u, v, G1, G2, p):
    g1 = (((u * ((v @ G1.T) % p)) % p).sum(1)) % p
    g2 = (((u * ((v @ G2.T) % p)) % p).sum(1)) % p
    return g1, g2


def grid(sizes):
    axes = [np.arange(m) * 5 + a for a, m in zip(range(2, 7), sizes)]
    W = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 5).astype(np.int64)
    return np.concatenate([np.ones((len(W), 1), dtype=np.int64), W], 1)


def exact_proof():
    orders, _, G1, G2 = colour(6)
    W = grid([10] * 5)
    out = dict(points=len(W), primes=list(PRIMES), nnz_G1=int(G1.sum()), nnz_G2=int(G2.sum()))
    for p in PRIMES:
        bad1 = bad2 = 0
        for s in range(0, len(W), 20000):
            w = W[s:s + 20000] % p
            g1, g2 = forms_mod(pt_mod((w * w) % p, orders, p), pt_mod(w, orders, p), G1, G2, p)
            bad1 += int(np.count_nonzero(g1))
            bad2 += int(np.count_nonzero(g2))
        out[f"nonzero_Gamma1_mod_{p}"] = bad1
        out[f"nonzero_H2_mod_{p}"] = bad2
    bound = max(out["nnz_G1"], out["nnz_G2"]) * 2 ** 27
    out["coefficient_bound"] = bound
    out["proved"] = (all(out[f"nonzero_Gamma1_mod_{p}"] == 0 and out[f"nonzero_H2_mod_{p}"] == 0 for p in PRIMES)
                     and PRIMES[0] * PRIMES[1] > 2 * bound)
    # control: degree three
    p = PRIMES[0]
    W3 = grid([3] * 5) % p
    g1, _ = forms_mod(pt_mod((W3 * W3 % p) * W3 % p, orders, p), pt_mod(W3, orders, p), G1, G2, p)
    out["cube_control_points"] = len(W3)
    out["cube_control_nonzero"] = int(np.count_nonzero(g1))
    return out


# ------------------------------------------------------------------------------------------------ (b) controls
def pt_float(x, orders):
    n = orders.shape[1]
    den = np.ones((x.shape[0], len(orders)), dtype=complex)
    for k in range(n):
        den *= x[:, orders[:, k]] - x[:, orders[:, (k + 1) % n]]
    return 1 / den


def random_maps(rng, trials=20):
    out = {}
    for n in (5, 6, 7):
        orders, _, G1, _ = colour(n)
        G1 = G1.astype(float)
        for deg in (1, 2, 3, 4):
            worst = 0.0
            for _ in range(trials):
                w = rng.normal(size=n) + 1j * rng.normal(size=n)
                a = rng.normal(size=deg + 1) + 1j * rng.normal(size=deg + 1)
                b = rng.normal(size=deg + 1) + 1j * rng.normal(size=deg + 1)
                z = np.polyval(a, w) / np.polyval(b, w)
                u, v = pt_float(z[None], orders)[0], pt_float(w[None], orders)[0]
                u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
                worst = max(worst, abs(u @ G1 @ v))
            out[f"n{n}_deg{deg}"] = worst
    return out


# ------------------------------------------------------------------------------------------------ (c) four dimensions
def deg2_residual(z, w):
    """Smallest/largest singular value of the system a w^2 + b w + c - z (d w^2 + e w + f) = 0 (rows normalised)."""
    M = np.stack([w ** 2, w, np.ones_like(w), -z * w ** 2, -z * w, -z], 1)
    sv = np.linalg.svd(M / np.linalg.norm(M, axis=1, keepdims=True), compute_uv=False)
    return float(sv[-1] / sv[0])


def four_dimensions(rng, points=15):
    res = {"MHV-NMHV": [], "anti-NMHV": [], "MHV-anti": [], "NMHV-NMHV": []}
    used = 0
    while used < points:
        mom = kinematics(4, CHANNELS["2->4"], rng)
        sig, dg = chy.solve(mom[None])
        if not dg["ok"][0]:
            continue
        used += 1
        zc = chy.finite_chart(sig[0])[..., 1]                      # rows: MHV, NMHV x 4, anti-MHV
        zM, zN, zA = zc[0], zc[1:5], zc[5]
        for w in zN:
            res["MHV-NMHV"].append(deg2_residual(zM, w))
            res["anti-NMHV"].append(deg2_residual(zA, w))
        res["MHV-anti"].append(deg2_residual(zA, zM))
        res["NMHV-NMHV"].append(deg2_residual(zN[1], zN[0]))
    return {k: dict(max=max(v), min=min(v), count=len(v)) for k, v in res.items()}


# ------------------------------------------------------------------------------------------------ (d) exact selection rule
def selection_rule(n, primes, points, seed):
    orders, _, G1, G2 = colour(n)
    nplus = np.array([bin(h).count("1") for h in range(2 ** n)])
    kneg = n - nplus
    helis = [h for h in range(2 ** n) if 2 <= kneg[h] <= n - 2]
    tally = {}
    rng = np.random.default_rng(seed)
    for p in primes:
        F = Field(p)
        for _ in range(points):
            lam, lamt, mom = fp_kinematics(F, rng, n)
            A = amplitudes(F, mom, polarizations(F, lam, lamt, rng), [tuple(o) for o in orders])
            A = A[:, helis]
            G1A = (G1 @ A) % p
            G2A = (G2 @ A) % p
            Ao = A.astype(object)
            B1 = (Ao.T.dot(G1A.astype(object))) % p
            B2 = (Ao.T.dot(G2A.astype(object))) % p
            for i, h in enumerate(helis):
                for j in range(i, len(helis)):
                    key = f"{min(kneg[h], kneg[helis[j]])},{max(kneg[h], kneg[helis[j]])}"
                    t = tally.setdefault(key, [0, 0, 0])
                    t[0] += 1
                    t[1] += int(B1[i, j] == 0)
                    t[2] += int(B2[i, j] == 0)
    return {k: dict(pairs=v[0], Gamma1_zero=v[1], H2_zero=v[2]) for k, v in sorted(tally.items())}


# ------------------------------------------------------------------------------------------------ (e) D >= 5
def higher_dimensions(rng, points=12):
    orders6 = canonical_orders(6)
    _, _, G1, _ = colour(6)
    G1 = G1.astype(float)
    out = {}
    for D in (5, 6, 10):
        diag, offmin, offmed = 0.0, np.inf, []
        used = 0
        while used < points:
            s = mandelstam(kinematics(D, CHANNELS["2->4"], rng))
            zf, res = solutions(s)
            if res > 1e-9:
                continue
            used += 1
            U = pt_vectors(homogeneous(zf[None]), orders6)[0]
            U = U / np.linalg.norm(U, axis=1, keepdims=True)
            B = np.abs(U @ G1 @ U.T)
            diag = max(diag, float(np.abs(np.diag(B)).max()))
            off = B[np.triu_indices(6, 1)]
            offmin = min(offmin, float(off.min()))
            offmed.append(float(np.median(off)))
        out[f"D{D}"] = dict(points=used, same_solution_max=diag, different_solutions_min=offmin,
                            different_solutions_median=float(np.median(offmed)))
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261122)
    out = {}
    out["proof"] = exact_proof()
    print(f"(a) Eq. (G1) on the {out['proof']['points']} grid points: Gamma_1^hol != 0 at "
          f"{[out['proof'][f'nonzero_Gamma1_mod_{p}'] for p in PRIMES]}, H_2 != 0 at "
          f"{[out['proof'][f'nonzero_H2_mod_{p}'] for p in PRIMES]} (mod {PRIMES}); coefficient bound "
          f"{out['proof']['coefficient_bound']:.2e} < p1 p2 / 2 = {PRIMES[0] * PRIMES[1] / 2:.2e}; proved: {out['proof']['proved']}")
    print(f"    control w -> w^3: nonzero at {out['proof']['cube_control_nonzero']} of {out['proof']['cube_control_points']} points")
    out["random_maps"] = random_maps(rng)
    print("(b) random maps, max |Gamma_1^hol| of normalised vectors: "
          + ", ".join(f"{k} {v:.1e}" for k, v in out["random_maps"].items()))
    out["four_dimensions"] = four_dimensions(rng)
    print("(c) D = 4, 2 -> 4: degree-two system, smallest/largest singular value: "
          + "; ".join(f"{k} max {v['max']:.1e} min {v['min']:.1e}" for k, v in out["four_dimensions"].items()))
    out["selection_rule_n6"] = selection_rule(6, PRIMES, 3, 6)
    print("(d) n = 6, exact, (k, k'): pairs / Gamma_1^hol = 0 / H_2 = 0: "
          + "; ".join(f"({k}) {v['pairs']}/{v['Gamma1_zero']}/{v['H2_zero']}" for k, v in out["selection_rule_n6"].items()))
    out["selection_rule_n7"] = selection_rule(7, PRIMES[:1], 1, 7)
    print("    n = 7, exact: " + "; ".join(f"({k}) {v['pairs']}/{v['Gamma1_zero']}" for k, v in out["selection_rule_n7"].items()))
    out["higher_dimensions"] = higher_dimensions(rng)
    print("(e) " + "; ".join(f"{k}: same solution {v['same_solution_max']:.1e}, different solutions min "
                             f"{v['different_solutions_min']:.1e}, median {v['different_solutions_median']:.1e}"
                             for k, v in out["higher_dimensions"].items()))
    out["seconds"] = round(time.time() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"written {OUT} ({out['seconds']} s)")


if __name__ == "__main__":
    main()
