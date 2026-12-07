"""The conventions of this project are those of Badger, Henn, Plefka, Zoia (BHPZ), "Scattering Amplitudes in Quantum
Field Theory", Lect. Notes Phys. 1021 (2024), doi:10.1007/978-3-031-46987-9. This script checks every convention
and closed-form result we rely on against amplab, with BHPZ equation numbers. Couplings are stripped (g = 1).

  A  spinors        (1.97), (1.101), (1.113), (1.116), (1.117), (1.119)
  B  polarizations  (1.123), (1.124), reference-spinor independence (1.127)
  C  colour         (1.46)-(1.48), (1.51), (1.60)
  D  3-point        (1.170), (1.171) on complex kinematics
  E  MHV            (1.188), (1.190), (1.192), (1.193) for n = 4..7
  F  NMHV           (2.67), split-helicity six-gluon amplitude
  G  relations      reflection (1.155), U(1) (1.156), Kleiss-Kuijf (1.157), BCJ (1.158) = (2.133), (2.132)
  H  soft gluon     (2.24), (2.25)

Run from the project root:  python -m crosscheck.bhpz_conventions   (a few seconds; writes data/bhpz_conventions.json)
"""

import itertools
import json
from pathlib import Path

import numpy as np

from amplab.color import sun_generators
from amplab.gluon_bg import ordered_amplitude, ordered_amplitudes
from amplab.kinematics import cs_ff_map, mdot, two_to_n
from amplab.run_checks import insert_leg
from amplab.spinors import (all_pol_vectors_spinor, all_spinors, angle, matrix_to_vector, pol_vectors_spinor,
                            spinors, square)

TOL = 1e-9
OUT = Path(__file__).resolve().parent / "data" / "bhpz_conventions.json"
rng = np.random.default_rng(2024)
results = {}


def record(key, value, tol=TOL):
    ok = bool(value < tol)
    results[key] = {"max_deviation": float(value), "pass": ok}
    print(f"{'PASS' if ok else 'FAIL'}  {key:62s} {value:.1e}")


def hidx(hel):
    """helicity string, e.g. '--++', -> index of the amplab helicity axis (leftmost leg = most significant bit)."""
    return int("".join("1" if c == "+" else "0" for c in hel), 2)


def event(n):
    mom = two_to_n(n - 2, 100.0, rng)          # all outgoing, legs 0 and 1 have negative energy
    la, lt = all_spinors(mom)
    return mom, la, lt, angle(la), square(lt)


def amp(mom, la, lt, hel, order=None):
    eps = all_pol_vectors_spinor(la, lt)
    order = tuple(range(len(mom))) if order is None else order
    return ordered_amplitudes(mom, eps, [order])[0][hidx(hel)]


def cyc(M, order):
    return np.prod([M[order[k], order[(k + 1) % len(order)]] for k in range(len(order))])


def rel(x, y):
    return np.max(np.abs(np.asarray(x) - np.asarray(y))) / np.max(np.abs(y))


# ---------------------------------------------------------------- A spinors
dev = {k: 0.0 for k in ("p", "s", "cont", "conj", "schouten", "momcons")}
for _ in range(10):
    mom, la, lt, A, S = event(6)
    dev["p"] = max(dev["p"], max(np.abs(matrix_to_vector(np.outer(la[i], lt[i])) - mom[i]).max() for i in range(6))
                   / np.abs(mom).max())
    s = 2 * mdot(mom[:, None, :], mom[None, :, :])
    dev["s"] = max(dev["s"], rel(A * S.T, s))
    for i in (0, 1):                                            # negative energy: |-p> = i|p>, |-p] = i|p]
        l0, t0 = spinors(-mom[i])
        dev["cont"] = max(dev["cont"], np.abs(la[i] - 1j * l0).max() + np.abs(lt[i] - 1j * t0).max())
    out = range(2, 6)
    dev["conj"] = max(dev["conj"], max(abs(np.conj(A[i, j]) - S[j, i]) for i in out for j in out) / np.abs(A).max())
    i, j, k = 2, 3, 4
    dev["schouten"] = max(dev["schouten"], np.abs(A[i, j] * la[k] + A[j, k] * la[i] + A[k, i] * la[j]).max())
    dev["momcons"] = max(dev["momcons"], np.abs(A @ S).max() / np.abs(A).max() ** 2)
record("A (1.97)  p^{adot a} = lambda~ lambda, both energy signs", dev["p"])
record("A (1.101) s_ij = 2 p_i.p_j = <ij>[ji]", dev["s"])
record("A (1.113) |-p> = i|p>, |-p] = i|p]", dev["cont"])
record("A (1.119) <ij>* = [ji] (real outgoing momenta)", dev["conj"])
record("A (1.116) Schouten", dev["schouten"])
record("A (1.117) sum_i <ai>[ib] = 0", dev["momcons"])

# ---------------------------------------------------------------- B polarizations
dev = {k: 0.0 for k in ("cc", "transv", "norm", "null", "ref")}
for _ in range(10):
    mom, la, lt, A, S = event(6)
    eps = all_pol_vectors_spinor(la, lt)
    for i in range(2, 6):
        em, ep = eps[i]
        dev["cc"] = max(dev["cc"], np.abs(np.conj(ep) - em).max())
        dev["transv"] = max(dev["transv"], abs(mdot(mom[i], ep)) + abs(mdot(mom[i], em)))
        dev["norm"] = max(dev["norm"], abs(mdot(ep, em) + 1))
        dev["null"] = max(dev["null"], abs(mdot(ep, ep)) + abs(mdot(em, em)))
    a1 = ordered_amplitudes(mom, eps, [tuple(range(6))])[0]
    a2 = ordered_amplitudes(mom, all_pol_vectors_spinor(la, lt, qref=(1.0, -0.6, 0.0, 0.8)), [tuple(range(6))])[0]
    dev["ref"] = max(dev["ref"], rel(a2, a1))
record("B (1.123) eps+* = eps- (outgoing)", dev["cc"])
record("B (1.123) p.eps = 0", dev["transv"])
record("B (1.123) eps+.eps- = -1", dev["norm"])
record("B (1.123) eps+^2 = eps-^2 = 0", dev["null"])
record("B (1.127) amplitudes independent of the reference spinors", dev["ref"])

# ---------------------------------------------------------------- C colour
NC = 3
T = sun_generators(NC)
f = -1j / np.sqrt(2) * (np.einsum("aij,bjk,cki->abc", T, T, T) - np.einsum("aij,cjk,bki->abc", T, T, T))
record("C (1.47)  Tr(T^a T^b) = delta^ab", np.abs(np.einsum("aij,bji->ab", T, T) - np.eye(NC**2 - 1)).max())
record("C (1.48)  f^abc real, totally antisymmetric", np.abs(f.imag).max() + np.abs(f + f.transpose(1, 0, 2)).max()
       + np.abs(f - f.transpose(1, 2, 0)).max())
f = f.real
comm = np.einsum("aij,bjk->abik", T, T) - np.einsum("bij,ajk->abik", T, T)
record("C (1.46)  [T^a, T^b] = i sqrt2 f^abc T^c", np.abs(comm - 1j * np.sqrt(2) * np.einsum("abc,cik->abik", f, T)).max())
d = np.eye(NC)
fierz = np.einsum("aij,akl->ijkl", T, T) - (np.einsum("il,kj->ijkl", d, d) - np.einsum("ij,kl->ijkl", d, d) / NC)
record("C (1.51)  T^a_ij T^a_kl = d_il d_kj - d_ij d_kl / N", np.abs(fierz).max())
record("C (1.60)  C_F = (N^2 - 1)/N", np.abs(np.einsum("aij,ajk->ik", T, T) - (NC**2 - 1) / NC * d).max())
TA = -1j * np.sqrt(2) * f.transpose(1, 0, 2)                      # (T_A^a)^{bc} = -i sqrt2 f^{abc}, (1.56)
record("C (1.60)  C_A = 2N", np.abs(np.einsum("abc,acd->bd", TA, TA) - 2 * NC * np.eye(NC**2 - 1)).max())


# ---------------------------------------------------------------- D three-point amplitudes, complex kinematics
def three_point(mhv):
    """Complex 3-point kinematics with [ij] = 0 (mhv) or <ij> = 0 (anti-MHV); returns mom, la, lt."""
    z = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
    eta = rng.normal(size=2) + 1j * rng.normal(size=2)
    br = lambda x, i, j: x[i, 0] * x[j, 1] - x[i, 1] * x[j, 0]
    c = np.array([br(z, 1, 2), br(z, 2, 0), br(z, 0, 1)])          # sum_i c_i z_i = 0 (Schouten)
    la, lt = (z, c[:, None] * eta) if mhv else (c[:, None] * eta, z)
    mom = np.array([matrix_to_vector(np.outer(la[i], lt[i])) for i in range(3)])
    return mom, la, lt


dev = [0.0, 0.0]
for _ in range(10):
    for k, (mhv, hel) in enumerate([(True, "--+"), (False, "++-")]):
        mom, la, lt = three_point(mhv)
        q_la, q_lt = np.array([0.3, 1.1 + 0.2j]), np.array([0.7 - 0.4j, 0.5])
        eps = np.stack([pol_vectors_spinor(la[i], lt[i], q_la, q_lt) for i in range(3)])
        a = ordered_amplitude(mom, eps, (0, 1, 2))[tuple(1 if c == "+" else 0 for c in hel)]
        A, S = angle(la), square(lt)
        ref = (1j * A[0, 1] ** 3 / (A[1, 2] * A[2, 0]) if mhv else -1j * S[0, 1] ** 3 / (S[1, 2] * S[2, 0]))
        dev[k] = max(dev[k], abs(a / ref - 1))
record("D (1.170) A3(1-,2-,3+) = i <12>^3/(<23><31>)", dev[0])
record("D (1.171) A3(1+,2+,3-) = -i [12]^3/([23][31])", dev[1])

# ---------------------------------------------------------------- E MHV and anti-MHV
dev = {k: 0.0 for k in ("4a", "4b", "mhv", "anti")}
for _ in range(4):
    mom, la, lt, A, S = event(4)
    o = (0, 1, 2, 3)
    dev["4a"] = max(dev["4a"], abs(amp(mom, la, lt, "--++") / (1j * A[0, 1] ** 4 / cyc(A, o)) - 1))
    dev["4b"] = max(dev["4b"], abs(amp(mom, la, lt, "-+-+") / (1j * A[2, 0] ** 4 / cyc(A, o)) - 1))
    for n in (4, 5, 6, 7):
        mom, la, lt, A, S = event(n)
        eps = all_pol_vectors_spinor(la, lt)
        order = tuple(rng.permutation(n))
        a = ordered_amplitudes(mom, eps, [order])[0]
        for i, j in itertools.combinations(range(n), 2):
            h = ["+"] * n; h[i] = h[j] = "-"
            dev["mhv"] = max(dev["mhv"], abs(a[hidx(h)] / (1j * A[i, j] ** 4 / cyc(A, order)) - 1))
            h = ["-"] * n; h[i] = h[j] = "+"
            dev["anti"] = max(dev["anti"], abs(a[hidx(h)] / ((-1) ** n * 1j * S[i, j] ** 4 / cyc(S, order)) - 1))
record("E (1.188) A4(1-,2-,3+,4+) = i <12>^4/(<12><23><34><41>)", dev["4a"])
record("E (1.190) A4(1-,2+,3-,4+) = i <31>^4/(<12><23><34><41>)", dev["4b"])
record("E (1.192) MHV = i <ij>^4/PT, n = 4..7, all pairs, random orderings", dev["mhv"])
record("E (1.193) anti-MHV = (-1)^n i [ij]^4/PT~, n = 4..7", dev["anti"])

# ---------------------------------------------------------------- F six-gluon split-helicity NMHV
dev = 0.0
for _ in range(10):
    mom, la, lt, A, S = event(6)
    sand = lambda a, idx, b: sum(A[a, i] * S[i, b] for i in idx)           # <a|P|b]
    sanq = lambda a, idx, b: sum(S[a, i] * A[i, b] for i in idx)           # [a|P|b>
    P2 = lambda idx: mdot(mom[idx].sum(0), mom[idx].sum(0))
    t1 = sand(5, [0, 1], 2) ** 3 / (A[5, 0] * A[0, 1] * S[2, 3] * S[3, 4] * sanq(4, [0, 5], 1) * P2([5, 0, 1]))
    t2 = sand(3, [4, 5], 0) ** 3 / (A[1, 2] * A[2, 3] * S[0, 5] * S[5, 4] * sanq(4, [0, 5], 1) * P2([4, 5, 0]))
    dev = max(dev, abs(amp(mom, la, lt, "+++---") / (1j * (t1 + t2)) - 1))
record("F (2.67) A6(1+,2+,3+,4-,5-,6-)", dev)

# ---------------------------------------------------------------- G relations among colour-ordered amplitudes
n = 6
mom, la, lt, A, S = event(n)
eps = all_pol_vectors_spinor(la, lt)
amps = {}


def A_(order):
    order = tuple(order)
    if order not in amps:
        amps[order] = ordered_amplitudes(mom, eps, [order])[0]
    return amps[order]


scale = np.abs(A_(range(n))).max()
record("G (1.152) cyclicity", np.abs(A_((1, 2, 3, 4, 5, 0)) - A_(range(n))).max() / scale)
record("G (1.155) reflection A(1..n) = (-1)^n A(n..1)", np.abs(A_(range(n)) - (-1) ** n * A_(range(n)[::-1])).max() / scale)
u1 = sum(A_(tuple(np.roll(range(n - 1), k)) + (n - 1,)) for k in range(n - 1))
record("G (1.156) U(1) decoupling", np.abs(u1).max() / scale)
alpha, beta = (1, 2), (4, 3)                                       # A(1,{2,3},6,{5,4}) in 1-based labels


def shuffles(a, b):
    if not a or not b:
        yield tuple(a) + tuple(b)
        return
    for rest in shuffles(a[1:], b):
        yield (a[0],) + rest
    for rest in shuffles(a, b[1:]):
        yield (b[0],) + rest


kk = A_((0,) + alpha + (5,) + beta) - (-1) ** len(beta) * sum(A_((0,) + s + (5,)) for s in shuffles(alpha, beta[::-1]))
record("G (1.157) Kleiss-Kuijf", np.abs(kk).max() / scale)
bcj = sum(mdot(mom[0], mom[1:i].sum(0)) * A_(tuple(range(1, i)) + (0,) + tuple(range(i, n))) for i in range(2, n))
record("G (1.158) = (2.133) fundamental BCJ, n = 6", np.abs(bcj).max() / (scale * np.abs(mom).max() ** 2))
mom, la, lt, A, S = event(4)
eps = all_pol_vectors_spinor(la, lt)
a1234, a1324 = ordered_amplitudes(mom, eps, [(0, 1, 2, 3), (0, 2, 1, 3)])
s, u = mdot(mom[0] + mom[1], mom[0] + mom[1]), mdot(mom[0] + mom[2], mom[0] + mom[2])
record("G (2.132) s A(1234) = u A(1324)", np.abs(s * a1234 - u * a1324).max() / np.abs(s * a1234).max())

# ---------------------------------------------------------------- H soft gluon, (2.23)-(2.25)
dev = [0.0, 0.0]
for _ in range(3):
    n = 5
    prev = two_to_n(n - 2, 100.0, rng)
    lp, tp = all_spinors(prev)
    lam = 1e-7
    mom = insert_leg(prev, 2, 3, *cs_ff_map(prev[2], prev[3], 0.6 * lam, 1 - 0.8 * lam))   # soft leg = last (5)
    la, lt = all_spinors(mom)
    A, S = angle(la), square(lt)
    a_, b_, q = n - 1, 0, n                                            # ordering (0..4, 5): neighbours a = 4, b = 0
    for k, (hs, fac) in enumerate([("+", A[a_, b_] / (A[a_, q] * A[q, b_])), ("-", -S[a_, b_] / (S[a_, q] * S[q, b_]))]):
        for hard in ("--+++", "-+-++", "+-+--"):
            big = amp(mom, la, lt, hard + hs)
            small = amp(prev, lp, tp, hard)
            dev[k] = max(dev[k], abs(big / (fac * small) - 1))
record("H (2.24) soft S+ = <ab>/(<aq><qb>)", dev[0], tol=1e-5)
record("H (2.25) soft S- = -[ab]/([aq][qb])", dev[1], tol=1e-5)

OUT.write_text(json.dumps({"reference": "Badger, Henn, Plefka, Zoia, Lect. Notes Phys. 1021 (2024)",
                           "checks": results}, indent=1))
n_fail = sum(not v["pass"] for v in results.values())
print(f"\n{len(results) - n_fail}/{len(results)} BHPZ convention checks pass; written to {OUT.relative_to(Path.cwd())}")
