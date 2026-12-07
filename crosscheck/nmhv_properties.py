"""Analytic properties of the NMHV amplitudes of the generator, checked numerically (BHPZ conventions, couplings stripped).

Engines: the generator's NMHV closed form (the RSV/CHY formula, amplab.chy via amplab.fastgen, n = 6, real momenta) and
the Berends-Giele recursion with spinor polarizations (amplab.gluon_bg), which also runs at complex momenta; BCFW and
pole tests use the latter. Equation numbers refer to BHPZ.

  rsv          generator (RSV) = Berends-Giele for all 20 NMHV helicities x 120 orderings
  lorentz_rsv  |A_RSV| invariant under boosts and rotations; mass dimension 4 - n; Bose: relabelling the momenta
               permutes the amplitudes (ordering and helicity)
  ward         eps_i -> p_i gives zero for NMHV helicities                               n = 6, 7
  littlegroup  A -> t^(-2h) A                                                              n = 6, 7
  bcfw         [n 1> shift with 1-, n- (a valid shift, 2.48): A(z) ~ 1/z, no boundary term; poles exactly at
               z_i = P_i^2 / <n|P_i|1], i = 3..n-1 (2.43), and A(0) = -sum of residues; every residue factorizes,
               Res = -z_P sum_h A_L(..., -P^(-h)) (i/P^2) A_R(P^h, ...) with Berends-Giele sub-amplitudes  (2.46)
  spurious     the BCFW spurious pole <5|1+6|2] (3.36) is absent: A finite where it vanishes
  collinear    |A_6(1-,2-,3-,4+,a+,b+)| -> |Split_-(x,a+,b+)| |A_5(1-,2-,3-,4+,P+)|                      (2.7)
  soft         A_6(1-,2-,3-,4+,5+,q+) -> S+ A_5 with S+ = <ab>/(<aq><qb>)                                 (2.24)
Usage: python -m crosscheck.nmhv_properties   (writes crosscheck/data/nmhv_properties.json)
"""

import itertools
import json
from pathlib import Path

import numpy as np

from amplab import fastgen
from amplab.gluon_bg import ordered_amplitude, ordered_amplitudes
from amplab.kinematics import cs_ff_map, mdot, two_to_n
from amplab.run_checks import insert_leg
from amplab.spinors import all_pol_vectors_spinor, all_spinors, angle, matrix_to_vector, pol_vectors_spinor, square

rng = np.random.default_rng(11)
OUT = Path(__file__).resolve().parent / "data" / "nmhv_properties.json"
QREF = (np.array([0.7 + 0.2j, 1.3]), np.array([0.4, -0.9 + 0.3j]))
res = {}


def record(key, value, tol):
    ok = bool(value < tol)
    res[key] = dict(max_deviation=float(value), tol=tol, pass_=ok)
    print(f"{'PASS' if ok else 'FAIL'}  {key:72s} {value:.1e}")


def hidx(h):
    return int("".join("1" if c == "+" else "0" for c in h), 2)


def htuple(h):
    return tuple(1 if c == "+" else 0 for c in h)


def event(n):
    return two_to_n(n - 2, 100.0, rng)


def bg(la, lt, order=None):
    n = len(la)
    mom = np.array([matrix_to_vector(np.outer(la[i], lt[i])) for i in range(n)])
    eps = np.stack([pol_vectors_spinor(la[i], lt[i], *QREF) for i in range(n)])
    return ordered_amplitude(mom, eps, tuple(range(n)) if order is None else order)


# --------------------------------------------------------------------------------------- generator (RSV) vs BG
moms = np.stack([event(6) for _ in range(20)])
A = fastgen.amplitudes(moms)
dev = 0.0
for p in range(len(moms)):
    ref = ordered_amplitudes(moms[p], all_pol_vectors_spinor(*all_spinors(moms[p])), fastgen.ORDERS).T
    dev = max(dev, np.abs(A[p, fastgen.NMHV] - ref[fastgen.NMHV]).max() / np.abs(ref[fastgen.NMHV]).max())
record("generator RSV closed form = Berends-Giele, 20 NMHV helicities x 120 orderings", dev, 1e-9)

# --------------------------------------------------------------------------------------- Lorentz, dimension, Bose (RSV)
dev_l, dev_d, dev_b = 0.0, 0.0, 0.0
for p in range(5):
    m = moms[p]
    b = rng.normal(size=3)
    b *= 0.8 / np.linalg.norm(b)
    g = 1 / np.sqrt(1 - b @ b)
    L = np.eye(4)
    L[0, 0], L[0, 1:], L[1:, 0] = g, g * b, g * b
    L[1:, 1:] += (g - 1) * np.outer(b, b) / (b @ b)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R = np.eye(4)
    R[1:, 1:] = q * np.sign(np.linalg.det(q))
    a0 = fastgen.amplitudes(m[None])[0][fastgen.NMHV]
    a1 = fastgen.amplitudes((m @ (R @ L).T)[None])[0][fastgen.NMHV]
    a2 = fastgen.amplitudes((3.7 * m)[None])[0][fastgen.NMHV]
    big = np.abs(a0) > 1e-9 * np.abs(a0).max()
    dev_l = max(dev_l, np.abs(np.abs(a1[big]) / np.abs(a0[big]) - 1).max())
    dev_d = max(dev_d, np.abs(np.abs(a2[big]) / (3.7 ** (4 - 6) * np.abs(a0[big])) - 1).max())
    # Bose: permute the two final-state gluons 2 <-> 3 and two incoming 0 <-> 1
    perm = [1, 0, 3, 2, 4, 5]
    a3 = fastgen.amplitudes(m[perm][None])[0]                  # A'[h', sigma'] for momenta relabelled
    full0 = fastgen.amplitudes(m[None])[0]
    order_index = {o: k for k, o in enumerate(fastgen.ORDERS)}

    def canon(o):
        k = o.index(0)
        return o[k:] + o[:k]

    for h in fastgen.NMHV:
        hb = [(h >> (5 - i)) & 1 for i in range(6)]
        hp = sum(hb[perm[i]] << (5 - i) for i in range(6))      # helicity of new leg i is that of old leg perm[i]
        for k, o in enumerate(fastgen.ORDERS):
            o2 = canon(tuple(perm.index(x) for x in o))            # old ordering written in the new labels
            x, y = full0[h, k], a3[hp, order_index[o2]]
            if abs(x) > 1e-9 * np.abs(full0[fastgen.NMHV]).max():
                dev_b = max(dev_b, abs(abs(y) / abs(x) - 1))
record("RSV: Lorentz invariance of |A| (boost |beta| = 0.8 and rotation)", dev_l, 1e-8)
record("RSV: mass dimension 4 - n", dev_d, 1e-8)
record("RSV: Bose symmetry, relabelling momenta permutes orderings and helicities", dev_b, 1e-8)

# --------------------------------------------------------------------------------------- Ward identity, little group (BG)
dev_w, dev_lg = 0.0, 0.0
for n in (6, 7):
    nm = [h for h in range(2 ** n) if bin(h).count("1") == n - 3]
    for _ in range(2):
        mom = event(n)
        la, lt = all_spinors(mom)
        eps = all_pol_vectors_spinor(la, lt)
        a = ordered_amplitudes(mom, eps, [tuple(range(n))])[0]
        ref = np.abs(a[nm]).max()
        for leg in range(n):
            e2 = eps.copy()
            e2[leg, :] = mom[leg]
            dev_w = max(dev_w, np.abs(ordered_amplitudes(mom, e2, [tuple(range(n))])[0][nm]).max() / ref)
        t = rng.normal(size=n) + 1j * rng.normal(size=n)
        a0, a1 = bg(la, lt), bg(la * t[:, None], lt / t[:, None])
        for h in nm:
            hs = "".join("+" if (h >> (n - 1 - i)) & 1 else "-" for i in range(n))
            x = a0[htuple(hs)]
            if abs(x) < 1e-12 * np.abs(a0).max():
                continue
            w = np.prod([t[i] ** (-2 if c == "+" else 2) for i, c in enumerate(hs)])
            dev_lg = max(dev_lg, abs(a1[htuple(hs)] / (w * x) - 1))
record("Ward identity: eps_i -> p_i gives 0 for NMHV helicities (n = 6, 7)", dev_w, 1e-12)
record("little-group covariance A -> t^(-2h) A, complex t (n = 6, 7)", dev_lg, 1e-10)


# --------------------------------------------------------------------------------------- BCFW
def shifted(la, lt, z):
    la2, lt2 = la.astype(complex).copy(), lt.astype(complex).copy()
    n = len(la)
    la2[0] = la[0] - z * la[n - 1]
    lt2[n - 1] = lt[n - 1] + z * lt[0]
    return la2, lt2


def contour(f, center, radius, m=256):
    th = 2 * np.pi * (np.arange(m) + 0.5) / m
    zs = center + radius * np.exp(1j * th)
    return np.mean([f(z) * (z - center) for z in zs])


def spinors_of(Pmat):
    """lambda, lambda~ of a (complex) null 2x2 matrix P = lambda lambda~^T."""
    u, sv, vh = np.linalg.svd(Pmat)
    return u[:, 0] * np.sqrt(sv[0]), vh[0] * np.sqrt(sv[0])


dev_fall, dev_bound, dev_sum, dev_fact, npoles = 0.0, 0.0, 0.0, 0.0, []
for n, hel in ((6, "--+++-"), (6, "-+-++-"), (7, "--++++-"), (7, "-+-+++-")):
    for _ in range(2):
        mom = event(n)
        la, lt = all_spinors(mom)
        Af = lambda z: bg(*shifted(la, lt, z))[htuple(hel)]
        a0 = Af(0.0)
        # poles z_i = P_i^2 / <n|P_i|1], P_i = p_1 + ... + p_(i-1), i = 3..n-1
        zs = []
        for i in range(3, n):
            Pm = sum(np.outer(la[k], lt[k]) for k in range(i - 1))
            P2 = np.linalg.det(Pm)                                     # det of P^{a adot} = P^2
            nP1 = la[n - 1] @ np.array([[0, 1], [-1, 0]]) @ Pm @ np.array([[0, -1], [1, 0]]) @ lt[0]
            zs.append((i, P2 / (-nP1) if False else None, Pm))
        # locate the poles numerically along z from the analytic condition det(P^_i(z)) = 0 (linear in z)
        poles = []
        for i, _, Pm in zs:
            f = lambda z: np.linalg.det(Pm - z * np.outer(la[n - 1], lt[0]))
            z_i = -f(0) / (f(1) - f(0))                                 # det is linear in z
            poles.append((i, z_i))
        R = 30 * (max(abs(z) for _, z in poles) + 1)
        dev_bound = max(dev_bound, abs(contour(lambda z: Af(z) / z, 0.0, R)) / abs(a0))
        # log-slope per decade from |z| ~ R up; it settles at 1 before double-precision round-off sets in near
        # |z| ~ 1e7 (the recursion builds the 1/z amplitude from currents that grow with z), so take the best decade
        vals = [abs(Af(R * 10.0 ** k)) for k in range(0, 6)]
        dev_fall = max(dev_fall, min(abs(np.log10(vals[k] / vals[k + 1]) - 1) for k in range(5)))
        tot, cnt = a0, 0
        for i, z_i in poles:
            rad = 1e-4 * min([abs(z_i - zz) for _, zz in poles if zz != z_i] + [abs(z_i)])
            r = contour(Af, z_i, rad)
            if abs(r / z_i) < 1e-10 * abs(a0):
                continue                                                # channel vanishes (special 3-point kinematics)
            cnt += 1
            tot += r / z_i
            # factorization of the residue with Berends-Giele sub-amplitudes, summed over the internal helicity
            la1, lt1 = shifted(la, lt, z_i)
            Phat = sum(np.outer(la1[k], lt1[k]) for k in range(i - 1))
            lP, ltP = spinors_of(Phat)
            P2 = np.linalg.det(Pm := sum(np.outer(la[k], lt[k]) for k in range(i - 1)))
            sumh = 0.0
            for hP in "+-":
                hm = "-" if hP == "+" else "+"
                # left: legs 1^, 2, ..., i-1, (-P^) with helicity -h; |-P> = i|P>, |-P] = i|P]
                laL = np.vstack([la1[:i - 1], 1j * lP])
                ltL = np.vstack([lt1[:i - 1], 1j * ltP])
                AL = bg(laL, ltL)[htuple(hel[:i - 1] + hm)]
                laR = np.vstack([lP, la1[i - 1:]])
                ltR = np.vstack([ltP, lt1[i - 1:]])
                AR = bg(laR, ltR)[htuple(hP + hel[i - 1:])]
                sumh += AL * AR
            pred = -z_i * sumh * 1j / P2                               # Res_{z_i} A(z) = -z_i A_L (i/P^2) A_R
            dev_fact = max(dev_fact, abs(abs(r) / abs(pred) - 1))
        npoles.append(cnt)
        dev_sum = max(dev_sum, abs(tot) / abs(a0))
record("BCFW [n1> (1-, n-): large-z falloff A(z) ~ 1/z (exponent)", dev_fall, 1e-3)
record("BCFW: no boundary term (large contour)", dev_bound, 1e-8)
record(f"BCFW: A(0) = -sum of residues at z_i = P_i^2/<n|P_i|1] ({min(npoles)}-{max(npoles)} poles)", dev_sum, 1e-8)
record("BCFW: every residue = -z_P sum_h A_L (i/P^2) A_R, |.| (BG sub-amplitudes)", dev_fact, 1e-6)

# --------------------------------------------------------------------------------------- spurious pole <5|1+6|2]
dev_sp = 0.0
for _ in range(3):
    mom = event(6)
    la, lt = all_spinors(mom)
    # [2 5> shift (E&H 3.9): |2^] = |2] + z|5], |5^> = |5> - z|2>; <5^|p1+p6|2^] is quadratic in z
    def sh(z):
        la2, lt2 = la.astype(complex).copy(), lt.astype(complex).copy()
        lt2[1] = lt[1] + z * lt[4]
        la2[4] = la[4] - z * la[1]
        return la2, lt2

    def spur(z):
        la2, lt2 = sh(z)
        A_, S_ = angle(la2), square(lt2)
        return A_[4, 0] * S_[0, 1] + A_[4, 5] * S_[5, 1]

    c0, c1, c2 = spur(0), (spur(1) - spur(-1)) / 2, (spur(1) + spur(-1)) / 2 - spur(0)
    for zr in np.roots([c2, c1, c0]):
        a6 = abs(bg(*sh(zr * (1 + 1e-6)))[htuple("---+++")])          # a pole would grow as 1/delta
        a9 = abs(bg(*sh(zr * (1 + 1e-9)))[htuple("---+++")])
        dev_sp = max(dev_sp, abs(a9 / a6 - 1))
record("no spurious poles: |A(1-2-3-4+5+6+)| constant approaching <5|1+6|2] = 0 (delta 1e-6 -> 1e-9)", dev_sp, 1e-3)

# --------------------------------------------------------------------------------------- collinear and soft
dev_c = {}
for y in (1e-6, 1e-8, 1e-10):
    worst = 0.0
    for _ in range(3):
        prev = event(5)
        x = 0.37
        mom6 = insert_leg(prev, 4, 2, *cs_ff_map(prev[4], prev[2], y, x))
        la6, lt6 = all_spinors(mom6)
        A6 = ordered_amplitudes(mom6, all_pol_vectors_spinor(la6, lt6), [tuple(range(6))])[0]
        A5 = ordered_amplitudes(prev, all_pol_vectors_spinor(*all_spinors(prev)), [tuple(range(5))])[0]
        split = 1 / (np.sqrt(x * (1 - x)) * abs(angle(la6)[4, 5]))
        worst = max(worst, abs(abs(A6[hidx("---+++")]) / (split * abs(A5[hidx("---++")])) - 1))
    dev_c[y] = worst
print("collinear deviation vs y:", {f"{k:.0e}": f"{v:.1e}" for k, v in dev_c.items()})
record("collinear: |A_6(1-2-3-4+a+b+)| -> |Split_-(x,a+,b+)| |A_5(1-2-3-4+P+)|, y = 1e-10", dev_c[1e-10], 1e-4)

dev_s = 0.0
for _ in range(3):
    prev = event(5)
    lam = 1e-7
    mom = insert_leg(prev, 2, 3, *cs_ff_map(prev[2], prev[3], 0.6 * lam, 1 - 0.8 * lam))
    la, lt = all_spinors(mom)
    A_ = angle(la)
    S = A_[4, 0] / (A_[4, 5] * A_[5, 0])                               # soft gluon 5 between 4 and 0
    A6 = ordered_amplitudes(mom, all_pol_vectors_spinor(la, lt), [tuple(range(6))])[0]
    A5 = ordered_amplitudes(prev, all_pol_vectors_spinor(*all_spinors(prev)), [tuple(range(5))])[0]
    for hard in ("---++", "--+-+", "-+-+-"):
        if bin(hidx(hard)).count("1") != 2:
            continue
        dev_s = max(dev_s, abs(A6[hidx(hard + "+")] / (S * A5[hidx(hard)]) - 1))
record("soft: A_6(.., q+) -> S+ A_5 for NMHV parents, delta = 1e-7", dev_s, 1e-5)

OUT.write_text(json.dumps(res, indent=1))
print(f"\n{sum(v['pass_'] for v in res.values())}/{len(res)} pass; written to {OUT.relative_to(Path.cwd())}")
