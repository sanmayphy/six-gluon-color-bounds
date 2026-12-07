"""Analytic properties of the MHV amplitudes of the generator, checked numerically (BHPZ conventions, couplings stripped).

Two independent engines are used: the closed form of the fast generator, A = i <ab>^4 PT (amplab.fastgen, n = 6), and the
Berends-Giele recursion with spinor polarizations (amplab.gluon_bg), which also runs at complex momenta, so BCFW and
pole tests probe the amplitude itself and not only the Parke-Taylor formula. Equation numbers refer to BHPZ.

  ward        Ward identity: eps_i -> p_i gives zero                                   n = 4..7
  helicity    all-plus and one-minus amplitudes vanish (1.161), (1.162)                 n = 4..7
  littlegroup lambda_i -> t lambda_i, lambda~_i -> lambda~_i / t:  A -> t^(-2 h_i) A (1.177), complex t
  lorentz     |A| invariant under boosts and rotations (Lorentz invariance up to little-group phases)
  dimension   p -> L p:  A -> L^(4-n) A (mass dimension 4 - n)
  fastgen     the generator's closed form equals Berends-Giele for all 15 MHV helicities x 120 orderings (n = 6)
  bcfw        [n 1> shift of A(1-, 2+, ..., n-): A(z) ~ 1/z, a single pole at z = <12>/<n2>, A(0) = -Res, and
              |Res| = |z_P A_L A_R / P^2| with A_L the 3-point anti-MHV and A_R the (n-1)-point MHV amplitude (2.46)-(2.61)
  poles       no multi-particle poles: A finite at the zeros of shifted three-particle invariants
  collinear   |A_n| -> |Split_-(x, a+, b+)| |A_(n-1)| as two positive-helicity gluons become collinear (2.7)
Already checked elsewhere: cyclicity, reflection, U(1) decoupling, KK, BCJ, reference-spinor independence, leading
soft factors, three-gluon amplitudes (crosscheck.bhpz_conventions); Bose symmetry, parity, collinear and soft limits of
r (amplab.run_checks).

Usage: python -m crosscheck.mhv_properties          (about a minute; writes crosscheck/data/mhv_properties.json)
"""

import json
from pathlib import Path

import numpy as np

from amplab import fastgen
from amplab.gluon_bg import ordered_amplitude, ordered_amplitudes
from amplab.kinematics import mdot, two_to_n
from amplab.spinors import all_pol_vectors_spinor, all_spinors, angle, matrix_to_vector, pol_vectors_spinor, square

rng = np.random.default_rng(7)
OUT = Path(__file__).resolve().parent / "data" / "mhv_properties.json"
res = {}


def record(key, value, tol):
    ok = bool(value < tol)
    res[key] = dict(max_deviation=float(value), tol=tol, pass_=ok)
    print(f"{'PASS' if ok else 'FAIL'}  {key:70s} {value:.1e}")


def hidx(h):
    return int("".join("1" if c == "+" else "0" for c in h), 2)


def mhv_hel(n, a=0, b=1):
    h = ["+"] * n
    h[a] = h[b] = "-"
    return "".join(h)


def event(n):
    return two_to_n(n - 2, 100.0, rng)


def bg_from_spinors(la, lt, order=None, qref=None):
    """Berends-Giele amplitudes (all helicities) from spinors; momenta p = lambda lambda~^T (complex allowed)."""
    n = len(la)
    mom = np.array([matrix_to_vector(np.outer(la[i], lt[i])) for i in range(n)])
    if qref is None:
        q_la, q_lt = np.array([0.7 + 0.2j, 1.3]), np.array([0.4, -0.9 + 0.3j])
    else:
        q_la, q_lt = qref
    eps = np.stack([pol_vectors_spinor(la[i], lt[i], q_la, q_lt) for i in range(n)])
    return ordered_amplitude(mom, eps, tuple(range(n)) if order is None else order), mom, eps


# --------------------------------------------------------------------------------------- Ward identity, helicity rules
dev_w, dev_h = 0.0, 0.0
for n in (4, 5, 6, 7):
    for _ in range(3):
        mom = event(n)
        la, lt = all_spinors(mom)
        eps = all_pol_vectors_spinor(la, lt)
        ref = np.abs(ordered_amplitudes(mom, eps, [tuple(range(n))])).max()
        for leg in range(n):
            e2 = eps.copy()
            e2[leg, :] = mom[leg]                                   # both helicity slots -> p
            a = ordered_amplitudes(mom, e2, [tuple(range(n))])
            dev_w = max(dev_w, np.abs(a).max() / ref)
        a = ordered_amplitudes(mom, eps, [tuple(range(n))])[0]
        bad = [hidx("+" * n)] + [hidx("+" * k + "-" + "+" * (n - k - 1)) for k in range(n)]
        dev_h = max(dev_h, np.abs(a[bad]).max() / np.abs(a).max())
record("Ward identity: eps_i -> p_i gives 0 (n = 4..7, every leg)", dev_w, 1e-12)
record("helicity selection: A(+...+) = A(-+...+) = 0 (n = 4..7)", dev_h, 1e-12)

# --------------------------------------------------------------------------------------- little group, Lorentz, dimension
dev_lg, dev_lor, dev_dim = 0.0, 0.0, 0.0
for n in (4, 5, 6):
    mom = event(n)
    la, lt = all_spinors(mom)
    a0, _, _ = bg_from_spinors(la, lt)
    t = rng.normal(size=n) + 1j * rng.normal(size=n)
    a1, _, _ = bg_from_spinors(la * t[:, None], lt / t[:, None])
    for hel in ("".join("-+"[(k >> (n - 1 - i)) & 1] for i in range(n)) for k in range(2 ** n)):
        x = a0[tuple(1 if c == "+" else 0 for c in hel)]
        if abs(x) < 1e-12 * np.abs(a0).max():
            continue
        w = np.prod([t[i] ** (-2 * (1 if c == "+" else -1)) for i, c in enumerate(hel)])
        dev_lg = max(dev_lg, abs(a1[tuple(1 if c == "+" else 0 for c in hel)] / (w * x) - 1))
    # Lorentz: random boost + rotation
    b = rng.normal(size=3)
    b *= 0.8 / np.linalg.norm(b)
    g = 1 / np.sqrt(1 - b @ b)
    L = np.eye(4)
    L[0, 0], L[0, 1:], L[1:, 0] = g, g * b, g * b
    L[1:, 1:] += (g - 1) * np.outer(b, b) / (b @ b)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R = np.eye(4)
    R[1:, 1:] = q * np.sign(np.linalg.det(q))
    mom2 = mom @ (R @ L).T
    A0 = ordered_amplitudes(mom, all_pol_vectors_spinor(*all_spinors(mom)), [tuple(range(n))])[0]
    A2 = ordered_amplitudes(mom2, all_pol_vectors_spinor(*all_spinors(mom2)), [tuple(range(n))])[0]
    big = np.abs(A0) > 1e-9 * np.abs(A0).max()
    dev_lor = max(dev_lor, np.abs(np.abs(A2[big]) / np.abs(A0[big]) - 1).max())
    # dimension
    lam = 3.7
    A3 = ordered_amplitudes(lam * mom, all_pol_vectors_spinor(*all_spinors(lam * mom)), [tuple(range(n))])[0]
    dev_dim = max(dev_dim, np.abs(np.abs(A3[big]) / (lam ** (4 - n) * np.abs(A0[big])) - 1).max())
record("little-group covariance: A -> t^(-2h) A, complex t, all helicities (n = 4..6)", dev_lg, 1e-10)
record("Lorentz invariance of |A| (boost with |beta| = 0.8 and rotation, n = 4..6)", dev_lor, 1e-10)
record("mass dimension 4 - n: |A(L p)| = L^(4-n) |A(p)| (n = 4..6)", dev_dim, 1e-10)

# --------------------------------------------------------------------------------------- generator closed form vs BG
dev_fg = 0.0
moms = np.stack([event(6) for _ in range(20)])
A = fastgen.amplitudes(moms)
for p in range(len(moms)):
    bg = ordered_amplitudes(moms[p], all_pol_vectors_spinor(*all_spinors(moms[p])), fastgen.ORDERS).T
    dev_fg = max(dev_fg, np.abs(A[p, fastgen.MHV] - bg[fastgen.MHV]).max() / np.abs(bg[fastgen.MHV]).max())
record("generator closed form i<ab>^4 PT = Berends-Giele, 15 MHV helicities x 120 orderings", dev_fg, 1e-10)


# --------------------------------------------------------------------------------------- BCFW
def shifted(la, lt, z):
    """[n 1> shift (BHPZ 2.56): |1^> = |1> - z|n>, |n^] = |n] + z|1]."""
    la2, lt2 = la.astype(complex).copy(), lt.astype(complex).copy()
    n = len(la)
    la2[0] = la[0] - z * la[n - 1]
    lt2[n - 1] = lt[n - 1] + z * lt[0]
    return la2, lt2


def A_shift(la, lt, z, hel):
    a, _, _ = bg_from_spinors(*shifted(la, lt, z))
    return a[tuple(1 if c == "+" else 0 for c in hel)]


def contour(f, center, radius, m=256):
    th = 2 * np.pi * (np.arange(m) + 0.5) / m
    zs = center + radius * np.exp(1j * th)
    return np.mean([f(z) * (z - center) for z in zs])        # (1/2 pi i) \oint f dz


dev_fall, dev_cauchy, dev_res, dev_single = 0.0, 0.0, 0.0, 0.0
for n in (5, 6):
    for _ in range(2):
        mom = event(n)
        la, lt = all_spinors(mom)
        hel = "-" + "+" * (n - 2) + "-"
        A_ = angle(la)
        S_ = square(lt)
        zP = A_[0, 1] / A_[n - 1, 1]                                    # BHPZ (2.58)
        a0 = A_shift(la, lt, 0.0, hel)
        # large-z falloff ~ 1/z
        r1, r2 = 1e3 * abs(zP) + 1e3, 1e4 * abs(zP) + 1e4
        f1, f2 = abs(A_shift(la, lt, r1, hel)), abs(A_shift(la, lt, r2, hel))
        dev_fall = max(dev_fall, abs(np.log(f1 / f2) / np.log(r2 / r1) - 1))
        # Cauchy: residue of A(z)/z at 0 plus residue at z_P = 0 (boundary term absent); single pole
        big = contour(lambda z: A_shift(la, lt, z, hel) / z, 0.0, 50 * (abs(zP) + 1))
        dev_cauchy = max(dev_cauchy, abs(big) / abs(a0))
        rP = contour(lambda z: A_shift(la, lt, z, hel), zP, 1e-3 * abs(zP))
        dev_single = max(dev_single, abs(a0 + rP / zP) / abs(a0))     # A(0) = -Res_{zP} A(z)/z
        # factorized residue: |Res_{zP} A| = |zP| |A_L A_R| / |P^2|, any factorization of P^
        la1, lt1 = shifted(la, lt, zP)
        Phat = np.outer(la1[0], lt1[0]) + np.outer(la[1], lt[1])
        u, sv, vh = np.linalg.svd(Phat)
        lP, ltP = u[:, 0] * np.sqrt(sv[0]), vh[0] * np.sqrt(sv[0])
        br = lambda x, y: x[0] * y[1] - x[1] * y[0]
        sq = lambda x, y: -(x[0] * y[1] - x[1] * y[0])
        AL = abs(sq(lt[1], ltP)) ** 3 / (abs(sq(ltP, lt1[0])) * abs(sq(lt1[0], lt[1])))   # A3(1^-, 2+, -P^+)
        chain = [lP] + [la[k] for k in range(2, n - 1)] + [la[n - 1]]
        den = np.prod([abs(br(chain[k], chain[(k + 1) % len(chain)])) for k in range(len(chain))])
        AR = abs(br(lP, la[n - 1])) ** 4 / den                          # A_(n-1)(P^-, 3+, ..., n^-)
        P2 = abs(mdot(mom[0] + mom[1], mom[0] + mom[1]))
        dev_res = max(dev_res, abs(abs(rP) / (abs(zP) * AL * AR / P2) - 1))
record("BCFW [n1> shift: large-z falloff A(z) ~ 1/z (exponent)", dev_fall, 1e-3)
record("BCFW: no boundary term, (1/2 pi i) \\oint A(z)/z dz over a large circle = 0", dev_cauchy, 1e-8)
record("BCFW: single pole, A(0) = -Res_{z_P} A(z)/z with z_P = <12>/<n2>", dev_single, 1e-8)
record("BCFW: |Res| = |z_P| |A_3(anti-MHV) A_(n-1)(MHV)| / |P^2| (BHPZ 2.59-2.61)", dev_res, 1e-6)

# --------------------------------------------------------------------------------------- no multi-particle poles
fin = 0.0
for n in (6, 7):
    mom = event(n)
    la, lt = all_spinors(mom)
    hel = "-" + "+" * (n - 2) + "-"
    A_ = angle(la)
    for k in range(3, n - 1):                                          # channels P_{1..k}, |P| >= 3
        Pk = sum(np.outer(la[i], lt[i]) for i in range(k))
        Pv = matrix_to_vector(Pk)
        # P^(z) = P - z |n> [1| ;  P^2(z) = P^2 - z <n|P|1] ; zero at z_k
        nP1 = (Pv @ np.diag([1, -1, -1, -1]) @ matrix_to_vector(np.outer(la[n - 1], lt[0])))
        zk = mdot(Pv, Pv) / (2 * nP1)
        near = abs(A_shift(la, lt, zk * (1 + 1e-7), hel)) / abs(A_shift(la, lt, zk * 1.3, hel))
        fin = max(fin, near)
record("no multi-particle poles: |A| at the zero of a shifted P_{1..k}^2 (k >= 3) stays O(1)", fin, 1e2)

# --------------------------------------------------------------------------------------- collinear splitting
from amplab.kinematics import cs_ff_map  # noqa: E402
from amplab.run_checks import insert_leg  # noqa: E402

dev_col = {}
for y in (1e-6, 1e-8, 1e-10):                                          # s_ab = 2 y P.p_k -> 0
    worst = 0.0
    for _ in range(3):
        prev = event(5)                                                # parent P = leg 4, spectator = leg 2
        x = 0.37
        mom6 = insert_leg(prev, 4, 2, *cs_ff_map(prev[4], prev[2], y, x))   # leg 4 -> a (fraction x), new leg 5 -> b
        la6, lt6 = all_spinors(mom6)
        A6 = ordered_amplitudes(mom6, all_pol_vectors_spinor(la6, lt6), [tuple(range(6))])[0]
        A5 = ordered_amplitudes(prev, all_pol_vectors_spinor(*all_spinors(prev)), [tuple(range(5))])[0]
        split = 1 / (np.sqrt(x * (1 - x)) * abs(angle(la6)[4, 5]))
        worst = max(worst, abs(abs(A6[hidx("--++++")]) / (split * abs(A5[hidx("--+++")])) - 1))
    dev_col[y] = worst
print("collinear deviation vs y:", {f"{k:.0e}": f"{v:.1e}" for k, v in dev_col.items()})
record("collinear: |A_6(..,a+,b+)| -> |Split_-(x,a+,b+)| |A_5(..,P+)| (BHPZ 2.7), y = 1e-10", dev_col[1e-10], 1e-4)

OUT.write_text(json.dumps(res, indent=1))
print(f"\n{sum(v['pass_'] for v in res.values())}/{len(res)} pass; written to {OUT.relative_to(Path.cwd())}")
