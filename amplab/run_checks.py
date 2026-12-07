"""Numerical checks of field-theory structure in r(x,h) = |M_FC|^2/|M_LC|^2 for n-gluon amplitudes.

Run from the project root:  python -m amplab.run_checks

Conventions as in Paper I and the notes: |M_FC|^2 = A^dagger C A with the SU(3) trace-basis colour matrix C,
and the planar leading colour |M_LC|^2 = N^n sum_sigma |A_sigma|^2 (AmpliCol's normalization; it reproduces the
8/9 edge of the FASTColor gg->4g data). The SU(N) diagonal sum_sigma C_sigma,sigma |A_sigma|^2 of Frederix and
Vitos differs from it by the constant C_11/N^n.
"""

from math import factorial

import json
import pathlib

import numpy as np

from .color import color_matrix, fc_lc, sun_generators
from .gluon_bg import canonical_orders, ordered_amplitudes
from .kinematics import all_pol_vectors, boost, cs_ff_map, mdot, parity, two_to_n

NC = 3
SQRT_S = 1000.0
T = sun_generators(NC)
_cache = {}


# largest deviations of the symmetry and spinor-representation tests, also written to crosscheck/data/run_checks.json
RESULTS = {}


def setup(n):
    if n not in _cache:
        orders = canonical_orders(n)
        _cache[n] = (orders, color_matrix(T, n, orders))
    return _cache[n]


def amps(mom):
    orders, _ = setup(len(mom))
    return ordered_amplitudes(mom, all_pol_vectors(mom), orders)


def ratio(mom):
    """r = |M_FC|^2/|M_LC|^2 (planar LC) for all helicities as an array (2,)*n, NaN where the amplitude vanishes."""
    n = len(mom)
    _, C = setup(n)
    A = amps(mom)
    FC = fc_lc(A, C)[0]
    LC = NC**n * np.sum(np.abs(A) ** 2, axis=0)
    r = FC / LC
    r[LC < 1e-12 * np.max(LC)] = np.nan
    return r.reshape((2,) * n)


def rel_dev(a, b):
    return np.nanmax(np.abs(a / b - 1))


def header(title):
    print(f"\n=== {title} " + "=" * max(0, 72 - len(title)))


def insert_leg(mom_prev, m, k, pi, pj, pkp):
    """n-point momenta: leg m -> pi, spectator k -> pk', new last leg -> pj."""
    mom = mom_prev.copy()
    mom[m], mom[k] = pi, pkp
    return np.vstack([mom, pj])


def check_4g_fc(rng):
    header("T0  4-gluon full color vs 3 - tu/s^2 - su/t^2 - st/u^2")
    vals = []
    for _ in range(5):
        mom = two_to_n(2, SQRT_S, rng)
        FC, _ = fc_lc(amps(mom), setup(4)[1])
        s, t, u = (2 * mdot(mom[0], mom[i]) for i in (1, 2, 3))
        vals.append(FC.sum() / (3 - t * u / s**2 - s * u / t**2 - s * t / u**2))
    vals = np.array(vals)
    print(f"helicity-summed FC / shape = {vals.mean():.6f}, rel. spread {vals.std() / vals.mean():.1e}")


def check_symmetries(rng, n, npts=4):
    header(f"T1  exact symmetries of r(x,h), n = {n} gluons, {npts} points")
    worst = dict.fromkeys(["helicity flip h->-h", "parity x->Px", "boost",
                           "Bose (all legs, incl. crossing)", "Bose (final-state legs)"], 0.0)
    for _ in range(npts):
        mom = two_to_n(n - 2, SQRT_S, rng)
        r = ratio(mom)
        d = rng.normal(size=3)
        pi = rng.permutation(n)
        pf = np.concatenate([[0, 1], 2 + rng.permutation(n - 2)])
        new = {
            "helicity flip h->-h": rel_dev(np.flip(r), r),
            "parity x->Px": rel_dev(ratio(parity(mom)), r),
            "boost": rel_dev(ratio(boost(mom, 0.6 * d / np.linalg.norm(d))), r),
            "Bose (all legs, incl. crossing)": rel_dev(ratio(mom[pi]), np.transpose(r, pi)),
            "Bose (final-state legs)": rel_dev(ratio(mom[pf]), np.transpose(r, pf)),
        }
        worst = {k: max(worst[k], new[k]) for k in worst}
    for k, v in worst.items():
        print(f"{k:34s} max |r'/r - 1| = {v:.1e}")
    RESULTS[f"T1 exact symmetries of r(x,h), n = {n}"] = {k: float(v) for k, v in worst.items()}


def spectrum(n):
    _, C = setup(n)
    mu, V = np.linalg.eigh(C / NC**n)
    groups = []
    for m in mu:
        if groups and abs(m - groups[-1][0]) < 1e-8 * max(1, abs(m)):
            groups[-1][1] += 1
        else:
            groups.append([m, 1])
    return mu, V, groups


def check_color_spectrum(rng, ns=(4, 5, 6), npts=20):
    header("T2  spectral form r = sum_m mu_m w_m, mu = eigenvalues of C/N^n")
    for n in ns:
        mu, V, groups = spectrum(n)
        print(f"n={n}: {len(mu)} orderings, {len(groups)} distinct mu: "
              + ", ".join(f"{g[0]:.4f}(x{g[1]})" for g in groups))
        rs, ws = [], []
        for _ in range(npts):
            A = amps(two_to_n(n - 2, SQRT_S, rng))
            FC = fc_lc(A, setup(n)[1])[0]
            LC = NC**n * np.sum(np.abs(A) ** 2, axis=0)
            keep = LC > 1e-12 * LC.max()
            proj = np.abs(V.conj().T @ A[:, keep]) ** 2
            w = proj / proj.sum(axis=0)
            assert np.allclose(mu @ w, (FC / LC)[keep])
            splits = np.cumsum([g[1] for g in groups])[:-1]
            ws.append(np.array([blk.sum(axis=0) for blk in np.split(w, splits)]))
            rs.append((FC / LC)[keep])
        rs, ws = np.concatenate(rs), np.concatenate(ws, axis=1)
        active = [f"{g[0]:.4f}" for g, m in zip(groups, ws.max(axis=1)) if m > 1e-12]
        print(f"      physical amplitudes populate {len(active)} of {len(groups)} eigenspaces: {', '.join(active)}; "
              f"r in [{rs.min():.4f}, {rs.max():.4f}]")


def check_gauge_relations(rng, ns=(5, 6, 7)):
    header("T3  Ward-identity consequences: U(1) decoupling, fundamental BCJ, amplitude-space rank")
    for n in ns:
        orders = canonical_orders(n)
        idx = {o: i for i, o in enumerate(orders)}
        mom = two_to_n(n - 2, SQRT_S, rng)
        A = ordered_amplitudes(mom, all_pol_vectors(mom), orders)
        norm2 = np.sum(np.abs(A) ** 2, axis=0)
        keep = norm2 > 1e-24 * norm2.max()
        s = 2 * mdot(mom[:, None, :], mom[None, :, :])
        rest = list(range(2, n))
        ins = [tuple([0] + rest[:k] + [1] + rest[k:]) for k in range(n - 1)]
        u1_terms = np.array([A[idx[o]] for o in ins])
        u1 = np.abs(u1_terms.sum(axis=0)).max() / np.abs(u1_terms).max()
        bcj_terms = np.array([sum(s[1, j] for j in rest[:k]) * A[idx[o]]
                              for k, o in enumerate(ins) if k >= 1])
        bcj = np.abs(bcj_terms.sum(axis=0)).max() / np.abs(bcj_terms).max()
        sv = np.linalg.svd(A[:, keep], compute_uv=False)
        rank = int(np.sum(sv > 1e-10 * sv[0]))
        print(f"n={n}: U(1) residual {u1:.1e}, BCJ residual {bcj:.1e}, rank of A[orderings x helicities] "
              f"= {rank}  ((n-1)! = {len(orders)}, KK (n-2)! = {factorial(n - 2)}, BCJ (n-3)! = {factorial(n - 3)})")


def check_collinear(rng, n, npts=3):
    header(f"T4  collinear g||g, n = {n}: r_n -> r_(n-1)")
    m, k, z = 2, 3, 0.37
    for p in range(npts):
        prev = two_to_n(n - 3, SQRT_S, rng)
        r_prev = ratio(prev)
        devs = []
        for y in (1e-4, 1e-6, 1e-8):
            r = ratio(insert_leg(prev, m, k, *cs_ff_map(prev[m], prev[k], y, z)))
            sel_n = [slice(None)] * n
            sel_n[m] = sel_n[n - 1] = 1
            sel_p = [slice(None)] * (n - 1)
            sel_p[m] = 1
            devs.append(f"y={y:.0e}: {rel_dev(r[tuple(sel_n)], r_prev[tuple(sel_p)]):.1e}")
        print(f"point {p} (i+,j+): max |r_n/r_(n-1) - 1| -> " + ", ".join(devs))


def check_spin_correlations(rng, n=7):
    header(f"T4b mixed-helicity collinear limit (i+,j-), n = {n}: azimuthal dependence")
    prev = two_to_n(n - 3, SQRT_S, rng)
    m, k, z = 2, 3, 0.37
    vals = []
    for v in [(0, 1, 0, 0), (0, 0, 1, 0), (0, .7, .7, .1), (0, -.4, .9, .3), (0, .2, -.5, -.8)]:
        r = ratio(insert_leg(prev, m, k, *cs_ff_map(prev[m], prev[k], 1e-9, z, v=v)))
        sel = [slice(None)] * n
        sel[m], sel[n - 1] = 1, 0
        vals.append(r[tuple(sel)].ravel())
    vals = np.array(vals)
    ok = np.all(np.isfinite(vals), axis=0)
    spread = (vals[:, ok].max(0) - vals[:, ok].min(0)) / vals[:, ok].mean(0)
    print(f"relative azimuthal spread of r_n over helicities of the other legs: "
          f"max {spread.max():.1e}, median {np.median(spread):.1e}  (zero for n <= 6)")


def check_soft(rng, n, npts=2):
    header(f"T5  soft gluon {n}->{n + 1}: eikonal factorization, and r_(n+1) vs r_n")
    orders_n, _ = setup(n)
    orders_N, C_N = setup(n + 1)
    idx_n = {o: i for i, o in enumerate(orders_n)}
    m, k, s_leg = 2, 3, n
    ratios = []
    for p in range(npts):
        prev = two_to_n(n - 2, SQRT_S, rng)
        A_n = amps(prev)
        r_prev = ratio(prev)
        for a, b, v in [(0.6, 0.8, (0, .3, -.7, .2)), (0.2, 1.5, (0, 1, 0, .3)), (1.3, 0.3, (0, -.5, .2, .9))]:
            lam = 1e-7
            mom = insert_leg(prev, m, k, *cs_ff_map(prev[m], prev[k], b * lam, 1 - a * lam, v=v))
            eps = all_pol_vectors(mom)
            A_N = ordered_amplitudes(mom, eps, orders_N)
            A_pred = np.zeros_like(A_N)
            for i, o in enumerate(orders_N):
                pos = o.index(s_leg)
                aa, bb = o[pos - 1], o[(pos + 1) % (n + 1)]
                S = (mdot(eps[s_leg], mom[aa]) / mdot(mom[s_leg], mom[aa])
                     - mdot(eps[s_leg], mom[bb]) / mdot(mom[s_leg], mom[bb]))
                reduced = tuple(l for l in o if l != s_leg)
                A_pred[i] = (A_n[idx_n[reduced]][:, None] * S[None, :]).reshape(-1)
            good = np.abs(A_pred) > 1e-6 * np.abs(A_pred).max()
            kappa = A_N[good] / A_pred[good]
            FCx, LCx = fc_lc(A_N, C_N)
            FCp, LCp = fc_lc(A_pred, C_N)
            keep = (LCx > 1e-12 * LCx.max()) & (LCp > 1e-12 * LCp.max())
            dev_r = np.max(np.abs((FCx[keep] / LCx[keep]) / (FCp[keep] / LCp[keep]) - 1))
            if a == 0.6:
                print(f"point {p}: A_(n+1)/(S A_n) = {np.mean(kappa):.4f} (spread {np.std(kappa) / abs(np.mean(kappa)):.1e}), "
                      f"max |r_(n+1)/R_soft - 1| = {dev_r:.1e}")
            rs = ratio(mom)
            ratios.append(np.concatenate([(rs[..., hs] / r_prev).ravel() for hs in (0, 1)]))
    ratios = np.concatenate(ratios)
    ratios = ratios[np.isfinite(ratios)]
    print(f"soft limit r_(n+1)/r_n over soft directions and helicities: "
          f"[{ratios.min():.6f}, {ratios.max():.6f}]  <- not a closed constraint on r")


def check_planar_sectors(rng):
    header("T6  r = 1 - 1/N^2 for n <= 5; range for n = 6, 7")
    for n, npts in ((4, 5), (5, 5), (6, 40), (7, 6)):
        vals = []
        for _ in range(npts):
            r = ratio(two_to_n(n - 2, SQRT_S, rng))
            vals.append(r[np.isfinite(r)])
        vals = np.concatenate(vals)
        print(f"n={n}: r in [{vals.min():.6f}, {vals.max():.6f}], fraction below 8/9: "
              f"{np.mean(vals < 8 / 9 - 1e-9):.3f}  ({len(vals)} values)")


def check_spinor_representation(rng, n=6):
    header(f"T7  spinor representation A_sigma = i Phi_h Ahat_sigma G_sigma, n = {n}")
    from .relations import bcj_basis
    from .spinors import all_pol_vectors_spinor, all_spinors, angle, helicity_prefactor, parke_taylor

    orders = canonical_orders(n)
    mom = two_to_n(n - 2, SQRT_S, rng)
    la, lt = all_spinors(mom)
    ang = angle(la)
    A = ordered_amplitudes(mom, all_pol_vectors_spinor(la, lt), orders)
    A_q = ordered_amplitudes(mom, all_pol_vectors_spinor(la, lt, qref=(1.0, -0.6, 0.0, 0.8)), orders)
    t = np.exp(1j * rng.uniform(0, 2 * np.pi, n))
    la2, lt2 = la * t[:, None], lt / t[:, None]
    A_t = ordered_amplitudes(mom, all_pol_vectors_spinor(la2, lt2), orders)
    ang2 = angle(la2)
    g_mhv, lg, par = [], 0.0, 0.0
    for h in range(2**n):
        bits = [(h >> (n - 1 - l)) & 1 for l in range(n)]
        k = bits.count(0)
        if k not in (2, 3):
            continue
        G = np.array([A[i, h] / (1j * helicity_prefactor(ang, bits) * parke_taylor(ang, o)) for i, o in enumerate(orders)])
        G2 = np.array([A_t[i, h] / (1j * helicity_prefactor(ang2, bits) * parke_taylor(ang2, o)) for i, o in enumerate(orders)])
        lg = max(lg, np.max(np.abs(G2 - G)) / np.max(np.abs(G)))
        if k == 2:
            g_mhv.append(G)
        eta = A[:, (2**n - 1) ^ h] / np.conj(A[:, h])
        par = max(par, np.max(np.abs(eta / eta[0] - 1)))
    g_mhv = np.concatenate(g_mhv)
    print(f"reference-spinor (gauge) independence   max|dA|/max|A| = {np.max(np.abs(A_q - A)) / np.max(np.abs(A)):.1e}")
    print(f"MHV sector: G = 1 exactly               max|G - 1| = {np.max(np.abs(g_mhv - 1)):.1e}")
    print(f"little-group invariance of G (MHV+NMHV) max rel. change = {lg:.1e}")
    print(f"parity: A(x,-h)/conj(A(x,h)) common to all orderings, max deviation = {par:.1e}")
    RESULTS["T7 spinor representation, n = 6"] = {
        "reference-spinor (gauge) independence": float(np.max(np.abs(A_q - A)) / np.max(np.abs(A))),
        "MHV sector: G = 1": float(np.max(np.abs(g_mhv - 1))), "little-group invariance of G": float(lg),
        "parity: A(x,-h)/conj(A(x,h)) common to all orderings": float(par)}
    for m in (5, 6):
        o_m = canonical_orders(m)
        mm = two_to_n(m - 2, SQRT_S, rng)
        l_m, t_m = all_spinors(mm)
        A_m = ordered_amplitudes(mm, all_pol_vectors_spinor(l_m, t_m), o_m)
        Q = bcj_basis(mm, o_m)
        keep = np.sum(np.abs(A_m) ** 2, 0) > 1e-20 * np.max(np.sum(np.abs(A_m) ** 2, 0))
        res = np.linalg.norm(A_m[:, keep] - Q @ (Q.conj().T @ A_m[:, keep]), axis=0) / np.linalg.norm(A_m[:, keep], axis=0)
        print(f"U(1)+BCJ projector, n={m}: subspace dim {Q.shape[1]} (= (n-3)! = {factorial(m - 3)}), "
              f"max |A - Pi A|/|A| = {res.max():.1e}")


def check_chy_sectors(rng, npts=6):
    header("T8  CHY scattering equations, 4D helicity sectors and the RSV formula (n=6)")
    import warnings
    from . import chy
    from .relations import relation_matrix
    from .spinors import all_pol_vectors_spinor, all_spinors
    o6 = canonical_orders(6)
    mom = np.stack([two_to_n(4, SQRT_S, rng) for _ in range(npts)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sig, dg = chy.solve(mom)
        pt = chy.pt_vectors(sig, o6)  # (P, 6 solutions, 120)
        A_rsv = chy.nmhv_amplitudes(mom, o6, [h for h in range(64) if bin(h).count("1") == 3], sig=sig)
    rel = span = mhv = rsv = 0.0
    nmhv = [h for h in range(64) if bin(h).count("1") == 3]
    for p in range(npts):
        V = pt[p].T / np.abs(pt[p].T).max(0)
        L = relation_matrix(mom[p], o6)
        rel = max(rel, np.abs((L / np.abs(L).max(1, keepdims=True)) @ V).max())
        l6, t6 = all_spinors(mom[p])
        A = ordered_amplitudes(mom[p], all_pol_vectors_spinor(l6, t6), o6)
        for h in range(64):
            a, k = A[:, h], bin(h).count("1")
            if k in (2, 4):  # anti-MHV / MHV: proportional to PT on the anti-MHV / MHV solution
                v = pt[p, 0 if k == 4 else 5]
                mhv = max(mhv, np.linalg.norm(a - v * (v.conj() @ a) / (v.conj() @ v)) / np.linalg.norm(a))
            if k == 3:
                B = pt[p, 1:5].T
                span = max(span, np.linalg.norm(B @ np.linalg.lstsq(B, a, rcond=None)[0] - a) / np.linalg.norm(a))
        ref = A[:, nmhv].T
        rsv = max(rsv, np.abs(A_rsv[p] - ref).max() / np.abs(ref).max())
    print(f"solver: {dg['ok'].sum()}/{npts} points with all 6 solutions, NMHV residual max {dg['residual'].max():.1e}")
    print(f"PT(zeta) on every solution obeys U(1)+BCJ: max residual {rel:.1e}")
    print(f"MHV / anti-MHV amplitudes = c PT(lambda) / c PT(lambda~): max rel. residual {mhv:.1e}")
    print(f"NMHV amplitudes lie in the span of the 4 NMHV-sector PT vectors: max rel. residual {span:.1e}")
    print(f"RSV closed form (C = {chy.C_RSV}) vs BG, 20 NMHV helicities x 120 orderings: max rel. error {rsv:.1e}")


def main():
    rng = np.random.default_rng(2026)
    check_spinor_representation(rng)
    check_4g_fc(rng)
    for n in (5, 6):
        check_symmetries(rng, n)
    check_color_spectrum(rng)
    check_gauge_relations(rng)
    for n in (6, 7):
        check_collinear(rng, n)
    check_spin_correlations(rng)
    for n in (5, 6):
        check_soft(rng, n)
    check_planar_sectors(rng)
    check_chy_sectors(rng)
    out = pathlib.Path(__file__).resolve().parents[1] / "crosscheck" / "data" / "run_checks.json"
    if out.parent.is_dir():
        out.write_text(json.dumps(RESULTS, indent=1) + "\n")


if __name__ == "__main__":
    main()
