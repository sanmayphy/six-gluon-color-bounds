"""Figure: the MHV colour floor and its equality locus (Corollary cor:locus, Theorem thm:sos, conjecture n = 7).

x: Moebius-invariant distance from the equality locus (n-1 concyclic spinors),
   nu = min_i max_k |Im chi_k| / |chi_k| over the cross ratios chi_k of the n-1 celestial coordinates other than i;
y: Gamma_1 / L, the excess above the floor (r = (1 - 1/N^2)(1 + Gamma_1/(N^2 L)) at n = 6, 7).
n = 6: physical 2 -> 4 events of the cross-check sample (spinors lambda); n = 7: random complex punctures.
Outputs: docs/figures/fig_equality_locus.pdf (copied to docs/paper/theory_prd_paper/figures for Paper I, theory only since 2026-12-05; the frozen
combined paper docs/paper/prd_paper keeps its copy; the archived Letter keeps
its own copy in docs/paper/figures), crosscheck/data/equality_locus.json

Usage: python -m crosscheck.equality_locus_figure
"""

import json
import shutil

import matplotlib.pyplot as plt
import numpy as np

from amplab.chy import pt_vectors, spinors_batch
from crosscheck import plot_style as ps
from crosscheck.mhv_allpoint import cycle_matrix, partial_sums
from crosscheck.plot_style import BLUE, ORANGE

INK = "black"


def locus_distance(x):
    """x: homogeneous points (P, n, 2). Distance from the (n-1)-concyclic locus via bracket cross ratios."""
    n = x.shape[1]
    br = lambda a, b: x[:, a, 0] * x[:, b, 1] - x[:, a, 1] * x[:, b, 0]
    best = np.full(len(x), np.inf)
    for i in range(n):
        o = [k for k in range(n) if k != i]
        a, b, c = o[:3]
        worst = np.zeros(len(x))
        for k in o[3:]:
            cr = br(a, c) * br(b, k) / (br(a, k) * br(b, c))
            worst = np.maximum(worst, np.abs(cr.imag) / np.abs(cr))
        best = np.minimum(best, worst)
    return best


AQUA = ps.GREEN


def approach(n, cyc, orders, rng, n_base=6, eps=np.logspace(-6, -0.5, 23)):
    """Gamma_1/L along controlled approaches to the locus: n-1 real punctures get imaginary parts eps * xi."""
    curves = []
    for _ in range(n_base):
        base = rng.normal(size=n) + 0j
        base[-1] += 1j * rng.normal()                       # the free puncture, generic
        xi = rng.normal(size=n)
        xi[-1] = 0
        z = base[None, :] + 1j * eps[:, None] * xi[None, :]
        V = pt_vectors(np.stack([np.ones_like(z), z], -1), orders)
        curves.append(partial_sums(V, cyc, n)[0])
    return eps, np.array(curves)


def main():
    rng = np.random.default_rng(6)
    out = {}
    ps.use()
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 11.5))
    a = ax[0]
    for n, color in ((6, BLUE), (7, ORANGE), (8, AQUA)):
        orders, cyc = cycle_matrix(n)
        eps, G = approach(n, cyc, orders, rng)
        slopes = [np.polyfit(np.log10(eps[:12]), np.log10(g[:12]), 1)[0] for g in G]
        out[f"approach_n{n}"] = dict(slopes=[float(s) for s in slopes], min=float(G.min()))
        for k, g in enumerate(G):
            a.loglog(eps, g, color=color, lw=1.6, alpha=0.85, label=f"$n={n}$" if k == 0 else None)
        print(f"n={n}: approach slopes {np.round(slopes, 3)}; min Gamma_1/L {G.min():.2e}")
    a.loglog(eps, 0.3 * eps ** 2, color=INK, lw=1.6, ls="--", label=r"$\propto\epsilon^2$")
    a.set_xlabel(r"displacement $\epsilon$ from $n-1$ concyclic points")
    a.set_ylabel(r"$\Gamma_1/L$")
    a.set_title("(a) controlled approach to the equality locus", loc="left")
    a.legend(loc="upper left")
    # (b) physical n = 6 events
    b = ax[1]
    orders, cyc = cycle_matrix(6)
    mom = np.load("crosscheck/data/events.npz")["mom"][:4000]
    la, _ = spinors_batch(mom)
    V = pt_vectors(la, orders)
    g1 = partial_sums(V, cyc, 6)[0]
    d = locus_distance(la)
    ok = (g1 > 0) & (d > 0)
    x, y = np.log10(d[ok]), np.log10(g1[ok])
    ps.hist2d(b, x, y, bins=[np.linspace(x.min(), x.max(), 45), np.linspace(y.min(), y.max(), 45)],
              label="events per bin")
    b.set_xlabel(r"$\log_{10}$ distance from the equality locus $\nu$")
    b.set_ylabel(r"$\log_{10}\,\Gamma_1/L = \log_{10}\,9\,(r_{\rm MHV}/(8/9)-1)$")
    b.set_title("(b) $n=6$, physical $2\\to4$ events", loc="left")
    out["physical_n6"] = dict(points=int(len(d)), min_gamma1_over_L=float(g1.min()),
                              corr_loglog=float(np.corrcoef(x, y)[0, 1]))
    fig.tight_layout(h_pad=2.0)
    fig.savefig("docs/figures/fig_equality_locus.pdf")
    shutil.copy("docs/figures/fig_equality_locus.pdf", "docs/paper/theory_prd_paper/figures/fig_equality_locus.pdf")
    with open("crosscheck/data/equality_locus.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
