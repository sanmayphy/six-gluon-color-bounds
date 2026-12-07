"""Double-line diagrams of the six-gluon colour factor C_N[sigma, tau] (Paper I, App. H, Fig. 5).

Build:  cd docs/paper/theory_prd_paper/figures && python3 make_fig_genus.py && latexmk -pdf fig_genus.tex

Conventions of Paper I (BHPZ): t_sigma = Tr(T^{a_sigma_1} ... T^{a_sigma_n}) with Tr(T^a T^b) = delta^{ab} and the Fierz
identity sum_{a=0}^{N^2-1} T^a_ij T^a_kl = delta_il delta_jk.  The figure is drawn as Fig. 80.4 of Srednicki's textbook.

Left comb: the trace of sigma, gluon sigma_k at height k (k = 0..n-1 from the top).  The spine segment above position k
carries i_k, the row index of that generator, and the one below carries i_{k+1}, its column index (i_n = i_0, carried by
the outer loop).  Right comb: the complex conjugate of the trace of tau, gluon tau_k at height k.  Since conj(T_ij) = T_ji,
the segment above position k carries j_k, the column index of that generator, and the one below j_{k+1}, its row index.
For gluon m at left position p and right position q the Fierz identity sets i_p = j_q (the upper lines of the double
line) and i_{p+1} = j_{q+1} (the lower lines).  Every class of identified indices is one closed index loop, a factor N.

index_loops() and build_tex() are imported by proof_check/checks/check_03d_genus_app.py [C3.23], which compares the loops
with explicit U(N) index sums and with c(sigma^ tau^-1), and the source on disk with build_tex().
"""

import pathlib

N_GLUONS = 6
SIGMA = (1, 2, 3, 4, 5, 6)
# (label, tau, where the double line of each moving gluon starts its jog).  A swapped pair must cross; the jog starts of
# the two partners differ by less than the jog length, so that their runs at equal heights never overlap, and by enough
# that the crossing point stays clear of the double line of gluon 4, which runs straight across in panel (c).
PANELS = [("a", (1, 2, 3, 4, 5, 6), {}),
          ("b", (1, 2, 4, 3, 5, 6), {3: 1.14, 4: 1.14}),
          ("c", (1, 6, 5, 4, 3, 2), {3: 0.55, 5: 0.90, 2: 1.30, 6: 1.45})]
COLOURS = ["0072B2", "D55E00", "009E73", "CC79A7", "E69F00", "56B4E9"]   # Okabe-Ito, colour-blind safe


def index_loops(sigma, tau):
    """Classes of the indices i_0..i_{n-1} (left) and j_0..j_{n-1} (right) identified by the Fierz identity."""
    n = len(sigma)
    parent = {("i", k): ("i", k) for k in range(n)} | {("j", k): ("j", k) for k in range(n)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for m in sigma:
        p, q = sigma.index(m), tau.index(m)
        for a, b in ((("i", p), ("j", q)), (("i", (p + 1) % n), ("j", (q + 1) % n))):
            parent[find(a)] = find(b)
    classes = {}
    for x in parent:
        classes.setdefault(find(x), []).append(x)
    # order the loops by their first left index, so that the outer loop (i_0) comes first
    loops = sorted((sorted(c) for c in classes.values()), key=lambda c: min(k for s, k in c if s == "i"))
    return {x: num for num, c in enumerate(loops) for x in c}, len(loops)


def tikz_panel(label, tau, jogs, x0):
    n = len(SIGMA)
    loop_of, n_loops = index_loops(SIGMA, tau)
    col = {x: f"c{loop_of[x]}" for x in loop_of}
    W, dy, d, s, out = 2.9, 0.56, 0.085, 0.42, 0.36          # width, spacing, half-gap, stub, outer-loop offset
    y = [-dy * k for k in range(n)]
    L = [f"% panel ({label}): tau = {tau}, {n_loops} index loops"]
    X = lambda v: f"{x0 + v:.3f}"
    # double lines, each drawn with a white halo so that crossings read as over and under.  A double line that changes
    # height jogs over a fixed length; the jogs of different gluons start at different places, so that no three double
    # lines meet in one point (with straight lines every reversed block would pass through a single point).
    movers = [m for m in SIGMA if SIGMA.index(m) != tau.index(m)]
    jog = 0.62
    span = W - 2 * s - 0.2 - jog
    for m in SIGMA:
        p, q = SIGMA.index(m), tau.index(m)
        if m in jogs:
            xa = jogs[m]
        elif m in movers:
            r = movers.index(m)
            xa = s + 0.1 + (span * r / (len(movers) - 1) if len(movers) > 1 else span / 2)
        else:
            xa = s
        for sgn, idx in ((+1, ("i", p)), (-1, ("i", (p + 1) % n))):
            ya, yb = y[p] + sgn * d, y[q] + sgn * d
            L.append(f"\\draw[idx={col[idx]}] ({X(0)},{ya:.3f}) -- ({X(xa)},{ya:.3f}) -- ({X(xa + jog)},{yb:.3f}) -- "
                     f"({X(W)},{yb:.3f});")
    # arrows on the stubs of both combs.  An index line keeps its direction: away from the trace of sigma on the upper line and
    # towards it on the lower line, hence towards the conjugate trace of tau on the upper line and away from it on the lower line.
    for k in range(n):
        L.append(f"\\draw[arr={col[('i', k)]}] ({X(0.02)},{y[k] + d:.3f}) -- ({X(s - 0.02)},{y[k] + d:.3f});")
        L.append(f"\\draw[arr={col[('i', (k + 1) % n)]}] ({X(s - 0.02)},{y[k] - d:.3f}) -- ({X(0.02)},{y[k] - d:.3f});")
        L.append(f"\\draw[arr={col[('j', k)]}] ({X(W - s + 0.02)},{y[k] + d:.3f}) -- ({X(W - 0.02)},{y[k] + d:.3f});")
        L.append(f"\\draw[arr={col[('j', (k + 1) % n)]}] ({X(W - 0.02)},{y[k] - d:.3f}) -- ({X(W - s + 0.02)},{y[k] - d:.3f});")
    # spines: the left one runs down, the right one up
    for k in range(1, n):
        L.append(f"\\draw[spine={col[('i', k)]}] ({X(0)},{y[k - 1] - d:.3f}) -- ({X(0)},{y[k] + d:.3f});")
        L.append(f"\\draw[spine={col[('j', k)]}] ({X(W)},{y[k] + d:.3f}) -- ({X(W)},{y[k - 1] - d:.3f});")
    top, bot = y[0] + 0.30, y[-1] - 0.30
    L.append(f"\\draw[spine={col[('i', 0)]},rounded corners=3pt] ({X(0)},{y[-1] - d:.3f}) -- ({X(0)},{bot:.3f}) -- "
             f"({X(-out)},{bot:.3f}) -- ({X(-out)},{top:.3f}) -- ({X(0)},{top:.3f}) -- ({X(0)},{y[0] + d:.3f});")
    L.append(f"\\draw[spine={col[('j', 0)]},rounded corners=3pt] ({X(W)},{y[0] + d:.3f}) -- ({X(W)},{top:.3f}) -- "
             f"({X(W + out)},{top:.3f}) -- ({X(W + out)},{bot:.3f}) -- ({X(W)},{bot:.3f}) -- ({X(W)},{y[-1] - d:.3f});")
    for k in range(n):
        L.append(f"\\node[gl,anchor=east] at ({X(-out - 0.06)},{y[k]:.3f}) {{{SIGMA[k]}}};")
        L.append(f"\\node[gl,anchor=west] at ({X(W + out + 0.06)},{y[k]:.3f}) {{{tau[k]}}};")
    L.append(f"\\node[hd] at ({X(0)},{top + 0.28:.3f}) {{$t_\\sigma$}};")
    L.append(f"\\node[hd] at ({X(W)},{top + 0.28:.3f}) {{$\\overline{{t_\\tau}}$}};")
    tau_s = ",".join(map(str, tau))
    power = {6: "N^6", 4: "N^4", 2: "N^2"}[n_loops]
    genus = (n - n_loops) // 2
    L.append(f"\\node[pcap] at ({X(W / 2)},{bot - 0.42:.3f}) {{({label})\\ $\\tau=({tau_s})$}};")
    L.append(f"\\node[pcap] at ({X(W / 2)},{bot - 0.86:.3f}) {{{n_loops} loops: ${power}$, $g={genus}$}};")
    return L, n_loops


def build_tex():
    """The TikZ source of the figure and the number of index loops in each panel."""
    body, counts = [], []
    for i, (label, tau, jogs) in enumerate(PANELS):
        lines, n_loops = tikz_panel(label, tau, jogs, i * 4.75)
        body += lines
        counts.append(n_loops)
    assert counts == [6, 4, 2], counts
    colours = "\n".join(f"\\definecolor{{c{k}}}{{HTML}}{{{h}}}" for k, h in enumerate(COLOURS))
    tex = rf"""% Double-line diagrams of C_N[sigma,tau] for six gluons (Paper I, App. H).  Generated by make_fig_genus.py; do not edit.
\documentclass[tikz,border=3pt]{{standalone}}
\usepackage{{amsmath}}
\usetikzlibrary{{arrows.meta}}
{colours}
\begin{{document}}
\begin{{tikzpicture}}[
  idx/.style={{draw=#1, line width=0.75pt, line cap=round, line join=round, preaction={{draw=white, line width=2.3pt}}}},
  spine/.style={{draw=#1, line width=0.75pt, line cap=round, line join=round}},
  arr/.style={{draw=#1, line width=0.75pt, -{{Stealth[length=1.5mm,width=1.3mm]}}}},
  gl/.style={{font=\footnotesize, inner sep=1pt}},
  hd/.style={{font=\small, inner sep=1pt}},
  pcap/.style={{font=\small, inner sep=1pt}}
]
{chr(10).join(body)}
\end{{tikzpicture}}
\end{{document}}
"""
    return tex, counts


def main():
    tex, counts = build_tex()
    (pathlib.Path(__file__).resolve().parent / "fig_genus.tex").write_text(tex)
    print("loops per panel:", counts)


if __name__ == "__main__":
    main()
