"""Part 3, Sec. 3.6: Paper I's Appendix H, double lines and six gluons (tags C3.23-C3.25).

C3.23 checks the double-line identifications behind Paper I's Eq. (H1) and its Fig. 5.  The figure is drawn by
docs/paper/theory_prd_paper/figures/make_fig_genus.py; this check imports its index_loops() and build_tex() on purpose, to test the code
that colours the figure against explicit U(N) index sums.  Everything else is rebuilt from the definitions in common.py.
C3.23a follows the arrows of Figs. 5 and 7 through their TikZ sources.

C3.24 checks Statement st:bmn, Paper I's Eq. (H6): the free two-point function of Tr Z^n by brute-force Wick contraction.

C3.25 reads Eqs. (H5) and (H7) and the numbers in the text around them from Paper I's source and compares them with the
enumeration of all orderings and with the spectrum of the colour matrix.
"""

import itertools
import math
import pathlib
import re
import sys

import numpy as np
import sympy as sp

from common import (C_N_matrix, PT, check, summary, un_generators, O, hat, compose, inverse, cycles, latex_expr, paper_display, paper_text,
                    reverse, trace_tensor)

FIGDIR = pathlib.Path(__file__).resolve().parents[2] / "docs" / "paper" / "theory_prd_paper" / "figures"
sys.path.insert(0, str(FIGDIR))
import make_fig_genus as fig  # noqa: E402


def c_pair(s, t):
    """c(sigma-hat tau-hat^{-1})."""
    return cycles(compose(hat(s), inverse(hat(t))))


SIGMA = (1, 2, 3, 4, 5, 6)

# ----------------------------------------------------------------------------------------------- C3.23
ok, notes = True, []
# (i) the Fierz identity with one generator conjugated, Eq. (3.dlrows)
for N in (2, 3):
    T = np.array(un_generators(N))
    lhs = np.einsum("aij,akl->ijkl", T, T.conj())
    rhs = np.einsum("ik,jl->ijkl", np.eye(N), np.eye(N))
    ok &= np.abs(lhs - rhs).max() < 1e-12
# (ii) the figure's identifications against c(sigma-hat tau-hat^-1) and against explicit U(2) index sums, all 120 orderings
T2 = np.array(un_generators(2))
t_sigma = trace_tensor(T2, SIGMA)
genus_count = {}
for tau in O(6):
    _, loops = fig.index_loops(SIGMA, tau)
    c = c_pair(SIGMA, tau)
    explicit = np.sum(t_sigma * np.conj(trace_tensor(T2, tau)))
    ok &= loops == c and abs(explicit - 2 ** c) < 1e-9
    genus_count[(6 - c) // 2] = genus_count.get((6 - c) // 2, 0) + 1
# U(3) for the three panels
T3 = np.array(un_generators(3))
t3 = trace_tensor(T3, SIGMA)
for _, tau, _ in fig.PANELS:
    explicit = np.sum(t3 * np.conj(trace_tensor(T3, tau)))
    ok &= abs(explicit - 3 ** c_pair(SIGMA, tau)) < 1e-6
# (iii) the loops of the three panels, as listed in Sec. 3.6 (0-based heights here)
expect = {
    "a": [{("i", k), ("j", k)} for k in range(6)],
    "b": [{("i", 0), ("j", 0)}, {("i", 1), ("j", 1)}, {("i", 2), ("i", 3), ("i", 4), ("j", 2), ("j", 3), ("j", 4)},
          {("i", 5), ("j", 5)}],
    "c": [{("i", 0), ("i", 2), ("i", 4), ("j", 0), ("j", 2), ("j", 4)}, {("i", 1), ("i", 3), ("i", 5), ("j", 1), ("j", 3), ("j", 5)}],
}
for label, tau, _ in fig.PANELS:
    loop_of, n_loops = fig.index_loops(SIGMA, tau)
    classes = {}
    for x, k in loop_of.items():
        classes.setdefault(k, set()).add(x)
    got = sorted(map(sorted, classes.values()))
    ok &= got == sorted(map(sorted, expect[label])) and n_loops == {"a": 6, "b": 4, "c": 2}[label]
ok &= fig.PANELS[2][1] == reverse(SIGMA)
# (iv) the figure source on disk is the script's output
ok &= (FIGDIR / "fig_genus.tex").read_text() == fig.build_tex()[0]
# (v) the examples of the paper, and the row (H5)
for tau, g in (((1, 2, 4, 3, 5, 6), 1), ((1, 4, 5, 2, 3, 6), 1), ((1, 5, 3, 4, 2, 6), 1), (reverse(SIGMA), 2)):
    ok &= (6 - c_pair(SIGMA, tau)) // 2 == g
ok &= genus_count == {0: 1, 1: 35, 2: 84} and math.comb(6, 3) + math.comb(6, 4) == 35
check("C3.23", "double lines: sum_a T_ij conj(T_kl) = d_ik d_jl (N = 2, 3); the figure's identifications i_p = j_q, "
      "i_(p+1) = j_(q+1) give c(s^ t^-1) loops = explicit U(2) sums for all 120 orderings (U(3) for the panels); panels "
      "6/4/2 loops with the stated classes; fig_genus.tex up to date; examples; row 1 + 35 + 84", ok)

# ----------------------------------------------------------------------------------------------- C3.23a
# the arrows of the double-line figures, Figs. 5 and 7, read from their TikZ sources
PT_ = r"\((-?[\d.]+),(-?[\d.]+)\)"
STYLE_ = r"\\draw\[(idx|arr|spine)=(c\d)(?:,rounded corners=3pt)?\] ((?:" + PT_ + r"(?: -- )?)+);"


def arrow_loops(panel, n):
    """The number of index loops that the arrows of a panel close, after checking every arrow."""
    items = [(m.group(1), m.group(2), [tuple(map(float, p)) for p in re.findall(PT_, m.group(3))]) for m in re.finditer(STYLE_, panel)]
    lines = [(c, p) for kind, c, p in items if kind == "idx"]
    arrows = [(c, p) for kind, c, p in items if kind == "arr"]
    spines = [(c, p) for kind, c, p in items if kind == "spine"]
    assert len(lines) == 2 * n and len(arrows) == 4 * n and len(spines) == 2 * n and all(len(p) == 2 for _, p in arrows), (len(lines), len(arrows), len(spines))
    left, right = min(p[0][0] for _, p in lines), max(p[-1][0] for _, p in lines)
    heights = {left: sorted((p[0][1] for _, p in lines), reverse=True), right: sorted((p[-1][1] for _, p in lines), reverse=True)}
    follow = {}                                                        # directed steps between the ends of the lines
    for c, p in lines:
        assert len(p) == 4 and p[0][0] == left and p[3][0] == right and p[0][1] == p[1][1] and p[2][1] == p[3][1], p
        at = []
        for x, lo, hi in ((left, p[0][0], p[1][0]), (right, p[2][0], p[3][0])):
            y = p[0][1] if x == left else p[3][1]
            near = [(ca, q) for ca, q in arrows if q[0][1] == q[1][1] == y and abs((q[0][0] + q[1][0]) / 2 - x) < (right - left) / 2]
            assert len(near) == 1 and near[0][0] == c, ("one arrow in the colour of the line", x, y, near)
            xs = [near[0][1][0][0], near[0][1][1][0]]
            assert lo <= min(xs) and max(xs) <= hi and abs(xs[0] - xs[1]) > 0.15, ("on the straight end", x, y)
            at.append(1 if xs[1] > xs[0] else -1)
        assert at[0] == at[1], ("the same direction at both ends", p)
        # left: the generator T_ij at position k has its row index on the upper and its column index on the lower line; right: conj(T_kl) = T_lk
        # has them on the lower and the upper line.  Row indices leave a trace, column indices enter it.
        row_left, row_right = heights[left].index(p[0][1]) % 2 == 0, heights[right].index(p[3][1]) % 2 == 1
        assert at[0] == (1 if row_left else -1) and at[1] == (-1 if row_right else 1), ("row indices leave and column indices enter the trace", p)
        a_, b_ = (left, p[0][1]), (right, p[3][1])
        follow[a_ if at[0] > 0 else b_] = b_ if at[0] > 0 else a_
    starts = set(follow)
    for _, p in spines:                                                # every spine piece joins an incoming to an outgoing line
        u, v = p[0], p[-1]
        assert u[0] == v[0] and u[0] in (left, right) and (u in starts) != (v in starts), ("spine", u, v)
        into, out = (v, u) if u in starts else (u, v)
        assert into not in follow
        follow[into] = out
    assert len(follow) == 4 * n and len(set(follow.values())) == 4 * n
    seen, loops = set(), 0
    for x in follow:
        if x not in seen:
            loops += 1
            while x not in seen:
                seen.add(x)
                x = follow[x]
    return loops


ok, why = True, []
for name, n, want in (("fig_genus.tex", 6, [6, 4, 2]), ("fig_cancel.tex", 5, [1, 1])):
    panels = (FIGDIR / name).read_text().split("% panel (")[1:]
    try:
        got = [arrow_loops(p, n) for p in panels]
    except (AssertionError, KeyError, ValueError) as e:
        got = [repr(e)[:150]]
    if got != want:
        why.append((name, got))
        ok = False
taus = [re.findall(r"\\tau=\(([\d,]+)\)", (FIGDIR / name).read_text()) for name in ("fig_genus.tex", "fig_cancel.tex")]
ok &= [[c_pair(tuple(range(1, n + 1)), tuple(map(int, t.split(",")))) for t in ts] for n, ts in ((6, taus[0]), (5, taus[1]))] == [[6, 4, 2], [1, 1]]
ok &= "The arrows show the direction of the index lines at both traces." in paper_text()
check("C3.23a", "arrows of Figs. 5 and 7: one at each end of every index line, in its colour, on its straight part and in the same direction; row indices leave and column "
      "indices enter each trace (conj(T_kl) = T_lk on the right); following them closes 6, 4, 2 and 1, 1 loops = c(s^ t^-1); caption of Fig. 5", ok)
for w in why:
    print("   ", w)

# ----------------------------------------------------------------------------------------------- C3.24
Nsym = sp.symbols("N")
ok = True
for n in range(1, 8):
    sigma = tuple(range(1, n + 1))
    # Wick contractions of Tr Z^n with conj(Tr Z^n): bijection b from positions p of the first trace to positions q of the
    # second; the propagator <Z_ij conj(Z_kl)> = d_ik d_jl identifies i_p = j_q and i_(p+1) = j_(q+1)
    hist = {}
    for b in itertools.permutations(range(n)):
        parent = list(range(2 * n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for p in range(n):
            q = b[p]
            parent[find(p)] = find(n + q)
            parent[find((p + 1) % n)] = find(n + (q + 1) % n)
        f = len({find(x) for x in range(2 * n)})
        hist[f] = hist.get(f, 0) + 1
    wick = sum(cnt * Nsym ** f for f, cnt in hist.items())
    rows = n * sum(Nsym ** c_pair(sigma, tau) for tau in O(n))
    closed = (sp.prod([Nsym + k for k in range(n + 1)]) - sp.prod([Nsym - k for k in range(n + 1)])) / (n + 1)
    ok &= sp.expand(wick - rows) == 0 and sp.expand(wick - closed) == 0
    # Kristjansen-Plefka-Semenoff-Staudacher Eq. (2.4) in Gamma functions, at integers N > n
    for N in range(n + 1, n + 5):
        kpss = sp.Rational(1, n + 1) * (sp.factorial(N + n) / sp.factorial(N - 1) - sp.factorial(N) / sp.factorial(N - n - 1))
        ok &= sp.simplify(closed.subs(Nsym, N) - kpss) == 0
    # the genus-one coefficient n * binom(n+1, 4)
    ok &= sp.Poly(sp.expand(wick), Nsym).coeff_monomial(Nsym ** (n - 2)) == n * math.comb(n + 1, 4) if n >= 2 else True
check("C3.24", "<Tr Z^n conj(Tr Z^n)> by brute-force Wick contraction (n = 1..7, N symbolic) = n sum_tau N^c(s^ t^-1) = "
      "[prod (N+k) - prod (N-k)]/(n+1); = Gamma form of KPSS Eq. (2.4) at integers N > n; genus-one coefficient "
      "n binom(n+1,4)", ok)

# ----------------------------------------------------------------------------------------------- C3.25
ok, txt = True, paper_text()
ns, gs, ks, ms, js = sp.symbols("n g k m j")
# the bracket of Eq. (H7) as the paper defines it: the coefficient of N^k in a product whose range and factor are read from the text
power, lo, hi, factor = re.search(r"where \$\\genfrac\{\[\}\{\]\}\{0pt\}\{\}\{m\}\{k\}\$ is the coefficient of \$N\^(\w)\$ in "
                                  r"\$\\prod_\{j=(\d+)\}\^\{([^}]*)\}\(([^)]*)\)\$", txt).groups()


def bracket(m, k):
    top = int(latex_expr(hi).subs(ms, m))
    poly = sp.Poly(sp.prod([latex_expr(factor).subs(js, j) for j in range(int(lo), top + 1)]), sp.Symbol("N"))
    return int(poly.coeff_monomial(sp.Symbol("N") ** {"k": k}[power]))


for m in range(1, 8):                                                        # "counts the permutations of m objects with k cycles"
    hist = {}
    for p in itertools.permutations(range(m)):
        c = cycles(dict(enumerate(p)))
        hist[c] = hist.get(c, 0) + 1
    ok &= all(bracket(m, k) == hist.get(k, 0) for k in range(1, m + 1))
# Eq. (H7) as printed against the enumeration of a row
pref, up, down = re.search(r"d_g\(n\)=(\\frac\{[^{}]*\}\{[^{}]*\})\\genfrac\{\[\}\{\]\}\{0pt\}\{\}\{([^{}]*)\}\{([^{}]*)\}", paper_display("eq:dg")).groups()
printed_d = lambda n, g: (latex_expr(pref).subs(ns, n) * bracket(int(latex_expr(up).subs(ns, n)), int(latex_expr(down).subs({ns: n, gs: g}))))
d = {}
for n in range(3, 9):
    sg = tuple(range(1, n + 1))
    for t in O(n):
        key = (n, (n - c_pair(sg, t)) // 2)
        d[key] = d.get(key, 0) + 1
    ok &= all(printed_d(n, g) == d[n, g] for g in range((n - 1) // 2 + 1))
# the definition of d_g(n) as printed (since 6 December 2026), and "the same for every ordering": every row of the count, n = 3..6
ok &= ("Let $d_g(n)$ be the number of orderings $\\tau$ that form a genus-$g$ pair with a given ordering $\\sigma$, its genus-$g$ partners. "
       "It is the same for every ordering, because relabeling the gluons does not change the number of loops.") in txt
for n in range(3, 7):
    for s in O(n):
        cnt = {}
        for t in O(n):
            gg = (n - c_pair(s, t)) // 2
            cnt[gg] = cnt.get(gg, 0) + 1
        ok &= all(cnt.get(g, 0) == d[n, g] for g in range((n - 1) // 2 + 1))
# the expansion behind it, Eq. (3.dgexpand)
for n in range(2, 13):
    up_, dn_ = sp.prod([Nsym + k for k in range(n + 1)]), sp.prod([Nsym - k for k in range(n + 1)])
    ok &= sp.expand(up_ - dn_ - 2 * sum(bracket(n + 1, n - 2 * g) * Nsym ** (n - 2 * g) for g in range((n - 1) // 2 + 1))) == 0
# the numbers in the text
ok &= all(d[6, int(g)] == int(v) for g, v in re.findall(r"\$d_(\d)\(6\)=(\d+)\$", txt)) and len(re.findall(r"\$d_(\d)\(6\)=(\d+)\$", txt)) == 2
ok &= sp.expand(latex_expr(re.search(r"=(.*?)\.?$", paper_display("eq:row6").split("C_N[\\sigma,\\tau]")[1]).group(1))
                - sum(d[6, g] * sp.Symbol("N") ** (6 - 2 * g) for g in range(3))) == 0
choose = re.search(r"In particular, \$d_1\(n\)=\\binom\{([^}]*)\}(\d)\$", txt).groups()
ok &= all(d[n, 1] == math.comb(int(latex_expr(choose[0]).subs(ns, n)), int(choose[1])) for n in range(3, 9))
ratios = re.search(r"For SU\(3\) the ratio \$d_1\(n\)/N\^2\$ is \$(\d+/\d+)\$ for four gluons, but \$(\d+/\d+)\$ for five and \$(\d+/\d+)\$ for six", txt)
ok &= all(sp.Rational(x) == sp.Rational(d[n, 1], 9) for n, x in zip((4, 5, 6), ratios.groups()))
bounds = re.search(r"stay far inside the bounds \$\|H_1\|\\le(\d+)L\$ and \$\|H_2\|\\le(\d+)L\$", txt).groups()
ok &= (int(bounds[0]), int(bounds[1])) == (d[6, 1], d[6, 2])
ok &= "any vector of partial amplitudes obeys $|H_g|\\le d_g(n)L$" in txt
r_top, r_dec = re.search(r"for six gluons and SU\(3\) it gives \$r=(\d+/\d+)\\approx([\d.]+)\$", txt).groups()
# the spectrum: the all-ones vector is the simple top eigenvector, it saturates every bound, and amplitudes are orthogonal to it
rngl = np.random.default_rng(20261129)
for n in (4, 5, 6):
    C3 = np.array(C_N_matrix(n, 3), dtype=float)
    ev = np.linalg.eigvalsh(C3)
    row = sum(d[n, g] * 3 ** (n - 2 * g) for g in range((n - 1) // 2 + 1))
    ok &= np.all(C3.sum(axis=1) == row) and abs(ev[-1] - row) < 1e-8 * row and ev[-2] < 0.99 * row and -ev[0] < row
    zz = {i + 1: complex(*rngl.normal(size=2)) for i in range(n)}
    v = np.array([PT(s, zz) for s in O(n)])
    ok &= abs(v.sum()) < 1e-9 * np.abs(v).sum()
    if n == 6:
        ok &= sp.Rational(r_top) == sp.Rational(row, 3 ** 6) and abs(float(sp.Rational(r_top)) - float(r_dec)) <= 0.05
check("C3.25", "Paper I, App. H, as printed: the definition of d_g(n) and the same partner counts for every ordering (n = 3..6), "
      "(H7) with its bracket = enumeration (n = 3..8), expansion of (H6) (n <= 12), (H5), d_1 = binom(n+1,4), "
      "5/9, 15/9, 35/9, the bounds 35 L and 84 L; the all-ones vector is the top eigenvector of C_N, r = 160/27, orthogonal to amplitudes", ok)

summary("check_03d_genus_app")
