"""Part 13 (tags C13.4, C13.5, C13.9): Paper I's App. A weight and two-stage unweighting, the BCFW test of App. B, and the event
samples of App. A with the acceptance rates of Sec. VI F. The surrogate study of the combined paper docs/paper/prd_paper (frozen; tags
C13.1-C13.3 and C13.6-C13.8), which the theory-only Paper I does not contain, is in check_13b_surrogates.py (split on 7 Dec. 2026, so
that the checks of Paper I need neither the combined paper nor its data)."""

import itertools
import json
import os
import re

import numpy as np

from common import RNG, angle, check, massless, paper_source, rel, spinors, square, summary

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")

# spinors of one random real 2 -> 4 point (the first draw from RNG, as in check_13b_surrogates.py)
mom = massless(4, incoming=2)
L = [spinors(p) for p in mom]
ab = lambda i, j: angle(L[i - 1][0], L[j - 1][0])
sq = lambda i, j: square(L[i - 1][1], L[j - 1][1])
den = lambda s, br: np.prod([br(s[k], s[(k + 1) % 6]) for k in range(6)])

# C13.4: the MHV + anti-MHV part of the single-flow LC weight; two-stage acceptance
sigma = (1, 2, 3, 4, 5, 6)
N = 3
Ahat = 1 / den(sigma, ab)
lhs = 0
for a, b in itertools.combinations(range(1, 7), 2):
    lhs += N ** 6 * (abs(1j * ab(a, b) ** 4 * Ahat) ** 2 + abs(1j * sq(a, b) ** 4 / den(sigma, sq)) ** 2)
rhs = 2 * N ** 6 * abs(Ahat) ** 2 * sum(abs(ab(a, b)) ** 8 for a, b in itertools.combinations(range(1, 7), 2))
x = RNG.uniform(size=400000)
q = 1 + np.sin(6 * x) ** 2
rho = 1 + 0.9 * x ** 2
acc = (RNG.uniform(size=x.size) < q / 2) & (RNG.uniform(size=x.size) < rho / 1.9)
hist, edges = np.histogram(x[acc], bins=20, range=(0, 1))
centers = 0.5 * (edges[1:] + edges[:-1])
target = (1 + np.sin(6 * centers) ** 2) * (1 + 0.9 * centers ** 2)
ratio = hist / target
check("C13.4", "sum over 30 helicities N^6|A_sigma|^2 = 2 N^6 |A-hat|^2 sum |<ab>|^8; two-stage acceptance density ~ q rho",
      rel(lhs, rhs) < 1e-12 and np.std(ratio) / np.mean(ratio) < 0.03)

# C13.5: MHV BCFW
n = 6
lam = [L[k][0] for k in range(n)]
ang = lambda x, y: x[0] * y[1] - x[1] * y[0]


def A_of(zz):
    l1 = lam[0] - zz * lam[n - 1]
    ls = [l1] + lam[1:]
    d = np.prod([ang(ls[k], ls[(k + 1) % n]) for k in range(n)])
    return 1j * ang(ls[0], ls[n - 1]) ** 4 / d


A0 = A_of(0)
zstar = ang(lam[0], lam[1]) / ang(lam[n - 1], lam[1])
ok = rel(A_of(0.37 + 0.2j), A0 * ang(lam[0], lam[1]) / (ang(lam[0], lam[1]) - (0.37 + 0.2j) * ang(lam[n - 1], lam[1]))) < 1e-12
eps = 1e-6
res = eps * A_of(zstar + eps) / (zstar + eps)
ok &= rel(res, -A0) < 1e-5
ok &= abs(np.log10(abs(A_of(1e6)) / abs(A_of(1e5))) + 1) < 1e-3
th = np.linspace(0, 2 * np.pi, 4001)[:-1]
Rbig = 1e4
contour = np.mean([A_of(Rbig * np.exp(1j * t)) for t in th])     # = (1/2 pi i) oint A(z)/z dz
ok &= abs(contour) < 1e-3 * abs(A0)
check("C13.5", "BCFW: A(z) = A(0)<12>/(<12> - z<n2>), Res A(z)/z at z* = -A(0), falloff 1/z, no boundary term", ok)

# C13.9: the event samples of Paper I's App. A and the acceptance rates of Sec. VI F (since 5 Dec. 2026), from the archived
# crosscheck/data/sample_acceptance.json (written by crosscheck/sample_acceptance.py from the two samples)
S = json.load(open(os.path.join(ROOT, "crosscheck", "data", "sample_acceptance.json")))
T = re.sub(r"\s+", " ", paper_source())
F, Lh = S["fixed"], S["lhc"]
f3 = lambda x: f"{x:.3f}"
f4 = lambda x: f"{x:.4f}"
sec_f = T[T.index("\\subsection{Consequences for event generation}"):T.index("\\section{Beyond six points}")]
appA = T[T.index("\\section{Exact six-gluon generator and event samples}"):T.index("\\section{Analytic properties of the generated amplitudes}")]
want_f = [f"In the LHC-like sample {round(100 * Lh['mhv_share'])}\\% of the events are MHV, and their reweighting factors lie in "
          f"$[{f4(Lh['mhv_r_min'])},{f4(Lh['mhv_r_max'])}]$.",
          f"they are accepted at an average rate of ${f3(Lh['accept_mhv_ceiling'])}$, against ${f3(Lh['accept_mhv_empirical'])}$ with the largest "
          f"value found in the sample, so the guarantee costs about half a percent of the events.",
          f"In the fixed-energy sample the two rates are ${f3(F['accept_mhv_ceiling'])}$ and ${f3(F['accept_mhv_empirical'])}$.",
          f"Over all helicities $r$ reaches ${f4(Lh['r_max'])}$ and ${f4(F['r_max'])}$ in the two samples, and using $104/81$ instead lowers the "
          f"acceptance rate by about 20\\%, from ${f3(Lh['accept_all_empirical'])}$ to ${f3(Lh['accept_all_kk'])}$ in the LHC-like sample."]
want_a = ["The fixed-energy sample has 300\\,000 events", "The sample has $10^6$ events.",
          f"(mean {f4(Lh['r_mean'])} against {f4(F['r_mean'])})"]
cost = 1 - Lh["accept_mhv_ceiling"] / Lh["accept_mhv_empirical"]
drop = 1 - Lh["accept_all_kk"] / Lh["accept_all_empirical"]
ok = (F["n"] == 300000 and Lh["n"] == 10 ** 6 and 0.004 <= cost <= 0.007 and 0.18 <= drop <= 0.22
      and min(F["r_min"], Lh["r_min"]) >= 8 / 9 - 1e-12 and max(F["mhv_r_max"], Lh["mhv_r_max"]) <= 28 / 27)
missing = [w[:70] for w in want_f if w not in sec_f] + [w[:70] for w in want_a if w not in appA]
ok &= "In realistic samples the guarantee costs about half a percent of the events." in T
check("C13.9", f"Paper I's samples (App. A) and acceptance rates (Sec. VI F) from the archived sample summary: MHV share, ranges, means, "
      f"rates {f3(Lh['accept_mhv_ceiling'])}/{f3(Lh['accept_mhv_empirical'])} (cost {100 * cost:.2f}%), {f3(Lh['accept_all_empirical'])} -> "
      f"{f3(Lh['accept_all_kk'])} ({100 * drop:.1f}%); every r within [8/9, 28/27] for MHV; {len(want_f) + len(want_a) - len(missing)}/"
      f"{len(want_f) + len(want_a)} sentences as printed", ok and not missing)
for m_ in missing:
    print("    not in Paper I:", m_)

# C13.10: the event-generation statements of the abstract and Sec. VI F are conditional (since 7 Dec. 2026, report C point M3, fixed by
# rewording the existing sentences, with no new lines). The ceiling 28/27 is a safe r_max only for MHV events unweighted separately from
# the other helicities: accepting the events of a mixed sample with probability r/r_max(h) would change the fractions of the classes, so
# all helicities unweighted together (sampled or summed) need one r_max, and only the KK bound 104/81 is safe for it (Part 13). The
# abstract presents the use as possible. Since the review of the same day the introduction and the conclusions say the same.
abstract_text = T[T.index("\\begin{abstract}"):T.index("\\end{abstract}")]
need = [(abstract_text, "As a possible use, full-color reweighting of six-gluon MHV events that are unweighted separately from the "
                        "other helicities would have a safe maximum weight known in advance and would accept at least $6/7$ of them."),
        (sec_f, "The results of this paper can provide a safe $r_{\\max}$ in advance."),
        (sec_f, "For MHV events unweighted separately, the ceiling~\\eqref{eq:band} gives $r_{\\max}=28/27$, which is both safe and "
                "attained."),
        (sec_f, "Together with the floor, the acceptance rate $r/r_{\\max}$ of these events is then at least $(8/9)/(104/81)=9/13$ "
                "with the KK bound alone, and at least $(8/9)/(28/27)=6/7$ with the ceiling."),
        (sec_f, "For NMHV amplitudes no ceiling below $104/81$ is known, so a safe $r_{\\max}$ for all helicities unweighted "
                "together is still $104/81$.")]
intro_text = T[T.index("\\section{Introduction}"):T.index("\\section{Color sums and the ratio $r$}")]
concl_text = T[T.index("\\section{Conclusions}"):T.index("\\begin{acknowledgments}")]
need += [(intro_text, "The results may also be useful in event generation. If six-gluon MHV events are unweighted separately from "
                      "the other helicities, their largest reweighting factor is known in advance and need not be estimated from a "
                      "sample, and the full-color reweighting accepts at least $6/7$ of them."),
         (concl_text, "If six-gluon MHV events are unweighted separately from the other helicities, the two bounds together fix a "
                      "safe maximum reweighting factor in advance, and they guarantee that the full-color reweighting accepts at least "
                      "$6/7$ of them.")]
old_wording = ["therefore has a safe maximum weight", "and it accepts at least", "For MHV amplitudes the ceiling",
               "for a sample of all helicities", "of the full-color reweighting of MHV events", "The results have a direct use",
               "For six-gluon MHV events the largest reweighting factor", "For six-gluon MHV events the two bounds together"]
missing = [t[:60] for part, t in need if t not in part] + [o for o in old_wording if o in abstract_text + sec_f + intro_text + concl_text]
check("C13.10", "P-I abstract, Secs. I and VI F and conclusions (report C, M3): 28/27 is a safe r_max for MHV events unweighted separately; all "
      "helicities unweighted together need one r_max, 104/81; the use is presented as possible; the unconditional wording is gone",
      not missing)
for m_ in missing:
    print("    missing or still present:", m_)

summary("check_13_applications")
