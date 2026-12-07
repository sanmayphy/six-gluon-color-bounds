"""The numbers of Paper I in machine-readable form: crosscheck/data/paper_results.json.

Every quantitative result of the paper is one entry: what it is, its value (exact rationals as strings), where it is printed
(a LaTeX label inside the section or subsection that prints it, and the printed text), its status, and, where the number comes
from an archived output of this project, the source it is recomputed from. Tables I-III are given cell by cell.

Covered: every table entry; every decimal number, power of ten, percentage and numeric fraction printed outside the displayed
equations, except those listed under "not_results" with the reason; the exact values the paper states as results; and the counts
that are results (sample sizes, certificate sizes, numbers of points). Not covered: coefficients inside displayed equations and
the arithmetic steps of the derivations, which proof_check reads and checks in the LaTeX source itself.

    python -m crosscheck.paper_results          # writes crosscheck/data/paper_results.json (needs both event samples)

proof_check/checks/check_17_results.py checks the file against the paper and against the archived outputs.
"""

import json
import pathlib
from fractions import Fraction

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "crosscheck" / "data"
OUT = DATA / "paper_results.json"

STATUS = {
    "proved": "proved in the paper (by hand, or by exact arithmetic that the paper describes in full)",
    "computer-assisted": "exact computer-assisted result (certificate or exact computation; data in this record)",
    "exact evaluation": "exact value at a point or on a family, from the paper's formulas",
    "numerical": "floating-point evidence (scans, minimizations, random samples)",
    "measured": "property of the generator or of the event samples, measured on them",
    "parameter": "input of a computation (cut, threshold, step, sample size requested)",
    "count": "size of an object that the paper constructs (terms, seeds, points, events)",
}


# ------------------------------------------------------------------------------------------------- archived sources
def _json(name):
    return json.loads((DATA / name).read_text())


def _sample(path):
    sample, key = path.split(".")
    return _json("sample_acceptance.json")[sample][key]


def _meta(key):
    return json.loads((DATA / "lhc" / "lhc_meta.json").read_text())[key]


def _mg5():
    """MG5_aMC against the generator on the first 20 000 events of the fixed-energy sample (App. A)."""
    m, e = np.load(DATA / "mg5_compare.npz"), np.load(DATA / "events.npz")
    n, g8 = int(m["n"]), float(m["G"]) ** 8
    fc, lcd = e["fc_full"][:n], e["lcd_full"][:n]
    nz = fc > 1e-12 * fc.max(1, keepdims=True)                     # non-vanishing (event, helicity) pairs, as in run_mg5.py
    dev = np.abs(m["me"][nz] / (g8 * fc[nz]) - 1)
    i, h = np.arange(n), e["hsel"][:n]
    rdev = np.abs((m["me"][i, h] / m["diag"][i, h]) / (fc[i, h] / lcd[i, h]) - 1)   # r at the drawn helicity
    return {"events": n, "pairs": int(nz.sum()), "median": float(np.median(dev)), "max": float(dev.max()),
            "r": float(rdev.max())}


def _median_energy():
    L = np.load(DATA / "lhc" / "lhc_events.npz")
    return float(np.median(np.sqrt(L["x1"] * L["x2"]) * _meta("sqrt_s")))


SOURCES = {
    "sample": (_sample, "crosscheck/data/sample_acceptance.json (written by crosscheck/sample_acceptance.py)"),
    "meta": (_meta, "crosscheck/data/lhc/lhc_meta.json (written by crosscheck/make_lhc_dataset.py)"),
    "mg5": (lambda key: _mg5()[key], "crosscheck/data/mg5_compare.npz and the fixed-energy sample (crosscheck/run_mg5.py)"),
    "energy": (lambda key: _median_energy(), "the LHC-like sample: median of sqrt(x1 x2 S)"),
    "d2": (lambda key: _json("degree_two_pairing.json")["proof"][key], "crosscheck/data/degree_two_pairing.json"),
}


def source_value(src):
    kind, key = src
    return SOURCES[kind][0](key)


# ------------------------------------------------------------------------------------------------------------ entries
ENTRIES = []


def R(id_, label, quantity, printed, value, status, by="", source=None, kind="value"):
    """One result: label of the (sub)section that prints it (or "abstract"), the printed LaTeX text (white space collapsed),
    its value, status, the proof_check tags that verify it (if any) and the archived source it is recomputed from (if any).
    kind "upper bound": the printed number bounds the value from above (largest deviations)."""
    ENTRIES.append(dict(id=id_, label=label, quantity=quantity, printed=printed, value=value, status=status,
                        checked_by=by, source=list(source) if source else None, kind=kind))


# Abstract and introduction
R("abstract.band", "abstract", "floor and ceiling of r_MHV for SU(N), six gluons",
  "$1-1/N^2\\le r_{\\rm MHV}\\le(1-1/N^2)(1+3/(2N^2))$", "1-1/N^2 <= r_MHV <= (1-1/N^2)(1+3/(2N^2))", "proved",
  "C11.1, C15.5")
R("abstract.floor_su3", "abstract", "floor of r_MHV for SU(3)", "$8/9\\le r_{\\rm MHV}", "8/9", "proved", "C11.1")
R("abstract.ceiling_su3", "abstract", "ceiling of r_MHV for SU(3)", "r_{\\rm MHV}\\le28/27$", "28/27", "computer-assisted", "C15.5")
R("abstract.acceptance", "abstract", "guaranteed acceptance of MHV full-color reweighting if MHV events are unweighted separately",
  "would accept at least $6/7$ of them",
  "6/7", "proved")
R("intro.squares", "sec:intro", "number of squares in the floor certificate", "explicit sum of 60 squares", 60, "count", "C10.2")
R("intro.ceiling_su3", "sec:intro", "ceiling for SU(3)", "which is $28/27$ for SU(3)", "28/27", "computer-assisted", "C15.5")
R("intro.kk_low", "sec:intro", "lowest r allowed by the KK relations at six points, SU(3)", "as low as $40/81$", "40/81", "proved")
R("intro.bcj_floor", "sec:intro", "floor of r on the BCJ subspace for 2 -> 4 kinematics, SU(3) (conjectured)",
  "raise the floor back to $8/9$", "8/9", "numerical")
R("intro.acceptance", "sec:intro", "guaranteed acceptance of MHV full-color reweighting", "accepts at least $6/7$ of them", "6/7",
  "proved")
R("intro.kk_nmhv", "sec:intro", "KK bound for NMHV events, SU(3)", "Kleiss-Kuijf bound $104/81$", "104/81", "proved")

# Sec. II A
for n_, val in ((4, "0.626"), (5, "0.555"), (6, "0.493")):
    R(f"colour.su3_diagonal_n{n_}", "sec:colour", f"C^SU(3)_sigma,sigma / 3^n at n = {n_}",
      {4: "N^n=0.626$", 5: "$0.555$ and", 6: "and $0.493$ for SU(3)"}[n_], val, "exact evaluation")

# Sec. III A and Table I
R("kk.n45", "sec:kkspace", "spectrum of r on the KK subspace at four and five points, SU(3)", "the single value $8/9$", "8/9",
  "proved", "C7.6")
R("kk.range6_low", "sec:kkspace", "lowest r on the KK subspace at six points, SU(3)", "anywhere between $40/81$", "40/81", "proved")
R("kk.range6_high", "sec:kkspace", "highest r on the KK subspace at six points, SU(3)", "and $104/81$. At eight", "104/81", "proved")

# Sec. III B
R("kkderivation.lowest", "sec:kkderivation", "lowest eigenvalue, SU(3)", "the lowest eigenvalue, $40/81$ for SU(3)", "40/81", "proved")
R("kkderivation.gamma_v6", "sec:kkderivation", "Gamma_1/L of the vector v at six points", "is $12/7$", "12/7", "proved")
R("kkderivation.gamma_v7", "sec:kkderivation", "Gamma_1/L of the vector v at seven points", "and $44/9$. At four", "44/9", "proved")
R("kkderivation.gamma_w7", "sec:kkderivation", "Gamma_1/L of the vector w at seven points", "\\Gamma_1/L=28/3$", "28/3", "proved")

# Sec. III C
R("bcj.points", "sec:bcjspace", "random 2 -> 4 points in D = 4 (and again in D = 10)", "At 400 random points in $D=4$", 400,
  "parameter")
R("bcj.converged", "sec:bcjspace", "minimizations of the smallest eigenvalue on the BCJ subspace converge to 8/9 within",
  "converged to $8/9$ to within $2\\times10^{-14}$", 2e-14, "numerical")
R("bcj.converged_d10", "sec:bcjspace", "the same in D = 10: every run ended within", "every run ended within $3\\times10^{-9}$",
  3e-9, "numerical")
R("bcj.lhc_events", "sec:bcjspace", "events of the LHC-like sample", "Among the $10^6$ events", 1000000, "count",
  source=("sample", "lhc.n"))
R("bcj.three_to_three", "sec:bcjspace", "smallest eigenvalue on the BCJ subspace for 3 -> 3 kinematics, about",
  "to about $0.7$", 0.7, "numerical")

# Sec. IV B
R("holo.nmhv_deviation", "sec:holo", "largest deviation of A^T C_N A/(N_6 A^T A) from one for six-gluon NMHV amplitudes",
  "by as much as $33\\%$", 0.33, "numerical")

# Sec. V C
R("floor.excess_005", "eq:sosmom", "smallest excess of r_MHV above the floor, LHC-like events with non-planarity above 0.05",
  "the smallest excess above the floor is $3\\times10^{-9}$", 3e-9, "measured")
R("floor.np_005", "eq:sosmom", "non-planarity threshold", "non-planarity above 0.05", 0.05, "parameter")
R("floor.excess_02", "eq:sosmom", "the same above non-planarity 0.2", "$1.4\\times10^{-5}$ among those above 0.2", 1.4e-5,
  "measured")
R("floor.dr", "eq:sosmom", "Delta R separation of the LHC-like sample", "separated by $\\Delta R>0.4$", 0.4, "parameter",
  source=("meta", "dr_min"))

# Sec. VI (introduction) and VI A
R("ceiling.numerical_max", "sec:ceiling", "largest X_h/L found from 60 random starts", "a largest value of $X_h/L=3/4$", "3/4",
  "numerical")
R("ceiling.starts", "sec:ceiling", "random starts of the maximization", "from 60 random starts", 60, "parameter")
R("ceiling.tolerance", "sec:ceiling", "agreement of the maximum with 3/4", "to within $10^{-8}$", 1e-8, "numerical")
R("ceiling.random", "sec:ceiling", "random configurations, none above 3/4", "None of $2\\times10^4$ random configurations", 20000,
  "parameter")
R("ceiling.band", "eq:band", "Eq. (52): floor and ceiling of r_MHV",
  "1-\\frac1{N^2}\\ \\le\\ r_{\\rm MHV}\\ \\le\\ \\Big(1-\\frac1{N^2}\\Big)\\Big(1+\\frac{3}{2N^2}\\Big)",
  "1-1/N^2 <= r_MHV <= (1-1/N^2)(1+3/(2N^2))", "computer-assisted", "C11.1, C15.5")

# Sec. VI B
R("ceilcert.blocks", "eq:Pc", "blocks of the ceiling certificate", "has thirteen blocks", 13, "count", "C15.3")
R("ceilcert.seeds", "eq:Pc", "seeds of the ceiling certificate", "m_\\beta=21$ seeds", 21, "count", "C15.3")
R("ceilcert.squares", "eq:Pc", "squares of the ceiling certificate, at most", "at most $21\\times720$ squares", "21*720", "count")

# Sec. VI D
R("isotypic.even", "eq:Pc", "even generators", "There are 130 of them", 130, "count", "C15.6")
R("isotypic.odd", "eq:Pc", "odd generators", "There are $15\\times21=315$ such generators", 315, "count", "C15.6")
R("isotypic.denominator", "eq:isotypic", "common denominator of the rational Gram matrices, about",
  "common denominator of about $10^{82}$", 1e82, "computer-assisted", "C15.3")

# Sec. VI E
R("structure.weights", "sec:structure", "irrep weights (alpha, beta, gamma) at the regular octahedron",
  "$(\\alpha,\\beta,\\gamma)=(105,101,50)/256$", "(105,101,50)/256", "exact evaluation", "C16")
R("structure.octahedron", "sec:structure", "X_h/L at the octahedron from the weights", "$X_h/L=192/256=\\frac34$", "3/4",
  "exact evaluation")
R("structure.su2_upper", "sec:structure", "ratio of the SU(2) color sum's upper bound to its baseline 3L",
  "$11/8$ times this value", "11/8", "proved")
R("structure.su2band", "sec:structure", "Eq. (58): SU(2) form of the bounds", "3L\\le|\\mathcal E|^2\\le\\tfrac{33}{8}L",
  "3L <= |E|^2 <= 33L/8", "computer-assisted")
R("structure.lambda_s", "sec:structure", "Hessian eigenvalue lambda_s at the octahedron", "$\\lambda_s=-\\frac{165}{64}$",
  "-165/64", "exact evaluation")
R("structure.lambda_b", "sec:structure", "Hessian eigenvalue lambda_b at the octahedron", "$\\lambda_b=-\\frac{75}{32}$",
  "-75/32", "exact evaluation")
R("structure.sum", "sec:structure", "(lambda_s + lambda_b)/4", "\\frac14(\\lambda_s+\\lambda_b)=-\\frac{315}{256}$", "-315/256",
  "exact evaluation")
R("structure.eps_low", "sec:structure", "smallest displacement in the random test", "$10^{-6}\\le\\epsilon", 1e-6, "parameter")

# Sec. VI F
R("efficiency.mhv_share", "sec:efficiency", "share of MHV and anti-MHV events in the LHC-like sample",
  "In the LHC-like sample 68\\% of the events are MHV", 0.680544, "measured", "C13.9", ("sample", "lhc.mhv_share"))
R("efficiency.mhv_rmin", "sec:efficiency", "smallest r of the MHV events, LHC-like sample", "lie in $[0.8889,", 0.8888888888889019,
  "measured", "C13.9", ("sample", "lhc.mhv_r_min"))
R("efficiency.mhv_rmax", "sec:efficiency", "largest r of the MHV events, LHC-like sample", "$[0.8889,1.0313]$", 1.031269783088095,
  "measured", "C13.9", ("sample", "lhc.mhv_r_max"))
R("efficiency.rmax", "sec:efficiency", "the safe r_max for MHV events unweighted separately, SU(3)", "$r_{\\max}=28/27=1.0370$", "28/27", "computer-assisted")
R("efficiency.accept_ceiling", "sec:efficiency", "acceptance rate of MHV events with r_max = 28/27, LHC-like sample",
  "average rate of $0.861$", 0.860846285637101, "measured", "C13.9", ("sample", "lhc.accept_mhv_ceiling"))
R("efficiency.accept_empirical", "sec:efficiency", "acceptance rate with the largest r of the sample, LHC-like sample",
  "against $0.866$", 0.8656604663894992, "measured", "C13.9", ("sample", "lhc.accept_mhv_empirical"))
R("efficiency.fixed_ceiling", "sec:efficiency", "acceptance rate with r_max = 28/27, fixed-energy sample", "rates are $0.867$",
  0.8673277850481664, "measured", "C13.9", ("sample", "fixed.accept_mhv_ceiling"))
R("efficiency.fixed_empirical", "sec:efficiency", "acceptance rate with the largest r, fixed-energy sample", "and $0.871$",
  0.8714447573510644, "measured", "C13.9", ("sample", "fixed.accept_mhv_empirical"))
R("efficiency.rmax_lhc", "sec:efficiency", "largest r over all helicities, LHC-like sample", "$r$ reaches $1.0313$",
  1.031269783088095, "measured", "C13.9", ("sample", "lhc.r_max"))
R("efficiency.rmax_fixed", "sec:efficiency", "largest r over all helicities, fixed-energy sample", "and $1.0324$ in the two samples",
  1.0324171679681573, "measured", "C13.9", ("sample", "fixed.r_max"))
R("efficiency.kk_bound", "sec:efficiency", "the KK bound used for all helicities", "using $104/81$ instead", "104/81", "proved")
R("efficiency.drop", "sec:efficiency", "relative drop of the acceptance rate with 104/81, LHC-like sample", "by about 20\\%",
  0.1968, "measured", "C13.9")
R("efficiency.accept_all", "sec:efficiency", "acceptance rate of all events with the largest r, LHC-like sample",
  "from $0.865$", 0.8654651885816167, "measured", "C13.9", ("sample", "lhc.accept_all_empirical"))
R("efficiency.accept_kk", "sec:efficiency", "acceptance rate of all events with r_max = 104/81, LHC-like sample",
  "to $0.695$", 0.6951420757808437, "measured", "C13.9", ("sample", "lhc.accept_all_kk"))

# Sec. VII
R("beyond.seven_min", "sec:beyond", "smallest Gamma_1/L found at seven points", "$\\Gamma_1/L$ at seven points is $2.8\\times10^{-4}$",
  2.8e-4, "numerical")
R("beyond.eight_g1", "sec:beyond", "smallest Gamma_1/L found at eight points", "stay above $5.7\\times10^{-4}$", 5.7e-4, "numerical")
R("beyond.eight_g2", "sec:beyond", "smallest Gamma_2/L found at eight points", "and $3.3\\times10^{-6}$", 3.3e-6, "numerical")
R("beyond.adversarial", "sec:beyond", "adversarial minimization of the partial sums does no better than zero, to",
  "better than zero, to $10^{-16}$", 1e-16, "numerical")
R("beyond.random_high", "sec:beyond", "Gamma_k/L on random KK vectors, upper end of the range", "between $-0.6$", -0.6, "numerical")
R("beyond.random_low", "sec:beyond", "Gamma_k/L on random KK vectors, lower end of the range", "and $-1.2$", -1.2, "numerical")
R("beyond.sdp", "sec:beyond", "smallest eigenvalue t* of the seven-point SDP", "$t^*=-3.8\\times10^{-3}$", -3.8e-3, "numerical")
R("beyond.sdp_lift", "sec:beyond", "the same with the lifted multipliers", "$t^*=-2.8\\times10^{-4}$", -2.8e-4, "numerical")

# App. A
R("generator.sijk", "app:generator", "threshold on min|s_ijk|/s for the Berends-Giele fallback", "/\\hat s<10^{-5}$", 1e-5,
  "parameter")
R("generator.sij", "app:generator", "threshold on min|s_ij|/s for the Berends-Giele fallback", "/\\hat s<10^{-6}$", 1e-6,
  "parameter")
R("generator.mg5_events", "app:generator", "events of the MG5_aMC comparison", "On 20\\,000 events", 20000, "count",
  source=("mg5", "events"))
R("generator.mg5_pairs", "app:generator", "non-vanishing (event, helicity) pairs of the comparison", "over 999\\,868 non-vanishing",
  999868, "count", source=("mg5", "pairs"))
R("generator.mg5_median", "app:generator", "median relative deviation from MG5_aMC", "deviation of $1.9\\times10^{-14}$",
  1.9206858326015208e-14, "measured", source=("mg5", "median"))
R("generator.mg5_max", "app:generator", "largest relative deviation from MG5_aMC", "a maximum of $5.1\\times10^{-9}$",
  5.052377405334596e-09, "measured", source=("mg5", "max"))
R("generator.mg5_r", "app:generator", "largest deviation of r at the drawn helicity from MG5_aMC", "At the drawn helicity of each event it reproduces the ratio $r$ to $1.4\\times10^{-13}$",
  1.44e-13, "measured", source=("mg5", "r"))
R("generator.checks", "app:generator", "convention checks of the generator", "All 32 checks pass", 32, "count")
R("generator.checks_dev", "app:generator", "largest deviation of the exact convention checks", "deviations below $2\\times10^{-10}$",
  2e-10, "measured")
R("generator.fixed_sij", "app:generator", "cut |s_ij| of the fixed-energy sample (GeV^2)", "$|s_{ij}|>10^3$\\,GeV$^2$", 1000,
  "parameter")
R("generator.fixed_n", "app:generator", "events of the fixed-energy sample", "The fixed-energy sample has 300\\,000 events", 300000,
  "count", "C13.9", ("sample", "fixed.n"))
R("generator.lhc_dr", "app:generator", "Delta R cut of the LHC-like sample", "and $\\Delta R>0.4$ (the cuts", 0.4, "parameter",
  source=("meta", "dr_min"))
R("generator.lhc_n", "app:generator", "events of the LHC-like sample", "The sample has $10^6$ events", 1000000, "count", "C13.9",
  ("sample", "lhc.n"))
R("generator.lhc_energy", "app:generator", "median partonic energy of the LHC-like sample (GeV)",
  "Its median partonic energy is 480\\,GeV", 480.51297538064705, "measured", source=("energy", "median"))
R("generator.lhc_mean", "app:generator", "mean r of the LHC-like sample", "(mean 0.8925", 0.8925280972988611, "measured", "C13.9",
  ("sample", "lhc.r_mean"))
R("generator.fixed_mean", "app:generator", "mean r of the fixed-energy sample", "against 0.8996)", 0.899638314783253, "measured",
  "C13.9", ("sample", "fixed.r_mean"))
R("generator.theta_max", "app:generator", "largest ratio of the full weight to its MHV part, theta_max", "$\\vartheta_{\\max}=2.903$",
  2.9026121799363147, "measured", source=("meta", "rho_max"))
R("generator.over1", "app:generator", "events above the maximum of the first unweighting stage", "recorded 74 events above", 74,
  "measured", source=("meta", "overweight_stage1"))
R("generator.over2", "app:generator", "events above theta_max", "and 26 above", 26, "measured", source=("meta", "overweight_stage2"))
R("generator.accepted", "app:generator", "accepted events of the LHC-like run", "among about $10^6$ accepted events", 1000000,
  "count", source=("meta", "n"))
R("generator.inexact", "app:generator", "fraction of events affected by the overweights, order of", "of order $10^{-4}$", 1e-4,
  "measured")

# App. B and Table III text
R("properties.boost", "app:properties", "boost of the Lorentz-invariance test", "a boost with $|\\beta|=0.8$", 0.8, "parameter")
R("properties.limit_from", "app:properties", "deviation in the collinear limit at y = 1e-6", "from $10^{-3}$ at $y=10^{-6}$", 1e-3,
  "measured")
R("properties.limit_to", "app:properties", "deviation in the collinear limit at y = 1e-10", "to $10^{-5}$ at $y=10^{-10}$", 1e-5,
  "measured")
R("properties.spurious_from", "app:properties", "distance to the spurious pole, from", "a distance $10^{-6}$", 1e-6, "parameter")
R("properties.spurious_to", "app:properties", "distance to the spurious pole, to", "to $10^{-9}$, against", 1e-9, "parameter")
R("properties.pole_factor", "app:properties", "factor a pole would produce over that range", "against the factor $10^3$", 1000,
  "exact evaluation")

# App. D
R("certificate.double", "app:certificate", "smallest excess on physical events, the double-precision limit",
  "to $3\\times10^{-9}$, the precision", 3e-9, "numerical")
R("certificate.dictionary", "app:certificate", "accuracy of the dictionary between momentum and celestial variables",
  "holds to $10^{-12}$", 1e-12, "numerical")
R("certificate.f0", "app:certificate", "polynomials in F^(0)", "$|\\mathcal F^{(0)}|=131$", 131, "count", "C15.10")
R("certificate.f1", "app:certificate", "polynomials in F^(1)", "$|\\mathcal F^{(1)}|=57$", 57, "count", "C15.10")
R("certificate.f2", "app:certificate", "polynomials in F^(2)", "$|\\mathcal F^{(2)}|=29$", 29, "count", "C15.10")
R("certificate.monomials", "app:certificate", "standard monomials (points of the equality locus)", "counts 30 standard monomials",
  30, "computer-assisted", "C15.10")

# App. G
R("sectors.terms", "app:sectors", "terms of N(w)", "Each of its 4320 terms", 4320, "count", source=("d2", "nnz_G1"))
R("sectors.coefficient_bound", "app:sectors", "bound on the sum of the absolute coefficients of N(w)",
  "$4320\\cdot2^{27}<6\\times10^{11}$", "4320*2^27 = 579820584960 < 6*10^11", "proved")
R("sectors.points", "app:sectors", "evaluation points of the degree-two proof", "at the $10^5$ points", 100000, "count",
  source=("d2", "points"))
R("sectors.p1", "app:sectors", "first prime", "$p_1=10^9+7$", "10^9+7", "parameter")
R("sectors.p2", "app:sectors", "second prime", "$p_2=998\\,244\\,353$", 998244353, "parameter")
R("sectors.p1p2", "app:sectors", "lower bound of p1 p2", "$p_1p_2>9\\times10^{17}$", 9e17, "proved")
R("sectors.bound_again", "app:sectors", "the coefficient bound again", "none exceeds $6\\times10^{11}$", 6e11, "proved")
R("sectors.nmhv_ratio", "app:sectors", "largest value of the ratio of Eq. (G8) at the sampled 2 -> 4 points", "points we sampled is $0.999$",
  0.999, "numerical")
R("sectors.typical_low", "app:sectors", "typical size of the non-vanishing blocks for unit vectors in D = 5, 6, 10, from",
  "typical values of $10^{-3}$", 1e-3, "numerical")
R("sectors.typical_high", "app:sectors", "the same, to", "to $10^{-2}$ for unit vectors", 1e-2, "numerical")


# Further exact values stated in the text (Secs. II C, VI and Apps. C, H, I)
R("genus.d1_n4", "app:genus", "d_1(n)/N^2 for SU(3), four gluons", "is $5/9$ for four gluons", "5/9", "exact evaluation")
R("genus.d1_n5", "app:genus", "d_1(n)/N^2 for SU(3), five gluons", "but $15/9$ for five", "15/9", "exact evaluation")
R("genus.d1_n6", "app:genus", "d_1(n)/N^2 for SU(3), six gluons", "and $35/9$ for six", "35/9", "exact evaluation")
R("kkderivation.dAdA", "sec:kkderivation", "contraction d_A^abcd d_A^abcd (normalization Tr T^a T^b = delta^ab)",
  "d_A^{abcd}d_A^{abcd}=\\frac23N^2(N^2-1)(N^2+36)$", "2/3 N^2 (N^2-1) (N^2+36)", "proved")
R("kkderivation.su2", "sec:kkderivation", "r at N = 2 in terms of Gamma_1/L", "$r=\\frac34(1+\\frac14\\Gamma_1/L)$",
  "3/4 (1 + Gamma_1/(4L))", "proved")
R("band.factor_su3", "eq:band", "largest factor 1 + 3/(2N^2) for SU(3)", "which is $7/6$ for SU(3)", "7/6", "computer-assisted")
R("attainment.L", "sec:attainment", "L at the octahedron",
  "$L=\\frac14\\big(32+\\frac{48}2+\\frac{24}4+\\frac{16}8\\big)=16$", 16, "exact evaluation", "C16")
R("attainment.X", "sec:attainment", "X_h at the octahedron", "so $X_h=12$", 12, "exact evaluation", "C16")
R("attainment.su3", "sec:attainment", "r_MHV at the octahedron, SU(3)",
  "$r_{\\rm MHV}=\\frac89\\big(1+\\frac29\\cdot\\frac34\\big)=\\frac{28}{27}$", "28/27", "exact evaluation")
R("attainment.classes", "sec:attainment", "Moebius classes of labelings of the octahedron", "$720/24=30$ M\\\"obius classes", 30,
  "count")
R("structure.L_first", "sec:structure", "L_jl for the pairs of gluon 1",
  "$L_{jl}=4(\\frac18+\\frac1{16}+\\frac1{32})=\\frac78$", "7/8", "exact evaluation")
R("structure.L_neighbors", "sec:structure", "L_jl for a pair of neighbors",
  "$L_{jl}=\\frac68+\\frac4{16}+\\frac2{32}=\\frac{17}{16}$", "17/16", "exact evaluation")
R("structure.L_opposite", "sec:structure", "L_jl for a pair of opposite gluons", "$L_{jl}=\\frac4{16}+\\frac8{32}=\\frac12$", "1/2",
  "exact evaluation")
R("structure.paths", "sec:structure", "|PT_sigma|^2 of the paths around the square, crossing it once and twice",
  "with $|\\PT_\\sigma|^2=1/8$, eight cross it once, with $1/16$, and eight cross it twice, with $1/32$", "1/8, 1/16, 1/32",
  "exact evaluation")
R("structure.L_psi2", "sec:structure", "L of the component psi_2", "$L(\\psi_2)=\\frac{41}2$", "41/2", "exact evaluation")
R("structure.L_delta1", "sec:structure", "L of the component delta_1", "$L(\\delta_1)=\\frac72$", "7/2", "exact evaluation")
R("structure.L_family", "sec:structure", "L on the family, up to a common factor",
  "$L\\propto16\\rho^6+\\frac{41}2\\rho^4+16\\rho^2+\\frac72$", "16 rho^6 + 41/2 rho^4 + 16 rho^2 + 7/2", "exact evaluation")
R("genus.components", "app:genus", "genus components (H_0, H_1, H_2) at the octahedral events", "$(L,\\frac12L,-\\frac32L)$",
  "(L, L/2, -3L/2)", "exact evaluation")
R("structure.curv_theta", "sec:structure", "coefficient of (pi-theta)^2 in X_h/L at the octahedron",
  "$X_h/L=\\frac34-\\frac{315}{512}(\\pi-\\theta)^2", "-315/512", "exact evaluation")
R("structure.curv_t", "sec:structure", "coefficient of t^2 in X_h/L at the octahedron", "$X_h/L=\\frac34-\\frac{165}{128}t^2",
  "-165/128", "exact evaluation")
R("efficiency.kk_only", "sec:efficiency", "guaranteed acceptance of MHV events with the KK bound alone",
  "$(8/9)/(104/81)=9/13$", "9/13", "proved")
R("efficiency.ceiling_only", "sec:efficiency", "guaranteed acceptance of MHV events unweighted separately, with the ceiling",
  "$(8/9)/(28/27)=6/7$", "6/7", "proved")
R("structure.above", "sec:structure", "Gamma_1/L above this value in about one sample in twenty", "values above $\\frac32$",
  "3/2", "numerical")
R("genus.allequal", "app:genus", "r of the all-equal vector, six gluons, SU(3)", "$r=160/27\\approx5.9$", "160/27",
  "exact evaluation")
R("interference.dAdA", "app:interference", "contraction d_A^abcd d_A^abcd again",
  "d_A^{abcd}d_A^{abcd}=\\frac23N^2(N^2-1)(N^2+36)$", "2/3 N^2 (N^2-1) (N^2+36)", "proved")

# ----------------------------------------------------------------------------------------------- not results (coverage)
NOT_RESULTS = [  # numbers printed outside the displays that are not results, with a text that locates them
    ("1/2", "with \\(T^0=N^{-1/2}\\mathbf 1\\)", "exponent in a definition"),
    ("1/2", "then $t_\\sigma=N^{-1/2}t_{\\sigma\\setminus j}$", "exponent in a definition"),
    ("8/9", "All thresholds quoted below ($8/9$, $40/81$, \\dots)", "named as examples; the results are listed elsewhere"),
    ("40/81", "All thresholds quoted below ($8/9$, $40/81$, \\dots)", "named as examples; the results are listed elsewhere"),
    ("8/9", "(c) $r-8/9$ on the", "quantity plotted in Fig. 1(c)"),
    ("10^6", "(c) $r-8/9$ on the $10^6$ events", "size of the LHC-like sample, listed under bcj.lhc_events"),
    ("80.4", "Fig.~80.4", "figure number in a textbook"),
    ("10^{-1/2}", "\\epsilon\\le10^{-1/2}$", "largest displacement in the random test (the smallest is structure.eps_low)"),
    ("1/2", "$a=0,\\dots,N^2-1$ and $T^0=N^{-1/2}\\mathbf 1$", "exponent in a definition"),
    ("\\frac12", "a loop of three lines gives $\\frac12C_A$ times a vertex", "coefficient in a color rule"),
    ("\\tfrac12", "=-\\tfrac12C_A\\ang{", "coefficient in a color identity"),
    ("\\frac12", "the triple product with $\\frac12C_A=N$", "coefficient in a color identity"),
    ("\\frac13", "$\\mathbf T_i\\cdot\\mathbf T_j=-\\frac13C_A$", "coefficient in a color identity"),
    ("\\frac1{16}", "the determinant is $\\frac1{16}(\\kappa_2", "coefficient of a determinant"),
    ("\\tfrac12", "reads $p_i=\\tfrac12{\\rm sgn}(E_i)|t_i|^2M_0Z_i$", "coefficient in the momentum dictionary"),
    ("\\tfrac12", "the four factors $\\tfrac12{\\rm sgn}(E_q)|t_q|^2$", "coefficient in the momentum dictionary"),
    ("1/64", "$(-2i)^{-6}=-1/64$ and $(-2i)^{-4}=1/16$", "arithmetic step"),
    ("1/16", "$(-2i)^{-6}=-1/64$ and $(-2i)^{-4}=1/16$", "arithmetic step"),
    ("\\frac14", "an odd square acquires $(-2i)^{-2}=-\\frac14$", "arithmetic step"),
    ("\\frac12", "with $X'=\\frac12\\sum_{", "coefficient in a definition"),
    ("\\frac32", "$|\\mathcal E|^2=3L+\\frac32X_h$", "coefficient in Eq. (21) restated"),
    ("\\frac14", "Each component therefore has squared length $\\frac14$", "step in the Hessian computation"),
    ("\\frac14", "on the displacement is $\\frac14(\\lambda_s+\\lambda_b)$", "coefficient of a formula"),
    ("1/2", "by $20$, $-5$ or $1/2$", "test values replacing one entry"),
]


def paper_table(label):
    """A table of the paper: its caption and its rows as lists of cells (LaTeX strings, white space collapsed)."""
    import re
    import sys
    sys.path.insert(0, str(ROOT / "proof_check" / "checks"))
    from common import paper_source
    src = re.sub(r"\s+", " ", re.sub(r"(?<!\\)%.*", "", paper_source()))
    i = src.index(f"\\label{{{label}}}")
    start = src.rfind("\\begin{table", 0, i)
    cap = src.index("\\caption{", start) + len("\\caption{")
    depth, k = 1, cap
    while depth:
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        k += 1
    caption = src[cap:k - 1].strip()
    a = src.index("\\begin{tabular}", i)
    b = src.index("\\end{tabular}", a)
    body = src[src.index("}", src.index("}", a) + 1) + 1:b]
    rows = [r.replace("\\hline", "").strip() for r in re.split(r"\\\\", body)]
    return caption, [[c.strip() for c in r.split("&")] for r in rows if r]


def build():
    tables = {}
    for label, name in (("tab:spectra", "Table I"), ("tab:octahedron", "Table II"), ("tab:properties", "Table III")):
        caption, rows = paper_table(label)
        tables[name] = {"label": label, "caption": caption, "header": rows[0], "rows": rows[1:]}
    results = []
    for e in ENTRIES:
        e = dict(e)
        if e["source"]:
            v = source_value(e["source"])
            e["value"] = v
            e["source"] = {"kind": e["source"][0], "key": e["source"][1], "file": SOURCES[e["source"][0]][1]}
        results.append(e)
    doc = {
        "paper": "Exact bounds on the full-color to leading-color ratio of squared six-gluon MHV tree amplitudes",
        "about": __doc__.split("\n\n")[1].replace("\n", " "),
        "conventions": "r = |M_FC|^2/|M_LC|^2 with |M_LC|^2 = N^n sum_sigma |A_sigma|^2 (Eq. (4)); N colors; numbers quoted "
                       "for SU(3) where the paper says so; exact rationals are strings p/q.",
        "status": STATUS,
        "results": results,
        "tables": tables,
        "not_results": [{"printed": t, "context": c, "reason": r} for t, c, r in NOT_RESULTS],
    }
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return doc


if __name__ == "__main__":
    d = build()
    print(f"{len(d['results'])} results, {sum(len(t['rows']) for t in d['tables'].values())} table rows, "
          f"{len(d['not_results'])} numbers marked as not results -> {OUT.relative_to(ROOT)}")
