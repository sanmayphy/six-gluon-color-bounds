"""Part 17 (tags C17.x): the numbers of Paper I in machine-readable form, crosscheck/data/paper_results.json (written by
crosscheck/paper_results.py; since 7 Dec. 2026).

C17.1  every result is printed where the file says (in the section or subsection of its label), with the value the file gives:
       exactly for fractions and counts, rounded to the printed digits for decimals, as an upper bound where the file says so.
C17.2  every result with an archived source agrees with that source (recomputed here from the archived files).
C17.3  Tables I-III of the file are the tables as printed; their columns obey the relations of the paper (Table I: hook lengths,
       (n-2)! dimensions, Gamma_1/L from L and |E|^2, the SU(3) column; Table II: the octahedral Parke-Taylor values, Re S, L = 16,
       X_h = 12); Table I agrees with the archived exact spectra, and Table III with the archived largest deviations.
C17.4  every decimal number, power of ten, percentage and numeric fraction printed outside the displayed equations is a result of
       the file, part of one of its tables, or listed under "not_results" with a reason.
C17.5  every status is one of the file's status codes, and every check tag the file names exists in these scripts.
"""

import json
import math
import pathlib
import re
import sys
from fractions import Fraction

import numpy as np

from common import check, paper_source, summary

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DOC = json.loads((ROOT / "crosscheck" / "data" / "paper_results.json").read_text())
FLAT = re.sub(r"\s+", " ", re.sub(r"(?<!\\)%.*", "", paper_source()))
norm = lambda s: re.sub(r"\s+", " ", s).strip()

# ------------------------------------------------------------------------------------------------------------ regions
HEADS = sorted(m.start() for m in re.finditer(r"\\(?:section|subsection)\*?\{|\\begin\{acknowledgments\}|\\end\{document\}", FLAT))


def region(label):
    """The text of the section or subsection that contains the label (the abstract for "abstract")."""
    if label == "abstract":
        a = FLAT.index("\\begin{abstract}")
        return a, FLAT.index("\\end{abstract}", a)
    p = FLAT.index(f"\\label{{{label}}}")
    start = max(h for h in HEADS if h <= p)
    return start, min(h for h in HEADS if h > p)


def occurrences(text, a, b):
    out, i = [], FLAT.find(text, a)
    while 0 <= i < b:
        if i + len(text) <= b:
            out.append((i, i + len(text)))
        i = FLAT.find(text, i + 1)
    return out


# ------------------------------------------------------------------------------------------------------------ numbers
NUM = re.compile(r"(?P<dec>\d+\.\d+)(?:\\times\s*10\^\{?(?P<e1>-?\d+)\}?)?"
                 r"|(?P<int1>\d+)\\times\s*10\^\{?(?P<e2>-?\d+)\}?"
                 r"|(?<![\d.])10\^\{?(?P<e3>-?\d+(?:/\d+)?)\}?"
                 r"|\\[td]?frac(?:\{(?P<fa>\d+)\}|(?P<fa1>\d))(?:\{(?P<fb>\d+)\}|(?P<fb1>\d))"
                 r"|(?P<sa>\d+)/(?P<sb>\d+)"
                 r"|(?P<pct>\d+)\\%"
                 r"|(?P<int>\d{1,3}(?:\\,\d{3})+|\d+)")
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                     "fifteen sixteen seventeen eighteen nineteen twenty".split())}
WORDS["thirty"] = 30


def tokens(text):
    """(value as Fraction, significant digits or None for exact, sign, span) for each number in a LaTeX text."""
    out = []
    for m in NUM.finditer(text):
        g, sig = m.groupdict(), None
        if g["dec"]:
            v = Fraction(g["dec"]) * (Fraction(10) ** int(g["e1"]) if g["e1"] else 1)
            digits = g["dec"].replace(".", "").lstrip("0")
            sig = ("dec", len(g["dec"].split(".")[1])) if not g["e1"] else ("sig", len(digits))
        elif g["int1"]:
            v, sig = Fraction(int(g["int1"])) * Fraction(10) ** int(g["e2"]), ("sig", len(g["int1"]))
        elif g["e3"]:
            if "/" in g["e3"]:
                continue
            v = Fraction(10) ** int(g["e3"])
        elif g["fa"] or g["fa1"]:
            v = Fraction(int(g["fa"] or g["fa1"]), int(g["fb"] or g["fb1"]))
        elif g["sa"]:
            v = Fraction(int(g["sa"]), int(g["sb"]))
        elif g["pct"]:
            v, sig = Fraction(int(g["pct"]), 100), ("pct", 0)
        else:
            raw = g["int"].replace("\\,", "")
            v = Fraction(int(raw))
            if raw.endswith("0") and len(raw.rstrip("0")) < len(raw):
                sig = ("int", len(raw.rstrip("0")))
        neg = text[:m.start()].rstrip("$").endswith("-")
        out.append((-v if neg else v, sig, m.span()))
    return out


def agrees(value, kind, printed):
    """Does the printed text contain the value (exactly, rounded to its digits, or as an upper bound)?"""
    if isinstance(value, str):
        try:
            value = Fraction(value)
        except ValueError:
            return True                                                  # formulas and products: located, not compared
    toks = tokens(printed)
    if not toks:
        words = [WORDS[w] for w in re.findall(r"[a-z]+", printed) if w in WORDS]
        return value in words
    for v, sig, _ in toks:
        x = Fraction(value) if not isinstance(value, float) else value
        if kind == "upper bound":
            if 0 < float(x) <= float(v) * (1 + 1e-12) and float(x) >= float(v) / 10:
                return True
            continue
        if sig is None:
            if (isinstance(x, Fraction) and x == v) or (isinstance(x, float) and math.isclose(x, float(v), rel_tol=1e-12)):
                return True
        elif sig[0] == "dec":
            if round(float(x), sig[1]) == float(v):
                return True
        elif sig[0] == "pct":
            if round(100 * float(x)) == 100 * v:
                return True
        else:                                                            # significant digits
            if float(x) != 0 and float(v) != 0:
                e = math.floor(math.log10(abs(float(v)))) - sig[1] + 1
                if round(float(x) / 10 ** e) == round(float(v) / 10 ** e):
                    return True
    return False


# --------------------------------------------------------------------------------------------------------------- C17.1
covered, bad = [], []
for e in DOC["results"]:
    a, b = region(e["label"])
    occ = occurrences(norm(e["printed"]), a, b)
    if not occ:
        bad.append(f"{e['id']}: not printed in its section")
        continue
    covered += occ
    if not agrees(e["value"], e.get("kind"), e["printed"]):
        bad.append(f"{e['id']}: value {e['value']} does not match '{e['printed']}'")
check("C17.1", f"{len(DOC['results'])} results of crosscheck/data/paper_results.json are printed in their sections with the "
      f"values the file gives", not bad)
for x in bad:
    print("    ", x)

# --------------------------------------------------------------------------------------------------------------- C17.2
from crosscheck import paper_results as PR  # noqa: E402

done, bad, skipped = 0, [], []
for e in DOC["results"]:
    if not e["source"]:
        continue
    try:
        v = PR.source_value((e["source"]["kind"], e["source"]["key"]))
    except FileNotFoundError as err:
        skipped.append(f"{e['id']} ({pathlib.Path(err.filename).name})")
        continue
    done += 1
    same = v == e["value"] if isinstance(v, int) else math.isclose(float(v), float(e["value"]), rel_tol=1e-12)
    if not same or not agrees(v, e.get("kind"), e["printed"]):
        bad.append(f"{e['id']}: archived {v} vs file {e['value']} and printed '{e['printed']}'")
check("C17.2", f"{done} results with an archived source agree with it" +
      (f" ({len(skipped)} skipped: inputs not present)" if skipped else ""), not bad)
for x in bad + skipped:
    print("    ", x)

# --------------------------------------------------------------------------------------------------------------- C17.3
T = DOC["tables"]
ok, notes = True, []
for name, t in T.items():
    caption, rows = PR.paper_table(t["label"])
    if [t["header"]] + t["rows"] != rows or t["caption"] != caption:
        ok = False
        notes.append(f"{name} differs from the table as printed")


def frac(cell):
    cell = cell.strip("$ ")
    return Fraction(cell) if cell else None


def partition(cell):
    parts = []
    for p in cell.strip("$()").split(","):
        base, _, mult = p.partition("^")
        parts += [int(base)] * int(mult or 1)
    return parts


def hook_dim(lam):
    n = sum(lam)
    conj = [sum(1 for r in lam if r > j) for j in range(lam[0])]
    hooks = math.prod(lam[i] - j + conj[j] - i - 1 for i in range(len(lam)) for j in range(lam[i]))
    return math.factorial(n) // hooks


# Table I: n, rep., dim, vector, L, |E|^2, Gamma_1/L, SU(3)
n_cur, dims, spectra = None, {}, {}
for row in T["Table I"]["rows"]:
    n_cell, rep, dim, _vec, L_, E2, g, su3 = row
    n_cur = int(n_cell) if n_cell else n_cur
    lam, d, g, su3 = partition(rep), int(dim), frac(g), frac(su3)
    ok &= sum(lam) == n_cur and hook_dim(lam) == d
    ok &= su3 == Fraction(8, 9) * (1 + g / 9)
    if L_ and E2:
        ok &= g == Fraction(4, 3) * (Fraction(int(E2), int(L_)) - 3)
    dims[n_cur] = dims.get(n_cur, 0) + d
    spectra.setdefault(n_cur, {})
    spectra[n_cur][su3] = spectra[n_cur].get(su3, 0) + d
ok &= all(dims[n] == math.factorial(n - 2) for n in dims)
arch = json.loads((ROOT / "crosscheck" / "data" / "kk_spectra_exact.json").read_text())
ok &= all({Fraction(v): m for v, m in arch[str(n)]["spectrum"]} == spectra[n] for n in spectra)

# Table II: the five classes at the octahedron z = (0, 1, i, -1, -i, oo)
zeta = [(0, 1), (1, 1), (1j, 1), (-1, 1), (-1j, 1), (1, 0)]
ang = lambda p, q: zeta[p - 1][0] * zeta[q - 1][1] - zeta[p - 1][1] * zeta[q - 1][0]


def cnum(cell):
    c = cell.strip("$ ").replace("\\frac{1+i}2", "(1+1j)/2").replace("i", "j")
    c = re.sub(r"(?<![\d)])j", "1j", c)
    return complex(eval(c, {"__builtins__": {}}))


Ltot = Xtot = 0
count = 0
for row in T["Table II"]["rows"]:
    sigma = tuple(int(x) for x in row[0].strip("$()").split(","))
    k, ell, pt, partners, reS = int(row[1]), int(row[2]), cnum(row[3]), [cnum(c) for c in row[4].split(",")], cnum(row[5])
    direct = 4 / np.prod([ang(sigma[m], sigma[(m + 1) % 6]) for m in range(6)])
    adj = {frozenset(p) for p in ((1, 6), (2, 4), (3, 5))}
    ell_direct = sum(frozenset((sigma[m], sigma[(m + 1) % 6])) in adj for m in range(6))
    ok &= abs(direct - pt) < 1e-12 and ell == ell_direct and abs((pt.conjugate() * sum(partners)).real - reS.real) < 1e-12
    count += k
    Ltot += k * abs(pt) ** 2 / 16
    Xtot += k * reS.real / 16
ok &= count == 120 and abs(Ltot - 16) < 1e-12 and abs(Xtot - 12) < 1e-12

# Table III: every entry is the archived largest deviation, rounded to the printed digits (one decimal since 7 Dec. 2026)
ARCH = {f: json.loads((ROOT / "crosscheck" / "data" / f).read_text())
        for f in ("mhv_properties.json", "nmhv_properties.json", "run_checks.json", "bhpz_conventions.json")}


def prop(f, prefix):
    hit = [v["max_deviation"] for k, v in ARCH[f].items() if k.startswith(prefix)]
    return hit[0] if len(hit) == 1 else None


RC = ARCH["run_checks.json"]
BH = ARCH["bhpz_conventions.json"]["checks"]
GAUGE = ("reference spinors", "cyclicity", "reflection", "U(1) decoupling", "Kleiss-Kuijf", "fundamental BCJ")
SOURCES3 = {   # row prefix: (MHV value, NMHV value), or one value for the rows that span both columns
    "closed form": (prop("mhv_properties.json", "generator closed form"), prop("nmhv_properties.json", "generator RSV closed form")),
    "Lorentz invariance": (prop("mhv_properties.json", "Lorentz invariance of |A|"), prop("nmhv_properties.json", "RSV: Lorentz invariance")),
    "little-group covariance": (prop("mhv_properties.json", "little-group covariance:"),
                                prop("nmhv_properties.json", "little-group covariance A")),
    "mass dimension": (prop("mhv_properties.json", "mass dimension 4 - n:"), prop("nmhv_properties.json", "RSV: mass dimension")),
    "Bose symmetry": (max(RC["T1 exact symmetries of r(x,h), n = 6"][k] for k in ("Bose (all legs, incl. crossing)",
                                                                                   "Bose (final-state legs)")),
                      prop("nmhv_properties.json", "RSV: Bose symmetry")),
    "Ward identity": (prop("mhv_properties.json", "Ward identity: eps_i -> p_i gives 0 (n"),
                      prop("nmhv_properties.json", "Ward identity: eps_i -> p_i gives 0 for NMHV")),
    "helicity selection rules": (prop("mhv_properties.json", "helicity selection"), None),
    "reference-spinor independence": max(v["max_deviation"] for k, v in BH.items() if any(g in k for g in GAUGE)),
    "BCFW: large-$z$ falloff": (prop("mhv_properties.json", "BCFW [n1> shift"), prop("nmhv_properties.json", "BCFW [n1> (1-, n-)")),
    "BCFW: no boundary term": (prop("mhv_properties.json", "BCFW: no boundary term,"),
                               prop("nmhv_properties.json", "BCFW: no boundary term (large")),
    "BCFW: $A(0)": (prop("mhv_properties.json", "BCFW: single pole"), prop("nmhv_properties.json", "BCFW: A(0) = -sum")),
    "BCFW: residues": (prop("mhv_properties.json", "BCFW: |Res|"), prop("nmhv_properties.json", "BCFW: every residue")),
    "no multi-particle poles": (None, prop("nmhv_properties.json", "no spurious poles")),
    "collinear splitting": (prop("mhv_properties.json", "collinear:"), prop("nmhv_properties.json", "collinear:")),
    "leading soft factor": (BH["H (2.24) soft S+ = <ab>/(<aq><qb>)"]["max_deviation"], prop("nmhv_properties.json", "soft:")),
    "parity": RC["T7 spinor representation, n = 6"]["parity: A(x,-h)/conj(A(x,h)) common to all orderings"],
}
linked = 0
rows3 = T["Table III"]["rows"]
for key, vals in SOURCES3.items():
    row = [r for r in rows3 if r[0].startswith(key)]
    if len(row) != 1:
        ok = False
        notes.append(f"Table III: no unique row for '{key}'")
        continue
    cells = [re.sub(r"^\\multicolumn\{2\}\{c\}\{(.*)\}$", r"\1", c).split("(")[0] for c in row[0][1:]]
    pairs = list(zip(cells, vals)) if isinstance(vals, tuple) else [(cells[0], vals)]
    for cell, v in pairs:
        if v is None:
            continue
        linked += 1
        toks = tokens(cell)
        if not toks or not agrees(v, None, cell) or toks[0][1] != ("sig", 2):
            ok = False
            notes.append(f"Table III '{key}': archived {v:.3e} vs printed '{cell.strip()}'")
ok &= linked == sum(1 + (r[2] not in ("-", "finite")) if len(r) == 3 else 1 for r in rows3) - 1   # every number linked

check("C17.3", f"Tables I-III as printed; Table I: hook lengths, dimensions (n-2)!, Gamma_1/L from L and |E|^2, the SU(3) column, "
      f"= archived exact spectra (n = 4..7); Table II: Parke-Taylor values at the octahedron, l, Re S, L = 16, X_h = 12; "
      f"Table III: all {linked} numbers = archived largest deviations to one decimal", ok)
for x in notes:
    print("    ", x)

# --------------------------------------------------------------------------------------------------------------- C17.4
displays = [m.span() for m in re.finditer(r"\\begin\{(equation\*?|align\*?)\}.*?\\end\{\1\}", FLAT)]
displays += [m.span() for m in re.finditer(r"\\begin\{acknowledgments\}.*?\\end\{acknowledgments\}", FLAT)]   # grant numbers
tables = [(FLAT.rfind("\\begin{table", 0, FLAT.index(f"\\label{{{t['label']}}}")),
           FLAT.index("\\end{table", FLAT.index(f"\\label{{{t['label']}}}"))) for t in T.values()]
for nr in DOC["not_results"]:
    for s, f in occurrences(norm(nr["context"]), 0, len(FLAT)):
        covered.append((s, f))
blank = lambda m: " " * len(m.group(0))
scan = re.sub(r"\\(eqref|ref|label|cite|bibliography|input|includegraphics|href|url|orcidlink|email|affiliation)"
              r"(\[[^]]*\])?\{[^}]*\}", blank, FLAT)
scan = re.sub(r"(Eqs?|Figs?|Secs?|Apps?|Table|Tables|Ref|Refs)\.?~\(?[A-Z]?[\d.,\\ ]+\)?", blank, scan)
COVER = re.compile(r"(?<![\w.{^_])(\d+\.\d+(?:\\times\s*10\^\{?-?\d+\}?)?|\d+\\times\s*10\^\{?-?\d+\}?|10\^\{?-?\d+(?:/\d+)?\}?"
                   r"|\\[td]?frac(?:\{\d+\}|\d)(?:\{\d+\}|\d)|\d+/\d+|\d+\\%)")
known = set()                                                         # values of the results and of the table cells
for e in DOC["results"]:
    v = e["value"]
    try:
        known.add(abs(Fraction(v)) if not isinstance(v, float) else abs(Fraction(v).limit_denominator(10 ** 15)))
    except (ValueError, TypeError):
        pass
for t in T.values():
    for row in t["rows"]:
        for cell in row:
            known |= {abs(v) for v, _, _ in tokens(cell)}
missing, restated = [], 0
for m in COVER.finditer(scan):
    p, q = m.span()
    if any(a <= p < b for a, b in displays) or any(a <= p < b for a, b in tables):
        continue
    if any(a <= p and q <= b for a, b in covered):
        continue
    vals = [abs(v) for v, _, _ in tokens(m.group(0))]
    if vals and vals[0] in known:
        restated += 1                                                    # the value of a listed result, printed again
        continue
    missing.append(f"{m.group(0)} in '...{FLAT[max(0, p - 50):q + 30]}...'")
check("C17.4", f"every decimal, power of ten, percentage and numeric fraction outside the displays is a result ({restated} of them "
      f"restating one), part of a table, or marked as not a result ({len(missing)} left)", not missing)
for x in missing:
    print("    ", x)

# --------------------------------------------------------------------------------------------------------------- C17.5
tags = set()
for f in pathlib.Path(__file__).resolve().parent.glob("check_*.py"):
    tags |= set(re.findall(r"\"(C\d+\.\d+[a-z]?)\"", f.read_text()))
bad = [e["id"] for e in DOC["results"] if e["status"] not in DOC["status"]]
for e in DOC["results"]:
    for tag in filter(None, (t.strip() for t in e["checked_by"].split(","))):
        if tag not in tags and not any(t.startswith(tag + ".") for t in tags):
            bad.append(f"{e['id']}: {tag}")
check("C17.5", "every status is a status code of the file and every check tag it names exists", not bad)
for x in bad:
    print("    ", x)

summary("check_17_results")
