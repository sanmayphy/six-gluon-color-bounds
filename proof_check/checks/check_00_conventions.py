"""Part 0: conventions and elementary identities (tags C0.x)."""

import json
import pathlib
import re

import numpy as np
import sympy as sp

from common import (PAPER_DIR, O, PT, RNG, C_N_matrix, adjoint_generators, angle, check, compose, cycles, hat, inverse, kk_matrix,
                    latex_expr, massless,
                    mdot, paper_source, random_punctures, rel, reverse, spinors, square, structure_constants, summary,
                    un_generators)

ROOT_PATH = pathlib.Path(__file__).resolve().parents[2]

# ------------------------------------------------------------------------------------------------ permutations
h123, h132, h1243 = hat((1, 2, 3)), hat((1, 3, 2)), hat((1, 2, 4, 3))
ok = (h123 == {1: 2, 2: 3, 3: 1} and h132 == {1: 3, 3: 2, 2: 1} and h1243 == {1: 2, 2: 4, 4: 3, 3: 1}
      and compose(h123, h123) == {1: 3, 3: 2, 2: 1} and cycles(compose(h123, h123)) == 1
      and cycles(compose(h123, inverse(h123))) == 3)
for n in range(3, 7):
    hs = [hat(s) for s in O(n)]
    ok &= len({tuple(sorted(h.items())) for h in hs}) == len(hs)                         # (a) injective
    ok &= all(cycles(h) == 1 for h in hs)                                                  # (a) n-cycles
    ok &= all(hat(reverse(s)) == inverse(hat(s)) for s in O(n))                           # (b)
    for h1 in hs[:6]:
        for h2 in hs[:6]:
            ok &= cycles(compose(h1, h2)) == cycles(compose(h2, h1)) == cycles(inverse(compose(h1, h2)))  # (c)
check("C0.0", "successor-permutation examples; facts (a), (b), (c) for n = 3..6", ok)

for N in (2, 3):
    T = un_generators(N)
    d = N * N
    f = structure_constants(T)
    TA = adjoint_generators(f)
    comm = np.einsum("aij,bjk->abik", T, T) - np.einsum("bij,ajk->abik", T, T)
    check("C0.1", f"U({N}): Hermitian, Tr(T^a T^b)=delta, [T^a,T^b]=i sqrt2 f^abc T^c, f real",
          max(np.abs(T - T.conj().transpose(0, 2, 1)).max(),
              np.abs(np.einsum("aij,bji->ab", T, T) - np.eye(d)).max(),
              np.abs(comm - 1j * np.sqrt(2) * np.einsum("abc,cij->abij", f, T)).max()))
    check("C0.1", f"U({N}): f totally antisymmetric",
          max(np.abs(f + f.transpose(1, 0, 2)).max(), np.abs(f + f.transpose(0, 2, 1)).max()))
    check("C0.2", f"U({N}): f^0bc = f^b0c = f^bc0 = 0",
          max(np.abs(f[0]).max(), np.abs(f[:, 0]).max(), np.abs(f[:, :, 0]).max()))
    su = np.einsum("aij,akl->ijkl", T[1:], T[1:])
    dd = np.einsum("il,jk->ijkl", np.eye(N), np.eye(N))
    check("C0.3", f"SU({N}) completeness BHPZ (1.51) + T^0 term = U({N}) Fierz",
          max(np.abs(su - dd + np.einsum("ij,kl->ijkl", np.eye(N), np.eye(N)) / N).max(),
              np.abs(np.einsum("aij,akl->ijkl", T, T) - dd).max()))
    X = RNG.normal(size=(N, N)) + 1j * RNG.normal(size=(N, N))
    check("C0.3a", f"U({N}): X = sum_a Tr(T^a X) T^a for a random complex X",
          rel(np.einsum("aij,ji,akl->kl", T, X, T), X))
    Y = RNG.normal(size=(N, N)) + 1j * RNG.normal(size=(N, N))
    check("C0.4", f"U({N}): sum_a T^a X T^a = Tr(X) 1", rel(np.einsum("aij,jk,akl->il", T, X, T), np.trace(X) * np.eye(N)))
    check("C0.5", f"U({N}): sum_a T^a T^a = N 1", rel(np.einsum("aij,ajk->ik", T, T), N * np.eye(N)))
    check("C0.6", f"U({N}): sum_a Tr(T^a X) Tr(T^a Y) = Tr(XY)",
          rel(np.einsum("aij,ji,akl,lk->", T, X, T, Y), np.trace(X @ Y)))
    check("C0.7", f"U({N}): adjoint generators antisymmetric, T_A^0 = 0, zero row/column 0",
          max(np.abs(TA + TA.transpose(0, 2, 1)).max(), np.abs(TA[0]).max(), np.abs(TA[:, 0]).max()))
    x = RNG.normal(size=d) + 1j * RNG.normal(size=d)
    Phi = lambda v: np.einsum("b,bij->ij", v, T)
    dev = max(rel(Phi(TA[c] @ x), T[c] @ Phi(x) - Phi(x) @ T[c]) for c in range(d))
    dev2 = max(rel(np.einsum("be,bij->eij", TA[c], T), np.einsum("ij,ejk->eik", T[c], T) - np.einsum("eij,jk->eik", T, T[c]))
               for c in range(1, d))
    check("C0.8", f"U({N}): Phi(T^c x) = [T^c, Phi(x)] and sum_b (T^c)_be T^b = [T^c, T^e]", max(dev, dev2))

# ------------------------------------------------------------------------------------------------ spinors
mom = massless(6, incoming=3)            # three negative-energy legs to test both signs
lam, lamt, t, z, s = [], [], [], [], []
for p in mom:
    l, lt = spinors(p)
    lam.append(l); lamt.append(lt)
    t.append(l[0]); z.append(l[1] / l[0]); s.append(np.sign(p[0]))
nl = len(mom)
eps = np.array([[0, 1], [-1, 0]])            # eps_{12} = +1 (lower indices)
dev = 0
for i in range(nl):
    for j in range(nl):
        lower_j = eps @ lam[j]                  # lam_{j alpha} = eps_{alpha beta} lam_j^beta
        lower_tj = eps @ lamt[i]
        dev = max(dev, abs(angle(lam[i], lam[j]) - lam[i] @ lower_j),
                  abs(square(lamt[i], lamt[j]) - lower_tj @ lamt[j]))
check("C0.9", "<ij> = lam_i^a lam_{ja}, [ij] = lamt_{i a.} lamt_j^{a.} with eps_12 = +1 (component forms)", dev)
check("C0.10", "lam_i = t_i (1, z_i)", max(rel(lam[i], t[i] * np.array([1, z[i]])) for i in range(nl)))
dev = 0
for i, p in enumerate(mom):
    q = s[i] * p
    zq = (q[1] + 1j * q[2]) / (q[0] + q[3])
    n = q[1:] / q[0]
    tt = np.sqrt(q[0] + q[3]) * (1 if s[i] > 0 else 1j)
    dev = max(dev, abs(z[i] - zq), abs(z[i] - (n[0] + 1j * n[1]) / (1 + n[2])),
              abs(abs(t[i]) ** 2 - abs(p[0] + p[3])), abs(t[i] - tt))
check("C0.11", "z_i = stereographic image of the direction of motion; |t_i|^2 = |p0+p3|; t_i = i sqrt(.) if E<0", dev)
dev = 0
for i in range(nl):
    dev = max(dev, rel(lamt[i], s[i] * np.conj(lam[i])))
    for j in range(nl):
        if i == j:
            continue
        sij = 2 * mdot(mom[i], mom[j])
        dev = max(dev,
                  rel(square(lamt[i], lamt[j]), -s[i] * s[j] * np.conj(t[i] * t[j]) * (np.conj(z[j]) - np.conj(z[i]))),
                  rel(np.conj(angle(lam[i], lam[j])), s[i] * s[j] * square(lamt[j], lamt[i])),
                  rel(angle(lam[i], lam[j]) * square(lamt[j], lamt[i]), sij),
                  rel(sij, s[i] * s[j] * abs(t[i] * t[j]) ** 2 * abs(z[i] - z[j]) ** 2))
check("C0.12", "lamt = s conj(lam); [ij], conj<ij> = s_i s_j [ji], s_ij = <ij>[ji] = s_i s_j |t_i t_j|^2 |z_ij|^2", dev)
check("C0.13", "<ij> = t_i t_j (z_j - z_i)",
      max(rel(angle(lam[i], lam[j]), t[i] * t[j] * (z[j] - z[i])) for i in range(nl) for j in range(nl) if i != j))

# ------------------------------------------------------------------------------------------------ sum_sigma A = 0
zz = random_punctures(4)
P = lambda s: PT(s, zz)
check("C0.14a", "n=4 U(1) example: A(1423)+A(1243)+A(1234) = 0 and = A(2314)+A(3124)+A(1234) (PT vector)",
      max(abs(P((1, 4, 2, 3)) + P((1, 2, 4, 3)) + P((1, 2, 3, 4))) / abs(P((1, 2, 3, 4))),
          abs(P((2, 3, 1, 4)) + P((3, 1, 2, 4)) + P((1, 2, 3, 4))) / abs(P((1, 2, 3, 4)))))
dev = 0
for n in (4, 5, 6, 7):
    zz = random_punctures(n)
    dev = max(dev, abs(sum(PT(sg, zz) for sg in O(n))) / sum(abs(PT(sg, zz)) for sg in O(n)))
mom = massless(4, incoming=2)
L = [spinors(p) for p in mom]
den = lambda sg, br: np.prod([br(sg[k] - 1, sg[(k + 1) % len(sg)] - 1) for k in range(len(sg))])
mhv = [1j * angle(L[0][0], L[2][0]) ** 4 / den(sg, lambda a, b: angle(L[a][0], L[b][0])) for sg in O(6)]
amhv = [1j * square(L[1][1], L[4][1]) ** 4 / den(sg, lambda a, b: square(L[a][1], L[b][1])) for sg in O(6)]
dev = max(dev, abs(sum(mhv)) / sum(map(abs, mhv)), abs(sum(amhv)) / sum(map(abs, amhv)))
check("C0.14", "sum over all orderings of A_sigma = 0 (PT vectors n=4..7; MHV and anti-MHV, n=6)", dev)

# ------------------------------------------------------------------------------------------------ scope: title, abstract
# Paper I's title and abstract as printed (since 2026-12-05): the title names tree level and the ratio of squared
# amplitudes; the abstract introduces n and SU(N) in the sentence where they first appear (the textbook formula), says
# "tree-level" once, in its first statement (the identities valid at every multiplicity), and its numbers follow from
# Eq. (4) of Paper I, |M_LC|^2 = N^n A^dagger A: the textbook formula gives r = 1 - 1/N^2, and the band at N = 3 is 8/9..28/27.
src = paper_source()
title = re.sub(r"\s+", " ", re.search(r"\\title\{(.*?)\}\n", src, re.S).group(1).replace("\\\\", " ")).strip()
abstract = re.sub(r"\s+", " ", re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", src, re.S).group(1)).strip()
sentences = re.split(r"(?<=\.)\s+(?=[A-Z])", abstract)
uses_N = [k for k, s in enumerate(sentences) if re.search(r"\$[^$]*N[^$]*\$", s)]
uses_n = [k for k, s in enumerate(sentences) if re.search(r"\$[^$]*(?<![\\A-Za-z])n(?![A-Za-z])[^$]*\$", s)]
tree = [k for k, s in enumerate(sentences) if "tree" in s]
first = sentences[uses_N[0]] if uses_N else ""
textbook = re.search(r"\\simeq\s*(N\^\{n-2\}\(N\^2-1\))", first)
band = re.search(r"obey \$([^$]*)\\le r_\{\\rm MHV\}\\le([^$]*)\$, that is \$([0-9/]+)\\le r_\{\\rm MHV\}\\le([0-9/]+)\$ for SU\(3\)",
                 abstract)
N, n = sp.symbols("N n", positive=True)
ok = (title == "Exact bounds on the full-color to leading-color ratio of squared six-gluon MHV tree amplitudes"
      and uses_N[:1] == uses_n[:1] == [0] and "SU($N$)" in first and "for $n$ gluons in SU($N$) gauge theory" in first
      and "the ratio $r$ of the full-color to the leading-color squared amplitude" in first and "$r=1-1/N^2$" in first
      and tree == [2] and sentences[2].startswith("For tree-level MHV amplitudes of any multiplicity and every $N$,")
      and abstract.count("tree") == 1 and "number of colors" not in abstract
      and textbook is not None and band is not None)
if ok:
    t = latex_expr(textbook.group(1)).subs({sp.Symbol("N"): N, sp.Symbol("n"): n})
    lo, hi = (latex_expr(band.group(i)).subs(sp.Symbol("N"), N) for i in (1, 2))
    ok = (sp.simplify(t / N**n - (1 - 1 / N**2)) == 0 and sp.simplify(lo - (1 - 1 / N**2)) == 0
          and [lo.subs(N, 3), hi.subs(N, 3)] == [sp.Rational(band.group(3)), sp.Rational(band.group(4))]
          == [sp.Rational(8, 9), sp.Rational(28, 27)])
check("C0.30", "Paper I title and abstract as printed: tree level, ratio of squared amplitudes, n and SU(N) where they first"
      " appear, 'tree-level' once (first statement); textbook r = 1 - 1/N^2 from Eq. (4), band at N = 3 = 8/9, 28/27", ok)

# C0.31: wording of the formula of Mangano, Parke and Xu and of its value (since 5 Dec 2026, seventh round). No "textbook" anywhere in
# Paper I; the eleven new phrases as printed, each once, in their files; "the same formula" right after the sentence that names "the
# familiar formula" (Sec. VI E's "The same formula" is the radiation pattern, another formula); and the arithmetic behind the phrases: the approximation gives r = 1 - 1/N^2 by Eq. (4); the value of Sec. VI A is
# exceeded by at most 1 + 3/(2N^2) = 7/6 (SU(3)), the ratio of the two ends of Eq. (52); in SU(2), |E|^2 = 3L + (3/2) X_h (Eq. (16) with
# Gamma_1 = 2 X_h), so 3L is the value without the subleading term, and with 0 <= X_h/L <= 3/4, 33/8 = (11/8)*3 = (1 + 3/8)*3.
files = ["paper_main.tex"] + [f"{d}/{q.name}" for d in ("sections", "appendices") for q in sorted((PAPER_DIR / d).glob("*.tex"))]
flat = {f: re.sub(r"\s+", " ", (PAPER_DIR / f).read_text()) for f in files}
phrases = [
    ("paper_main.tex", "Leading-color event generation starts from the standard approximation $"),
    ("paper_main.tex", "to the leading-color squared amplitude, for which this approximation gives $r=1-1/N^2$."),
    ("sections/01_intro.tex", "Every leading-color method starts from the classic formula of Mangano, Parke and "
                              "Xu~\\cite{Mangano:1987xk,Mangano:1990by},"),
    ("sections/01_intro.tex", "explain why the familiar formula works so well. Without complex conjugation, the color sum of an MHV "
                              "amplitude is given exactly by the same formula, at any multiplicity"),
    ("sections/01_intro.tex", "conjugated color sum: where it equals the approximate value, and how far it can depart from it."),
    ("sections/01_intro.tex", "there we bound it from both sides. The conventional estimate is a sharp lower bound,"),
    ("sections/03_spectra.tex", "the SU(2) color sum, which can vanish on the KK subspace, never falls below its value without "
                                "subleading color."),
    ("sections/06_ceiling.tex", "MHV amplitude therefore exceeds the value $N^4(N^2-1)\\sum_{\\sigma\\in\\mathcal O_6}|A_\\sigma|^2$ of "
                                "Mangano, Parke and Xu~\\cite{Mangano:1987xk,Mangano:1990by} by a factor of at most $1+3/(2N^2)$, "
                                "which is $7/6$ for SU(3)."),
    ("sections/06_ceiling.tex", "The SU(2) color sum $2^4|\\mathcal E|^2$ of a six-gluon MHV amplitude thus lies between its "
                                "baseline value $2^4\\cdot3L$ and $11/8$ times this value."),   # 2^(n-2)|E|^2 at n = 6 (since 7 Dec 2026)
    ("sections/08_conclusions.tex", "In SU(2) language they say that the color sum never falls below its uncorrected value and exceeds "
                                    "it by at most three eighths."),
]
words = ["standard approximation", "this approximation", "classic formula", "familiar formula", "given exactly by the same formula", "approximate value",
         "conventional estimate", "value without subleading color", "the value $N^4", "baseline value", "uncorrected value"]
Nn = sp.symbols("N", positive=True)
lo, hi = 1 - 1 / Nn**2, (1 - 1 / Nn**2) * (1 + sp.Rational(3, 2) / Nn**2)
X = sp.symbols("X")                                                      # X_h/L
E2 = 3 + sp.Rational(3, 2) * X                                           # |E|^2/L
ok = (not any("textbook" in s.lower() for s in flat.values())
      and all(flat[f].count(s) == 1 for f, s in phrases)
      and all(sum(s.count(w) for s in flat.values()) == 1 for w in words)
      and sp.simplify(Nn**4 * (Nn**2 - 1) / Nn**6 - lo) == 0 and sp.simplify(hi / lo - (1 + sp.Rational(3, 2) / Nn**2)) == 0
      and (hi / lo).subs(Nn, 3) == sp.Rational(7, 6)
      and E2.subs(X, 0) == 3 and E2.subs(X, sp.Rational(3, 4)) == sp.Rational(33, 8) == sp.Rational(11, 8) * 3
      and sp.Rational(11, 8) - 1 == sp.Rational(3, 8))
check("C0.31", "P-I wording: no 'textbook'; the eleven replacements as printed, each once and each word used once; 'the same formula' "
      "follows 'the familiar formula'; r = 1 - 1/N^2, ratio 1 + 3/(2N^2) = 7/6, |E|^2 = 3L at X_h = 0, 33/8 = (11/8)3 = (1 + 3/8)3", ok)

# C0.32: the opening of the introduction (since 5 Dec 2026, eighth round). The squared amplitude is a quadratic form in the (n-1)!
# colour-ordered amplitudes of the trace basis, of which (n-2)! are independent (the KK relations; DDM basis A(1, w, n), A = K A_DDM,
# K of full column rank); "the diagonal of this form" is the leading-colour sum: C_N[s, s] = N^n for every ordering, so
# |M_LC|^2 = N^n A^dagger A. In DDM variables it is N^n A_DDM^dagger K^T K A_DDM, and K^T K is not diagonal: at four points
# sum_O4 |A_s|^2 = 2(|a|^2 + |b|^2 + |a + b|^2), a = A(1,2,3,4), b = A(1,3,2,4). The citations as printed, Berends-Giele as on INSPIRE.
from math import factorial
intro = re.sub(r"\s+", " ", (PAPER_DIR / "sections" / "01_intro.tex").read_text())
opening = ("A full-color (FC) squared amplitude for $n$ gluons is a quadratic form in the $(n-1)!$ color-ordered amplitudes of the trace "
           "basis~\\cite{Berends:1987cv,Mangano:1987xk,Mangano:1990by}, of which only $(n-2)!$ are "
           "independent~\\cite{Kleiss:1988ne,DelDuca:1999rs}. The leading-color (LC) approximation keeps only the diagonal of this form.")
bibtext = (PAPER_DIR / "references.bib").read_text()
i_b = bibtext.find("@article{Berends:1987cv,")
berends = dict(re.findall(r'(\w+) = "\{?(.*?)\}?"', bibtext[i_b:bibtext.find("\n}\n", i_b)])) if i_b >= 0 else {}
ok = (intro.count(opening) == 1 and "$(n-2)!$ independent color-ordered amplitudes" not in intro
      and berends == {"author": "Berends, Frits A. and Giele, W.",
                      "title": "The Six Gluon Process as an Example of Weyl-Van Der Waerden Spinor Calculus",
                      "reportNumber": "Print-87-0522 (LEIDEN)", "doi": "10.1016/0550-3213(87)90604-3", "journal": "Nucl. Phys. B",
                      "volume": "294", "pages": "700-732", "year": "1987"})
for n in (4, 5, 6):
    K, basis = kk_matrix(n)
    Kf = np.array(K, dtype=float)
    KtK = np.array(K.T.dot(K), dtype=object)
    ok &= (len(O(n)) == factorial(n - 1) == Kf.shape[0] and Kf.shape[1] == factorial(n - 2) == np.linalg.matrix_rank(Kf)
           and any(KtK[i, j] != 0 for i in range(KtK.shape[0]) for j in range(KtK.shape[1]) if i != j))
    for Nc in (2, 3, 5):
        C = C_N_matrix(n, Nc)
        ok &= all(C[k, k] == Nc ** n for k in range(C.shape[0]))
K4, basis4 = kk_matrix(4)
a, b = RNG.normal(size=2) + 1j * RNG.normal(size=2)
A4 = np.array(K4, dtype=complex) @ np.array([a, b]) if basis4 == [(1, 2, 3, 4), (1, 3, 2, 4)] else np.zeros(6)
ok &= abs(np.vdot(A4, A4).real - 2 * (abs(a) ** 2 + abs(b) ** 2 + abs(a + b) ** 2)) < 1e-12
check("C0.32", "P-I Sec. I opening: (n-1)! amplitudes of the trace basis [Berends-Giele, MPX, MP], (n-2)! independent [KK, DDM], as "
      "printed; |O_n| = (n-1)!, rank K = (n-2)!, diag C_N = N^n (n = 4, 5, 6; N = 2, 3, 5); K^T K not diagonal; four points "
      "sum |A|^2 = 2(|a|^2 + |b|^2 + |a+b|^2)", ok)

# C0.33: the references for the large-N expansion at the start of Sec. II C (Moshe-Zinn-Justin and Schwartz since 5 Dec 2026, tenth
# round): the sentence and its six citations as printed, in chronological order, and the two new records as INSPIRE gives them
# (page range with a hyphen, as everywhere in Paper I; the book record unchanged).
setup = re.sub(r"\s+", " ", (PAPER_DIR / "sections" / "02_setup.tex").read_text())
large_n = ("We now organize the color sum in powers of $1/N^2$, as in 't~Hooft's large-$N$ expansion~\\cite{tHooft:1973alw,Coleman:1985rnk,"
           "Manohar:1998xv,Moshe:2003xn,Srednicki:2007qs,Schwartz:2014sze}.")
def bib_rec(kind, key):
    i = bibtext.find("@" + kind + "{" + key + ",")
    return dict(re.findall(r'(\w+) = "\{?(.*?)\}?"', bibtext[i:bibtext.find("\n}\n", i)])) if i >= 0 else {}
ok = (setup.count(large_n) == 1
      and bib_rec("article", "Moshe:2003xn") == {"author": "Moshe, Moshe and Zinn-Justin, Jean",
                                                 "title": "Quantum field theory in the large N limit: A Review", "eprint": "hep-th/0306133",
                                                 "archivePrefix": "arXiv", "doi": "10.1016/S0370-1573(03)00263-1", "journal": "Phys. Rept.",
                                                 "volume": "385", "pages": "69-228", "year": "2003"}
      and bib_rec("book", "Schwartz:2014sze") == {"author": "Schwartz, Matthew D.", "title": "Quantum Field Theory and the Standard Model",
                                                  "doi": "10.1017/9781139540940", "isbn": "978-1-107-03473-0, 978-1-107-03473-0",
                                                  "publisher": "Cambridge University Press", "month": "3", "year": "2014"}
      and [int(bib_rec(k, x).get("year", 0)) for k, x in (("article", "tHooft:1973alw"), ("book", "Coleman:1985rnk"),
           ("inproceedings", "Manohar:1998xv"), ("article", "Moshe:2003xn"), ("book", "Srednicki:2007qs"), ("book", "Schwartz:2014sze"))]
      == sorted(int(bib_rec(k, x).get("year", 0)) for k, x in (("article", "tHooft:1973alw"), ("book", "Coleman:1985rnk"),
           ("inproceedings", "Manohar:1998xv"), ("article", "Moshe:2003xn"), ("book", "Srednicki:2007qs"), ("book", "Schwartz:2014sze"))))
check("C0.33", "P-I Sec. II C: the 1/N^2 expansion as in 't Hooft's large-N expansion, six references in chronological order as printed "
      "('t Hooft, Coleman, Manohar, Moshe-Zinn-Justin, Srednicki, Schwartz); the two new records as on INSPIRE", ok)

# C0.34: App. H's large-N citations (Schwartz added since 5 Dec 2026, eleventh round). The double-line notation and Euler's formula cite
# Coleman, Manohar, Srednicki and Schwartz (Euler's formula also 't Hooft), in chronological order. Moshe-Zinn-Justin, a review of vector
# models (no double lines, no genus), is cited only in Sec. II C.
app_h = re.sub(r"\s+", " ", (PAPER_DIR / "appendices" / "H_genus.tex").read_text())
paper_all = paper_source()
ok = (app_h.count("the double-line notation of the large-$N$ literature~\\cite{Coleman:1985rnk,Manohar:1998xv,Srednicki:2007qs,"
                  "Schwartz:2014sze}") == 1
      and app_h.count("Euler's formula $V-E+F=2-2g$~\\cite{tHooft:1973alw,Coleman:1985rnk,Manohar:1998xv,Srednicki:2007qs,"
                      "Schwartz:2014sze}") == 1
      and "Moshe:2003xn" not in app_h and paper_all.count("Moshe:2003xn") == 1 and setup.count("Moshe:2003xn") == 1)
check("C0.34", "P-I App. H: double-line notation [Coleman, Manohar, Srednicki, Schwartz] and Euler's formula ['t Hooft, Coleman, Manohar, "
      "Srednicki, Schwartz] as printed; Moshe-Zinn-Justin (vector models) cited only in Sec. II C", ok)

# C0.35: outgoing gluons, not jets (since 6 Dec 2026). A jet is a spray of hadrons that an algorithm clusters, in general massive and
# without a celestial coordinate; the legs of the amplitude are gluons. "jet" stays only in the first paragraph of Sec. I (multi-jet final
# states at the LHC); "beam" stays (author's choice). In Sec. IV C the transverse momentum of an outgoing gluon points in the direction of
# its celestial coordinate: z = lam^2/lam^1 = (p^1 + i p^2)/(p^0 + p^3) [BHPZ (1.98)], so p^1 + i p^2 = (p^0 + p^3) z with p^0 + p^3 > 0.
intro_raw = (PAPER_DIR / "sections" / "01_intro.tex").read_text().split("\\label{sec:intro}", 1)[1]
intro_pars = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", "\n".join(l for l in intro_raw.splitlines() if not l.startswith("%")))]
first_par = next(p for p in intro_pars if p)
jet_hits = [(f_, m.group(0)) for f_, s_ in flat.items() for m in re.finditer(r"(?i)\b[\w-]*jets?\b", s_)]
gluon_phrases = [
    ("sections/04_identities.tex", "The transverse momentum of an outgoing gluon points in the direction of its celestial coordinate $z$."),
    ("sections/04_identities.tex", "In both cases, therefore, all outgoing gluons on the circle have transverse momenta with a positive component "
                                   "along a fixed direction, and so does their sum."),
    ("sections/04_identities.tex", "If the other beam is off the circle, all $n-2$ outgoing gluons lie on it, and transverse momentum is not conserved."),
    ("sections/04_identities.tex", "it contains both beams and $n-3$ outgoing gluons. Conservation of transverse momentum perpendicular to this "
                                   "plane then forces the last outgoing gluon into the plane as well."),
    ("sections/05_floor.tex", "In the LHC-like sample of App.~\\ref{app:generator}, where the outgoing gluons are separated by $\\Delta R>0.4$,"),
    ("appendices/A_generator.tex", "The outgoing gluons satisfy $p_T>30$\\,GeV, $|\\eta|<6$ and $\\Delta R>0.4$"),
    ("appendices/A_generator.tex", "we generate the transverse momenta, rapidities and azimuths of the outgoing gluons on an"),
    ("sections/06_ceiling.tex", "the octahedral events, with all four outgoing gluons at rapidity zero and at right angles to each other,"),
]
ok = (jet_hits == [("sections/01_intro.tex", "Multi-jet")]
      and first_par.startswith("Multi-jet final states, produced mainly by gluons in the initial state, are among the most expensive "
                               "processes to simulate for the Large Hadron Collider (LHC) program")
      and all(flat[f_].count(p_) == 1 for f_, p_ in gluon_phrases)
      and sum(len(re.findall(r"\bbeams?\b", s_)) for s_ in flat.values()) == 8)
for _ in range(200):                                                     # outgoing gluons: p_T is a positive multiple of z
    E_, th, ph = RNG.uniform(0.1, 10), RNG.uniform(0.01, np.pi - 0.01), RNG.uniform(0, 2 * np.pi)
    p_ = E_ * np.array([1, np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    lam_, _ = spinors(p_)
    q_ = (p_[1] + 1j * p_[2]) / (lam_[1] / lam_[0])
    ok &= abs(q_.imag) < 1e-12 * abs(q_) and q_.real > 0 and abs(q_.real - (p_[0] + p_[3])) < 1e-12 * p_[0]
check("C0.35", "P-I wording: 'jet' only in the first paragraph of Sec. I ('Multi-jet final states'); the eight places that now say "
      "'outgoing gluon(s)' (Secs. IV C, V, VI F, App. A) as printed; 'beam' kept (8 uses); p^1 + i p^2 = (p^0 + p^3) z, a positive "
      "multiple of z, for outgoing gluons (200 random momenta)", ok)

# C0.36: the SL(2,C) elements of the Lorentz-covariance argument of Sec. V C are written fraktur g, g' and g~ (since 6 Dec 2026), because
# g is the genus (Secs. II C, App. H). The paragraph as printed; no group element called g left in Paper I; and the identity
# (1, gz) = (gamma z + delta)^-1 g~ (1, z) with g~ = (delta gamma; beta alpha), det g~ = 1, for random g in SL(2,C).
sec5 = flat["sections/05_floor.tex"]
ok = (sec5.count(r"\emph{Lorentz covariance.} Let $\mathfrak g=\big(\begin{smallmatrix}\alpha&\beta\\\gamma&\delta\end{smallmatrix}\big)\in "
                 r"{\rm SL}(2,\mathbb C)$ act on the $z_i$ and, independently, $\mathfrak g'$ on the $w_i$.") == 1
      and sec5.count(r"$(1,\mathfrak g z_i)=(\gamma z_i+\delta)^{-1}\tilde{\mathfrak g}(1,z_i)$ with $\det\tilde{\mathfrak g}=1$.") == 1
      and not any(p_ in s_ for s_ in flat.values() for p_ in ("\\tilde g", "$g=\\big(", "(1,gz", "$g'$ on the"))
      # App. D: the complexified generators of the ceiling certificate are Xi' (since 6 Dec 2026; they were g'), and no g' is left
      and flat["appendices/D_certificate.tex"].count("(\\max_a\\|h^\\beta_a\\|_1)^2\\max|\\Xi'|^2") == 1
      and flat["appendices/D_certificate.tex"].count("and $\\Xi'$ the complexified generators.") == 1
      and not any(re.search(r"(?<![A-Za-z\\])g'", s_.replace("\\mathfrak g", "")) for s_ in flat.values()))
for _ in range(50):
    a_, b_, c_, z_ = (complex(*RNG.normal(size=2)) for _ in range(4))
    d_ = (1 + b_ * c_) / a_                                              # alpha delta - beta gamma = 1
    gt = np.array([[d_, c_], [b_, a_]])
    ok &= (np.allclose(np.array([1, (a_ * z_ + b_) / (c_ * z_ + d_)]), gt @ np.array([1, z_]) / (c_ * z_ + d_))
           and abs(np.linalg.det(gt) - 1) < 1e-9)
check("C0.36", "P-I: g is the genus only. Sec. V C: the SL(2,C) elements are fraktur g, g' and g~, as printed; App. D: the complexified "
      "generators are Xi'; no group element or generator called g left; "
      "(1, g z) = (gamma z + delta)^-1 g~ (1, z), det g~ = 1 (50 random elements)", ok)

# C0.37: App. B, which tests the generated amplitudes (Table III), is cited where NMHV amplitudes first appear in Sec. III C (since 6 Dec 2026);
# before, only App. A pointed to it. The sentence as printed; the first "NMHV" of Sec. III C is the one that carries the pointer; App. B
# exists under its label, and App. A still points to it.
s3 = flat["sections/03_spectra.tex"]
c3 = s3[s3.index("\\subsection{The BCJ subspace}"):]
lead = "a third of which are NMHV (the amplitudes are tested in App.~\\ref{app:properties}), none has $r$ below $8/9$"
ok = (c3.count(lead) == 1 and c3.index("NMHV") == c3.index(lead) + len("a third of which are ")
      and "\\label{app:properties}" in flat["appendices/B_properties.tex"]
      and "We test the analytic properties of the MHV and NMHV amplitudes themselves in App.~\\ref{app:properties}." in flat["appendices/A_generator.tex"])
check("C0.37", "P-I Sec. III C: the first mention of NMHV amplitudes points to App. B, which tests them (Table III); App. B exists and App. A "
      "still points to it", ok)

# C0.38: Paper I cites Badger, Henn, Plefka and Zoia [Badger:2023eqz] without their equation numbers (since 6 Dec 2026, at the author's
# request). App. A introduced the polarizations (A1), the propagator and the vertices (A3) with "[its Eq. (1.124)]", "[its Eq. (1.148)]"
# and "[its Eq. (1.149)]", and App. B called the BCFW shift valid with "[Eq. (2.48) of Ref. ...]"; the author had replaced "[Eqs. (1.192)
# and (1.193) of Ref. ...]" by "[Ref. ...]" by hand. Part 0 and the notes keep the numbers, since they check the code against the book
# equation by equation, and other references keep theirs (App. H: Eq. (2.4) of Kristjansen et al.). Comments are not printed and are
# skipped. The attributions stay: App. A names the source of the polarizations and Feynman rules before (A1) and (A3), and the
# Parke-Taylor sentence and App. B cite it.
live = {f: re.sub(r"\s+", " ", re.sub(r"(?<!\\)%.*", "", (PAPER_DIR / f).read_text())) for f in files}
alltext = " ".join(live.values())
at = [m.span() for m in re.finditer(r"\\cite\{[^}]*Badger:2023eqz[^}]*\}", alltext)]


def around(i, j):
    """The words that go with a citation: back to the last '[' or sentence end, forward to the next ']' or sentence end."""
    return re.split(r"\[|\.\s", alltext[max(0, i - 60):i])[-1] + " | " + re.split(r"\]|\.\s", alltext[j:j + 40])[0]


numbered = [around(i, j) for i, j in at if re.search(r"\(\d+\.\d+\)", around(i, j))]
its = re.findall(r"\[its\s", alltext)
a_app, b_app = live["appendices/A_generator.tex"], live["appendices/B_properties.tex"]
src = ("For the recursion we use the polarizations and the color-ordered Feynman rules of Ref.~\\cite{Badger:2023eqz}. Written as "
       "bispinors, the polarizations are \\begin{equation}")
prop = ("has the propagator ${-i\\eta_{\\nu_1\\nu_2}/(k^2+i0)}$. With all momenta outgoing and the gluons in cyclic order, the three- "
        "and four-gluon vertices are \\begin{equation}")
ok = (len(at) > 0 and not numbered and not its
      and a_app.count(src) == 1 and a_app.find(src) < a_app.find("\\label{eq:polarizations}")
      and a_app.count(prop) == 1 and a_app.find(prop) < a_app.find("\\label{eq:feynrules}")
      and "Parke-Taylor formula and its conjugate~\\cite{Badger:2023eqz}." in a_app      # since 7 Dec 2026 without the
      and "a valid shift~\\cite{Badger:2023eqz}." in b_app                               # brackets "[Ref. [41]]"
      and "[Ref.~\\cite{" not in alltext)
check("C0.38", f"P-I cites Badger-Henn-Plefka-Zoia without their equation numbers ({len(at)} citations, {len(numbered)} with an equation "
      f"number, {len(its)} '[its ...]'); App. A names them as the source before (A1) and (A3); the Parke-Taylor sentence and App. B cite them", ok)

# C0.39: the front matter (since 6 Dec 2026). The orcidlink package links its logo to https://orcid.org/<argument>, so the argument must be
# the bare identifier: given the full URL, the link was https://orcid.org/https://orcid.org/... . The identifier is tested by its
# ISO 7064 MOD 11-2 check character, and the logo follows the name after a thin space, not a comma. The acknowledgments as printed: the
# three grants as a list, each number in parentheses with no spaces around the slashes, no spaced hyphen. The e-mail is not read.
front = (PAPER_DIR / "paper_main.tex").read_text()
au = re.search(r"\\author\{([^{}]*?)\\,\\orcidlink\{([^{}]*)\}\}", front)


def orcid_ok(x):
    """Bare ORCID identifier with a valid ISO 7064 MOD 11-2 check character."""
    m = re.fullmatch(r"(\d{4})-(\d{4})-(\d{4})-(\d{3})([\dX])", x)
    if not m:
        return False
    total = 0
    for ch in "".join(m.groups()[:4]):
        total = (total + int(ch)) * 2
    r = (12 - total % 11) % 11
    return m.group(5) == ("X" if r == 10 else str(r))


ack = re.search(r"\\begin\{acknowledgments\}(.*?)\\end\{acknowledgments\}", front, re.S)
ack_flat = re.sub(r"\s+", " ", ack.group(1)).strip() if ack else ""
want_ack = ("The author is supported by the IIT Kanpur faculty initiation grant (IITK/PHY/2023499), by the Advanced Research Grant of the "
            "Anusandhan National Research Foundation (ANRF/ARG/2025/005801/PS), and by the ANRF MISSION AI for Science and Engineering "
            "Grant (ANRF/AISE/2025/000373/AISSAI). The author acknowledges the use of the Claude Opus 5.5 model for generating the "
            "cross-check scripts for numerical verification and for partly designing the certificate-based derivation. The main proofs are "
            "the author's own and were worked out by hand, and the author wrote the manuscript.")   # second paragraph: the author, 7 Dec 2026
ok = (au is not None and not au.group(1).rstrip().endswith(",") and orcid_ok(au.group(2))
      and front.count("\\orcidlink{") == 1 and "\\usepackage{orcidlink}" in front
      and ack_flat == want_ack and not re.search(r"\s-\s|\s/|/\s|\w\(", ack_flat)
      and re.search(r"\(ANRF/AISE/2025/000373/AISSAI\)\.[ \t]*\n[ \t]*\n[ \t]*The author acknowledges", ack.group(1)) is not None
      and "\\\\" not in ack.group(1))                      # a new paragraph, not a forced line break
check("C0.39", "P-I front matter: the ORCID logo follows the name after a thin space (no comma) and links to https://orcid.org/<iD> with "
      "a bare iD whose ISO 7064 check character is valid; the acknowledgments as printed (three grants, numbers in parentheses, no "
      "spaced hyphen; the use of Claude Opus 5.5 in a paragraph of its own)", ok)

# C0.40: the bibliography starts on a page of its own (since 7 Dec 2026, at the author's request): \clearpage between the last
# appendix and \bibliography. In two-column REVTeX \newpage would only end the column. The appendices come in the order A to J.
back = re.sub(r"(?<!\\)%.*", "", front)
inputs = re.findall(r"\\input\{appendices/([A-Z])_[a-z]+\}", back)
tail = back[back.find("\\input{appendices/J_identities}"):]
ok = (inputs == list("ABCDEFGHIJ") and back.count("\\bibliography{references}") == 1
      and re.fullmatch(r"\\input\{appendices/J_identities\}\s*\\clearpage\s*\\bibliography\{references\}\s*\\end\{document\}\s*", tail)
      is not None)
check("C0.40", "P-I back matter: appendices A to J, then \\clearpage, so that the bibliography starts on a new page", ok)

# C0.41: App. A quotes no timings of the generator (since 7 Dec 2026, at the author's request: the sentence with the times per event
# on two CPUs was removed); the MG5_aMC comparison states that r agrees at the drawn helicity of each event.
appa = flat["appendices/A_generator.tex"]
timing = re.findall(r"\\,ms\b|ms per event|M1 Max|Xeon|one core|per event for all helicities", appa)
ok = (not timing and appa.count("At the drawn helicity of each event it reproduces the ratio $r$ to $1.4\\times10^{-13}$.") == 1)
check("C0.41", "P-I App. A: no timings of the generator; the agreement of r with MG5_aMC is stated at the drawn helicity", ok)

# C0.42: the data-availability statement cites the Zenodo record of Paper I (since 7 Dec 2026, when the author reserved its DOI): no
# placeholder is left, the statement cites the record, and the reference prints its DOI. In the repository the DOI also equals the
# one in release/zenodo/record.json, from which the record's README and CITATION.cff are built (that file is not in the record).
DOI = "10.5281/zenodo.24904482"
# since 7 Dec 2026 an unnumbered section (the author's edit; it was \paragraph*), with or without a final period
avail_head = re.search(r"\\section\*\{Data and code availability\.?\}", front)
avail = front[avail_head.start():front.index("\\appendix")] if avail_head else ""
entry = re.search(r"@misc\{Ganguly:2026zenodo,(.*?)\n\}", bibtext, re.S)
rec = ROOT_PATH / "release" / "zenodo" / "record.json"
ok = (not re.search(r"\\todo\{", "\n".join(l for l in front.splitlines() if "\\newcommand" not in l))
      and all("\\todo{" not in flat[f_] for f_ in flat if f_ != "paper_main.tex")
      and "are openly available on Zenodo~\\cite{Ganguly:2026zenodo}." in re.sub(r"\s+", " ", avail)
      and entry is not None and f'doi = "{DOI}"' in entry.group(1) and f"{{doi:{DOI}}}" in entry.group(1)
      and (not rec.exists() or json.loads(rec.read_text())["doi"] == DOI))
check("C0.42", f"P-I data availability: no placeholder left; the statement cites the Zenodo record, whose reference prints "
      f"doi:{DOI}" + (" (= release/zenodo/record.json)" if rec.exists() else ""), ok)

# C0.43: the GitHub repository of Paper I (since 7 Dec 2026, at the author's request; private until the paper is announced). The
# data and code availability statement names it after the Zenodo record, and its reference prints the URL of
# release/zenodo/record.json, from which the record's README, CITATION.cff and metadata and the repository itself are built
# (release/github/build_github.py, from the record's zip). In the project repository also: the README template of the GitHub
# repository cites equations by label, numbered from Paper I's aux file at build time, and sections of the record's README by
# heading, and all of them exist; its two figures are Figs. 1 and 2 of the derivations document, whose flow map says "standard
# results" (no "textbook" on a public page). The files of release/ and proof_check/sections/ are not in the record.
GH = "https://github.com/sanmayphy/six-gluon-color-bounds"
avail_flat = re.sub(r"\s+", " ", avail)
gh_entry = re.search(r"@misc\{Ganguly:2026github,(.*?)\n\}", bibtext, re.S)
note = re.search(r'note = "\\href\{([^}]*)\}\{(.*)\}",', gh_entry.group(1)) if gh_entry else None
ok = ("are openly available on Zenodo~\\cite{Ganguly:2026zenodo}. The code is also on GitHub~\\cite{Ganguly:2026github}, together "
      "with instructions for repeating the checks and an overview of the proofs." in avail_flat
      and paper_source().count("Ganguly:2026github") == 1
      and note is not None and note.group(1) == GH and note.group(2).replace("\\allowbreak ", "") == GH.split("://")[1]
      and 'howpublished = "GitHub repository"' in gh_entry.group(1))
release = ROOT_PATH / "release"
in_repo = (release / "github" / "README_github.md").exists()
if in_repo:
    tpl = (release / "github" / "README_github.md").read_text()
    labels = set(re.findall(r"\\label\{([^}]+)\}", paper_source()))
    headings = set(re.findall(r"^## (.+)$", (release / "zenodo" / "README_record.md").read_text(), re.M))
    used_eqs = set(re.findall(r"@@EQ:([^@]+)@@", tpl))
    used_secs = set(re.findall(r"@@RECORD:([^@]+)@@", tpl))
    flowmap = (ROOT_PATH / "proof_check" / "sections" / "00a_flowmap.tex").read_text()
    builder = (release / "github" / "build_github.py").read_text()
    ok &= (json.loads((release / "zenodo" / "record.json").read_text()).get("github") == GH
           and len(used_eqs) >= 10 and used_eqs <= labels and used_secs <= headings
           and "figures/flowmap.svg" in tpl and "figures/design.svg" in tpl
           and '"sections/00a_flowmap.tex"' in builder and '"sections/00b_design.tex"' in builder
           and "textbook" not in flowmap and "Inputs used throughout (standard results, BHPZ)" in flowmap
           and "@@GITHUB_SENTENCE@@" in (release / "zenodo" / "README_record.md").read_text())
check("C0.43", "P-I data and code availability also cites the GitHub repository, whose reference prints the URL of record.json"
      + (f"; the README template's {len(used_eqs)} equation labels and {len(used_secs)} record sections exist; Figs. 1, 2 of "
         "the derivations as its figures, without 'textbook'" if in_repo else ""), ok)

# C0.44: the review of Paper I of 7 Dec 2026, applied at the author's request ("Apply all of these"): the reworded sentences as
# printed, each once, and the rules they enforce from now on. First person (no imperative such as "To see it, choose" or "For (b),
# write"); no sentence starts with an abbreviation (APS); lambda only for spinors (Hessian eigenvalues mu_s, mu_b; representations R in
# App. E); no run times; "gauge" not for fixing the Moebius frame; weights with their sign; notation without clashes: the adjacency
# sums \mathcal A_{kl} (not A, the amplitudes), the Cholesky factors \mathcal L_beta (not L), \mathcal Q in App. E, the four other
# gluons k_1 < ... < k_4 of Eq. (42) (n is the multiplicity), P_6^{(i)} (the bar is complex conjugation), Psi(w) in App. G (N is the
# number of colors); no commit hash of pyAmpliCol; and the display after Eq. (9) without blank lines around it.
src44 = re.sub(r"\s+", " ", re.sub(r"(?<!\\)%.*", "", paper_source()))
printed44 = [
    "Exact properties of $r$ have yet to be established.",
    "with run times that grow exponentially, rather than factorially, with the multiplicity",
    "Both identities rest on an exact color-dressed eikonal insertion, which is the Ward identity of a Kac-Moody current algebra",
    "What is new here are these identities and what they imply for the physical, conjugated color sum:",
    "The squares carry a representation of $S_6$ tied to its exceptional outer automorphism,",
    "The KK subspace of six gluons splits into three irreducible representations of the permutation group,",
    "makes conjugation act on at most one celestial coordinate",
    "Section~\\ref{sec:floor} proves the six-point floor. Section~\\ref{sec:ceiling} proves the ceiling,",
    "so it cancels in $r$ and factors out of every color sum below.",
    "as implemented in pyAmpliCol~\\cite{Frederix:2026lml}, we checked",
    "Here $z=(z_1,\\dots,z_n)$ denotes the celestial coordinates of the $n$ gluons.",
    "where $g$ is the genus of the closed surface~\\cite{tHooft:1973alw}.",
    "Without complex conjugation the answer is simple:",
    "asks whether this persists beyond six points.",
    "can also be derived by hand.",
    "A loop of four lines is therefore the symmetrized trace",
    "the top-genus form $H_{(n-1)/2}$ vanishes on the KK subspace",
    "with $M_{H_3}$ the 0/1 matrix of $H_3$",
    "Each cross product of two of the vectors or triple product of three is a column of two or three boxes",
    "With $P_0$ the projector onto the U(1) component and $C_A=2N$ the adjoint Casimir",
    "Hence $\\Phi$ has no poles at all",
    "To see it, let us choose three points", "To see it, let us map the $n-1$ celestial coordinates",
    "For (b), let us write $P=(p_1,\\dots,p_6)$", "Let us now count the factors.",
    "By Eq.~\\eqref{eq:rXh}, proving the floor",
    "let $k_1<k_2<k_3<k_4$ be the four \\emph{other} gluons.",
    "with $s$ the squared center-of-mass energy",
    "the correction $\\delta_{\\rm MHV}=r_{\\rm MHV}/(1-N^{-2})-1$",
    "a ceiling for $r_{\\rm MHV}$ that holds for every $N$.",
    "squares of polynomials of weight $-2$ in every gluon.",
    "$\\ell(\\sigma)-1$ of them opposite ones.",
    "Positivity thus cannot come from",
    "Equation~\\eqref{eq:pyramidforms} therefore gives",
    "At eight points $\\Gamma_1/L$ and $\\Gamma_2/L$ stay above",
    "has weight $-4$ in each gluon, so the natural ansatz is a sum of squares of invariants of weight $-2$.",
    "since the six-point certificate rests on structure that is special to six points.",
    "the octahedral events, in which the six gluons move along the coordinate axes of some Lorentz frame.",
    "whose structure reflects the outer automorphism of $S_6$.",
    "and the BCJ floor becomes one inequality",
    "away from the two families through the octahedron.",
    "The tests of symmetries and of the Ward identity are direct.",
    "on the slice $z_{1,2,3}=w_{1,2,3}=(0,1,-1)$,", "without fixing the frame,",
    "\\mathcal Q(A)=\\sum_{R\\in\\{(4,2),(2^3),(3,1^3)\\}}q_R\\,L(A_R)",
    "$\\Psi$ is therefore a polynomial",
    "where $P_6^{(i)}$ is the six-point target",
]
forbidden44 = ["\\lambda_s", "\\lambda_b", "\\sum_{\\lambda\\in", "q_\\lambda", "L_\\beta L_\\beta", "(L_\\beta)", "[Q]'", "k<l<m<n",
               "\\bar\\imath", "N(w)=D(w)", "de667a9", "minutes", "one core", "takes 15", "gauge slice", "gauge fixing",
               "weight-two", "weight four", "Such a loop is therefore", "Positivity can thus not"]
imperative = re.findall(r"To see (?:it|this), (?!let us|we)\w+|For \([a-c]\), (?!let us|we )\w+|\. Now [a-z]+ the", src44)
abbrev = re.findall(r"[a-z0-9)\]}$][.!?] (?:Eqs?|Figs?|Secs?|Refs?|Apps?)\.~", src44)
plainA = [m.start() for m in re.finditer(r"A'?_\{(?:kl|12)\}", src44) if not src44[:m.start()].endswith("\\mathcal ")]
raw2 = (PAPER_DIR / "sections" / "02_setup.tex").read_text()
missing44 = [t[:60] for t in printed44 if src44.count(t) != 1]
present44 = [t for t in forbidden44 if t in src44]
ok = (not missing44 and not present44 and not imperative and not abbrev and not plainA
      and "\\mathcalL_\\beta\\mathcalL_\\beta^T" in src44.replace(" ", "")
      and "given by\n\\begin{equation*}" in raw2 and "\\end{equation*}\nThe summation runs over" in raw2)
check("C0.44", f"P-I review of 7 Dec 2026: {len(printed44)} reworded statements as printed, each once; first person, no sentence starts with "
      "an abbreviation, lambda only for spinors, no run times, no 'gauge' for the frame, weights with sign, the new symbols (mathcal A_kl, "
      "mathcal L_beta, mathcal Q, k_1..k_4, P_6^(i), Psi), no commit hash, no blank lines around the display after Eq. (9)", ok)
for m_ in missing44:
    print("    not printed once:", m_)
for m_ in present44 + imperative + abbrev:
    print("    still present:", m_)

# C0.45: the connection to the amplituhedron community (since 7 Dec 2026, at the author's request, for the visibility of Paper I there).
# The abstract says that the subleading term is manifestly positive; Sec. II B says that, with the measure on the moduli space, the
# Parke-Taylor factor is the canonical form of the region of ordered real points, a positive geometry (Arkani-Hamed, Bai, Lam; Arkani-Hamed,
# Bai, He, Yan); Sec. V C puts the certificate next to the positivity of amplitudes that is not manifest, the amplitude form inside the
# amplituhedron (Arkani-Hamed, Trnka; Arkani-Hamed, Hodges, Trnka) and the multi-loop positivity of six-point amplitudes (Dixon, von Hippel,
# McLeod, Trnka). The five references as INSPIRE gives them, with the JHEP convention of the file (volume = year, number = issue).
src45 = re.sub(r"\s+", " ", re.sub(r"(?<!\\)%.*", "", paper_source()))
printed45 = [
    "The floor holds because the subleading term is manifestly positive, an explicit sum of squares of Mandelstam and parity-odd "
    "invariants,",
    "With the measure on the moduli space of $n$ points, $\\PT_\\sigma$ is the canonical form of the region in which real points are "
    "ordered as in $\\sigma$, a positive geometry~\\cite{Arkani-Hamed:2017tmz,Arkani-Hamed:2017mur}.",
    "Positivity that is not manifest is known as well: in planar $\\mathcal N=4$ super-Yang-Mills theory the amplitude form is "
    "conjectured to be positive inside the amplituhedron~\\cite{Arkani-Hamed:2013jha,Arkani-Hamed:2014dca}, and six-point amplitudes "
    "are found to stay positive in the corresponding kinematic region through several loops~\\cite{Dixon:2016apl}.",
]
refs45 = {"Arkani-Hamed:2013jha": ("1312.2007", "10.1007/JHEP10(2014)030", "2014", "10", "030"),
          "Arkani-Hamed:2014dca": ("1412.8478", "10.1007/JHEP08(2015)030", "2015", "08", "030"),
          "Dixon:2016apl": ("1611.08325", "10.1007/JHEP02(2017)112", "2017", "02", "112"),
          "Arkani-Hamed:2017tmz": ("1703.04541", "10.1007/JHEP11(2017)039", "2017", "11", "039"),
          "Arkani-Hamed:2017mur": ("1711.09102", "10.1007/JHEP05(2018)096", "2018", "05", "096")}


def rec45(key):
    m = re.search(r"@article\{" + re.escape(key) + r",(.*?)\n\}", bibtext, re.S)
    return dict(re.findall(r'(\w+) = "\{?(.*?)\}?"', m.group(1))) if m else {}


ok = (all(src45.count(t) == 1 for t in printed45)
      and src45.count("Arkani-Hamed:2017tmz") == 1 and src45.count("Dixon:2016apl") == 1
      and src45.index("Arkani-Hamed:2017tmz") < src45.index("\\label{eq:mhvamp}")                       # Sec. II B, after Eq. (6)
      and src45.index("\\subsection{The certificate}") < src45.index("Dixon:2016apl") < src45.index("\\label{eq:sosmom}")
      and all(rec45(k).get("eprint") == e and rec45(k).get("doi") == d and rec45(k).get("journal") == "JHEP"
              and rec45(k).get("volume") == v and rec45(k).get("number") == n_ and rec45(k).get("pages") == p_
              for k, (e, d, v, n_, p_) in refs45.items()))
check("C0.45", "P-I amplituhedron community: 'manifestly positive' in the abstract; Parke-Taylor factors as canonical forms of a positive "
      "geometry (Sec. II B) and the positivity of amplitudes inside the amplituhedron (Sec. V C), as printed; five references as on "
      "INSPIRE (1312.2007, 1412.8478, 1611.08325, 1703.04541, 1711.09102)", ok)
for t in printed45:
    if src45.count(t) != 1:
        print("    not printed once:", t[:70])

summary("check_00_conventions")
