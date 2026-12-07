"""Shared, self-contained building blocks for the proof_check scripts.

Nothing here imports from amplab/ or crosscheck/: every object is rebuilt from its definition in the
conventions of Badger, Henn, Plefka and Zoia (BHPZ), as summarised in proof_check/sections/00_conventions.tex.

Labels: legs are 1..n. An ordering sigma is a tuple (sigma_1, ..., sigma_n) with sigma_1 = 1 (canonical
representative of its cyclic class); O(n) lists the (n-1)! of them.
"""

import itertools
import pathlib
import re
from fractions import Fraction

import numpy as np

RNG = np.random.default_rng(20261004)
_results = []


# ----------------------------------------------------------------------------------------------- reporting
def check(tag, desc, dev, tol=1e-10):
    """Record and print one check; dev is a max deviation (0 for exact checks) or a bool (True = pass)."""
    ok = bool(dev) if isinstance(dev, (bool, np.bool_)) else float(dev) <= tol
    shown = "exact" if isinstance(dev, (bool, np.bool_)) else f"{float(dev):.1e}"
    print(f"[{tag:>7}] {'PASS' if ok else 'FAIL'}  {desc}  ({shown})")
    _results.append((tag, ok))
    return ok


def summary(name):
    n_ok = sum(ok for _, ok in _results)
    print(f"{name}: {n_ok}/{len(_results)} checks pass")
    if n_ok != len(_results):
        raise SystemExit(1)


# ----------------------------------------------------------------------------------------------- Paper I source
# Paper I is the theory-only paper docs/paper/theory_prd_paper/paper_main.tex (since 2026-12-05), which inputs one file per
# section (sections/) and one per appendix (appendices/); its references are in references.bib (BibTeX). The combined
# paper with the surrogate study, docs/paper/prd_paper, is frozen at commit c60dd2d; Part 13 reads its Sec. VIII through
# combined_source().
PAPER_DIR = pathlib.Path(__file__).resolve().parents[2] / "docs" / "paper" / "theory_prd_paper"
COMBINED_DIR = pathlib.Path(__file__).resolve().parents[2] / "docs" / "paper" / "prd_paper"


def _joined(folder):
    def expand(path):
        lines = []
        for line in path.read_text().splitlines():
            m = re.fullmatch(r"\\input\{([^}]*)\}", line.strip())
            lines += expand(folder / f"{m.group(1)}.tex") if m else [line]
        return lines
    return "\n".join(expand(folder / "paper_main.tex")) + "\n"


def paper_source():
    """Paper I's source as one text: paper_main.tex with every line \\input{file} replaced by that file."""
    return _joined(PAPER_DIR)


def combined_source():
    """The frozen combined paper (docs/paper/prd_paper) as one text, for the surrogate study of its Sec. VIII."""
    return _joined(COMBINED_DIR)


def paper_text():
    """Paper I's source with every run of white space replaced by one space, for checks that read a sentence of it."""
    return re.sub(r"\s+", " ", paper_source())


def strip_layout(text):
    """LaTeX without layout: spaces, line breaks, alignment, thin and thick spaces."""
    for tok in ("\\\\", "&", "\\qquad", "\\quad", "\\,", "\\;", "\\!"):
        text = text.replace(tok, "")
    return re.sub(r"\s+", "", text)


def paper_display(label):
    """The numbered display of Paper I with this label, without layout."""
    src = paper_source()
    i = src.index("\\label{" + label + "}")
    return strip_layout(src[src.rindex("\\begin{equation}", 0, i):i])


def latex_expr(text):
    """SymPy expression of a short LaTeX formula: letters, Greek letters, digits, +, -, powers, parentheses, \\frac{}{},
    and products written by juxtaposition."""
    import sympy as sp
    t = re.sub(r"\\[,;!]|\\q?quad|\\[bB]ig[lr]?", " ", text)
    frac = re.compile(r"\\[td]?frac\{([^{}]*)\}\{([^{}]*)\}")
    while frac.search(t):
        t = frac.sub(r"((\1)/(\2))", t)
    toks = re.findall(r"\\[A-Za-z]+|[A-Za-z]|\d+|[-+*/^()]", t.replace("{", "(").replace("}", ")"))
    names, out, prev = {}, "", ""
    for tok in toks:
        word = tok.lstrip("\\")
        if prev and (prev == ")" or prev.isalnum()) and (word == "(" or word.isalnum()):
            out += "*"
        if word.isalpha():
            names[f"v_{word}"] = sp.Symbol(word)
            out += f"v_{word}"
        else:
            out += "**" if word == "^" else word
        prev = word
    return sp.sympify(out, locals=names)


# ----------------------------------------------------------------------------------------------- colour
def un_generators(N):
    """U(N) generators T^0..T^{N^2-1}: Hermitian, Tr(T^a T^b) = delta^{ab} [BHPZ (1.47)], T^0 = 1/sqrt(N).

    T^1..T^{N^2-1} are the generalized Gell-Mann matrices divided by sqrt(2), i.e. a basis of SU(N)."""
    T = [np.eye(N, dtype=complex) / np.sqrt(N)]
    for j in range(N):
        for k in range(j + 1, N):
            S = np.zeros((N, N), complex); S[j, k] = S[k, j] = 1
            A = np.zeros((N, N), complex); A[j, k] = -1j; A[k, j] = 1j
            T += [S / np.sqrt(2), A / np.sqrt(2)]
    for l in range(1, N):
        D = np.zeros((N, N), complex)
        D[:l, :l] = np.eye(l); D[l, l] = -l
        T.append(D / np.sqrt(l * (l + 1)))
    return np.array(T)


def structure_constants(T):
    """f^{abc} = -i/sqrt(2) Tr(T^a [T^b, T^c])  [BHPZ (1.48)], for all U(N) indices (f^{0bc} = 0)."""
    comm = np.einsum("bij,cjk->bcik", T, T) - np.einsum("cij,bjk->bcik", T, T)
    return (-1j / np.sqrt(2) * np.einsum("aij,bcji->abc", T, comm)).real


def adjoint_generators(f):
    """(T_A^c)_{be} = -i sqrt(2) f^{cbe}  [BHPZ (1.56)], as an array [c, b, e]."""
    return -1j * np.sqrt(2) * f


# ----------------------------------------------------------------------------------------------- orderings
def O(n):
    """Canonical orderings of legs 1..n: tuples starting with 1, (n-1)! of them."""
    return [(1,) + p for p in itertools.permutations(range(2, n + 1))]


def hat(sigma):
    """sigma-hat as a dict: leg sigma_k -> sigma_{k+1} (cyclically)."""
    n = len(sigma)
    return {sigma[k]: sigma[(k + 1) % n] for k in range(n)}


def compose(p, q):
    """(p q)(m) = p(q(m)): apply q first."""
    return {m: p[q[m]] for m in q}


def inverse(p):
    return {v: k for k, v in p.items()}


def cycles(p):
    """Number of cycles of a permutation given as a dict, fixed points included."""
    seen, c = set(), 0
    for m in p:
        if m not in seen:
            c += 1
            while m not in seen:
                seen.add(m); m = p[m]
    return c


def reverse(sigma):
    """sigma^R = (sigma_n, ..., sigma_1), returned as its canonical representative."""
    return canonical(tuple(reversed(sigma)))


def canonical(seq):
    k = seq.index(1)
    return tuple(seq[k:] + seq[:k])


def C_N_matrix(n, N):
    """U(N) colour matrix C_N[sigma, tau] = N^{c(sigma-hat tau-hat^{-1})} (paper Eq. (3)), exact integers."""
    orders = O(n)
    hats = [hat(s) for s in orders]
    return np.array([[N ** cycles(compose(hs, inverse(ht))) for ht in hats] for hs in hats], dtype=object)


# ----------------------------------------------------------------------------------------------- traces
def trace_tensor(T, sigma):
    """t_sigma^{a_1...a_n} = Tr(T^{a_{sigma_1}} ... T^{a_{sigma_n}}) as an array indexed [a_1, ..., a_n]."""
    n = len(sigma)
    letters = "abcdefghij"[:n]
    # matrix chain in the order sigma_1, ..., sigma_n, closed into a trace
    idx = "klmnopqrst"
    ops = []
    for k, leg in enumerate(sigma):
        ops.append(f"{letters[leg - 1]}{idx[k]}{idx[(k + 1) % n]}")
    expr = ",".join(ops) + "->" + letters
    return np.einsum(expr, *([T] * n), optimize=True)


def dressed(T, n, coeffs):
    """sum_sigma coeffs[sigma] t_sigma  (a colour tensor), coeffs a dict over O(n)."""
    out = 0
    for s in O(n):
        out = out + coeffs[s] * trace_tensor(T, s)
    return out


def unconj(X, Y):
    """<X, Y> = sum_a X^a Y^a (no complex conjugation), over all U(N) indices."""
    return np.sum(X * Y)


def apply_colour_op(TA, c, leg, X):
    """(T^c_leg X)^{... a_leg ...} = sum_e (T_A^c)_{a_leg e} X^{... e ...}; leg is 1-based."""
    Xm = np.moveaxis(X, leg - 1, 0)
    Y = np.tensordot(TA[c], Xm, axes=([1], [0]))
    return np.moveaxis(Y, 0, leg - 1)


# ----------------------------------------------------------------------------------------------- kinematics
def PT(sigma, z):
    """PT_sigma(z) = prod_k 1/(z_{sigma_k} - z_{sigma_{k+1}}), z indexed by leg (z[leg])."""
    n = len(sigma)
    out = 1
    for k in range(n):
        out = out / (z[sigma[k]] - z[sigma[(k + 1) % n]])
    return out


def random_punctures(n, rng=RNG, complex_=True):
    z = rng.normal(size=n) + (1j * rng.normal(size=n) if complex_ else 0)
    return {i + 1: z[i] for i in range(n)}


def massless(n_out, rng=RNG, incoming=2):
    """Random real massless momenta, legs 1..incoming incoming (E < 0, all-outgoing convention).
    Momentum conservation is not imposed (not needed for the spinor identities)."""
    p = []
    for i in range(n_out + incoming):
        v = rng.normal(size=3)
        E = np.linalg.norm(v)
        sgn = -1 if i < incoming else 1
        p.append(sgn * np.array([E, *v]))
    return np.array(p)


def spinors(p):
    """BHPZ (1.98) for p0 > 0, continued with |-p> = i|p>, |-p] = i|p]  [BHPZ (1.113)] for p0 < 0.
    Returns (lam, lamt) with lam = (lam^1, lam^2), lamt = (lamt^1, lamt^2)."""
    if p[0] > 0:
        r = np.sqrt(p[0] + p[3] + 0j)
        lam = np.array([p[0] + p[3], p[1] + 1j * p[2]]) / r
        lamt = np.array([p[0] + p[3], p[1] - 1j * p[2]]) / r
        return lam, lamt
    lam, lamt = spinors(-p)
    return 1j * lam, 1j * lamt


def angle(li, lj):
    """<ij> = lam_i^alpha lam_{j alpha} = eps_{alpha beta} lam_i^alpha lam_j^beta, eps_12 = +1 [BHPZ (1.100)]."""
    return li[0] * lj[1] - li[1] * lj[0]


def square(lti, ltj):
    """[ij] = lamt_{i alpha-dot} lamt_j^{alpha-dot} = -eps_{alpha-dot beta-dot} lamt_i lamt_j [BHPZ (1.100)]."""
    return -(lti[0] * ltj[1] - lti[1] * ltj[0])


def mdot(p, q):
    return p[0] * q[0] - p[1] * q[1] - p[2] * q[2] - p[3] * q[3]


def rel(a, b):
    a, b = np.asarray(a, complex), np.asarray(b, complex)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def frac_matrix(M):
    return np.array([[Fraction(int(x)) for x in row] for row in M], dtype=object)


# ----------------------------------------------------------------------------------------------- KK basis
def shuffles(a, b):
    """All shuffles of the sequences a and b (order within each preserved)."""
    if not a:
        return [tuple(b)]
    if not b:
        return [tuple(a)]
    return [(a[0],) + s for s in shuffles(a[1:], b)] + [(b[0],) + s for s in shuffles(a, b[1:])]


def kk_matrix(n):
    """Integer matrix K (|O_n| x (n-2)!) with A = K A_DDM, A_DDM = (A(1, w, n))_w, from the Kleiss-Kuijf relation
    A(1, alpha, n, beta) = (-1)^|beta| sum_{s in alpha shuffle beta^T} A(1, s, n)   [BHPZ (1.157)]."""
    orders = O(n)
    basis = [(1,) + w + (n,) for w in itertools.permutations(range(2, n))]
    col = {b: k for k, b in enumerate(basis)}
    K = np.zeros((len(orders), len(basis)), dtype=object)
    for r, s in enumerate(orders):
        k = s.index(n)
        alpha, beta = s[1:k], s[k + 1:]
        for sh in shuffles(alpha, tuple(reversed(beta))):
            K[r, col[(1,) + sh + (n,)]] += (-1) ** len(beta)
    return K, basis
