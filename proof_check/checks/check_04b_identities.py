"""Parts 4 and 6: Paper I's Eqs. (25), (26), (28), (37) and their proofs in its App. J, as printed (tags C4.2a, C4.7b, C4.7c, C4.8d, C6.7a).

The checks read the formulas and the sentences from Paper I's source and evaluate every expression with explicit U(N) generators.
C4.2a reads sums over colour orderings (Eq. (25) and the three steps of its proof), C4.7b formulas with the matrices T^c, the adjoint
generators (bold T^c) and the map Theta (Eqs. (26) and (J1)), C4.8d the sums over insertions of a gluon (Eqs. (28) and
(J2)-(J7)), C6.7a the quadratic forms of two configurations (Eqs. (37)-(39) and (J8)-(J15)); C4.7c is about the references of Sec. IV to the
subsections of App. J.
"""

import itertools
import re
from fractions import Fraction

import numpy as np

from common import (O, PT, RNG, adjoint_generators, apply_colour_op, check, compose, cycles, hat, inverse, paper_display,
                    paper_source, random_punctures, rel, reverse, strip_layout, structure_constants, summary, trace_tensor,
                    un_generators, unconj)

src = paper_source()
TEXT = re.sub(r"\s+", " ", src)
i0 = src.find("Up to the common factor")
MAIN = src[i0:src.find("Parke-Taylor factors obey an exact eikonal identity.", i0)]          # Sec. IV A from Eq. (24) to Eq. (26)
i1 = src.find("\\section{Proofs of the color identities}")
APP = src[i1:src.find("\\bibliography{references}", i1)]                                      # App. J
PART, SUBLABEL = {}, {}                                                                     # its subsections and their labels
for title, label, body in re.findall(r"\\subsection\{([^}]*)\}\n(?:\\label\{([^}]*)\}\n)?(.*?)(?=\\subsection\{|\Z)", APP, re.S):
    PART[title], SUBLABEL[title] = body, label
flat = {k: re.sub(r"\s+", " ", v) for k, v in {**PART, "main": MAIN, "app": APP}.items()}

problems = []


def expect(name, ok):
    if not ok:
        problems.append(name)


def tested(name, fn, *args):
    """Record name unless fn(*args) is true; a printed text that cannot be read counts as wrong."""
    try:
        ok = bool(fn(*args))
    except (AssertionError, AttributeError, IndexError, KeyError, TypeError, ValueError) as e:
        problems.append((name, "not readable", repr(e)[:80]))
        return
    expect(name, ok)


def clean(display):
    """A formula without layout."""
    t = re.sub(r"\\label\{[^}]*\}|\\(?:begin|end)\{(?:aligned|gathered|align)\}|\\[bB]ig|\\textstyle|\\nonumber", "", display.replace("\\\\*", "\\\\"))
    return strip_layout(t).rstrip(".,")


def split_top(text, sep):
    """text split at sep outside of braces, brackets and parentheses."""
    out, depth, last = [], 0, 0
    for k, ch in enumerate(text):
        depth += (ch in "{[(") - (ch in "}])")
        if ch == sep and depth == 0:
            out.append(text[last:k])
            last = k + 1
    return out + [text[last:]]


# ----------------------------------------------------------------------------------------------- C4.2a
VAR = r"sigma|tau|rho"
SUB = r"(?:\\(" + VAR + r")|\{\\(" + VAR + r")\^R\})"                       # \sigma or {\sigma^R}
PERM = r"(?:\\hat\\(?:" + VAR + r")(?:\^\{-1\})?)+"


def perm(text, env):
    """The product of the permutations printed in text, \\hat\\sigma or \\hat\\sigma^{-1}; parentheses play no role."""
    out = None
    for v, inv in re.findall(r"\\hat\\(" + VAR + r")(\^\{-1\})?", text):
        p = inverse(hat(env[v])) if inv else hat(env[v])
        out = p if out is None else compose(out, p)
    return out


def read(text, X):
    """A product of factors up to a comma, a closing bracket or the end: a function of the orderings, and the rest of the text.
    X holds n, N, the traces and the Parke-Taylor factors at w and z."""
    order = lambda env, v, r: env[v] if v else reverse(env[r])
    fns = []
    while text and text[0] not in ",}" and not text.startswith("\\rangle"):
        m = re.match(r"\\sum_\{((?:\\(?:" + VAR + r"),?)+)\\in\\mathcalO_n\}", text)
        if m:
            names = re.findall(r"\\(\w+)", m.group(1))
            body, text = read(text[m.end():], X)
            fns.append(lambda env, names=names, body=body: sum(body({**env, **dict(zip(names, o))})
                                                               for o in itertools.product(O(X["n"]), repeat=len(names))))
            break
        m = re.match(r"\\PT_" + SUB + r"\(([wz])\)", text)
        if m:
            fns.append(lambda env, g=m.groups(): X[g[2]][order(env, g[0], g[1])])
            text = text[m.end():]
            continue
        m = re.match(r"t_" + SUB, text)
        if m:
            fns.append(lambda env, g=m.groups(): X["t"][order(env, *g)])
            text = text[m.end():]
            continue
        m = re.match(r"\\mathcalP_n\(([wz])\)", text)
        if m:
            fns.append(lambda env, g=m.group(1): sum(X[g][s_] * X["t"][s_] for s_ in O(X["n"])))
            text = text[m.end():]
            continue
        m = re.match(r"\\ang\{|\\langle", text)
        if m:
            left, rest = read(text[m.end():], X)
            assert rest[0] == ",", rest[:20]
            right, rest = read(rest[1:], X)
            close = "}" if m.group(0) == "\\ang{" else "\\rangle"
            assert rest.startswith(close), rest[:20]
            fns.append(lambda env, a=left, b=right: unconj(a(env), b(env)))
            text = rest[len(close):]
            continue
        m = re.match(r"N\^\{c\((" + PERM + r")\)\}", text)
        if m:
            fns.append(lambda env, p=m.group(1): X["N"] ** cycles(perm(p, env)))
            text = text[m.end():]
            continue
        m = re.match(r"C_N\[\\(" + VAR + r"),\\(" + VAR + r")\]", text)
        if m:
            fns.append(lambda env, g=m.groups(): X["N"] ** cycles(compose(hat(env[g[0]]), inverse(hat(env[g[1]])))))
            text = text[m.end():]
            continue
        assert text.startswith("(-1)^n"), text[:30]
        fns.append(lambda env: (-1) ** X["n"])
        text = text[6:]

    def value(env):
        out = 1
        for fn in fns:
            out = out * fn(env)
        return out
    return value, text


def sides(display):
    """The expressions of a display about orderings, in the order in which it equates them."""
    return clean(display).split("=")


STEPS = PART.get("Color matrix and dressed factors", "")
sflat = re.sub(r"\s+", " ", STEPS)
m25 = re.search(r"\\begin\{equation\}(.*?)\\label\{eq:bilinear\}\s*\\end\{equation\}", MAIN, re.S)
steps = re.findall(r"\\begin\{equation\*\}(.*?)\\end\{equation\*\}", STEPS, re.S)
expect("Eq. (25) has a number, its three steps have none", bool(m25) and len(steps) == 3 and STEPS.count("\\begin{equation") == 3)
heads = re.findall(r"\\emph\{(Step \d) \((.*?)\)\.\}", STEPS)
expect("the three steps", "The proof of Eq.~\\eqref{eq:bilinear} has three steps." in sflat
       and heads == [("Step 1", "color matrix"), ("Step 2", "bilinearity"), ("Step 3", "relabeling")])
sketch = re.search(r"Appendix~\\ref\{app:colormatrix\} proves this in three steps: the color matrix is a contraction of two traces, "
                   r"\$(.*?)\$, the color sum is bilinear, and reversing all orderings gives the factor \$(.*?)\$\.", flat["main"])
expect("the sketch in Sec. IV A", bool(sketch) and sketch.group(2) == "(-1)^n")
if m25 and len(steps) == 3:
    E25, (S1, S2, S3) = sides(m25.group(1)), [sides(x) for x in steps]
    expect("lengths of the chains", [len(x) for x in (E25, S1, S2, S3)] == [2, 5, 3, 4])
    rules = [re.search(r"The contraction rule \$(.*?)\$ and Eq\.~\\eqref\{eq:PT\} relate", flat["main"]), re.search(r"so the contraction rule \$(.*?)\$ gives", sflat)]
    rules = [sides(x.group(1)) if x else [] for x in rules]
    expect("contraction rule", all(len(x) == 2 for x in rules))
    for N, ns in ((2, (3, 4, 5)), (3, (3, 4))):
        T = un_generators(N)
        for n in ns:
            w, z = random_punctures(n), random_punctures(n)
            X = dict(n=n, N=N, t={s_: trace_tensor(T, s_) for s_ in O(n)}, w={s_: PT(s_, w) for s_ in O(n)}, z={s_: PT(s_, z) for s_ in O(n)})

            def agree(chain, free):
                fns = [read(x, X) for x in chain]
                assert all(rest == "" for _, rest in fns), [rest for _, rest in fns]
                for o in itertools.product(O(n), repeat=len(free)):
                    vals = [fn(dict(zip(free, o))) for fn, _ in fns]
                    if max(rel(v, vals[0]) for v in vals) > 1e-9:
                        return False
                return True
            for name, chain, free in (("contraction rule in Sec. IV A", rules[0], ("sigma", "rho")), ("contraction rule in App. J", rules[1], ("sigma", "rho")),
                                      ("sketch", sides(sketch.group(1)) if sketch else [], ("sigma", "tau")), ("Step 1", S1, ("sigma", "tau")), ("Step 2", S2, ()),
                                      ("Step 3", S3, ()), ("Eq. (25)", E25, ())):
                tested((name, f"U({N})", f"n={n}"), lambda: len(chain) > 1 and agree(chain, free))
    # the steps fit together: Step 1 in the first expression of Step 2 is the left side of Eq. (25), and Step 3 in its last one the right side
    expect("Steps 1 and 2 give the left side", S2[0].replace(S1[0], S1[-1]) == E25[0] and S2[0] != E25[0])
    expect("Steps 2 and 3 give the right side", S2[-1].replace(S3[0], S3[-1]) == "\\langle(-1)^n\\mathcalP_n(w),\\mathcalP_n(z)\\rangle"
           and E25[1] == "(-1)^n\\ang{\\mathcalP_n(w),\\mathcalP_n(z)}")
    # the reasons, for every pair of orderings
    why = re.search(r"The reversed ordering \$\\sigma\^R\$ corresponds to \$(" + PERM + r")\$, so the contraction rule \$.*?\$ gives .*?"
                    r"The second equality holds because \$(" + PERM + r")=(" + PERM + r")\((" + PERM + r")\)(" + PERM + r")\$ is conjugate to "
                    r"\$(" + PERM + r")\$, the third because \$(" + PERM + r")\$ is the inverse of \$(" + PERM + r")\$\. Conjugation and inversion do not "
                    r"change the number of cycles\. The last equality is Eq\.~\\eqref\{eq:CN\}\.", sflat)
    expect("reasons of Step 1", bool(why))
    if why:
        rev, p1, q, p2, qi, p3, p4, p5 = why.groups()
        exps = [re.fullmatch(r"N\^\{c\((.*)\)\}", x) for x in S1[1:4]]
        expect("the permutations of the reasons are those of the display", all(exps) and [x.group(1) for x in exps] == [p3, p1, p4] and p2 == p3 and p5 == p1)
        expect("Eq. (3)", paper_display("eq:CN").split("}", 1)[1] == f"{S1[-1]}={S1[-2]}")
        for n in (3, 4, 5):
            for s_, t_ in itertools.product(O(n), repeat=2):
                env = dict(sigma=s_, tau=t_)
                if not (hat(reverse(s_)) == perm(rev, env) and perm(p1, env) == perm(q + p2 + qi, env) and perm(qi, env) == inverse(perm(q, env))
                        and perm(p4, env) == inverse(perm(p5, env)) and cycles(perm(p1, env)) == cycles(perm(p3, env)) == cycles(perm(p4, env))):
                    problems.append(("reasons of Step 1", n, s_, t_))
                    break
    expect("reason of Step 2", "The color sum $\\ang{\\cdot,\\cdot}$ is bilinear, since it contains no complex conjugation. Hence \\begin{equation*}" in sflat
           and "$\\ang{X,Y}=\\sum_{a_1,\\dots,a_n=0}^{N^2-1}X^{a_1,\\dots,a_n}Y^{a_1,\\dots,a_n}$" in TEXT)
    expect("reason of Step 3", "The map $\\sigma\\mapsto\\sigma^R$ is a bijection of $\\mathcal O_n$. Substituting $\\sigma=\\rho^R$ and using "
           "$\\PT_{\\rho^R}=(-1)^n\\PT_\\rho$ from Eq.~\\eqref{eq:PT}, we obtain \\begin{equation*}" in sflat
           and "\\PT_{\\sigma^R}(z)=(-1)^n\\PT_\\sigma(z)" in paper_display("eq:PT"))
    for n in (3, 4, 5, 6):
        x = {k: Fraction(k * k + 3, k + 1) for k in range(1, n + 1)}
        expect(("reversal", n), sorted(map(reverse, O(n))) == sorted(O(n)) and all(PT(reverse(s_), x) == (-1) ** n * PT(s_, x) for s_ in O(n)))
    expect("conclusion", "Inserting the results of Steps 1 and 3 into that of Step 2 gives Eq.~\\eqref{eq:bilinear}." in sflat)
# the common factor of Eq. (24) is the prefactor of Eq. (7)
factor = re.search(r"Up to the common factor \$(.*?)\$, \$\\mathcal P_n\$ is the full color-dressed MHV amplitude", flat["main"])
eq7 = re.sub(r"\\Big[()]", "", paper_display("eq:mhvamp"))
expect("common factor", bool(factor) and eq7.endswith("=" + strip_layout(factor.group(1)) + "\\PT_\\sigma(z).\\end{aligned}"))
check("C4.2a", "Paper I's proof of Eq. (25) in App. J, as printed: every expression of Eq. (25), of its sketch in Sec. IV A and of the three steps (U(2) n = 3..5, "
      "U(3) n = 3, 4), the steps fit together, the reasons for every pair of orderings, and the common factor of Eq. (24) is the prefactor of Eq. (7)", not problems)
for p in problems:
    print("   ", p)

# ----------------------------------------------------------------------------------------------- C4.7b
problems = []
IDX = r"a_k|a_p|a_j|[a-e]"


class Formula:
    """Reader of the matrix formulas of App. J. Values are numbers, vectors over the adjoint index, N x N matrices, adjoint matrices, and
    colour tensors X, Y with the index of gluon k first; unit is the dimension of the unit matrix in the formula (N or N^2)."""

    def __init__(self, N, unit, env, tensors=False):
        self.N, self.d, self.env = N, N * N, dict(env)
        self.T, self.f = un_generators(N), structure_constants(un_generators(N))
        self.TA, self.one = adjoint_generators(self.f), np.eye(self.d if unit == "adjoint" else N)
        shape = (self.d, 5) if tensors else (N, N)
        self.X, self.Y = (RNG.normal(size=shape) + 1j * RNG.normal(size=shape) for _ in range(2))
        self.x = RNG.normal(size=self.d) + 1j * RNG.normal(size=self.d)

    def theta(self, v):
        return np.einsum("b,bij->ij", v, self.T)

    def value(self, text):
        out, rest = self.expr(text)
        assert rest == "", ("rest", rest[:40])
        return out

    def expr(self, text):
        total, sign = None, 1
        if text[:1] == "-":
            sign, text = -1, text[1:]
        while True:
            v, text = self.term(text)
            total = sign * v if total is None else total + sign * v
            if text[:1] not in ("+", "-"):
                return total, text
            sign, text = (1 if text[0] == "+" else -1), text[1:]

    @staticmethod
    def times(a, b):
        return b if a is None else (a @ b if np.ndim(a) and np.ndim(b) else a * b)

    def term(self, text):
        out = None
        while text and text[0] not in "+-,)]}=":
            m = re.match(r"\\sum_\{((?:(?:" + IDX + r"),?)+)=([01])\}\^\{N\^2-1\}", text)
            if m:                                                    # a sum extends to the end of the term
                names, lo, body = m.group(1).split(","), int(m.group(2)), text[m.end():]
                tot = None
                for vals in itertools.product(range(lo, self.d), repeat=len(names)):
                    saved = dict(self.env)
                    self.env.update(zip(names, vals))
                    v, rest = self.term(body)
                    self.env = saved
                    tot = v if tot is None else tot + v
                return self.times(out, tot), rest
            v, text = self.factor(text)
            out = self.times(out, v)
        assert out is not None, text[:30]
        return out, text

    def bracket(self, text, close):
        v, rest = self.expr(text)
        assert rest.startswith(close), (close, rest[:30])
        return v, rest[len(close):]

    def factor(self, text):
        e = self.env
        for pattern, fn in ((r"\(\\mathbfT\^(?:\{(a_[kpj])\}|([a-e]))\)_\{(" + IDX + r")(" + IDX + r")\}", lambda g: self.TA[e[g[0] or g[1]]][e[g[2]], e[g[3]]]),
                            (r"\\mathbfT\^(" + IDX + r")(?:_k)?", lambda g: self.TA[e[g[0]]]), (r"\\mathbfT\^0", lambda g: self.TA[0]),
                            (r"T\^(?:\{(a_[kpj])\}|([a-e]))", lambda g: self.T[e[g[0] or g[1]]]), (r"T\^0", lambda g: self.T[0]),
                            (r"([XY])\^\{\\cdots(" + IDX + r")\\cdots\}", lambda g: getattr(self, g[0])[e[g[1]]]),
                            (r"f\^\{(" + IDX + r")(" + IDX + r")(" + IDX + r")\}", lambda g: self.f[e[g[0]], e[g[1]], e[g[2]]]),
                            (r"x_([a-e])", lambda g: self.x[e[g[0]]]), (r"x_0", lambda g: self.x[0]), (r"x", lambda g: self.x),
                            (r"X", lambda g: self.X), (r"Y", lambda g: self.Y), (r"i\\sqrt2", lambda g: 1j * np.sqrt(2)), (r"\\mathbf1", lambda g: self.one),
                            (r"P_0", lambda g: np.diag(np.eye(self.d)[0])), (r"\\tfrac12", lambda g: 0.5), (r"C_A", lambda g: 2 * self.N),
                            (r"N\^\{-1/2\}", lambda g: self.N ** -0.5), (r"N", lambda g: self.N), (r"(\d+)", lambda g: int(g[0]))):
            m = re.match(pattern, text)
            if m:
                return fn(m.groups()), text[m.end():]
        if text.startswith("["):
            a, rest = self.bracket(text[1:], ",")
            b, rest = self.bracket(rest, "]")
            return a @ b - b @ a, rest
        if text.startswith("\\Tr("):
            v, rest = self.bracket(text[4:], ")")
            return np.trace(v), rest
        if text.startswith("\\Theta("):
            v, rest = self.bracket(text[7:], ")")
            return self.theta(v), rest
        if text.startswith("\\ang{"):
            a, rest = self.bracket(text[5:], ",")
            b, rest = self.bracket(rest, "}")
            return np.sum(a * b), rest
        assert text.startswith("("), text[:30]
        return self.bracket(text[1:], ")")


def holds(chain, free=(), unit="fund", tensors=False, values=None, Ns=(2, 3)):
    """All expressions of the chain agree for every value of the free indices; values(F) may fix X before the evaluation."""
    for N in Ns:
        for vals in itertools.product(range(N * N), repeat=len(free)):
            F = Formula(N, unit, dict(zip(free, vals)), tensors)
            if values:
                values(F)
            got = [F.value(x) for x in chain]
            scale = max(float(np.max(np.abs(v))) for v in got) + 1
            if any(np.max(np.abs(v - got[0])) > 1e-9 * scale for v in got):
                return False
    return True


def display(label):
    m = re.search(r"\\begin\{(equation|align)\}((?:(?!\\begin\{(?:equation|align)\}).)*?)\\label\{" + re.escape(label) + r"\}\s*\\end\{\1\}", src, re.S)
    assert m, label
    return clean(m.group(2))


def inline(where, pattern):
    """The formulas that a sentence prints, without layout."""
    m = re.search(pattern, flat[where])
    assert m, pattern[:60]
    return [clean(g) for g in m.groups()]


S2 = "Standard relations for color operators"
expect("subsections of App. J", list(PART) == ["Color matrix and dressed factors", S2, "The dressed eikonal insertion", "The pairing identity"])
LABELS = ["eq:adjmap", "eq:insertsorted", "eq:tracediff", "eq:insertgrouped", "eq:commutator", "eq:insertacted", "eq:insertsummed",
          "eq:pairbase", "eq:pairinsert", "eq:pairleft", "eq:pairproduct", "eq:pairright", "eq:pairPi", "eq:pairdiagonal", "eq:pairoffdiagonal"]
expect("displays of App. J", re.findall(r"\\label\{(eq:[^}]*)\}", APP) == LABELS and APP.count("\\begin{equation}") + APP.count("\\begin{align}") == 15)
pairs = lambda label: [split_top(x, "=") for x in split_top(display(label), ",")]
one = lambda label: split_top(display(label), "=")

# Eq. (26), its generators and the sentence after it
E26 = lambda: pairs("eq:colourops")
tested("Eq. (26): four relations", lambda: [len(x) for x in E26()] == [2, 2, 2, 2])
tested("Eq. (26), first relation", lambda: holds(E26()[0], ("c",), tensors=True))
tested("Eq. (26), second relation", lambda: E26()[1] == ["\\sum_{k=1}^{n}\\mathbfT^c_kt_\\sigma", "0"])
tested("Eq. (26), third relation", lambda: holds(E26()[2], unit="adjoint"))
tested("Eq. (26), fourth relation", lambda: holds(E26()[3], ("d",), unit="adjoint"))
tested("generators of Sec. IV A", lambda: holds(split_top(inline("main", r"with the adjoint generator \$(.*?)\$(?: \[Eq|\. The color correlator)")[0], "="), ("b", "c", "e")))
expect("sentence after Eq. (26)", "The first relation is the antisymmetry of $(\\mathbf T^c)_{be}$ in $b$ and $e$, the second is color conservation, the third is the quadratic "
       "Casimir, and the last contracts two generators around a third. They are standard~\\cite{Catani:1996vz,vanRitbergen:1998pn}, and App.~\\ref{app:standard} recalls how "
       "they follow from the commutators and the Fierz identity of Sec.~\\ref{sec:colour}." in flat["main"])
expect("first sentence of App. J", "Here we prove Eq.~\\eqref{eq:bilinear} and the dressed eikonal insertion~\\eqref{eq:insert} of Sec.~\\ref{sec:colourops} and the pairing "
       "identity~\\eqref{eq:polarized} of Sec.~\\ref{sec:pairing}, and we recall how the four relations of Eq.~\\eqref{eq:colourops} follow in our normalization." in flat["app"])


# J 2: the standard relations, every formula of the subsection as printed
def by_theta(F):
    F.X = F.theta(F.x)


def conservation():
    """T^c_k replaces T^{a_k} in t_sigma by -[T^c, T^{a_k}], in its place; the sum over k vanishes (n = 4, U(2) and U(3))."""
    n = 4
    for N in (2, 3):
        T, TA = un_generators(N), adjoint_generators(structure_constants(un_generators(N)))
        for sigma, c in itertools.product(O(n), range(1, N * N, 2)):
            total = 0
            for k in range(1, n + 1):
                com = np.einsum("ij,ajk->aik", T[c], T) - np.einsum("aij,jk->aik", T, T[c])
                mats = [com if leg == k else T for leg in sigma]
                idx = "klmn"
                right = -np.einsum(",".join(f"{'abcd'[leg - 1]}{idx[q]}{idx[(q + 1) % n]}" for q, leg in enumerate(sigma)) + "->abcd", *mats, optimize=True)
                left = apply_colour_op(TA, c, k, trace_tensor(T, sigma))
                if rel(left, right) > 1e-9:
                    return False
                total = total + left
            if np.abs(total).max() > 1e-9:
                return False
    return True


tested("standard: they are standard", lambda: flat[S2].strip().startswith("The four relations of Eq.~\\eqref{eq:colourops} are standard~\\cite{Catani:1996vz,vanRitbergen:1998pn}, "
                                                                             "and we only indicate how they follow in our normalization."))
tested("standard: f^{abc} with an index 0", lambda: "Since $T^0$ commutes with every matrix, the structure constants vanish when one of their indices is 0," in flat[S2] and all(
    np.abs(np.take(structure_constants(un_generators(N)), 0, axis=k)).max() < 1e-12 for N in (2, 3) for k in range(3)))
tested("standard: adjoint generators and commutators", lambda: holds(split_top(inline(S2, r"the commutator of Sec\.~\\ref\{sec:colour\} gives \$(.*?)\$\. The map")[0], "="), ("c", "e")))
tested("standard: Theta", lambda: holds(split_top(inline(S2, r"The map \$(.*?)\$ from adjoint vectors to \$N\\times N\$ matrices therefore turns")[0], "=")))
tested("(J1)", lambda: holds(one("eq:adjmap"), ("c",)) and len(one("eq:adjmap")) == 2)
tested("standard: Theta is invertible", lambda: "Since the $T^b$ form a basis of the $N\\times N$ matrices, $\\Theta$ is invertible, so identities among nested commutators are "
       "identities among the $\\mathbf T$'s" in flat[S2] and all(np.linalg.matrix_rank(un_generators(N).reshape(N * N, -1)) == N * N for N in (2, 3)))
tested("standard: Fierz in matrix form", lambda: holds(split_top(inline(S2, r"and the Fierz identity sums them in the form \$(.*?)\$\. The first relation")[0], "=")))
tested("standard: first relation", lambda: holds(split_top(inline(S2, r"The first relation is the antisymmetry of \$(.*?)\$ in \$b\$ and \$e\$, applied to the summed "
                                                                       r"index of gluon \$k\$\.")[0], "="), ("c", "b", "e")))
tested("standard: second relation", lambda: "For the second, $\\mathbf T^c_k$ replaces $T^{a_k}$ in the trace $t_\\sigma$ by $-[T^c,T^{a_k}]$, and the sum of these replacements over "
       "$k$ is minus the trace of the commutator of $T^c$ with the product of all the generators, which vanishes." in flat[S2] and conservation())
tested("standard: third relation", lambda: (lambda g: holds(split_top(g[0], "=")) and g[1] == "X=\\Theta(x)" and holds([split_top(g[0], "=")[1], g[2]], values=by_theta)
                                                    and holds(split_top(g[3], "="), values=by_theta))(
    inline(S2, r"For the third, the Fierz identity gives \$(.*?)\$, and for \$(.*?)\$ the right side is \$(.*?)\$, because \$(.*?)\$\. For the last,")))
tested("standard: last relation", lambda: holds(split_top(inline(S2, r"For the last, it gives \$(.*?)\$: of the eight products in the expansion, six cancel in pairs and the "
                                                                    r"two with \$T\^cT\^c\$ remain\.")[0], "="), ("d",)))
tested("standard: restriction to SU(N) and the constants", lambda: "Since $\\mathbf T^0=0$, the sums over $c$ may be restricted to $c=1,\\dots,N^2-1$, and "
       "Eq.~\\eqref{eq:adjmap} turns the last two results into the Casimir relation with $C_A=2N$ and the triple product with $\\frac12C_A=N$." in flat[S2]
       and all(np.abs(adjoint_generators(structure_constants(un_generators(N)))[0]).max() < 1e-12 for N in (2, 3)))
expect("outline in Sec. I", "derive the five-point truncation of the genus expansion from the pairing identity, give the computer-assisted parts" in TEXT
       and "draw the genus expansion in double-line notation, evaluate the color factors of interfering diagrams, and prove the color identities, the dressed eikonal insertion and the pairing identity of "
       "Sec.~\\ref{sec:identities}." in TEXT)
check("C4.7b", "Paper I's derivation of the four identities of Eq. (26) in App. J 2, as printed: Eq. (26), the display (J1) and every formula of the "
      "sentences, evaluated with explicit U(2) and U(3) generators for all values of the free indices; the sentences in Sec. IV A and in the outline", not problems)
for p in problems:
    print("   ", p)

# ----------------------------------------------------------------------------------------------- C4.8d
problems = []
E = "The dressed eikonal insertion"
G = r"([ijkp])"
SUMJ, SUMO = r"\\sum_\{j=1,j\\nep\}\^\{m\}", r"\\sum_\{\\sigma'\\in\\mathcalO_\{m-1\}\}\\PT_\{\\sigma'\}\(\\hatx\)"


def rotated(sgp, j):
    """sigma' written from the left-hand neighbour i of j on: (i, j, k, ...)."""
    pos = sgp.index(j)
    return sgp[pos - 1:] + sgp[:pos - 1] if pos else (sgp[-1],) + sgp[:-1]


def inserted(order, sgp, p, j):
    """The ordering (..., a, b, c, (d), ...) printed with the letters i, j, p, (k), read from sigma'."""
    r = rotated(sgp, j)
    name = {"i": r[0], "j": r[1], "p": p, "k": r[2 % len(r)]}
    assert sorted(order[:3]) == ["i", "j", "p"] and order[3:] in ((), ("k",)), order
    return canonical_from(tuple(name[x] for x in order[:3]) + r[2:])


def canonical_from(seq):
    """The trace depends on the cyclic order only: start at gluon 1."""
    k = seq.index(1)
    return seq[k:] + seq[:k]


def cases():
    """Configurations (N, m, p): the m-gluon factor, the factors and traces of the others, and the eikonal factors."""
    for N, ms in ((2, (3, 4, 5)), (3, (3, 4))):
        T = un_generators(N)
        TA = adjoint_generators(structure_constants(T))
        for m in ms:
            x = random_punctures(m)
            Pm = sum(PT(s_, x) * trace_tensor(T, s_) for s_ in O(m))
            for p in range(1, m + 1):
                others = [k for k in range(1, m + 1) if k != p]
                sgps = [(others[0],) + r for r in itertools.permutations(others[1:])]
                lab = {l: k + 1 for k, l in enumerate(others)}
                ts = {s_: trace_tensor(T, tuple(lab[l] for l in s_)) for s_ in sgps}
                Pp = sum(PT(s_, x) * ts[s_] for s_ in sgps)

                def act(j, X, TA=TA, lab=lab, p=p):                       # T^{a_p}_j X, the label a_p in the slot of gluon p
                    return np.moveaxis(np.stack([apply_colour_op(TA, c, lab[j], X) for c in range(len(TA))], axis=-1), -1, p - 1)
                yield dict(T=T, m=m, p=p, x=x, Pm=Pm, Pp=Pp, others=others, sgps=sgps, ts=ts, act=act, e=lambda j, x=x, p=p: 1 / (x[p] - x[j]))


def every(pattern, label, value):
    """The display has the printed form, and value(configuration, letters) reproduces P_m for every configuration."""
    m = re.fullmatch(pattern, display(label))
    assert m, display(label)
    return all(rel(value(C, m.groups()), C["Pm"]) < 1e-9 for C in cases())


sgn = lambda g: -1 if g == "-" else 1
ends = lambda C, s_, j, g: {"i": rotated(s_, j)[0], "j": j, "k": rotated(s_, j)[2 % len(s_)], "p": C["p"]}[g]
J14 = lambda: every(r"\\mathcalP_m\(x\)=" + SUMO + r"\\times" + SUMJ + r"\[e_" + G + r"\(x_p\)-e_" + G + r"\(x_p\)\]t_\{\(\\dots," + ",".join([G] * 3) + r",\\dots\)\}", "eq:insertsorted",
                    lambda C, g: sum(PT(s_, C["x"]) * (C["e"](ends(C, s_, j, g[0])) - C["e"](ends(C, s_, j, g[1]))) * trace_tensor(C["T"], inserted(g[2:], s_, C["p"], j))
                                     for s_ in C["sgps"] for j in C["others"]))
J16 = lambda: every(r"\\mathcalP_m\(x\)=" + SUMO + SUMJ + r"e_j\(x_p\)\\times\[t_\{\(\\dots," + ",".join([G] * 4) + r",\\dots\)\}-t_\{\(\\dots," + ",".join([G] * 4) + r",\\dots\)\}\]", "eq:insertgrouped",
                    lambda C, g: sum(PT(s_, C["x"]) * C["e"](j) * (trace_tensor(C["T"], inserted(g[:4], s_, C["p"], j)) - trace_tensor(C["T"], inserted(g[4:], s_, C["p"], j)))
                                     for s_ in C["sgps"] for j in C["others"]))
J18 = lambda: every(r"\\mathcalP_m\(x\)=(-?)" + SUMO + SUMJ + r"e_j\(x_p\)\\mathbfT\^\{a_p\}_jt_\{\\sigma'\}", "eq:insertacted",
                    lambda C, g: sgn(g[0]) * sum(PT(s_, C["x"]) * C["e"](j) * C["act"](j, C["ts"][s_]) for s_ in C["sgps"] for j in C["others"]))
J19 = lambda: every(r"\\mathcalP_m\(x\)=(-?)" + SUMJ + r"e_j\(x_p\)\\mathbfT\^\{a_p\}_j\\mathcalP_\{m-1\}\(\\hatx\)", "eq:insertsummed",
                    lambda C, g: sgn(g[0]) * sum(C["e"](j) * C["act"](j, C["Pp"]) for j in C["others"]))
E28 = lambda: every(r"\\mathcalP_m\(x\)=" + SUMJ + r"\\frac\{\\mathbfT\^\{a_p\}_j\}\{x_" + G + "-x_" + G + r"\}\\mathcalP_\{m-1\}\(\\hatx\)", "eq:insert",
                    lambda C, g: sum(C["act"](j, C["Pp"]) / (C["x"][{"j": j, "p": C["p"]}[g[0]]] - C["x"][{"j": j, "p": C["p"]}[g[1]]]) for j in C["others"]))
W = r"T\^\{a_" + G + r"\}"


def J15():
    """The coefficient: a difference of two traces is the trace with a commutator, and the traces are those of (J4)."""
    m = re.fullmatch(r"\\Tr\(\\cdots" + W * 4 + r"\\cdots\)-\\Tr\(\\cdots" + W * 4 + r"\\cdots\)=\\Tr\(\\cdots" + W + r"\[" + W + "," + W + r"\]" + W + r"\\cdots\)", display("eq:tracediff"))
    two = re.search(r"\[t_\{\(\\dots,(.*?),\\dots\)\}-t_\{\(\\dots,(.*?),\\dots\)\}\]", display("eq:insertgrouped"))
    assert m and two
    g = m.groups()
    ok = (",".join(g[:4]), ",".join(g[4:8])) == two.groups()
    for C in cases():
        for s_, j in itertools.product(C["sgps"], C["others"]):
            t = lambda o: trace_tensor(C["T"], inserted(tuple(o), s_, C["p"], j))
            ok &= rel(t(g[:4]) - t(g[4:8]), t((g[8], g[9], g[10], g[11])) - t((g[8], g[10], g[9], g[11]))) < 1e-9
            ok &= rel(t(g[:4]) - t(g[4:8]), -C["act"](j, C["ts"][s_])) < 1e-9
    return ok


def step1():
    text = ("Every ordering $\\sigma\\in\\mathcal O_m$ arises exactly once from a pair $(\\sigma',j)$, where $\\sigma'\\in\\mathcal O_{m-1}$ is an ordering of the other gluons and $j$ is the "
            "right-hand neighbor of $p$ in $\\sigma$. Deleting $p$ from $\\sigma$ gives $\\sigma'=\\sigma\\setminus p$, and inserting $p$ immediately before $j$ gives $\\sigma$ back, as the count "
            "$(m-2)!\\,(m-1)=(m-1)!$ confirms. Let $i$ be the left-hand neighbor of $j$ in $\\sigma'$, so that $\\sigma=(\\dots,i,p,j,\\dots)$.")
    ok = text in flat[E]
    for C in cases():
        made = [inserted(("i", "p", "j"), s_, C["p"], j) for s_ in C["sgps"] for j in C["others"]]
        ok &= len(made) == len(set(made)) and sorted(made) == sorted(O(C["m"]))
        ok &= all(s_[(s_.index(C["p"]) + 1) % C["m"]] in C["others"] for s_ in made)
    return ok


def step2():
    g = re.search(r"Equation~\\eqref\{eq:insertPT\} with \$a=(\w)\$ and \$b=(\w)\$ gives \$\\PT_\\sigma\(x\)=\\PT_\{\\sigma'\}\(\\hat x\)\\,\[e_(\w)\(x_p\)-e_(\w)\(x_p\)\]\$\. "
                  r"Summing over \$\\sigma'\$ and \$j\$, we obtain", flat[E])
    first = re.fullmatch(r"\\PT_\\sigma\(x\)=\\PT_\{\\sigma\\setminusp\}\(\\hatx\)\[e_(\w)\(x_p\)-e_(\w)\(x_p\)\]", display("eq:insertPT"))
    assert g and first
    ab = dict(a=g.group(1), b=g.group(2))
    ok = (ab[first.group(1)], ab[first.group(2)]) == g.groups()[2:] == ("j", "i")
    for m_ in (4, 5):
        x = {k: Fraction(k * k + 3, k + 1) for k in range(1, m_ + 1)}
        for p, s_ in itertools.product(range(1, m_ + 1), O(m_)):
            k = s_.index(p)
            i, j = s_[k - 1], s_[(k + 1) % m_]
            hat_ = tuple(l for l in s_ if l != p)
            name = dict(i=i, j=j)
            ok &= PT(s_, x) == PT(hat_, x) * (1 / (x[p] - x[name[g.group(3)]]) - 1 / (x[p] - x[name[g.group(4)]]))
    return ok


def step3():
    m = re.search(r"We fix \$\\sigma'\$ and a gluon \$j\$ with left-hand neighbor \$i\$ and right-hand neighbor \$k\$, so that \$\\sigma'=\(\\dots,i,j,k,\\dots\)\$\. The factor \$e_j\(x_p\)\$ occurs in "
                  r"exactly two terms of the inner sum\. It comes with a (plus|minus) sign from the insertion immediately before \$j\$, which gives \$\(\\dots,(\S+?),\\dots\)\$, and with a (plus|minus) "
                  r"sign from the insertion immediately after \$j\$, which gives \$\(\\dots,(\S+?),\\dots\)\$\. Its coefficient is", flat[E])
    two = re.search(r"\[t_\{\(\\dots,(.*?),\\dots\)\}-t_\{\(\\dots,(.*?),\\dots\)\}\]", display("eq:insertgrouped"))
    ok = bool(m) and m.groups() == ("plus", "i,p,j,k", "minus", "i,j,p,k") and two.groups() == (m.group(2), m.group(4))
    ok &= ("that is, $t_{\\sigma'}$ with $T^{a_j}$ replaced by $[T^{a_p},T^{a_j}]$. For $m\\ge3$ the gluons $j$ and $k$ differ, so the two insertions are in different gaps of $\\sigma'$. "
           "Running over all $j$ uses each of the $m-1$ gaps exactly twice, once for each of its ends, so this accounts for every term. Grouped in this way, Eq.~\\eqref{eq:insertsorted} becomes" in flat[E])
    ok &= "with $i$ and $k$ the neighbors of $j$ in $\\sigma'$." in flat[E]
    for C in cases():                                       # e_j occurs with + for the insertion before j and with - for the one after j
        for s_ in C["sgps"]:
            uses = [(j, +1, inserted(("i", "p", "j"), s_, C["p"], j)) for j in C["others"]] + [(rotated(s_, j)[0], -1, inserted(("i", "p", "j"), s_, C["p"], j)) for j in C["others"]]
            want = [(j, +1, inserted(("i", "p", "j", "k"), s_, C["p"], j)) for j in C["others"]] + [(j, -1, inserted(("i", "j", "p", "k"), s_, C["p"], j)) for j in C["others"]]
            ok &= sorted(uses) == sorted(want) and len(set(uses)) == 2 * (C["m"] - 1)
    return ok


def step4():
    g = inline(E, r"The commutator of Sec\.~\\ref\{sec:colour\} and the adjoint generators \$(.*?)\$ give")
    ok = holds(split_top(g[0], "="), ("a_p", "a_j", "e"), Ns=(2,)) and holds(one("eq:commutator"), ("a_p", "a_j")) and len(one("eq:commutator")) == 3
    ok &= ("The replacement in Step 3 is therefore $-\\mathbf T^{a_p}_j$ acting on $t_{\\sigma'}$, where the label $a_p$ of the operator becomes the index of gluon $p$. With this, "
           "Eq.~\\eqref{eq:insertgrouped} reads" in flat[E])
    ok &= ("Neither $e_j(x_p)$ nor $\\mathbf T^{a_p}_j$ depends on $\\sigma'$. We can take both out of the sum over $\\sigma'$, which is then "
           "$\\sum_{\\sigma'\\in\\mathcal O_{m-1}}\\PT_{\\sigma'}(\\hat x)\\,t_{\\sigma'}=\\mathcal P_{m-1}(\\hat x)$, so" in flat[E])
    m = re.search(r"and \$(-?)e_j\(x_p\)=(-?)1/\(x_(\w)-x_(\w)\)=(-?)1/\(x_(\w)-x_(\w)\)\$\. This is Eq\.~\\eqref\{eq:insert\}\.", flat[E])
    assert m
    x = dict(j=Fraction(2, 7), p=Fraction(-5, 3))
    v = lambda s_, a, b: sgn(s_) / (x[a] - x[b])
    return ok and sgn(m.group(1)) / (x["p"] - x["j"]) == v(*m.groups()[1:4]) == v(*m.groups()[4:7])


tested("structure", lambda: "Here we prove Eq.~\\eqref{eq:insert} for every $m\\ge3$, distinct $x\\in\\mathbb C^m$ and every gluon $p$. The proof has four steps." in flat[E]
       and re.findall(r"\\emph\{(Step \d \(.*?\))\.\}", PART[E]) == ["Step 1 (bijection)", "Step 2 (eikonal identity)", "Step 3 (eikonal factors)", "Step 4 (color operator)"])
for name, fn in (("Step 1", step1), ("Step 2", step2), ("Step 3", step3), ("Step 4", step4), ("(J2)", J14), ("(J3)", J15), ("(J4)", J16), ("(J6)", J18), ("(J7)", J19), ("Eq. (28)", E28)):
    tested(name, fn)
tested("sketch in Sec. IV A", lambda: "Equation~\\eqref{eq:insert} holds for every $m\\ge3$, and Appendix~\\ref{app:insertion} proves it in four steps. Equation~\\eqref{eq:insertPT} sorts the terms of "
       "$\\mathcal P_m$ by the position of gluon $p$. Each eikonal factor $e_j(x_p)$ then multiplies two traces that differ only in whether $T^{a_p}$ stands immediately before or immediately after "
       "$T^{a_j}$, and their difference is $-\\mathbf T^{a_p}_j$ acting on $t_{\\sigma\\setminus p}$. Since $\\mathbf T^0=0$, Eq.~\\eqref{eq:insert} also shows that $P_0^{(p)}\\mathcal P_m=0$ for every "
       "$p$, which is U(1) decoupling." in TEXT)
tested("App. C", lambda: TEXT.count("\\section{The five-point truncation}") == 1 and "Here we derive the truncation of the genus expansion at five points, which App.~\\ref{app:interference} proves for every odd "
       "$n\\ge5$, from the pairing identity~\\eqref{eq:polarized}." in TEXT)
check("C4.8d", "Paper I's proof of Eq. (28) in App. J, as printed: Eq. (28), the displays (J2)-(J7), the four steps with their reasons and the last line (U(2) m = 3..5, U(3) m = 3, 4, every "
      "gluon p), and the sketch in Sec. IV A", not problems)
for p in problems:
    print("   ", p)

# ----------------------------------------------------------------------------------------------- C4.7c
problems = []
E, V0 = "The dressed eikonal insertion", "The pairing identity"
WANTED = {"Color matrix and dressed factors": "app:colormatrix", S2: "app:standard", E: "app:insertion", V0: "app:pairingproof"}
i3 = src.find("\\section{Exact identities for MHV amplitudes}")
SEC4 = src[i3:src.find("\\section{", i3 + 5)]
NUMBERED = [(m.start(), m.group(1)) for m in re.finditer(r"\\label\{(eq:[^}]*)\}", SEC4)]


def cited():
    """The references of Sec. IV to App. J, each with the numbered equation before it, in the order of the text."""
    out = []
    for m in re.finditer(r"\\(?:ref|eqref)\{(app:[^}]*)\}", SEC4):
        if m.group(1) in {*WANTED.values(), "app:coloridentities"}:
            out.append((m.group(1), [x for p, x in NUMBERED if p < m.start()][-1]))
    return out


proves = lambda title, start, end: flat[title].strip().startswith(start) and end in flat[title]
tested("one label for each subsection", lambda: SUBLABEL == WANTED and list(SUBLABEL) == list(PART) and all(src.count("\\label{%s}" % x) == 1 for x in SUBLABEL.values()))
tested("references of Sec. IV", lambda: cited() == [("app:colormatrix", "eq:bilinear"), ("app:standard", "eq:colourops"), ("app:insertion", "eq:insert"),
                                                    ("app:pairingproof", "eq:polarized")])
# since 5 December 2026 Sec. VI E also cites App. J 3 (the insertion holds for any vector e); every subsection is cited, none as a whole
tested("no reference to App. J as a whole", lambda: "\\ref{app:coloridentities}" not in src
       and set(re.findall(r"\\ref\{(%s)\}" % "|".join(WANTED.values()), src)) == set(WANTED.values()))
tested("App. J 1 proves Eq. (25)", lambda: proves("Color matrix and dressed factors", "The proof of Eq.~\\eqref{eq:bilinear} has three steps.", "gives Eq.~\\eqref{eq:bilinear}."))
tested("App. J 2 has the commutators, the Fierz identity and the four relations of Eq. (26)", lambda: re.findall(r"\\label\{(eq:[^}]*)\}", PART[S2]) == ["eq:adjmap"]
       and "the Fierz identity sums them in the form" in flat[S2]
       and all(x in flat[S2] for x in ("The first relation is", "For the second,", "For the third,", "For the last,")))
tested("App. J 3 proves Eq. (28)", lambda: proves(E, "Here we prove Eq.~\\eqref{eq:insert} for every $m\\ge3$", "This is Eq.~\\eqref{eq:insert}."))
tested("App. J 4 proves Eq. (37)", lambda: proves(V0, "Here we prove Eq.~\\eqref{eq:polarized} for two configurations", "the two sides of Eq.~\\eqref{eq:polarized} agree for all $k$ and $l$"))
tested("no other appendix has subsections", lambda: src[src.find("\\appendix"):].count("\\subsection{") == len(WANTED) == APP.count("\\subsection{"))
check("C4.7c", "Sec. IV of Paper I names the exact subsection of App. J that proves Eq. (25), derives the relations of Eq. (26), and proves Eq. (28) and Eq. (37); every "
      "subsection has its own label and no reference to App. J as a whole is left", not problems)
for p in problems:
    print("   ", p)

# ----------------------------------------------------------------------------------------------- C6.7a
problems = []
V = "The pairing identity"
EPS = {"n": lambda S: S.n, "{n+1}": lambda S: S.n + 1, "m": lambda S: S.m, "{n+1+m}": lambda S: S.n + 1 + S.m, "{2m+2}": lambda S: 2 * S.m + 2}


class Pairing:
    """Reader of the formulas of the proof of Eq. (37): two configurations w = (x, u) and z = (x, v) of n gluons, with explicit U(N)
    generators.  env holds the gluons k, l, the colour c and the orderings sigma, tau of n and sigma' of m gluons."""

    def __init__(self, N, n):
        self.N, self.n, self.m, self.env = N, n, n - 1, {}
        z = random_punctures(n)
        self.z, self.w = z, {**z, n: random_punctures(1)[1]}
        T = un_generators(N)
        self.TA = adjoint_generators(structure_constants(T))
        self.O, self.Om = O(n), O(n - 1)
        self.Pw, self.Pz = (sum(PT(s_, p) * trace_tensor(T, s_) for s_ in self.O) for p in (self.w, z))
        self.Pm = sum(PT(s_, z) * trace_tensor(T, s_) for s_ in self.Om)
        self.TP = {k: np.stack([apply_colour_op(self.TA, c, k, self.Pm) for c in range(N * N)], axis=-1) for k in range(1, n)}   # T^{a_n}_k P_m
        self.TT = {(k, l): sum(apply_colour_op(self.TA, c, k, apply_colour_op(self.TA, c, l, self.Pm)) for c in range(1, N * N))
                   for k in range(1, n) for l in range(1, n)}
        self.C = {(s_, t_): N ** cycles(compose(hat(s_), inverse(hat(t_)))) for s_ in self.O for t_ in self.O}

    def c(self, k, s_):
        """+1 (-1) if gluon n immediately precedes (follows) gluon k in the ordering, 0 otherwise."""
        p = s_.index(self.n)
        return (s_[(p + 1) % self.n] == k) - (s_[p - 1] == k)

    def minus(self, s_):
        return tuple(x for x in s_ if x != self.n)

    def Pi(self, k, l):
        return sum(self.c(k, s_) * self.c(l, s_) * PT(self.minus(s_), self.z) ** 2 for s_ in self.O)

    @staticmethod
    def adjacent(k, l, s_):
        d = (s_.index(k) - s_.index(l)) % len(s_)
        return d in (1, len(s_) - 1)

    def A(self, k, l):
        return sum(PT(s_, self.z) ** 2 for s_ in self.Om if self.adjacent(k, l, s_))

    def value(self, text):
        out, rest = self.expr(text)
        assert rest == "", ("rest", rest[:50])
        return out

    def expr(self, text):
        total, sign = None, 1
        if text[:1] == "-":
            sign, text = -1, text[1:]
        while True:
            v, text = self.term(text)
            total = sign * v if total is None else total + sign * v
            if text[:1] not in ("+", "-"):
                return total, text
            sign, text = (1 if text[0] == "+" else -1), text[1:]

    def term(self, text):
        out = None
        while text and text[0] not in "+-,)]}=":
            if text.startswith("\\sum_"):
                head, body = self.sum_head(text)
                tot = None
                for vals in head:
                    saved = dict(self.env)
                    self.env.update(vals)
                    v, rest = self.term(body)
                    self.env = saved
                    tot = v if tot is None else tot + v
                return (tot if out is None else out * tot), rest
            v, text = self.factor(text)
            out = v if out is None else out * v
        assert out is not None, text[:40]
        return out, text

    def sum_head(self, text):
        ks = range(1, self.n)
        for pat, gen in ((r"\\sum_\{\\sigma,\\tau\\in\\mathcalO_(n|3)\}", lambda g: ({"sigma": a, "tau": b} for a in self.O for b in self.O)),
                         (r"\\sum_\{\\sigma\\in\\mathcalO_(n|3)\}", lambda g: ({"sigma": a} for a in self.O)),
                         (r"\\sum_\{\\sigma'\\in\\mathcalO_m\}", lambda g: ({"sigma'": a} for a in self.Om)),
                         (r"\\sum_\{\\sigma'\\in\\mathcalO_m:k,l(?:\\)?\\text\{adjacent\}\}", lambda g: ({"sigma'": a} for a in self.Om if self.adjacent(self.env["k"], self.env["l"], a))),
                         (r"\\sum_\{k,l=1\}\^\{m\}", lambda g: ({"k": a, "l": b} for a in ks for b in ks)),
                         (r"\\sum_\{(k|l)=1\}\^\{m\}", lambda g: ({g[0]: a} for a in ks)),
                         (r"\\sum_\{c=1\}\^\{N\^2-1\}", lambda g: ({"c": a} for a in range(1, self.N ** 2)))):
            m = re.match(pat, text)
            if m:
                return list(gen(m.groups())), text[m.end():]
        raise AssertionError(("sum", text[:40]))

    def factor(self, text):
        e, N = self.env, self.N
        pt = {"u": lambda: self.w[self.n], "v": lambda: self.z[self.n]}
        for pattern, fn in ((r"\\PT_\\(sigma|tau)\((w|z)\)", lambda g: PT(e[g[0]], getattr(self, g[1]))), (r"\\PT_\{\\sigma'\}\(x\)\^2", lambda g: PT(e["sigma'"], self.z) ** 2),
                            (r"\\PT_\{\\sigma\\setminusn\}\(x\)\^2", lambda g: PT(self.minus(e["sigma"]), self.z) ** 2), (r"C_N\[\\sigma,\\tau\]", lambda g: self.C[e["sigma"], e["tau"]]),
                            (r"e_(k|l)\((u|v)\)", lambda g: 1 / (pt[g[1]]() - self.z[e[g[0]]])), (r"c_(k|l)\[\\sigma\]\^2", lambda g: self.c(e[g[0]], e["sigma"]) ** 2),
                            (r"c_(k|l)\[\\sigma\]", lambda g: self.c(e[g[0]], e["sigma"])),
                            (r"\\ang\{\\mathcalP_n\((w|z)\),\\mathcalP_n\((w|z)\)\}", lambda g: unconj(getattr(self, "P" + g[0]), getattr(self, "P" + g[1]))),
                            (r"\\ang\{\\mathcalP_m,\\mathcalP_m\}", lambda g: unconj(self.Pm, self.Pm)),
                            (r"\\ang\{\\mathbfT\^c_(k|l)\\mathcalP_m,\\mathbfT\^c_(k|l)\\mathcalP_m\}", lambda g: unconj(*(self.TP[e[x]][..., e["c"]] for x in g))),
                            (r"\\ang\{\\mathcalP_m,\\mathbfT_(k|l)\\cdot\\mathbfT_(k|l)\\mathcalP_m\}", lambda g: unconj(self.Pm, self.TT[e[g[0]], e[g[1]]])),
                            (r"\\mathbfT_(k|l)\\cdot\\mathbfT_(k|l)\\mathcalP_m", lambda g: self.TT[e[g[0]], e[g[1]]]), (r"\\mathbfT\^\{a_n\}_(k|l)\\mathcalP_m", lambda g: self.TP[e[g[0]]]),
                            (r"\\mathcalP_n\((w|z)\)", lambda g: getattr(self, "P" + g[0])), (r"\\mathcalP_m", lambda g: self.Pm),
                            (r"\\mathcalN_(n|m|3)", lambda g: (lambda q: N ** q - N ** (q - 2))({"n": self.n, "m": self.m, "3": 3}[g[0]])),
                            (r"\(-1\)\^(n|m|\{n\+1\}|\{n\+1\+m\}|\{2m\+2\})", lambda g: (-1) ** EPS[g[0]](self)), (r"\\Pi_\{(k|l)(k|l)\}", lambda g: self.Pi(e[g[0]], e[g[1]])),
                            (r"\\Pi_m(?:\(x,x\))?", lambda g: sum(PT(s_, self.z) ** 2 for s_ in self.Om)), (r"\\mathcalA_\{(k|l)(k|l)\}", lambda g: self.A(e[g[0]], e[g[1]])), (r"C_A", lambda g: 2 * N),
                            (r"\\(?:cdot|times)", lambda g: 1), (r"N\^3", lambda g: N ** 3), (r"N", lambda g: N), (r"(\d+)", lambda g: int(g[0])),
                            (r"P", lambda g: PT((1, 2, 3), self.w) * PT((1, 2, 3), self.z))):
            m = re.match(pattern, text)
            if m:
                return fn(m.groups()), text[m.end():]
        for a, b in ("()", "[]"):
            if text.startswith(a):
                v, rest = self.expr(text[1:])
                assert rest.startswith(b), rest[:30]
                return v, rest[1:]
        raise AssertionError(("factor", text[:40]))


SIZES = [(2, 4), (2, 5), (3, 4)]
SYS = {q: Pairing(*q) for q in SIZES + [(2, 3), (3, 3)]}


def pair_holds(chain, over="", sizes=SIZES):
    """All expressions of the chain agree; over = "k=l", "k!=l", "kl" or "sigma" says for which values of the free letters."""
    for q in sizes:
        S = SYS[q]
        ks = range(1, S.n)
        cases = {"": [{}], "k=l": [{"k": a, "l": a} for a in ks], "k!=l": [{"k": a, "l": b} for a in ks for b in ks if a != b],
                 "kl": [{"k": a, "l": b} for a in ks for b in ks], "sigma": [{"sigma": s_} for s_ in S.O]}[over]
        for env in cases:
            S.env = dict(env)
            got = [S.value(x) for x in chain]
            scale = max(float(np.max(np.abs(v))) for v in got) + 1e-12
            if any(np.max(np.abs(v - got[0])) > 1e-8 * scale for v in got):
                return False
    return len(chain) > 1


def pdisplay(label):
    m = re.search(r"\\begin\{(equation|align)\}((?:(?!\\begin\{(?:equation|align)\}).)*?)\\label\{" + re.escape(label) + r"\}\s*\\end\{\1\}", src, re.S)
    assert m, label
    return clean(m.group(2))


peq = lambda label: split_top(pdisplay(label), "=")
ppair = lambda label: [split_top(x, "=") for x in split_top(pdisplay(label), ",")]


def signs_of(label, signs):
    """the two lines of Eq. (39), or of any aligned pair separated by a comma"""
    return [pair_holds(x, o) for x, o in zip(ppair(label), signs)] == [True] * len(signs)


def relabel():
    m = re.search(r"With \$\(z\\circ\\pi\)_i=z_\{\\pi\(i\)\}\$ and \$\\pi\\sigma=\(\\pi\(\\sigma_1\),\\dots,\\pi\(\\sigma_n\)\)\$ it gives \$(.*?)\$ and \$(.*?)\$, so neither side of "
                  r"Eq\.~\\eqref\{eq:polarized\} changes\.", flat[V])
    assert m
    one_, two_ = clean(m.group(1)), clean(m.group(2))
    ok = one_ == "\\PT_\\sigma(z\\circ\\pi)=\\PT_{\\pi\\sigma}(z)" and two_ == "C_N[\\sigma,\\tau]=C_N[\\pi\\sigma,\\pi\\tau]"
    for n in (3, 4, 5):
        x = {k: Fraction(k * k + 3, k + 1) for k in range(1, n + 1)}
        for pi in list(itertools.permutations(range(1, n + 1)))[1::5]:
            pm = dict(zip(range(1, n + 1), pi))
            xp = {i: x[pm[i]] for i in x}
            im = lambda s_: canonical_from(tuple(pm[a] for a in s_))
            ok &= all(PT(s_, xp) == PT(tuple(pm[a] for a in s_), x) for s_ in O(n))
            ok &= all(cycles(compose(hat(s_), inverse(hat(t_)))) == cycles(compose(hat(im(s_)), inverse(hat(im(t_))))) for s_ in O(n) for t_ in O(n))
    return ok


def combinatorics():
    """The sentences of Step 2 on the coefficients c_k, for every ordering."""
    text = flat[V]
    ok = ("with the coefficients of Sec.~\\ref{sec:holo}: $c_k[\\sigma]=+1$ ($-1$) if gluon $n$ immediately precedes (follows) gluon $k$ in $\\sigma$, and $c_k[\\sigma]=0$ otherwise." in text
          and "$c_j[\\sigma]=+1$ ($-1$) if $n$ immediately precedes (follows) $j$ in $\\sigma$, and $c_j[\\sigma]=0$ otherwise" in TEXT)
    ok &= ("For $k=l$, each ordering $\\sigma'\\in\\mathcal O_m$ of the other gluons has exactly two insertions of gluon $n$ next to gluon $k$, one on each side, and $c_k[\\sigma]^2=1$ for both." in text)
    ok &= ("For $k\\ne l$ the product $c_k[\\sigma]\\,c_l[\\sigma]$ differs from zero only if gluon $n$ is adjacent to both, that is, for $\\sigma=(\\dots,k,n,l,\\dots)$ or "
           "$\\sigma=(\\dots,l,n,k,\\dots)$. Then $k$ and $l$ are adjacent in $\\sigma\\setminus n$, and gluon $n$ stands in the gap between them. It precedes one of them and follows the other, so "
           "$c_k[\\sigma]\\,c_l[\\sigma]=(+1)(-1)=-1$. Since $m\\ge3$, each $\\sigma'$ in which $k$ and $l$ are adjacent has exactly one such gap." in text)
    ok &= "In $w$ and in $z$ gluon $n$ has the same neighbors in $\\sigma$ and leaves the same $\\sigma\\setminus n$. Equation~\\eqref{eq:insertPT}, applied to both, therefore gives" in text
    for n in (4, 5, 6):
        S = Pairing.__new__(Pairing)
        S.n, S.m = n, n - 1
        for k in range(1, n):
            for sp in O(n - 1):
                ins = [s_ for s_ in O(n) if S.minus(s_) == sp and S.c(k, s_)]
                ok &= len(ins) == 2 and sorted(S.c(k, s_) for s_ in ins) == [-1, 1]
                for l in range(1, n):
                    if l != k:
                        both = [s_ for s_ in O(n) if S.minus(s_) == sp and S.c(k, s_) * S.c(l, s_)]
                        ok &= len(both) == (1 if S.adjacent(k, l, sp) else 0) and all(S.c(k, s_) * S.c(l, s_) == -1 for s_ in both)
                        for s_ in both:
                            p = s_.index(n)
                            ok &= {s_[p - 1], s_[(p + 1) % n]} == {k, l}
    return ok


def step3_text():
    m = re.search(r"Since \$n=m\+1\$, we have \$(.*?)\$ and \$(.*?)\$\. For \$k=l\$ we use the Casimir relation in Eq\.~\\eqref\{eq:colourops\} with the U\(1\) decoupling "
                  r"\$P_0\^\{\(k\)\}\\mathcal P_m=0\$, which give \$(.*?)\$, and Eq\.~\\eqref\{eq:holo\} in the form \$(.*?)\$ with \$\\Pi_m=\\Pi_m\(x,x\)\$:", flat[V])
    assert m
    g = [split_top(clean(x), "=") for x in m.groups()]
    ok = pair_holds(g[0]) and len(g[0]) == 3 and pair_holds(g[1]) and pair_holds(g[2], "k=l") and len(g[2]) == 3 and pair_holds(g[3])
    for q in SIZES:                                                    # U(1) decoupling
        ok &= all(np.abs(np.take(SYS[q].Pm, 0, axis=k)).max() < 1e-9 * np.abs(SYS[q].Pm).max() for k in range(SYS[q].m))
    return ok and "For $k\\ne l$ the color-correlated square~\\eqref{eq:correlated} gives" in flat[V]


i2 = TEXT.index("We call this the pairing identity, and")
SK = TEXT[i2:TEXT.index("As a consequence, the physical, conjugated color sum is fixed", i2)]


def sketch37():
    # since 6 December 2026 the sketch says which gluon can differ (n, after a relabeling) and what x, u and v are
    m = re.search(r"We call this the pairing identity, and Appendix~\\ref\{app:pairingproof\} proves it step by step\. A relabeling of the gluons changes "
                  r"neither side, so we may take gluon \$(\w)\$ to be the one whose direction can differ\. We write \$w=\(x,u\)\$ and \$z=\(x,v\)\$, where "
                  r"\$x\\in\\mathbb C\^\{m\}\$, \$m=n-1\\ge3\$, holds the celestial coordinates of gluons \$1,\\dots,(\w)\$, which the two configurations share, "
                  r"and \$u\$ and \$v\$ are the celestial coordinates of gluon \$(\w)\$ in \$w\$ and in \$z\$\. With \$\\mathcal P_m=\\mathcal P_m\(x\)\$, "
                  r"Eqs\.~\\eqref\{eq:bilinear\} and \\eqref\{eq:insert\} and the antisymmetry of the color operators turn the left side into ", SK)
    r = re.search(r"The right side of Eq\.~\\eqref\{eq:polarized\} equals \$(.*?)\$ by Eq\.~\\eqref\{eq:insertPT\}, with \$(.*?)\$ and, for \$k\\ne l\$, \$(.*?)\$\. The two sides agree term by "
                  r"term\. The Casimir relation with Eqs\.~\\eqref\{eq:holo\} and \\eqref\{eq:correlated\} gives, for \$k=l\$ and for \$k\\ne l\$ respectively,", SK)
    assert m and r
    return (m.groups() == ("n", "m", "n") and relabel() and pair_holds([clean(r.group(1)), peq("eq:polarized")[1]]) and pair_holds(split_top(clean(r.group(2)), "="), "k=l")
            and pair_holds(split_top(clean(r.group(3)), "="), "k!=l"))


tested("structure", lambda: list(PART)[-1] == V and re.findall(r"\\emph\{((?:Step \d|Three).*?)\.\}", PART[V]) == ["Three gluons", "Step 1 (left side)", "Step 2 (right side)", "Step 3 (comparison)"]
       and "For $n\\ge4$ the proof has three steps." in flat[V])
tested("hypotheses", lambda: "Here we prove Eq.~\\eqref{eq:polarized} for two configurations $w$ and $z$ of $n\\ge3$ gluons, each with distinct entries, that differ in at most one entry. If $w=z$, it is "
       "the holomorphic color sum~\\eqref{eq:holo}. Otherwise we may assume that they differ in gluon $n$. A relabeling $\\pi$ of the gluons in both configurations only permutes the orderings." in flat[V]
       and "We write $w=(x,u)$ and $z=(x,v)$ with $x\\in\\mathbb C^m$, $m=n-1$ and $u\\ne v$." in flat[V])
tested("relabeling", relabel)
tested("Eq. (37)", lambda: pair_holds(peq("eq:polarized")) and pair_holds(peq("eq:polarized"), sizes=[(2, 3), (3, 3)]) and len(peq("eq:polarized")) == 2)
tested("three gluons", lambda: "Let $n=3$. Since $\\PT_{(132)}(y)=-\\PT_{(123)}(y)$ for every $y$, both sides are multiples of $P=\\PT_{(123)}(w)\\,\\PT_{(123)}(z)$. With "
       "$C_N=\\big(\\begin{smallmatrix}N^3&N\\\\N&N^3\\end{smallmatrix}\\big)$ as in Sec.~\\ref{sec:holo}," in flat[V] and "$C_N=\\big(\\begin{smallmatrix}N^3&N\\\\N&N^3\\end{smallmatrix}\\big)$" in TEXT
       and all(PT((1, 3, 2), p) == -PT((1, 2, 3), p) for p in ({1: Fraction(1), 2: Fraction(3), 3: Fraction(7, 2)}, {1: Fraction(-2), 2: Fraction(5), 3: Fraction(1, 3)})))
tested("(J8)", lambda: pair_holds(peq("eq:pairbase"), sizes=[(2, 3), (3, 3)]) and len(peq("eq:pairbase")) == 4)
tested("Step 1", lambda: "By Eq.~\\eqref{eq:bilinear} the left side of Eq.~\\eqref{eq:polarized} is $(-1)^n\\ang{\\mathcal P_n(w),\\mathcal P_n(z)}$. Equation~\\eqref{eq:insert} for gluon $n$ expresses both "
       "factors through the same $\\mathcal P_m=\\mathcal P_m(x)$," in flat[V] and pair_holds(["(-1)^n\\ang{\\mathcalP_n(w),\\mathcalP_n(z)}", peq("eq:polarized")[0]])
       and "We insert both and sum over the color index of gluon $n$, where $\\mathbf T^0=0$ leaves only $c=1,\\dots,N^2-1$. The first relation in Eq.~\\eqref{eq:colourops} then moves "
       "$\\mathbf T^c_k$ to the right," in flat[V] and all(np.abs(S.TP[k][..., 0]).max() == 0 and np.abs(S.TP[k][..., 1]).max() > 0 for S in SYS.values() for k in S.TP)
       and "which is Eq.~\\eqref{eq:pairLHS}." in flat[V])
tested("(J9)", lambda: [len(x) for x in ppair("eq:pairinsert")] == [2, 2] and all(pair_holds(x) for x in ppair("eq:pairinsert")))
tested("(J10)", lambda: pair_holds(peq("eq:pairleft")) and len(peq("eq:pairleft")) == 3)
tested("Eq. (38)", lambda: pair_holds(peq("eq:pairLHS")) and len(peq("eq:pairLHS")) == 2 and peq("eq:pairLHS")[0] == peq("eq:polarized")[0] and peq("eq:pairLHS")[1] == peq("eq:pairleft")[2])
tested("Step 2", combinatorics)
tested("(J11)", lambda: pair_holds(peq("eq:pairproduct"), "sigma") and len(peq("eq:pairproduct")) == 2)
tested("(J12)", lambda: [len(x) for x in ppair("eq:pairright")] == [2, 2] and pair_holds(ppair("eq:pairright")[0]) and pair_holds(ppair("eq:pairright")[1], "kl")
       and ppair("eq:pairright")[0][0] == peq("eq:polarized")[1] and "Summing over $\\sigma$, we write the right side of Eq.~\\eqref{eq:polarized} as" in flat[V])
tested("(J13)", lambda: [len(x) for x in ppair("eq:pairPi")] == [3, 3] and signs_of("eq:pairPi", ["k=l", "k!=l"]) and "the second for $k\\ne l$." in flat[V])
tested("Step 3", step3_text)
tested("(J14)", lambda: pair_holds(peq("eq:pairdiagonal"), "k=l") and len(peq("eq:pairdiagonal")) == 6)
tested("(J15)", lambda: pair_holds(peq("eq:pairoffdiagonal"), "k!=l") and len(peq("eq:pairoffdiagonal")) == 5)
tested("Eq. (39)", lambda: [len(x) for x in ppair("eq:paircompare")] == [3, 3] and signs_of("eq:paircompare", ["k=l", "k!=l"]))
tested("conclusion", lambda: "These are the two lines of Eq.~\\eqref{eq:paircompare}. The coefficients of $e_k(u)\\,e_l(v)$ on the two sides of Eq.~\\eqref{eq:polarized} agree for all $k$ and $l$, and so do the two "
       "sides." in flat[V])
tested("sketch in Sec. IV C", sketch37)
check("C6.7a", "Paper I's proof of Eq. (37) in App. J, as printed: Eqs. (37)-(39), the displays (J8)-(J15), the relabeling, the counts of Step 2 for every ordering and the formulas of the "
      "sentences (U(2) n = 3..5, U(3) n = 3, 4, all k and l), and the sketch in Sec. IV C", not problems)
for p in problems:
    print("   ", p)

summary("check_04b_identities")
