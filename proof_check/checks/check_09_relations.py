"""Part 9: the opening of Paper I's Sec. V B, parity-odd invariants, Jacobi, Lemma 9, T_M and Y_(M,e), celestial scaling
(tags C9.x)."""

import itertools
import re

import numpy as np

from common import RNG, angle, check, latex_expr, massless, paper_source, rel, spinors, strip_layout, summary

LEGS = range(1, 7)
PAIRS = list(itertools.combinations(LEGS, 2))
MATCHINGS = []
for p in itertools.permutations(LEGS):
    M = frozenset(frozenset(p[2 * k:2 * k + 2]) for k in range(3))
    if M not in MATCHINGS:
        MATCHINGS.append(M)


def eps_ij(vecs, i, j):
    """Eq. (42): the sign of the permutation (i, j, others) times the det of the four other columns. For i < j that sign
    is (-1)^(i+j+1), and i > j follows by antisymmetry; C9.1 checks both against the paper."""
    if i > j:
        return -eps_ij(vecs, j, i)
    rest = [q for q in LEGS if q not in (i, j)]
    return (-1) ** (i + j + 1) * np.linalg.det(np.column_stack([vecs[q] for q in rest]))


def TY(E, S):
    """T_M for every matching (with a fixed orientation) and Y_(M,e) for every (M, e); E(i,j), S(i,j) callables."""
    T, Y = {}, {}
    for M in MATCHINGS:
        es = [tuple(sorted(e)) for e in M]
        T[M] = E(*es[0]) * E(*es[1]) * E(*es[2])
        for e in es:
            (a1, a2), (b1, b2) = [x for x in es if x != e]
            ec, ed = E(a1, b1) * E(a2, b2), E(a1, b2) * E(a2, b1)
            sc, sd = S(a1, b1) * S(a2, b2), S(a1, b2) * S(a2, b1)
            Y[(M, e)] = E(a1, a2) * E(b1, b2) * (sc - sd) - S(a1, a2) * S(b1, b2) * (ec + ed)
    return T, Y


# ------------------------------------------------------------------------------------- C9.0: the opening of Sec. V B
# Paper I's Sec. V B opens with what the floor is and what the parity-odd invariants control. Read from the source:
# the floor must be the inequality of Eq. (50); the cited equation, Eq. (41) as printed, must give r_MHV - floor = c X_h
# with c > 0 for N >= 2 and L > 0 (which Sec. V A states after Eq. (41)), so that the floor is X_h >= 0 and is reached
# at the zeros of X_h; every square of the certificate, Eqs. (45)-(47) as printed, must vanish with the invariants; and
# on events the invariants and X_h must vanish together for planar momenta, while X_h > 0 for generic ones. Its own
# random generator leaves the momenta of C9.1-C9.6 unchanged.
def opening_VB():
    import sympy as sp
    src = paper_source()
    text = re.sub(r"\s+", " ", src)
    head = "\\subsection{Parity-odd invariants} \\label{sec:parity} "

    def raw(label):                                    # a numbered display as printed, without its environment
        i = src.index("\\label{" + label + "}")
        return src[src.rindex("\\begin{equation}", 0, i) + len("\\begin{equation}"):i]

    def unlabelled(start):                             # the display that begins with this text
        found = re.search(r"\\begin\{equation\}\s*" + re.escape(start) + r"(.*?)\\end\{equation\}", src, re.S)
        return found.group(1) if found else ""

    def norm(f):                                       # r_{\rm MHV} -> r, X_h -> \Xh (one symbol), \frac1{N^2} -> \frac{1}{N^2}
        f = re.sub(r"\s+", "", f.replace("\\ ", ""))
        f = re.sub(r"\\frac(\d)\{", r"\\frac{\1}{", f)
        return f.replace("r_{\\rmMHV}", "r").replace("X_h", "\\Xh").rstrip(".,")

    def sym(f):                                        # Eqs. (45), (46): eps_x -> Ex, s_x -> Sx
        f = re.sub(r"\s+", "", f).rstrip(".")
        f = re.sub(r"s_([a-e])", r"\\S\1", re.sub(r"\\varepsilon_([a-e])", r"\\E\1", f))
        return latex_expr(f)

    if head not in text:
        return False, "Sec. V B not found"
    body = text.split(head, 1)[1]
    m = re.fullmatch(
        r"(?:By|Following) Eq\.~\\eqref\{(?P<ref>[^{}]+)\}(?: from the previous (?P<unit>section|subsection))?, "
        r"proving the floor \$(?P<floor>[^$]+)\$ means proving \$(?P<pos>[^$]+)\$, "
        r"and finding where it is reached means finding the zeros of \$(?P<zero>[^$]+)\$\. Both are controlled by the "
        r"parity-odd invariants of the six momenta\. For two distinct gluons \$i\$ and \$j\$, let \$k_1<k_2<k_3<k_4\$ be the four "
        r"\\emph\{other\} gluons\. We define the \$\\varepsilon\$-invariant of their momenta, ",
        body[:body.index("\\begin{equation}")])
    if not m:
        return False, "the opening sentence of Sec. V B is not as expected"
    why = []
    N, L, Xh = sp.Symbol("N"), sp.Symbol("L"), sp.Symbol("Xh")
    # (1) the floor of the sentence is the inequality of Eq. (50)
    try:
        f1, f50 = norm(m["floor"]).split("\\ge"), norm(raw("eq:floor")).split("\\ge")
        F = latex_expr(f1[1])
        if not (len(f1) == len(f50) == 2 and f1[0] == f50[0] == "r" and sp.simplify(F - latex_expr(f50[1])) == 0):
            why.append("the floor differs from Eq. (50)")
    except Exception as exc:
        return False, f"the floor is not readable ({exc})"
    # (2) the cited display gives r - floor = c X_h with c > 0 for N >= 2 and L > 0, and L > 0 is stated after it
    try:
        lhs, _, rhs = norm(raw(m["ref"])).partition("=")
        d = sp.simplify(latex_expr(rhs) - F)
        c = sp.simplify(d / Xh)
        good = lhs == "r" and sp.simplify(d.subs(Xh, 0)) == 0 and c.free_symbols <= {N, L}
        good = good and all(bool(c.subs({N: n, L: v}) > 0) for n in (2, 3, 4, 10) for v in (sp.Rational(1, 10), 1, 10))
    except Exception:
        good = False
    if not good:
        why.append(f"{m['ref']} does not give r - floor = (positive factor) X_h")
    k = text.find("\\label{" + m["ref"] + "}")
    if k < 0 or "since $L>0$" not in text[k:text.index(head)]:
        why.append("L > 0 is not stated between the cited equation and Sec. V B")
    # (2a) "from the previous section": the cited equation stands in the unit just before Sec. V B, that is, in Sec. V A
    # (the paper calls subsections "Sec." too, as in "Sec. V B")
    if m["unit"]:
        h = text.index(head)
        if not max(text.rfind("\\subsection{", 0, h), text.rfind("\\section{", 0, h)) <= k < h:
            why.append(f"{m['ref']} is not in the unit just before Sec. V B")
    # (3) what the sentence asks for: X_h >= 0, and the zeros of X_h
    if norm(m["pos"]) != "\\Xh\\ge0" or norm(m["zero"]) != "\\Xh":
        why.append("the sentence does not ask for X_h >= 0 and the zeros of X_h")
    # (4) Eqs. (45)-(47): a positive sum of the squares T_M^2 and Y_(M,e)^2, which vanish with the invariants
    try:
        T, Y = sym(unlabelled("T_M=")), sym(unlabelled("Y_{M,e}="))
        E = [sp.Symbol("E" + q) for q in "abcde"]
        gen = {x: sp.Rational(j + 2, 3) for j, x in enumerate(E + [sp.Symbol("S" + q) for q in "abcde"])}
        good = all(x.subs({e: 0 for e in E}) == 0 and x.subs(gen) != 0 for x in (T, Y))
        good = good and "$\\varepsilon_c=\\varepsilon_{a_1b_1}\\varepsilon_{a_2b_2}$" in text \
            and "$\\varepsilon_d=\\varepsilon_{a_1b_2}\\varepsilon_{a_2b_1}$" in text
        l47, _, r47 = strip_layout(raw("eq:sosmom")).replace("\\begin{aligned}", "").replace("\\end{aligned}", "").partition("=")
        r47 = re.sub(r"\\sum_\{[^{}]*\}", "", r47).rstrip(".")
        good = good and "X_h(\\hatA)" in l47 and re.fullmatch(r"\d+\\Big\[\d+T_M\^\{2\}\+Y_\{M,e\}\^\{2\}\\Big\]", r47) is not None
    except Exception:
        good = False
    if not good:
        why.append("the squares of Eqs. (45)-(47) do not all vanish with the invariants")
    # (5) events: planar momenta (all eps_ij = 0) give X_h = 0, generic ones X_h > 0; the pi_i as printed before Eq. (40)
    pis = [tuple(int(c) for c in s) for _, s in sorted(re.findall(r"\\pi_(\d)=\((\d{6})\)", text))]
    O6 = [(1,) + s for s in itertools.permutations(range(2, 7))]
    rng = np.random.default_rng(20261202)

    def x_and_l(mom):
        lam = {q: spinors(mom[q - 1])[0] for q in LEGS}
        A = lambda s: 1 / np.prod([angle(lam[s[j]], lam[s[(j + 1) % 6]]) for j in range(6)])
        X = sum(np.conj(A(s)) * A(tuple(s[j - 1] for j in pi)) for s in O6 for pi in pis)
        return X, sum(abs(A(s)) ** 2 for s in O6)

    def eps_max(mom):
        P = {q: mom[q - 1] for q in LEGS}
        return max(abs(eps_ij(P, i, j)) for i, j in PAIRS) / np.abs(mom).max() ** 4

    good = len(pis) == 3
    for _ in range(8):
        v = rng.normal(size=(6, 2))
        planar = np.array([(-1 if q < 2 else 1) * np.array([np.linalg.norm(v[q]), v[q][0], v[q][1], 0.0]) for q in range(6)])
        X, Lp = x_and_l(planar)
        good = good and eps_max(planar) < 1e-12 and abs(X) < 1e-10 * Lp
        generic = massless(4, rng=rng, incoming=2)
        X, Lg = x_and_l(generic)
        good = good and eps_max(generic) > 1e-6 and X.real > 1e-8 * Lg and abs(X.imag) < 1e-10 * Lg
    if not good:
        why.append("planar events do not give X_h = 0, or generic ones X_h > 0")
    return not why, "; ".join(why)


ok0, why0 = opening_VB()
check("C9.0", "Sec. V B opens with the floor of Eq. (50); Eq. (41) as printed gives r_MHV - (1 - N^-2) = c X_h, c > 0, "
      "L > 0 stated; the squares of Eqs. (45)-(47) vanish with the eps_ij; planar events: eps = 0 and X_h = 0, generic: "
      "X_h > 0" + (f"  [{why0}]" if why0 else ""), ok0)


mom = massless(4, incoming=2)                     # 6 generic real massless momenta, legs 1, 2 incoming
p = {q: mom[q - 1] for q in LEGS}
E = lambda i, j: eps_ij(p, i, j)


# C9.1 Eq. (42) as printed, the sentence after it and the first line of Eq. (43). The sign must be that of a permutation
# of (1, ..., 6) made of i, j and the four other gluons in the stated order, the same in the display and the sentence;
# eps_ij is then antisymmetric for all 15 pairs, as the sentence says. For i < j the sign must be the stated (-1)^(i+j+1),
# which is the sign of the first line of Eq. (43) (Jacobi with I = {i, j}, J = {5, 6}). That line holds for i < j and
# fails for i > j, so the text must restrict it to i < j and extend the result by antisymmetry; eps_ij = kappa
# det(w_i, w_j) then holds with one kappa for all 30 ordered pairs. Its own random generator leaves C9.2-C9.6 unchanged.
def eq42(p):
    src = paper_source()
    text = re.sub(r"\s+", " ", src)

    def raw(label):
        i = src.index("\\label{" + label + "}")
        return src[src.rindex("\\begin{equation}", 0, i) + len("\\begin{equation}"):i]

    def sign(perm):
        return (-1) ** sum(a > b for x, a in enumerate(perm) for b in perm[x + 1:])

    lab = r"[a-z](?:_[1-4])?"                         # a gluon label: a letter, or k_1, ..., k_4 (since 7 Dec 2026)
    d = re.fullmatch(rf"\\varepsilon_\{{ij\}}=\{{\\rmsgn\}}\((?P<perm>{lab}(?:,{lab}){{5}})\)"
                     rf"\\varepsilon\(p_\{{?(?P<a>{lab})\}}?,p_\{{?(?P<b>{lab})\}}?,p_\{{?(?P<c>{lab})\}}?,p_\{{?(?P<d>{lab})\}}?\),",
                     strip_layout(raw("eq:epsij")))
    if not d:
        return False, "Eq. (42) is not a permutation sign times the invariant of four momenta"
    # since 6 December 2026 the four other gluons are named before the display, in the lead-in, and not after it
    o = re.search(rf"For two distinct gluons \$i\$ and \$j\$, let \$(?P<order>{lab}(?:<{lab}){{3}})\$ be the four \\emph\{{other\}} gluons\. "
                  rf"We define the \$\\varepsilon\$-invariant of their momenta, \\begin\{{equation\}}", text)
    if not o or not 0 < text.index("\\label{eq:epsij}") - o.end() < 120:
        return False, "the four other gluons are not named right before Eq. (42)"
    t = re.match(r"\\label\{eq:epsij\} \\end\{equation\} where "
                 rf"\$\{{\\rm sgn\}}\((?P<perm>{lab}(?:,{lab}){{5}})\)\$ is the sign of the permutation "
                 rf"\$\((?P<perm2>{lab}(?:,{lab}){{5}})\)\$ of \$\(1,\\dots,6\)\$\. Exchanging \$i\$ and \$j\$ exchanges two "
                 r"entries of the permutation and leaves the other four in place\. The sign therefore flips, and "
                 r"\$\\varepsilon_\{ji\}=(?P<rel>-?)\\varepsilon_\{ij\}\$ by construction\. For \$i(?P<cmp>[<>])j\$ the sign "
                 r"is \$\(-1\)\^\{(?P<exp>[^{}]*)\}\$\.", text[text.index("\\label{eq:epsij}"):])
    if not t:
        return False, "the sentence after Eq. (42) is not as expected"
    why = []
    if not d["perm"] == t["perm"] == t["perm2"]:
        why.append("the sentence names another permutation than Eq. (42)")
    order = o["order"].split("<")
    if sorted(order + ["i", "j"]) != sorted(d["perm"].split(",")) or sorted([d["a"], d["b"], d["c"], d["d"]]) != sorted(order):
        return False, "Eq. (42) does not use i, j and the four other gluons"

    def value(i, j):                                   # the printed definition at the ordered pair (i, j)
        rest = [q for q in LEGS if q not in (i, j)]
        v = dict(zip(order, rest), i=i, j=j)
        perm = tuple(v[x] for x in d["perm"].split(","))
        cols = [p[v[x]] for x in (d["a"], d["b"], d["c"], d["d"])]
        return sign(perm), sign(perm) * np.linalg.det(np.column_stack(cols))

    eps = {(i, j): value(i, j)[1] for i in LEGS for j in LEGS if i != j}
    scale = max(map(abs, eps.values()))
    if t["rel"] != "-" or max(abs(eps[i, j] + eps[j, i]) for i, j in PAIRS) > 1e-12 * scale:
        why.append("eps_ij is not antisymmetric, or the sentence says otherwise")
    I, J = latex_expr("i"), latex_expr("j")
    pw = latex_expr(t["exp"])
    claimed = [(i, j) for i, j in eps if (i < j if t["cmp"] == "<" else i > j)]
    if any(value(i, j)[0] != (-1) ** int(pw.subs({I: i, J: j})) for i, j in claimed):
        why.append("the stated sign (-1)^(...) is wrong")
    # Eq. (43), first line: det(w_i, w_j) det G = (-1)^(...) det(p_k, p_l, p_m, p_n)/det Q = eps_ij/det Q, with the last two
    # columns of Q^{-1} as Omega^T (G = 1)
    g = re.fullmatch(r"\\det\(\\omega_i,\\omega_j\)\\detG=\(-1\)\^\{(?P<exp>[^{}]*)\}\\frac\{\\det\(p_\{k_1\},p_\{k_2\},p_\{k_3\},p_\{k_4\}\)\}\{\\detQ\}"
                     r"=\\frac\{\\varepsilon_\{ij\}\}\{\\detQ\}\.",
                     strip_layout(raw("eq:gale")).replace("\\begin{aligned}", "").replace("\\end{aligned}", "").replace("~", ""))
    if not g:
        return False, "Eq. (43) is not as expected"
    rng = np.random.default_rng(20261203)
    Q = np.vstack([np.column_stack([p[q] for q in LEGS]), rng.normal(size=(2, 6))])
    W = np.linalg.inv(Q)[:, 4:]
    dq = np.linalg.det(Q)
    w2 = lambda i, j: np.linalg.det(np.array([W[i - 1], W[j - 1]]))
    e43 = latex_expr(g["exp"])

    def line43(i, j):
        rest = [q for q in LEGS if q not in (i, j)]
        return (-1) ** int(e43.subs({I: i, J: j})) * np.linalg.det(np.column_stack([p[q] for q in rest])) / dq

    if any(abs(w2(i, j) - line43(i, j)) > 1e-9 * abs(line43(i, j)) or abs(eps[i, j] / dq - line43(i, j)) > 1e-9 * abs(line43(i, j))
           for i, j in PAIRS):
        why.append("the first line of Eq. (43) or its link to Eq. (42) fails for i < j")
    if not any(abs(w2(j, i) - line43(j, i)) > 1e-6 * abs(line43(j, i)) for i, j in PAIRS):
        why.append("the first line of Eq. (43) should fail for i > j")
    if "With $I=\\{i,j\\}$, $i<j$, and $J=\\{5,6\\}$," not in text:
        why.append("Eq. (43) is not restricted to i < j")
    if ("the same for all $i<j$. Both sides are antisymmetric in $i$ and $j$, so the relation holds for $i>j$ as well."
            not in text):
        why.append("the extension of Eq. (43) to i > j is not stated")
    kap = [eps[i, j] / w2(i, j) for i, j in eps]
    if np.ptp(kap) > 1e-9 * abs(np.mean(kap)):
        why.append("eps_ij = kappa det(w_i, w_j) fails for some ordered pair")
    return not why, "; ".join(why)


ok1, why1 = eq42(p)
check("C9.1", "Eq. (42) as printed: sign of the permutation (i,j,k_1,k_2,k_3,k_4), so eps_ji = -eps_ij for all pairs; (-1)^(i+j+1) "
      "for i < j as stated; first line of Eq. (43) holds for i < j (stated) and fails for i > j; eps_ij = kappa det(w_i, w_j) "
      "with one kappa for all 30 ordered pairs" + (f"  [{why1}]" if why1 else ""), ok1)

# C9.2 dictionary
lam = {q: spinors(p[q])[0] for q in LEGS}
t = {q: lam[q][0] for q in LEGS}
z = {q: lam[q][1] / lam[q][0] for q in LEGS}
w = {q: np.sign(p[q][0]) * abs(t[q]) ** 2 for q in LEGS}
Z = {q: np.array([1, z[q].real, z[q].imag, abs(z[q]) ** 2]) for q in LEGS}
B = lambda i, j: eps_ij(Z, i, j)
dev = max(rel(B(i, j), -2 * E(i, j) / np.prod([w[q] for q in LEGS if q not in (i, j)])) for i, j in PAIRS)
sij = lambda i, j: 2 * (p[i][0] * p[j][0] - p[i][1:] @ p[j][1:])
dev = max(dev, max(rel(abs(z[i] - z[j]) ** 2, abs(sij(i, j)) / abs(t[i] * t[j]) ** 2) for i, j in PAIRS))
check("C9.2", "B-hat_ij = -2 eps_ij / prod_(q not i,j) sgn(E_q)|t_q|^2 and d_ij = |s_ij|/|t_i t_j|^2", dev)

# C9.3 Jacobi
dev = 0
for _ in range(5):
    Q = RNG.normal(size=(6, 6))
    R = np.linalg.inv(Q)
    for I in itertools.combinations(range(6), 2):
        for J in itertools.combinations(range(6), 2):
            Ic = [k for k in range(6) if k not in I]
            Jc = [k for k in range(6) if k not in J]
            lhs = np.linalg.det(R[np.ix_(I, J)])
            rhs = (-1) ** (sum(I) + sum(J)) * np.linalg.det(Q[np.ix_(Jc, Ic)]) / np.linalg.det(Q)
            dev = max(dev, abs(lhs - rhs) / max(abs(rhs), 1e-12))
check("C9.3", "Jacobi: det R[I,J] = (-1)^(sum I + sum J) det Q[J^c, I^c]/det Q (all |I|=|J|=2, m=6)", dev, tol=1e-8)

# C9.4 Gale relation and omega_i = 0
P = np.column_stack([p[q] for q in LEGS])
Om = np.linalg.svd(P)[2][4:]                       # rows span the kernel
ratios = [E(i, j) / np.linalg.det(np.column_stack([Om[:, i - 1], Om[:, j - 1]])) for i, j in PAIRS]
ok = np.ptp(ratios) / abs(np.mean(ratios)) < 1e-9
# five concyclic directions (legs 2..6) and leg 1 generic: omega_1 = 0 for the Z vectors
c0, Rr = 0.3 + 0.2j, 1.4
zc = {q: c0 + Rr * np.exp(1j * th) for q, th in zip(range(2, 7), RNG.uniform(0, 2 * np.pi, 5))}
zc[1] = 2.0 - 1.1j
Zc = np.column_stack([[1, zc[q].real, zc[q].imag, abs(zc[q]) ** 2] for q in LEGS])
Omc = np.linalg.svd(Zc)[2][4:]
ok &= np.linalg.norm(Omc[:, 0]) < 1e-10 and min(np.linalg.norm(Omc[:, k]) for k in range(1, 6)) > 1e-3
check("C9.4", "eps_ij / det(omega_i, omega_j) is the same for all 15 pairs; omega_1 = 0 iff the other five are concyclic", ok)


# C9.4a The three properties of the relations as an enumerated list in Paper I's Sec. V B (since 3 Dec. 2026), read from
# the source: the items are labelled (a), (b), (c) in this order right after the lead-in, each states its property, the
# proofs "For (a)", "For (b)", "For (c)" follow in this order, and every later reference by letter points to the item
# whose statement it uses.
def properties_list():
    text = re.sub(r"\s+", " ", paper_source())
    lead = "These relations have three properties that we use below. \\begin{enumerate} "
    if text.count(lead) != 1:
        return False, "the properties do not follow the lead-in as an enumerated list"
    body, _, after = text.split(lead, 1)[1].partition(" \\end{enumerate}")
    items = re.findall(r"\\item\[\(([a-z])\)\] (.*?)(?= \\item\[|$)", body)
    if [x for x, _ in items] != ["a", "b", "c"] or not body.startswith("\\item[(a)] "):
        return False, "the items are not (a), (b), (c) in this order"
    item = dict(items)
    stated = {"Four momenta are linearly dependent if and only if their directions lie on one circle": "a",
              "$\\varepsilon_{ij}=\\kappa\\det(\\omega_i,\\omega_j)$ for all $i,j$": "b",
              "$\\omega_i=0$ if and only if the five momenta other than $p_i$ span only three dimensions": "c",
              "If the six momenta do not span four dimensions, all six directions lie on one circle.": "c"}
    why = [f"({x}) does not state '{s[:40]}'" for s, x in stated.items() if s not in item[x]]
    uses = [(r"For \(([a-z])\), we note that by Eq\.~\\eqref\{eq:dict\}", "Four momenta are linearly dependent"),   # "we note" (author, 6 Dec 2026)
            (r"For \(([a-z])\), let us write \$P=", "\\kappa\\det(\\omega_i,\\omega_j)"),
            (r"For \(([a-z])\), \$\\omega_i=0\$ if and only if every relation", "$\\omega_i=0$ if and only if"),
            (r"and by \(([a-z])\) their directions are concyclic\.", "Four momenta are linearly dependent"),
            (r"The last statement is \(([a-z])\) applied to any four of the momenta\.", "Four momenta are linearly dependent"),
            (r"all six directions are concyclic by property \(([a-z])\) of Sec\.~\\ref\{sec:parity\}\.",
             "If the six momenta do not span four dimensions"),
            (r"Otherwise we apply property \(([a-z])\) to the \$Z_i\$", "\\kappa\\det(\\omega_i,\\omega_j)"),
            (r"the other five directions are concyclic, again by \(([a-z])\)\.", "$\\omega_i=0$ if and only if"),
            (r"By property \(([a-z])\) both quadruples of directions are concyclic\.", "Four momenta are linearly dependent"),
            (r"By property \(([a-z])\), any four of the other five momenta are then linearly dependent",
             "Four momenta are linearly dependent")]
    for pat, phrase in uses:
        hits = re.findall(pat, after)
        if len(hits) != 1 or phrase not in item.get(hits[0], ""):
            why.append(f"'{pat[:32]}' does not point to the property it uses")
    order = [after.find(f"For ({x}), ") for x in "abc"]
    if min(order) < 0 or order != sorted(order):
        why.append("the proofs of (a), (b), (c) are not in this order")
    return not why, "; ".join(why)


ok4a, why4a = properties_list()
check("C9.4a", "Sec. V B lists properties (a), (b), (c) as enumerated items after the lead-in, each with its statement; proofs "
      "in order; all 10 later references by letter point to the property they use" + (f"  [{why4a}]" if why4a else ""), ok4a)

# C9.5 counts and orientation
T, Y = TY(E, lambda i, j: abs(sij(i, j)))
ok = len(MATCHINGS) == 15 and len(Y) == 45
for M in MATCHINGS:
    es = [tuple(sorted(e)) for e in M]
    for e in es:
        (a1, a2), (b1, b2) = [x for x in es if x != e]
        for (A1, A2), (B1, B2) in [((a2, a1), (b1, b2)), ((a1, a2), (b2, b1)), ((b1, b2), (a1, a2)), ((b2, b1), (a2, a1))]:
            ec, ed = E(A1, B1) * E(A2, B2), E(A1, B2) * E(A2, B1)
            S = lambda i, j: abs(sij(i, j))
            sc, sd = S(A1, B1) * S(A2, B2), S(A1, B2) * S(A2, B1)
            Yo = E(A1, A2) * E(B1, B2) * (sc - sd) - S(A1, A2) * S(B1, B2) * (ec + ed)
            ok &= rel(Yo, Y[(M, e)]) < 1e-10
    (a1, a2) = es[0]
    ok &= rel(E(a2, a1) * E(*es[1]) * E(*es[2]), -T[M]) < 1e-12
check("C9.5", "15 pairings, 45 pairs (M,e); Y invariant under pair reversal and a<->b exchange; T flips sign", ok)


# C9.5a The construction of T_M and Y_(M,e) at the start of Paper I's Sec. V C (since 3 Dec. 2026), read from the source,
# and its claims, tested with real massless momenta: the left side of Eq. (47) and every square scale with the fourth power
# of a factor on one momentum; the three channel products have the degree of eps_e in every momentum and fix its square by
# the Kallen function as printed; the two terms of Y are orientation independent and parity even, T_M is parity odd; with
# five concyclic directions every eps_iq of the odd gluon q vanishes, both terms vanish when q lies in a or b and are equal
# when q lies in e, and Eq. (46) as printed vanishes. Its own random generator leaves C9.6 unchanged.
def construction():
    import sympy as sp
    text = re.sub(r"\s+", " ", paper_source())
    # since 6 December 2026 the paragraph opens by naming the certificate and the number of requirements (it began a page without context)
    m0 = re.search(r"cases, since their sum vanishes only where every square does\. We construct the squares in the certificate for \$X_h\$, "
                   r"Eq\.~\\eqref\{(eq:\w+)\} below, from (\w+) requirements\.", text)
    i0 = m0.start() if m0 else -1
    i1 = text.find("The six-point subleading term is a sum of squares.")
    if not 0 <= text.find("\\subsection{The certificate}") < i0 < i1:
        return False, "the construction does not follow the opening of Sec. V C"
    part = text[i0:i1]
    if m0.group(1) != "eq:sosmom" or i1 > text.find("\\label{eq:sosmom}") or part.count("Each square must") != {"two": 2}.get(m0.group(2), -1):
        return False, "the opening does not name Eq. (47) or the number of requirements stated after it"
    claims = ["Each square must vanish wherever $X_h$ does, and $X_h$ vanishes when the directions of five gluons lie on one circle "
              "(Sec.~\\ref{sec:pairing}).",
              "By property (a), any four of the other five momenta are then linearly dependent, so every invariant "
              "$\\varepsilon_{iq}$ vanishes",
              "multiplied by the fourth power of that number", "a product of parity-odd invariants alone needs exactly three factors",
              "the set $\\mathfrak M$ of pairings has 15 elements", "Like the $s$-, $t$- and $u$-channels of a four-particle process",
              "have the same degree as $\\varepsilon_e$ in every momentum",
              "Both terms are parity even, since the product of two $\\varepsilon$-tensors is a determinant of scalar products.",
              "Both vanish when $q$ lies in $a$ or $b$", "When $q$ lies in $e$, they do not vanish separately, but they are equal",
              "therefore vanishes wherever the floor is reached. There are 45 pairs $(M,e)$.",
              "$\\varepsilon_a=\\varepsilon_{a_1a_2}$", "$s_a=|s_{a_1a_2}|$", "$s_c=|s_{a_1b_1}s_{a_2b_2}|$", "$s_d=|s_{a_1b_2}s_{a_2b_1}|$",
              "$\\varepsilon_c=\\varepsilon_{a_1b_1}\\varepsilon_{a_2b_2}$", "$\\varepsilon_d=\\varepsilon_{a_1b_2}\\varepsilon_{a_2b_1}$"]
    why = [f"missing: '{c[:45]}'" for c in claims if c not in part]

    def sym(f):
        f = re.sub(r"\s+", "", f).rstrip(".,")
        return latex_expr(re.sub(r"s_([a-e])", r"\\S\1", re.sub(r"\\varepsilon_([a-e])", r"\\E\1", f)))

    try:
        T = sym(re.search(r"\\begin\{equation\} T_M=(.*?)\\end\{equation\}", part).group(1))
        Y = sym(re.search(r"\\begin\{equation\} Y_\{M,e\}=(.*?)\\end\{equation\}", part).group(1))
        kal = re.search(r"\$(-?\d+)\\,\\varepsilon_e\^2=([^$]*)\$", part)
        K = sym(kal.group(2)); kfac = int(kal.group(1))
    except Exception as exc:
        return False, f"formulas not readable ({exc})"
    Ea, Eb, Ec, Ed, Ee, Sa, Sb, Sc, Sd = (sp.Symbol(x) for x in ("Ea", "Eb", "Ec", "Ed", "Ee", "Sa", "Sb", "Sc", "Sd"))
    t1, t2 = Y.subs({Ec: 0, Ed: 0}), -Y.subs({Ea: 0})
    syms = (Ea, Eb, Ec, Ed, Ee, Sa, Sb, Sc, Sd)
    if not (T.free_symbols | Y.free_symbols | K.free_symbols) <= set(syms):
        return False, "Eqs. (45), (46) or the Kallen relation contain symbols that the text does not define"
    f = {name: sp.lambdify(syms, x) for name, x in (("T", T), ("Y", Y), ("t1", t1), ("t2", t2), ("K", K), ("ch", Sa * Sb + 3 * Sc + 7 * Sd))}
    rng = np.random.default_rng(20261205)
    gm = np.diag([1., -1, -1, -1])

    def vals(mom, a=(1, 2), b=(3, 4), e=(5, 6)):
        P = {q: mom[q - 1] for q in LEGS}
        E = lambda i, j: eps_ij(P, i, j)
        s = lambda i, j: abs((P[i] + P[j]) @ gm @ (P[i] + P[j]))
        x = (E(*a), E(*b), E(a[0], b[0]) * E(a[1], b[1]), E(a[0], b[1]) * E(a[1], b[0]), E(*e),
             s(*a), s(*b), s(a[0], b[0]) * s(a[1], b[1]), s(a[0], b[1]) * s(a[1], b[0]))
        return {k: g(*x) for k, g in f.items()}, x

    def lhs47(mom):                                    # (prod |s_ij|) X_h(A-hat) W
        lam = {q: spinors(mom[q - 1])[0] for q in LEGS}
        pis = [tuple(int(c) for c in s) for _, s in sorted(re.findall(r"\\pi_(\d)=\((\d{6})\)", text))]
        A = lambda o: 1 / np.prod([angle(lam[o[j]], lam[o[(j + 1) % 6]]) for j in range(6)])
        O6 = [(1,) + o for o in itertools.permutations(range(2, 7))]
        X = sum(np.conj(A(o)) * A(tuple(o[j - 1] for j in pi)) for o in O6 for pi in pis).real
        s = lambda i, j: abs((mom[i - 1] + mom[j - 1]) @ gm @ (mom[i - 1] + mom[j - 1]))
        W = sum(np.prod([s(*sorted(x)) for x in M]) for M in MATCHINGS)
        return np.prod([s(i, j) for i, j in PAIRS]) * X * W

    ok = len(MATCHINGS) == 15 and 3 * len(MATCHINGS) == 45
    for _ in range(4):
        mom = massless(4, rng=rng, incoming=2)
        v, x = vals(mom)
        ok &= rel(kfac * x[4] ** 2, v["K"]) < 1e-9                                    # Kallen relation as printed
        for q in LEGS:                                                                   # degrees
            m2 = [p_ * (2.0 if k == q - 1 else 1.0) for k, p_ in enumerate(mom)]
            v2, x2 = vals(m2)
            ok &= all(rel(v2[k], 4 * v[k]) < 1e-9 for k in ("T", "Y", "t1", "t2"))
            ok &= rel(x2[4] / x[4], (2.0 if q < 5 else 1.0)) < 1e-9 and rel(v2["ch"] / v["ch"], (2.0 if q < 5 else 1.0)) < 1e-9
            ok &= rel(lhs47(m2), 16 * lhs47(mom)) < 1e-8
        vr, _ = vals(mom, a=(2, 1))                                                      # orientation of a
        ok &= rel(vr["Y"], v["Y"]) < 1e-9 and rel(vr["t1"], v["t1"]) < 1e-9 and rel(vr["t2"], v["t2"]) < 1e-9 and rel(vr["T"], -v["T"]) < 1e-9
        vp, _ = vals([np.array([p_[0], -p_[1], -p_[2], -p_[3]]) for p_ in mom])         # parity
        ok &= rel(vp["T"], -v["T"]) < 1e-9 and rel(vp["t1"], v["t1"]) < 1e-9 and rel(vp["t2"], v["t2"]) < 1e-9
        for odd in (1, 6):                                                               # five concyclic directions
            nvec = rng.normal(size=3); nvec /= np.linalg.norm(nvec)
            u1 = np.cross(nvec, rng.normal(size=3)); u1 /= np.linalg.norm(u1); u2 = np.cross(nvec, u1)
            cc = rng.uniform(-0.6, 0.6)
            dirs = [cc * nvec + np.sqrt(1 - cc * cc) * (np.cos(th) * u1 + np.sin(th) * u2) for th in rng.uniform(0, 2 * np.pi, 5)]
            out = rng.normal(size=3); dirs.insert(odd - 1, out / np.linalg.norm(out))
            mom5 = [(-1 if k < 2 else 1) * rng.uniform(0.5, 2.0) * np.array([1.0, *d]) for k, d in enumerate(dirs)]
            P5 = {q: mom5[q - 1] for q in LEGS}
            sc = max(abs(eps_ij(P5, i, j)) for i, j in PAIRS)
            ok &= max(abs(eps_ij(P5, i, odd)) for i in LEGS if i != odd) < 1e-10 * sc
            v5, x5 = vals(mom5)
            big = max(abs(y) for y in x5[:4]) * max(abs(y) for y in x5[5:])
            if odd == 1:
                ok &= abs(v5["t1"]) < 1e-9 * big and abs(v5["t2"]) < 1e-9 * big
            else:
                ok &= abs(v5["t1"]) > 1e-6 * big and rel(v5["t1"], v5["t2"]) < 1e-8
            ok &= abs(v5["Y"]) < 1e-9 * big
    if not ok:
        why.append("the claims about T_M and Y_(M,e) do not hold for the formulas as printed")
    return not why, "; ".join(why)


ok5a, why5a = construction()
check("C9.5a", "Sec. V C builds T_M and Y_(M,e) from their requirements: degree two per momentum (left side of Eq. (47) x16 under "
      "p_q -> 2 p_q), Kallen relation as printed, orientation and parity, eps_iq = 0 and the two terms on five concyclic "
      "directions (vanish for q in a, equal for q in e), 15 pairings, 45 pairs" + (f"  [{why5a}]" if why5a else ""), ok5a)

# C9.6 scaling relations
Th, Yh = TY(B, lambda i, j: abs(z[i] - z[j]) ** 2)
T4 = np.prod([abs(t[q]) ** 4 for q in LEGS])
W = sum(np.prod([abs(sij(*sorted(e))) for e in M]) for M in MATCHINGS)
Wh = sum(np.prod([abs(z[min(e)] - z[max(e)]) ** 2 for e in M]) for M in MATCHINGS)
dev = max(max(rel(Th[M] ** 2, 64 * T[M] ** 2 / T4 ** 2) for M in MATCHINGS),
          max(rel(Yh[k] ** 2, 16 * Y[k] ** 2 / T4 ** 2) for k in Y),
          rel(Wh, W / np.prod([abs(t[q]) ** 2 for q in LEGS])))
check("C9.6", "T-hat^2 = 64 T^2/prod|t|^8, Y-hat^2 = 16 Y^2/prod|t|^8, W-hat = W/prod|t|^2", dev, tol=1e-8)

summary("check_09_relations")
