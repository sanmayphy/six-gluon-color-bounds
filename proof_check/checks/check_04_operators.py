"""Part 4: dressed PT, bilinear relation, colour-operator relations, dressed insertion (tags C4.x)."""

import itertools
import re

import numpy as np
import sympy as sp

from common import (PAPER_DIR, C_N_matrix, O, PT, RNG, adjoint_generators, angle, apply_colour_op, check, dressed, massless,
                    paper_source, random_punctures, rel, spinors, structure_constants, summary, trace_tensor, un_generators,
                    unconj)

for N, ns in ((2, (3, 4, 5)), (3, (3, 4))):
    T = un_generators(N)
    d = N * N
    f = structure_constants(T)
    TA = adjoint_generators(f)
    for n in ns:
        orders = O(n)
        z, w = random_punctures(n), random_punctures(n)
        Pz = dressed(T, n, {s: PT(s, z) for s in orders})
        Pw = dressed(T, n, {s: PT(s, w) for s in orders})
        C = C_N_matrix(n, N).astype(float)
        vz = np.array([PT(s, z) for s in orders]); vw = np.array([PT(s, w) for s in orders])
        check("C4.2", f"U({N}) n={n}: sum PT(w) C_N PT(z) = (-1)^n <P_n(w), P_n(z)> (w != z)",
              rel(vw @ C @ vz, (-1) ** n * unconj(Pw, Pz)))
        if n == 4 and N == 3:
            # C4.1: the MHV amplitude equals c P_n with spinors from momenta
            mom = massless(2, incoming=2)
            L = [spinors(p) for p in mom]
            tt = np.array([l[0][0] for l in L]); zz = {i + 1: L[i][0][1] / L[i][0][0] for i in range(n)}
            a, b = 1, 3
            ab = lambda i, j: angle(L[i - 1][0], L[j - 1][0])
            A = {s: 1j * ab(a, b) ** 4 / np.prod([ab(s[k], s[(k + 1) % n]) for k in range(n)]) for s in orders}
            M = dressed(T, n, A)
            c = (-1) ** n * 1j * ab(a, b) ** 4 * np.prod(tt ** -2.0)
            check("C4.1", "U(3) n=4: M^MHV = c P_n(z), c = (-1)^n i <ab>^4 prod t^-2",
                  rel(M, c * dressed(T, n, {s: PT(s, zz) for s in orders})))

    # C4.1a: P_3 = i sqrt2 f^{a1 a2 a3} PT_123 ; C4.4a: Jacobi form of colour conservation on f
    z3 = random_punctures(3)
    P3 = dressed(T, 3, {s_: PT(s_, z3) for s_ in O(3)})
    check("C4.1a", f"U({N}): P_3 = i sqrt2 f^(a1 a2 a3) PT_(123)", rel(P3, 1j * np.sqrt(2) * f * PT((1, 2, 3), z3)))
    jac = (np.einsum("cae,ebd->cabd", f, f) + np.einsum("cbe,aed->cabd", f, f) + np.einsum("cde,abe->cabd", f, f))
    check("C4.4a", f"U({N}): sum_e f^(c a1 e) f^(e a2 a3) + f^(c a2 e) f^(a1 e a3) + f^(c a3 e) f^(a1 a2 e) = 0 (Jacobi)",
          np.abs(jac).max())
    # C4.7a: the eight words, one by one
    Xw = RNG.normal(size=(N, N)) + 1j * RNG.normal(size=(N, N))
    S = lambda fn: sum(fn(c) for c in range(d))
    I = np.eye(N)
    dev = 0
    for dd in range(d):
        D = T[dd]
        words = [(S(lambda c: T[c] @ D @ T[c] @ Xw), np.trace(D) * Xw),
                 (S(lambda c: -T[c] @ D @ Xw @ T[c]), -np.trace(D @ Xw) * I),
                 (S(lambda c: -T[c] @ T[c] @ Xw @ D), -N * Xw @ D),
                 (S(lambda c: T[c] @ Xw @ T[c] @ D), np.trace(Xw) * D),
                 (S(lambda c: -D @ T[c] @ Xw @ T[c]), -np.trace(Xw) * D),
                 (S(lambda c: D @ Xw @ T[c] @ T[c]), N * D @ Xw),
                 (S(lambda c: T[c] @ Xw @ D @ T[c]), np.trace(Xw @ D) * I),
                 (S(lambda c: -Xw @ T[c] @ D @ T[c]), -np.trace(D) * Xw)]
        dev = max(dev, max(np.abs(a_ - b_).max() for a_, b_ in words))
        full = S(lambda c: T[c] @ (D @ (T[c] @ Xw - Xw @ T[c]) - (T[c] @ Xw - Xw @ T[c]) @ D)
                 - (D @ (T[c] @ Xw - Xw @ T[c]) - (T[c] @ Xw - Xw @ T[c]) @ D) @ T[c])
        dev = max(dev, np.abs(full - sum(b_ for _, b_ in words)).max())
    check("C4.7a", f"U({N}): each of the eight words of sum_c [T^c,[T^d,[T^c,X]]], all d", dev)

    # C4.3 antisymmetry on random tensors, C4.4 colour conservation on single traces (n = 4)
    n = 4
    X = RNG.normal(size=(d,) * n) + 1j * RNG.normal(size=(d,) * n)
    Y = RNG.normal(size=(d,) * n) + 1j * RNG.normal(size=(d,) * n)
    dev = max(abs(unconj(apply_colour_op(TA, c, k, X), Y) + unconj(X, apply_colour_op(TA, c, k, Y)))
              / abs(unconj(X, Y)) for c in range(d) for k in range(1, n + 1))
    check("C4.3", f"U({N}): <T^c_k X, Y> = -<X, T^c_k Y> (random tensors, all c, k)", dev)
    dev = 0
    for s in O(n):
        ts = trace_tensor(T, s)
        for c in range(d):
            dev = max(dev, np.abs(sum(apply_colour_op(TA, c, k, ts) for k in range(1, n + 1))).max())
    check("C4.4", f"U({N}): sum_k T^c_k t_sigma = 0 (all sigma, c; n = 4)", dev)

    Xm = RNG.normal(size=(N, N)) + 1j * RNG.normal(size=(N, N))
    cas = sum(T[c] @ (T[c] @ Xm - Xm @ T[c]) - (T[c] @ Xm - Xm @ T[c]) @ T[c] for c in range(d))
    check("C4.5", f"U({N}): sum_c [T^c,[T^c,X]] = 2N X - 2 Tr(X) 1", rel(cas, 2 * N * Xm - 2 * np.trace(Xm) * np.eye(N)))
    P0 = np.zeros((d, d)); P0[0, 0] = 1
    check("C4.6", f"U({N}): sum_c T^c T^c = 2N (1 - P_0) in index space",
          rel(np.einsum("cbe,cef->bf", TA, TA), 2 * N * (np.eye(d) - P0)))
    adv = lambda c, Z: T[c] @ Z - Z @ T[c]
    dev = max(rel(sum(adv(c, adv(dd, adv(c, Xm))) for c in range(d)), N * adv(dd, Xm)) for dd in range(1, d))
    dev2 = max(rel(np.einsum("cbe,ef,cfg->bg", TA, TA[dd], TA), N * TA[dd]) for dd in range(1, d))
    check("C4.7", f"U({N}): sum_c [T^c,[T^d,[T^c,X]]] = N [T^d,X] and sum_c T^c T^d T^c = N T^d", max(dev, dev2))

    # C4.8 dressed insertion, every p; C4.9 U(1) components
    for m in ((3, 4, 5) if N == 2 else (3, 4)):
        x = random_punctures(m)
        Pm = dressed(T, m, {s: PT(s, x) for s in O(m)})
        dev = dev9 = 0
        for p in range(1, m + 1):
            others = [k for k in range(1, m + 1) if k != p]
            xh = {k + 1: x[others[k]] for k in range(m - 1)}          # relabel the m-1 others as 1..m-1
            Pp = dressed(T, m - 1, {s: PT(s, xh) for s in O(m - 1)})
            rhs = 0
            for jj, j in enumerate(others, start=1):
                term = np.stack([apply_colour_op(TA, c, jj, Pp) for c in range(d)], axis=-1)   # new axis = a_p
                rhs = rhs + term / (x[j] - x[p])
            rhs = np.moveaxis(rhs, -1, p - 1)           # put a_p at its leg position
            dev = max(dev, rel(rhs, Pm))
            idx = [slice(None)] * m; idx[p - 1] = 0
            dev9 = max(dev9, np.abs(Pm[tuple(idx)]).max() / np.abs(Pm).max())
        check("C4.8", f"U({N}) m={m}: P_m = sum_j T^(a_p)_j/(x_j - x_p) P_(m-1), every p", dev)
        check("C4.9", f"U({N}) m={m}: P_0^(p) P_m = 0 (a_p = 0 components vanish), every p", dev9)

# C4.8a: m = 3 example in closed form; C4.8b: collected coefficient = -T^(a_p)_j t_sigma'
T = un_generators(3); d = 9; f = structure_constants(T); TA = adjoint_generators(f)
x3 = random_punctures(3)
x12, x13, x23 = x3[1] - x3[2], x3[1] - x3[3], x3[2] - x3[3]
P3 = dressed(T, 3, {s_: PT(s_, x3) for s_ in O(3)})
check("C4.8a", "U(3) m=3: P_3 = -i sqrt2 f/(x12 x13 x23), and T^(a3)_1 delta = -i sqrt2 f, T^(a3)_2 delta = +i sqrt2 f",
      max(rel(P3, -1j * np.sqrt(2) * f / (x12 * x13 * x23)),
          rel(np.einsum("cae->aec", TA), -1j * np.sqrt(2) * f), rel(np.einsum("cbe->ebc", TA), 1j * np.sqrt(2) * f)))
dev = 0
m, pl = 4, 4
for sgp in O(m - 1):
    tsp = trace_tensor(T, sgp)
    for pos, j in enumerate(sgp):
        k = sgp[(pos + 1) % (m - 1)]
        before = list(sgp); before.insert(pos, pl)            # (.., i, p, j, k, ..)
        after = list(sgp); after.insert(pos + 1, pl)          # (.., i, j, p, k, ..)
        lhs = trace_tensor(T, tuple(before)) - trace_tensor(T, tuple(after))
        op = np.stack([apply_colour_op(TA, c, j, tsp) for c in range(d)], axis=-1)
        dev = max(dev, rel(lhs, -op))
check("C4.8b", "U(3) m=4: t(..i p j k..) - t(..i j p k..) = Tr(..[T^ap,T^aj]..) = -T^(a_p)_j t_sigma', all sigma', j", dev)

# C4.8c: the displays of the step-by-step proofs of Paper I's Eq. (28) (App. J; App. C until 1 Dec 2026) and the Supplement's Eq. (S4)
# (since 14 Nov 2026; the two print the same five displays), every p
from common import canonical
ok_bij = True
for mm in range(3, 8):                                       # (sigma', j) -> sigma is a bijection onto O_m
    for p in range(1, mm + 1):
        others = [k for k in range(1, mm + 1) if k != p]
        made = []
        for rest in itertools.permutations(others[1:]):
            sgp = (others[0],) + rest
            for pos in range(mm - 1):
                s_ = list(sgp); s_.insert(pos, p)            # p immediately before j = sgp[pos]
                made.append(canonical(tuple(s_)))
        ok_bij &= len(made) == len(set(made)) and sorted(made) == sorted(O(mm))
dev = 0.0
for N, ms in ((2, (3, 4, 5)), (3, (3, 4))):
    T = un_generators(N); d = N * N; f = structure_constants(T); TA = adjoint_generators(f)
    comm = np.einsum("aij,bjk->abik", T, T) - np.einsum("bij,ajk->abik", T, T)        # [T^a, T^b]
    dev = max(dev, rel(comm, 1j * np.sqrt(2) * np.einsum("abe,eik->abik", f, T)),     # = i sqrt2 f^abe T^e
              rel(comm, -np.einsum("abe,eik->abik", TA, T)))                           # = -(T^a)_be T^e
    for m in ms:
        x = random_punctures(m)
        Pm = dressed(T, m, {s_: PT(s_, x) for s_ in O(m)})
        for p in range(1, m + 1):
            others = [k for k in range(1, m + 1) if k != p]
            relabel = {l: k + 1 for k, l in enumerate(others)}
            e = {j: 1 / (x[p] - x[j]) for j in others}                                 # e_j(x_p)
            sorted_sum = collected = 0
            for rest in itertools.permutations(others[1:]):
                sgp = (others[0],) + rest
                w = PT(sgp, x)                                                          # PT_sigma'(x-hat)
                tsp = trace_tensor(T, tuple(relabel[l] for l in sgp))                  # t_sigma', m-1 indices
                for pos, j in enumerate(sgp):
                    i = sgp[pos - 1]
                    before = list(sgp); before.insert(pos, p)                          # (.., i, p, j, k, ..)
                    after = list(sgp); after.insert(pos + 1, p)                        # (.., i, j, p, k, ..)
                    tb, ta = trace_tensor(T, tuple(before)), trace_tensor(T, tuple(after))
                    sorted_sum = sorted_sum + w * (e[j] - e[i]) * tb
                    collected = collected + w * e[j] * (tb - ta)
                    op = np.stack([apply_colour_op(TA, c, relabel[j], tsp) for c in range(d)], axis=-1)
                    dev = max(dev, rel(tb - ta, -np.moveaxis(op, -1, p - 1)))
            dev = max(dev, rel(sorted_sum, Pm), rel(collected, Pm))
check("C4.8c", "proofs of P-I Eq. (28) / Eq. (S4): (sigma', j) -> sigma bijective (m = 3..7); sorted and collected sums = P_m; "
      "[T^a,T^b] = i sqrt2 f^abe T^e = -(T^a)_be T^e; t(..p j..) - t(..j p..) = -T^(a_p)_j t_sigma' "
      "(U(2) m = 3..5, U(3) m = 3, 4, every p)", dev if ok_bij else 1.0)

tp, tj, zp, zj = sp.symbols("t_p t_j z_p z_j")
xi = (0, 1)
ang = lambda l1, l2: l1[0] * l2[1] - l1[1] * l2[0]
lp, lj = (tp, tp * zp), (tj, tj * zj)
check("C4.10", "<xi j>/(<xi p><p j>) = t_p^-2/(z_j - z_p) for xi = (0,1) (SymPy)",
      sp.simplify(ang(xi, lj) / (ang(xi, lp) * ang(lp, lj)) - tp ** -2 / (zj - zp)) == 0)

# C4.10a: the Ward identity of the current. Moving the reference spinor changes every eikonal factor by the same amount
# (Schouten), so the current changes by a multiple of the colour charge sum_j T_j, which annihilates P_{m-1}(x-hat).
x1, x2, y1, y2 = sp.symbols("xi_1 xi_2 eta_1 eta_2")
kap = lambda r: ang(r, lj) / (ang(r, lp) * ang(lp, lj))
schouten = sp.simplify(kap((x1, x2)) - kap((y1, y2)) + ang((x1, x2), (y1, y2)) / (ang((x1, x2), lp) * ang((y1, y2), lp))) == 0
dev, control = 0.0, np.inf
for N, ms in ((2, (3, 4, 5)), (3, (3, 4))):
    T = un_generators(N); d = N * N; f = structure_constants(T); TA = adjoint_generators(f)
    for m in ms:
        x = random_punctures(m)
        t = {i: RNG.normal() + 1j * RNG.normal() for i in range(1, m + 1)}
        lam = {i: np.array([t[i], t[i] * x[i]]) for i in range(1, m + 1)}                   # lambda_i = t_i (1, z_i)
        Pm = dressed(T, m, {s_: PT(s_, x) for s_ in O(m)})
        for p in range(1, m + 1):
            others = [k for k in range(1, m + 1) if k != p]
            relabel = {l: k + 1 for k, l in enumerate(others)}
            Phat = sum(PT((others[0],) + rest, x) * trace_tensor(T, tuple(relabel[l] for l in (others[0],) + rest))
                       for rest in itertools.permutations(others[1:]))                     # P_{m-1}(x-hat)
            charge = lambda Y, j: np.moveaxis(np.stack([apply_colour_op(TA, c, relabel[j], Y) for c in range(d)], axis=-1), -1, p - 1)
            current = lambda Y, ref: sum(ang(ref, lam[j]) / (ang(ref, lam[p]) * ang(lam[p], lam[j])) * charge(Y, j) for j in others)
            dev = max(dev, np.abs(sum(charge(Phat, j) for j in others)).max() / np.abs(Phat).max())   # sum_j T^c_j P = 0
            refs = [np.array([0.0, 1.0])] + [RNG.normal(size=2) + 1j * RNG.normal(size=2) for _ in range(3)]
            for ref in refs:
                dev = max(dev, rel(current(Phat, ref), t[p] ** -2 * Pm))
            X = RNG.normal(size=Phat.shape) + 1j * RNG.normal(size=Phat.shape)                     # not a colour singlet
            control = min(control, rel(current(X, refs[1]), current(X, refs[2])))
check("C4.10a", "Ward identity of the current: <xi j>/(<xi p><pj>) - <eta j>/(<eta p><pj>) = -<xi eta>/(<xi p><eta p>) for all j "
      "(SymPy); sum_j T^c_j P_(m-1) = 0 and current(xi) P_(m-1) = t_p^-2 P_m for xi = (0,1) and three random xi "
      "(U(2) m = 3..5, U(3) m = 3, 4, every p); on a non-singlet the current depends on xi",
      dev if schouten and control > 1e-3 else 1.0)

# C4.10b: the question of Paper I's introduction (since 5 Dec 2026, sixth round: the Slavnov-Taylor identities; fifth round: the
# Ward-Takahashi identity; until then gauge invariance), its place before the Kac-Moody sentence, and the two references as INSPIRE
# gives them (page ranges with a hyphen, as everywhere in Paper I)
src = paper_source()
intro = re.sub(r"\s+", " ", (PAPER_DIR / "sections" / "01_intro.tex").read_text())
question = ("In this paper we ask a more basic question: which values can $r$ take, and which of them are fixed exactly by the "
            "Slavnov-Taylor identities~\\cite{Taylor:1971ff,Slavnov:1972fg}, by the Kleiss-Kuijf (KK)~\\cite{Kleiss:1988ne} and "
            "Bern-Carrasco-Johansson (BCJ)~\\cite{Bern:2008qj} relations, or by the Parke-Taylor form of MHV "
            "amplitudes~\\cite{Parke:1986gb}?")
kac = ("Both identities rest on an exact color-dressed eikonal insertion, which is the Ward identity of a Kac-Moody current "
       "algebra on the celestial sphere~\\cite{Nair:1988bq}.")   # "insertion", as in Sec. IV A (since 7 Dec 2026)
bib = (PAPER_DIR / "references.bib").read_text()
want = {"Taylor:1971ff": {"author": "Taylor, J. C.", "title": "Ward Identities and Charge Renormalization of the Yang-Mills Field",
                          "doi": "10.1016/0550-3213(71)90297-5", "journal": "Nucl. Phys. B", "volume": "33", "pages": "436-444",
                          "year": "1971"},
        "Slavnov:1972fg": {"author": "Slavnov, A. A.", "title": "Ward Identities in Gauge Theories", "doi": "10.1007/BF01090719",
                           "journal": "Theor. Math. Phys.", "volume": "10", "pages": "99-107", "year": "1972"}}
def bib_record(key):
    i = bib.find("@article{" + key + ",")
    return dict(re.findall(r'(\w+) = "\{?(.*?)\}?"', bib[i:bib.find("\n}\n", i)])) if i >= 0 else {}
cited = []
for mc in re.finditer(r"\\cite[tp]?\*?(?:\[[^\]]*\])?\{([^}]*)\}", src):
    cited += [k.strip() for k in mc.group(1).split(",") if k.strip() not in cited]
order_ok = re.findall(r"^@\w+\{([^,]+),", bib, re.M) == cited
q_cite = src.find("\\cite{Taylor:1971ff,Slavnov:1972fg}")                         # first cited in the question, one after the other
first_here = (q_cite >= 0 and src.find("Taylor:1971ff") == q_cite + 6 and src.find("Slavnov:1972fg") == q_cite + 6 + len("Taylor:1971ff,")
              and cited.index("Slavnov:1972fg") == cited.index("Taylor:1971ff") + 1)
check("C4.10b", "P-I Sec. I asks which values of r the Slavnov-Taylor identities fix [Taylor 1971, Slavnov 1972], before the "
      "Kac-Moody sentence; no 'gauge invariance' in Sec. I; both references as on INSPIRE, cited first there, bib in citation order",
      0 <= intro.find(question) < intro.find(kac) and re.sub(r"\s+", " ", src).count(question) == 1
      and "gauge invariance" not in intro and all(bib_record(k) == v for k, v in want.items()) and order_ok and first_here)

summary("check_04_operators")
