"""Part 11: the six-point MHV floor and its equality locus (tag C11.1)."""

import itertools

import numpy as np

from common import RNG, check, summary

ORD = [(0,) + p for p in itertools.permutations(range(1, 6))]
PIS = [(0, 2, 4, 1, 5, 3), (0, 4, 2, 5, 1, 3), (0, 2, 5, 3, 1, 4)]
PAIRS_X = [(s, tuple(s[k] for k in pi)) for s in ORD for pi in PIS]
MATCH = []
for p in itertools.permutations(range(6)):
    M = frozenset(frozenset(p[2 * k:2 * k + 2]) for k in range(3))
    if M not in MATCH:
        MATCH.append(M)
MATCH = [[tuple(sorted(e)) for e in M] for M in MATCH]
PT = lambda o, x: 1 / np.prod([x[o[k]] - x[o[(k + 1) % 6]] for k in range(6)])


def Xh(z):
    return sum(np.conj(PT(a, z)) * PT(b, z) for a, b in PAIRS_X)


def That(z):
    rows = [[1, q.real, q.imag, abs(q) ** 2] for q in z]
    det = lambda e: np.linalg.det(np.array([rows[q] for q in range(6) if q not in e]))
    B = lambda i, j: (-1) ** (i + j + 1) * det((i, j))
    return [B(*M[0]) * B(*M[1]) * B(*M[2]) for M in MATCH]


ok = True
# random and near-concyclic punctures: X_h >= 0 (relative to L)
for _ in range(300):
    z = list(RNG.normal(size=6) + 1j * RNG.normal(size=6))
    L = sum(abs(PT(o, z)) ** 2 for o in ORD)
    x = Xh(z)
    ok &= x.real >= -1e-12 * L and abs(x.imag) <= 1e-10 * L
c0, R = 0.2 + 0.1j, 1.3
for _ in range(100):
    z = [c0 + R * np.exp(1j * t) for t in RNG.uniform(0, 2 * np.pi, 6)]
    z = [q + 1e-3 * complex(*RNG.normal(size=2)) for q in z]
    ok &= Xh(z).real >= -1e-12
# five concyclic: X_h = 0 and all T_M = 0; four concyclic: X_h > 0
for _ in range(20):
    z = [c0 + R * np.exp(1j * t) for t in RNG.uniform(0, 2 * np.pi, 5)] + [complex(*RNG.normal(size=2)) * 2]
    L = sum(abs(PT(o, z)) ** 2 for o in ORD)
    ok &= abs(Xh(z)) < 1e-10 * L and max(map(abs, That(z))) < 1e-10
    z4 = [c0 + R * np.exp(1j * t) for t in RNG.uniform(0, 2 * np.pi, 4)] + [complex(*RNG.normal(size=2)) for _ in range(2)]
    L4 = sum(abs(PT(o, z4)) ** 2 for o in ORD)
    ok &= Xh(z4).real > 1e-12 * L4 and max(map(abs, That(z4))) > 1e-6


# pairing lemma over all set partitions with blocks of size <= 3
def partitions(s):
    if not s:
        yield []
        return
    first, rest = s[0], s[1:]
    for k in range(len(rest) + 1):
        for comb in itertools.combinations(rest, k):
            for p in partitions([x for x in rest if x not in comb]):
                yield [[first, *comb]] + p


count = 0
for P in partitions(list(range(6))):
    if max(map(len, P)) > 3:
        continue
    order = [g for blk in P for g in blk]
    cls = {g: i for i, blk in enumerate(P) for g in blk}
    ok &= all(cls[order[k]] != cls[order[k + 3]] for k in range(3))
    count += 1
check("C11.1", f"X_h >= 0 (random, near-concyclic); X_h = 0 and T_M = 0 for 5 concyclic; X_h > 0 and some T_M != 0 for 4 "
      f"concyclic; pairing lemma on all {count} partitions with classes of size <= 3", ok)

summary("check_11_floor")
