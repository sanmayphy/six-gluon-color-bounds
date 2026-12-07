"""Mangano-Parke (Phys. Rept. 200 (1991), eq. D.25) vs Prop. 13.1 at n = 6.

D.25: sum_col |M6|^2 = N^4 (N^2-1) sum_s [ |m_s|^2 + (2/N^2) m_s^* (m_{s.p1} + m_{s.p2} + m_{s.p3}) ],
p1,p2,p3 = 135264, 153624, 136425. Prop. 13.1 is equivalent to the holomorphic X = sum_s PT_s (PT_{s.p1}+...) = 0.
Prints |X|/L (should be ~1e-16) and r from our colour matrix vs r from D.25 (should agree).

Usage: python -m crosscheck.mangano_parke_d25
"""
import itertools, numpy as np
from amplab.gluon_bg import canonical_orders
from amplab.run_checks import setup
rng = np.random.default_rng(1)
cross = [(0, 2, 4, 1, 5, 3), (0, 4, 2, 5, 1, 3), (0, 2, 5, 3, 1, 4)]   # 135264, 153624, 136425 (0-based slots)
def pt(z, o):
    return 1 / np.prod([z[o[k]] - z[o[(k + 1) % 6]] for k in range(6)])
perms = [(0,) + p for p in itertools.permutations(range(1, 6))]
for trial in range(3):
    z = rng.normal(size=6) + 1j * rng.normal(size=6)
    L = sum(pt(z, s) ** 2 for s in perms)
    X = sum(pt(z, s) * sum(pt(z, tuple(s[i] for i in c)) for c in cross) for s in perms)
    Lh = sum(abs(pt(z, s)) ** 2 for s in perms)
    Xh = sum(np.conj(pt(z, s)) * sum(pt(z, tuple(s[i] for i in c)) for c in cross) for s in perms)
    # full-colour sesquilinear r from our colour matrix, vs D.25 prediction (N=3)
    orders, C = setup(6)
    V = np.array([pt(z, tuple(o)) for o in orders])
    r_ours = (V.conj() @ C @ V).real / (3**6 * (np.abs(V) ** 2).sum())
    r_d25 = (8 / 9) * (Lh + (2 / 9) * Xh.real) / Lh
    print(f"holomorphic X/L = {abs(X / L):.1e}   hermitian: r_ours={r_ours:.12f}  r_D25={r_d25:.12f}  ReX/L={Xh.real / Lh:.4f}")
