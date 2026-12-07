"""Compare the exact fast generator with MG5 standalone (g g > g g g g) on the dataset's own events.

(1) |M|^2 and the colour-diagonal sum for all 64 helicities on the first --n events (mg5 driver dump_me);
(2) the 120 colour-flow amplitudes (JAMPs) for all helicities on the first --n-jamp events (driver dump_jamps).
Results go to crosscheck/data/mg5_compare.npz.

Usage: python -m crosscheck.run_mg5 --n 20000 --n-jamp 20
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from amplab.fastgen import amplitudes

P1 = Path(__file__).resolve().parent.parent / "mg5/gg_4g_sa/SubProcesses/P1_gg_gggg"


def write_points(path, moms):
    with open(path, "w") as f:
        f.write(f"{len(moms)}\n")
        for mom in moms:
            for i, p in enumerate(mom):
                q = -p if i < 2 else p  # MG5: incoming momenta with positive energy
                f.write(" ".join(f"{x:.17e}" for x in q) + "\n")


def lab_index(nhel):
    """MG5 NHEL (physical helicities, legs 1,2 incoming) -> lab helicity index (all outgoing, bit 1 = '+')."""
    h = [-nhel[0], -nhel[1]] + list(nhel[2:])
    return sum((1 if hk > 0 else 0) << (5 - k) for k, hk in enumerate(h))


def run_me(moms):
    write_points(P1 / "points_me.txt", moms)
    t0 = time.time()
    subprocess.run(["./dump_me"], cwd=P1, check=True)
    dt = time.time() - t0
    G, nhel, rows = None, {}, []
    for line in open(P1 / "mg5_me.txt"):
        t = line.split()
        if t[0] == "G":
            G = float(t[1])
        elif t[0] == "H":
            nhel[int(t[1]) - 1] = tuple(int(x) for x in t[2:8])
        else:
            rows.append([float(x) for x in t])
    rows = np.array(rows)
    lab = np.array([lab_index(nhel[i]) for i in range(64)])
    me = np.zeros((len(moms), 64))
    diag = np.zeros((len(moms), 64))
    me[:, lab] = rows[:, :64]
    diag[:, lab] = rows[:, 64:]
    return G, me, diag, dt


def run_jamps(moms):
    write_points(P1 / "points.txt", moms)
    subprocess.run(["./dump_jamps"], cwd=P1, check=True)
    G, jamp, nhel = None, {}, {}
    for line in open(P1 / "mg5_dump.txt"):
        t = line.split()
        if t[0] == "G":
            G = float(t[1])
        elif t[0] == "M":
            nhel[int(t[2]) - 1] = tuple(int(x) for x in t[3:9])
        elif t[0] == "J":
            key = (int(t[1]) - 1, int(t[2]) - 1)
            jamp.setdefault(key, np.zeros(120, complex))[int(t[3]) - 1] = complex(float(t[4]), float(t[5]))
    J = np.zeros((len(moms), 64, 120), complex)
    for (p, ih), v in jamp.items():
        J[p, lab_index(nhel[ih])] = v
    return G, J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--n-jamp", type=int, default=20)
    ap.add_argument("--data", default="crosscheck/data/events.npz")
    args = ap.parse_args()
    d = np.load(args.data)
    mom = d["mom"][:args.n]
    G, me, diag, dt = run_me(mom)
    print(f"MG5 dump_me: {len(mom)} points x 64 helicities in {dt:.1f} s ({1e3 * dt / len(mom):.2f} ms/point)")
    fc, lcd = d["fc_full"][:args.n], d["lcd_full"][:args.n]
    nz = fc > 1e-12 * fc.max(1, keepdims=True)
    rfc = me[nz] / (G**8 * fc[nz])
    rlc = diag[nz] / (G**8 * lcd[nz])
    print(f"|M|^2_MG5 / (g^8 FC): mean {rfc.mean():.14f}, max |dev| {np.abs(rfc - 1).max():.2e}")
    print(f"LC_MG5 / (g^8 LC_diag): mean {rlc.mean():.14f}, max |dev| {np.abs(rlc - 1).max():.2e}")

    mj = mom[:args.n_jamp]
    Gj, J = run_jamps(mj)
    A = amplitudes(mj)                                    # (p, 64, 120)
    col = 20                                              # a non-vanishing helicity to fix the colour-flow map
    rat = np.abs(J[:, col, :, None]) / np.abs(A[:, col, None, :])
    spread = rat.std(0) / rat.mean(0)
    _, perm = linear_sum_assignment(spread)
    A_m = A[:, :, perm]                                   # orderings matched to JAMP index
    good = np.abs(A_m) > 1e-9 * np.abs(A_m).max(axis=2, keepdims=True)
    ratio = np.where(good, J / np.where(good, A_m, 1), np.nan)
    ref = np.nanmedian(ratio.real, axis=2) + 1j * np.nanmedian(ratio.imag, axis=2)
    phase_dev = np.abs(ratio / ref[..., None] - 1)
    print(f"JAMP -> ordering map bijective: {len(set(perm)) == 120}; |JAMP/A| median {np.nanmedian(np.abs(ratio)):.6f} "
          f"vs 8 g^4 = {8 * Gj**4:.6f}; common-phase deviation max {np.nanmax(phase_dev):.2e}")
    np.savez_compressed(Path(args.data).with_name("mg5_compare.npz"), G=G, me=me, diag=diag, dt=dt, n=args.n,
                        jamp=J, amp=A_m, perm=perm, phase_dev=phase_dev)


if __name__ == "__main__":
    main()
