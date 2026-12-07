"""Run every proof_check script in order and print a summary table. Usage: python checks/run_all.py"""

import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
rows, failed = [], False
for script in sorted(HERE.glob("check_*.py")):
    t0 = time.time()
    res = subprocess.run([sys.executable, script.name], cwd=HERE, capture_output=True, text=True)
    lines = res.stdout.strip().splitlines()
    n_pass = sum(" PASS " in l for l in lines)
    n_fail = sum(" FAIL " in l for l in lines)
    failed |= res.returncode != 0
    rows.append((script.stem, n_pass, n_fail, time.time() - t0, res.returncode))
    if res.returncode:
        print(res.stdout[-3000:], res.stderr[-3000:])
print(f"{'script':28s} {'pass':>5s} {'fail':>5s} {'time':>7s}")
for name, p, f, t, rc in rows:
    print(f"{name:28s} {p:5d} {f:5d} {t:6.1f}s" + ("  ERROR" if rc else ""))
print(f"total: {sum(r[1] for r in rows)} pass, {sum(r[2] for r in rows)} fail")
sys.exit(1 if failed else 0)
