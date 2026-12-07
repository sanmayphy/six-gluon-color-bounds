"""Where trained networks and benchmark outputs live.

By default, trained FASTColor networks are in crosscheck/runs and benchmark outputs in crosscheck/data, the reference
results quoted in Paper I. A separate campaign (e.g. the GPU suite, crosscheck/gpu_suite.py) redirects both with
environment variables, so that it never overwrites the reference results:
  FC_RUNS_ROOT     directory of trained networks          (default crosscheck/runs)
  FC_RESULTS_DIR   directory of benchmark JSON/NPZ output  (default crosscheck/data)
  FC_N_SEEDS       ensemble size used by the ensemble and conformal benchmarks (default 5)
Input data (events.npz, gg_ng/, lhc/, pdf/) always stay in crosscheck/data.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crosscheck" / "data"


def runs_root():
    return Path(os.environ.get("FC_RUNS_ROOT", ROOT / "crosscheck" / "runs"))


def results_dir():
    d = Path(os.environ.get("FC_RESULTS_DIR", DATA))
    d.mkdir(parents=True, exist_ok=True)
    return d
