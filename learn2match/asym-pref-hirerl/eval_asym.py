"""Evaluate a checkpoint on HireRL with asymmetric preferences.

Runs learn2match/examples/eval_and_plot.py with the asymmetric env, metrics,
rollout and planner swapped in (asym_patch.install_eval). Same flags and the
same CSVs, plus cumulative_sides.csv with the per-side ground-truth terms.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", ".."),
           os.path.join(_HERE, ".."),
           os.path.join(_HERE, "..", "examples")):
    sys.path.insert(0, _p)

import eval_and_plot  # noqa: E402
from asym_patch import install_eval  # noqa: E402

install_eval(eval_and_plot)

if __name__ == "__main__":
    eval_and_plot.main()
