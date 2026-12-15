"""UCB-D4 / CA-TS on HireRL with asymmetric preferences.

Runs learn2match/adaptive-bandit-hirerl/run_bandit.py with the asymmetric env,
oracle and metrics (asym_bandit.install). Same flags and outputs, plus
cumulative_sides.csv.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", ".."),
           os.path.join(_HERE, ".."),
           os.path.join(_HERE, "..", "adaptive-bandit-hirerl")):
    sys.path.insert(0, _p)

import run_bandit  # noqa: E402
from asym_bandit import install  # noqa: E402

install(run_bandit)

if __name__ == "__main__":
    run_bandit.main()
