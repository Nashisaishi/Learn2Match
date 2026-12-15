"""RR-ETC on HireRL with asymmetric preferences.

Runs "Decentralized Two-Sided Bandit Learning in Matching Market/rr-etc-hirerl/
plot_batched_rr_etc_baseline.py" with the asymmetric env, samples, oracle and
metrics (asym_rr_etc.install). Same flags and outputs, plus
cumulative_sides.csv.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", ".."),
           os.path.join(_HERE, ".."),
           os.path.join(_HERE, "..", "..",
                        "Decentralized Two-Sided Bandit Learning in Matching Market",
                        "rr-etc-hirerl")):
    sys.path.insert(0, _p)

import plot_batched_rr_etc_baseline  # noqa: E402
from asym_rr_etc import install  # noqa: E402

install(plot_batched_rr_etc_baseline)

if __name__ == "__main__":
    plot_batched_rr_etc_baseline.main()
