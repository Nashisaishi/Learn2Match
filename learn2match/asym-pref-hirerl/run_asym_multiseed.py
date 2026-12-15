"""run_multiseed.py for the asymmetric-preference env.

Identical to learn2match/examples/run_multiseed.py except that its eval stage
runs eval_asym.py instead of eval_and_plot.py. Pass
--train_script learn2match/asym-pref-hirerl/train_asym_ippo.py for training.
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "examples"))

import run_multiseed  # noqa: E402

run_multiseed._EVAL_SCRIPT = _HERE / "eval_asym.py"

if __name__ == "__main__":
    run_multiseed.main()
