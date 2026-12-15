"""Train IPPO on HireRL with asymmetric preferences (asym_env.py).

Runs learn2match/examples/train_hirerl_ippo.py with its env class and metric
functions swapped for the asymmetric ones (asym_patch.install_train), so it
takes exactly the same flags and writes the same checkpoint format.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", ".."),          # repo root, for jax_pbt
           os.path.join(_HERE, ".."),                # learn2match, for hirerl
           os.path.join(_HERE, "..", "examples")):   # train / eval scripts
    sys.path.insert(0, _p)

import eval_and_plot  # noqa: E402
import train_hirerl_ippo  # noqa: E402
from asym_patch import install_train  # noqa: E402

install_train(train_hirerl_ippo, eval_and_plot)

if __name__ == "__main__":
    train_hirerl_ippo.main()
