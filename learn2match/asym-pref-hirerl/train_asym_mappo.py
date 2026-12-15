"""Train MAPPO, with the paper's privileged critic, under asymmetric preferences.

Runs learn2match/mappo-hirerl/train_hirerl_mappo.py with the asymmetric env and
metrics (asym_patch.install_train, as for IPPO) and the critic given both
sides' true values (asym_mappo.install). Same flags and checkpoint format;
eval_asym.py evaluates the checkpoints like IPPO's (actors only).
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", ".."),              # repo root, for jax_pbt
           os.path.join(_HERE, ".."),                    # learn2match, for hirerl
           os.path.join(_HERE, "..", "examples"),        # train / eval scripts
           os.path.join(_HERE, "..", "mappo-hirerl")):   # MAPPO trainer, critic
    sys.path.insert(0, _p)

import eval_and_plot  # noqa: E402
import mappo_trainer  # noqa: E402
import train_hirerl_ippo  # noqa: E402
import train_hirerl_mappo  # noqa: E402
from asym_mappo import install  # noqa: E402
from asym_patch import install_train  # noqa: E402

install_train(train_hirerl_ippo, eval_and_plot)
install(train_hirerl_mappo, mappo_trainer)

if __name__ == "__main__":
    train_hirerl_mappo.main()
