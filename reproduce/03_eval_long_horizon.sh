#!/bin/bash
# IPPO and MAPPO at T = 20,000 in the 100x100 market. Nothing is trained: the
# policies trained at T = 800 (02_train_marl.sh, settings 100x100 and
# shrink_100x100) are evaluated on the same 32 markets for 20,000 periods.
#
#   bash reproduce/03_eval_long_horizon.sh [100x100_T20k] [shrink_100x100_T20k]
#
# Writes eval_runs/{ippo,mappo}_asym_<SETTING>/seed<i>/. About 20 minutes per
# policy on a 24 GB GPU, two at a time with GPUS=0,1. --slim_history drops
# three per-period (N, N) arrays from the rollout record, which would not fit
# in memory at this size; the metrics are unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
. reproduce/common.sh
A=learn2match/asym-pref-hirerl
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}

for key in ${@:-100x100_T20k shrink_100x100_T20k}; do
  setting "$key"
  trained=${key%_T20k}        # the T = 800 setting whose policies are evaluated
  for m in ippo mappo; do
    $PY $A/run_asym_multiseed.py \
        --base_run_name ${m}_asym_$trained \
        --ckpt_dir eval_runs/${m}_asym_$trained/checkpoints \
        --eval_root eval_runs/${m}_asym_$key \
        --Nw $N --Nf $N --num_periods $T $MODEL $MARKET \
        --interview_mode capacity_limited \
        --num_eval_envs 32 --eval_seed 0 \
        --skip_train --slim_history --num_train_seeds $SEEDS --gpus $GPUS
    for i in $(seq 0 $((SEEDS - 1))); do
      f=eval_runs/${m}_asym_$key/seed$i/cumulative_regret_welfare.csv
      [ "$(rows "$f")" = "$T" ] && echo "ok       $f" || echo "MISSING  $f"
    done
  done
done
