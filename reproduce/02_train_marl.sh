#!/bin/bash
# Train IPPO and MAPPO and evaluate the final policies, in the five settings
# that have their own training runs.
#
#   bash reproduce/02_train_marl.sh [SETTING ...]
#
# SETTING is one of nonoise_20x20 20x20 shrink_20x20 100x100 shrink_100x100
# (default: all five). Six training seeds at 20x20, five at 100x100. Each seed
# is trained on one GPU and then evaluated on the 32 markets of seed 0:
#   eval_runs/{ippo,mappo}_asym_<SETTING>/seed<i>/    evaluation CSVs
#   eval_runs/{ippo,mappo}_asym_<SETTING>/checkpoints/ final policies
#   learn2match/examples/plots/, learn2match/mappo-hirerl/plots/
#                                                     *_learning_curve.npz
#
# We used two 24 GB GPUs (GPUS=0,1; set GPUS=0 for one). On that hardware the
# 20x20 settings take about an hour for IPPO and MAPPO together, and at
# 100x100 IPPO takes about 3.5 hours and MAPPO about 4. At 100x100 the
# trainers are given 0.80 (IPPO) and 0.90 (MAPPO) of the GPU memory; MAPPO
# does not fit in less.
set -euo pipefail
cd "$(dirname "$0")/.."
. reproduce/common.sh
A=learn2match/asym-pref-hirerl
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-./.jax_cache/multiseed}

for key in ${@:-$TRAINED_SETTINGS}; do
  setting "$key"
  if [ "$T" -ge 20000 ]; then echo "$key has no training run; see 03_eval_long_horizon.sh" >&2; exit 2; fi
  COMMON="--Nw $N --Nf $N --num_periods $T $MODEL $MARKET \
      --interview_mode capacity_limited --use_rnn \
      --num_train_seeds $SEEDS --gpus $GPUS --num_eval_envs 32 --eval_seed 0 $NO_WANDB_TRAIN"

  if [ "$N" = 20 ]; then
    $PY $A/run_asym_multiseed.py --train_script $A/train_asym_ippo.py \
        --base_run_name ippo_asym_$key --eval_root eval_runs/ippo_asym_$key \
        --ckpt_dir eval_runs/ippo_asym_$key/checkpoints $COMMON \
        --entropy_coef 0.05 --total_env_steps 600000 --num_envs 128

    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    $PY $A/run_asym_multiseed.py --train_script $A/train_asym_mappo.py \
        --base_run_name mappo_asym_$key --eval_root eval_runs/mappo_asym_$key \
        --ckpt_dir eval_runs/mappo_asym_$key/checkpoints $COMMON \
        --entropy_coef 0.01 --total_env_steps 600000 --num_envs 128 \
        --num_eval_periods $T --save_all_checkpoints --save_best_ckpt
  else
    XLA_PYTHON_CLIENT_MEM_FRACTION=${IPPO_MEM_FRACTION:-0.80} \
    $PY $A/run_asym_multiseed.py --train_script $A/train_asym_ippo.py \
        --base_run_name ippo_asym_$key --eval_root eval_runs/ippo_asym_$key \
        --ckpt_dir eval_runs/ippo_asym_$key/checkpoints $COMMON \
        --entropy_coef 0.05 --total_env_steps 1500000 --num_envs 64 \
        --minibatch_size 16384 --metric_log_every_env_steps 25000 \
        --num_eval_periods $T

    XLA_PYTHON_CLIENT_MEM_FRACTION=${MAPPO_MEM_FRACTION:-0.90} \
    $PY $A/run_asym_multiseed.py --train_script $A/train_asym_mappo.py \
        --base_run_name mappo_asym_$key --eval_root eval_runs/mappo_asym_$key \
        --ckpt_dir eval_runs/mappo_asym_$key/checkpoints $COMMON \
        --entropy_coef 0.05 --total_env_steps 1500000 --num_envs 64 \
        --minibatch_size 160 --metric_log_every_env_steps 25000 \
        --num_eval_periods $T --save_all_checkpoints --save_best_ckpt
  fi

  # The runner reports a failed seed but still exits 0, so count the rows.
  for m in ippo mappo; do
    for i in $(seq 0 $((SEEDS - 1))); do
      f=eval_runs/${m}_asym_$key/seed$i/cumulative_regret_welfare.csv
      [ "$(rows "$f")" = "$T" ] && echo "ok       $f" || echo "MISSING  $f"
    done
  done
done
