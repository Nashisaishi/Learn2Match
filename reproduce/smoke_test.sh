#!/bin/bash
# A check that the code runs end to end, on a CPU, in about ten minutes:
#   1. the unit tests of the asymmetric-preference env and of the baselines
#      on it (skip with SKIP_TESTS=1);
#   2. a 5x5 market for 30 periods through every stage: the four baselines,
#      IPPO and MAPPO (two seeds, a few thousand environment steps), the
#      merge, and the figure PDFs.
# The numbers of step 2 mean nothing; the point is that every script runs and
# that all methods are evaluated on the same markets. Output goes to
# eval_runs/_smoke/.
#
#   bash reproduce/smoke_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
. reproduce/common.sh
export JAX_PLATFORMS=${JAX_PLATFORMS:-cpu}
A=learn2match/asym-pref-hirerl
RUNS=eval_runs/_smoke
NO_WANDB="--no_wandb"; NO_WANDB_TRAIN="--no_wandb_train"

if [ "${SKIP_TESTS:-0}" != 1 ]; then
  for t in test_asym_env test_asym_ca_etc test_asym_rr_etc test_asym_bandit test_asym_mappo; do
    echo "=== $t"
    $PY $A/$t.py
  done
fi

N=5; T=30; M=4; key=5x5
rm -rf $RUNS

$PY $A/run_asym_rr_etc.py --Nw $N --Nf $N --horizon $T --num_seeds $M \
    $SIGMOID $MARKET --unified_seeds --seed 0 --gauge committed $NO_WANDB \
    --run_name rr_etc_asym_$key --out_dir $RUNS/rr_etc_asym_$key
$PY $A/run_asym_ca_etc.py --Nw $N --Nf $N --horizon $T --num_seeds $M \
    $SIGMOID $MARKET --unified_seeds --seed 0 $NO_WANDB --gs_search \
    --run_name ca_etc_asym_$key --out_dir $RUNS/ca_etc_asym_$key
$PY $A/run_asym_ca_etc.py --Nw $N --Nf $N --horizon $T --num_seeds $M \
    $SIGMOID $MARKET --unified_seeds --seed 0 $NO_WANDB \
    --run_name ca_etc_central_asym_$key --out_dir $RUNS/ca_etc_central_asym_$key
for algo in ucb_d4 ca_ts; do
  tag=$([ $algo = ucb_d4 ] && echo ucbd4 || echo cats)
  $PY $A/run_asym_bandit.py --algo $algo --occupancy strict \
      --Nw $N --Nf $N --num_periods $T $SIGMOID $MARKET \
      --interview_mode capacity_limited \
      --num_seeds $M --seed 0 --unified_seeds --out_dir $RUNS/${tag}_asym_$key
done

TINY="--Nw $N --Nf $N --num_periods $T $SIGMOID $MARKET \
    --interview_mode capacity_limited --use_rnn \
    --total_env_steps 2048 --num_envs 8 --metric_log_every_env_steps 1024 \
    --num_eval_episodes 2 --num_eval_periods $T --num_eval_envs $M --eval_seed 0 \
    --num_train_seeds 2 --gpus 0 $NO_WANDB_TRAIN"
$PY $A/run_asym_multiseed.py --train_script $A/train_asym_ippo.py \
    --base_run_name smoke_ippo_asym_$key --eval_root $RUNS/ippo_asym_$key \
    --ckpt_dir $RUNS/ippo_asym_$key/checkpoints $TINY --entropy_coef 0.05
$PY $A/run_asym_multiseed.py --train_script $A/train_asym_mappo.py \
    --base_run_name smoke_mappo_asym_$key --eval_root $RUNS/mappo_asym_$key \
    --ckpt_dir $RUNS/mappo_asym_$key/checkpoints $TINY --entropy_coef 0.01 \
    --save_all_checkpoints --save_best_ckpt

merge $key 2 ca_etc         $RUNS/figures/$key                $RUNS
merge $key 2 ca_etc_central $RUNS/figures_central_ca_etc/$key $RUNS

echo
echo "summary at t = $T (two_v_per_period must be the same in every row):"
cat $RUNS/figures/$key/summary_final.csv
ls $RUNS/figures/$key/${key}_grid.pdf $RUNS/figures_central_ca_etc/$key/${key}_grid.pdf
echo "smoke test finished"
