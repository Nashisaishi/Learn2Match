#!/bin/bash
# The four bandit baselines in the seven settings, plus RR-ETC at T = 60,000.
# No training. Every run uses the 32 evaluation markets of seed 0.
#
#   bash reproduce/01_baselines.sh [SETTING ...]
#
# SETTING is one of
#   nonoise_20x20 20x20 shrink_20x20 100x100 shrink_100x100
#   100x100_T20k shrink_100x100_T20k rr_etc_T60k
# and the default is all of them. Each run writes eval_runs/<method>_asym_<SETTING>/.
#
# CA-ETC runs twice: with the decentralized search (--gs_search, the version
# in the main text) into ca_etc_asym_*, and with the centrally computed
# matching (the variant in the appendix) into ca_etc_central_asym_*.
#
# The runs at T = 600 and T = 800 take minutes on a CPU. The runs at
# T >= 20,000 are much faster on a GPU (about half an hour each; RR-ETC at
# T = 60,000 about an hour). JAX picks the device; set JAX_PLATFORMS=cpu or
# CUDA_VISIBLE_DEVICES to choose.
set -euo pipefail
cd "$(dirname "$0")/.."
. reproduce/common.sh
A=learn2match/asym-pref-hirerl

for key in ${@:-$ALL_SETTINGS rr_etc_T60k}; do
  if [ "$key" = rr_etc_T60k ]; then
    # RR-ETC alone, long enough for it to start committing.
    $PY $A/run_asym_rr_etc.py --Nw 100 --Nf 100 --horizon 60000 --num_seeds 32 \
        $SIGMOID $MARKET --unified_seeds --seed 0 --gauge committed \
        --eps_w 1.3 --eps_f 1.3 $NO_WANDB \
        --run_name rr_etc_asym_100x100_T60k --out_dir eval_runs/rr_etc_asym_100x100_T60k
    continue
  fi
  setting "$key"

  # RR-ETC. Exact ranking rule at T = 600 / 800, tolerance 1.3 at T = 20,000.
  EPS=""; [ "$T" -ge 20000 ] && EPS="--eps_w 1.3 --eps_f 1.3"
  $PY $A/run_asym_rr_etc.py --Nw $N --Nf $N --horizon $T --num_seeds 32 \
      $MODEL $MARKET --unified_seeds --seed 0 --gauge committed $EPS $NO_WANDB \
      --run_name rr_etc_asym_$key --out_dir eval_runs/rr_etc_asym_$key

  # CA-ETC, decentralized search (main text) and centrally computed matching.
  # Do not add --no_plots: it also suppresses the CSVs.
  $PY $A/run_asym_ca_etc.py --Nw $N --Nf $N --horizon $T --num_seeds 32 \
      $MODEL $MARKET --unified_seeds --seed 0 $NO_WANDB --gs_search \
      --run_name ca_etc_asym_$key --out_dir eval_runs/ca_etc_asym_$key
  $PY $A/run_asym_ca_etc.py --Nw $N --Nf $N --horizon $T --num_seeds 32 \
      $MODEL $MARKET --unified_seeds --seed 0 $NO_WANDB \
      --run_name ca_etc_central_asym_$key --out_dir eval_runs/ca_etc_central_asym_$key

  # UCB-D4 and CA-TS. At T = 20,000 regret, friction and execution loss are
  # computed every 25th period and held in between (--friction_every 25), as
  # in the paper's runs; social welfare is exact in every period.
  EVERY=""; [ "$T" -ge 20000 ] && EVERY="--friction_every 25"
  for algo in ucb_d4 ca_ts; do
    tag=$([ $algo = ucb_d4 ] && echo ucbd4 || echo cats)
    $PY $A/run_asym_bandit.py --algo $algo --occupancy strict \
        --Nw $N --Nf $N --num_periods $T $MODEL $MARKET \
        --interview_mode capacity_limited $EVERY \
        --num_seeds 32 --seed 0 --unified_seeds \
        --out_dir eval_runs/${tag}_asym_$key
  done
done

# Every run must have written one row per period.
for d in eval_runs/*_asym_*; do
  f=$d/cumulative_regret_welfare.csv
  if [ -f "$f" ]; then echo "$(rows "$f") rows  $f"; fi
done
