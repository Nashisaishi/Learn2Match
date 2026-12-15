# Shared definitions for the scripts in this folder. Sourced, not run.
#
#   PY          python interpreter (default: python)
#   GPUS        GPU ids for IPPO / MAPPO, comma separated (default: 0,1)
#   USE_WANDB   set to 1 to log to Weights & Biases (default: off)
PY=${PY:-python}
GPUS=${GPUS:-0,1}

# The three observation models of the paper.
SIGMOID="--sigma_interview 1 --sigma_match 0.6 --lambda_reveal 1 --revelation_model scaled_noisy"
SHRINK="--sigma_interview 1 --sigma_match 0.6 --lambda_reveal 1 --revelation_model shrinking_noise --sigma_reveal 3.0"
LOWNOISE="--sigma_interview 0.000001 --sigma_match 0 --lambda_reveal 100 --revelation_model scaled_noisy"
# Markets: d = 3, non-negative profiles, no outside option.
MARKET="--d 3 --non_negative_features --outside_option=-1e9"

ALL_SETTINGS="nonoise_20x20 20x20 shrink_20x20 100x100 shrink_100x100 100x100_T20k shrink_100x100_T20k"
TRAINED_SETTINGS="nonoise_20x20 20x20 shrink_20x20 100x100 shrink_100x100"

# setting NAME: sets N (agents per side), T (periods), MODEL (observation
# flags) and SEEDS (IPPO / MAPPO training seeds).
setting () {
  case $1 in
    nonoise_20x20)        N=20;  T=600;   SEEDS=6; MODEL=$LOWNOISE ;;
    20x20)                N=20;  T=600;   SEEDS=6; MODEL=$SIGMOID ;;
    shrink_20x20)         N=20;  T=600;   SEEDS=6; MODEL=$SHRINK ;;
    100x100)              N=100; T=800;   SEEDS=5; MODEL=$SIGMOID ;;
    shrink_100x100)       N=100; T=800;   SEEDS=5; MODEL=$SHRINK ;;
    100x100_T20k)         N=100; T=20000; SEEDS=5; MODEL=$SIGMOID ;;
    shrink_100x100_T20k)  N=100; T=20000; SEEDS=5; MODEL=$SHRINK ;;
    *) echo "unknown setting: $1" >&2; return 2 ;;
  esac
}

if [ "${USE_WANDB:-0}" = 1 ]; then
  NO_WANDB=""; NO_WANDB_TRAIN=""
else
  NO_WANDB="--no_wandb"; NO_WANDB_TRAIN="--no_wandb_train"
fi

# rows FILE: number of data rows of a CSV (0 if it does not exist).
rows () { [ -f "$1" ] && echo $(( $(wc -l < "$1") - 1 )) || echo 0; }

# merge KEY SEEDS CA_ETC_PREFIX OUT_DIR [RUNS_DIR]
# Builds one comparison figure from the run folders of one setting:
#   plot_multiseed_ci.py     per-period CSVs of all six methods (IPPO / MAPPO
#                            with 95% t-intervals across training seeds)
#   compile_asym_summary.py  summary_final.csv, the values at t = T
#   make_gt_pdfs.py          one PDF per panel and <KEY>_grid.pdf, the figure
#                            as it appears in the paper
# CA_ETC_PREFIX is ca_etc (decentralized search) or ca_etc_central.
merge () {
  local key=$1 seeds=$2 caetc=$3 out=$4 runs=${5:-eval_runs}
  $PY learn2match/examples/plot_multiseed_ci.py \
      --ppo_eval_root $runs/ippo_asym_$key --num_seeds $seeds \
      --mappo_eval_root $runs/mappo_asym_$key --mappo_num_seeds $seeds \
      --ppo_label IPPO --mappo_label MAPPO \
      --ca_etc_dir $runs/${caetc}_asym_$key --rr_etc_dir $runs/rr_etc_asym_$key \
      --ucbd4_dir $runs/ucbd4_asym_$key --cats_dir $runs/cats_asym_$key \
      --gauge committed --no_wandb --out_dir $out
  $PY learn2match/asym-pref-hirerl/compile_asym_summary.py \
      --marl "IPPO=$runs/ippo_asym_$key:$seeds" --marl "MAPPO=$runs/mappo_asym_$key:$seeds" \
      --baseline "CA-TS=$runs/cats_asym_$key" --baseline "UCB-D4=$runs/ucbd4_asym_$key" \
      --baseline "CA-ETC=$runs/${caetc}_asym_$key" --baseline "RR-ETC=$runs/rr_etc_asym_$key" \
      --out_dir $out
  $PY graphs/make_gt_pdfs.py --csv_dir $out --mappo_label MAPPO --legend_outside --per_period_window 25
  $PY graphs/make_gt_pdfs.py --csv_dir $out --mappo_label MAPPO --grid_pdf ${key}_grid.pdf --grid_only
}
