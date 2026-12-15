#!/bin/bash
# Figures and tables from the run folders in eval_runs/. Seconds to a few
# minutes on a CPU.
#
#   bash reproduce/04_figures.sh [SETTING ...]      default: everything
#
# Writes
#   eval_runs/figures/<SETTING>/                 CA-ETC with the decentralized
#                                                search (main text, Appendix A)
#   eval_runs/figures_central_ca_etc/<SETTING>/  CA-ETC with the centrally
#                                                computed matching (Appendix C)
# each with the per-panel CSVs and PDFs, <SETTING>_grid.pdf and
# summary_final.csv. With no arguments it also writes
#   eval_runs/figures/rr_etc_100x100_T60k/       RR-ETC at T = 60,000
#   eval_runs/figures/learning_curves/           IPPO / MAPPO learning curves
#   eval_runs/figures/final_regret_tests.txt     the significance tests of the
#                                                final-regret tables
#
# In every summary_final.csv the column two_v_per_period must hold the same
# value in all rows: 89.62 at 20x20 and 471.59-471.61 at 100x100. It is the
# welfare of the worker-optimal stable matching per period, so equal values
# mean that all methods ran on the same markets. (UCB-D4 and CA-TS at
# T = 20,000 may read up to 0.57 lower, because --friction_every 25 records
# no regret in periods 1-24.)
set -euo pipefail
cd "$(dirname "$0")/.."
. reproduce/common.sh

for key in ${@:-$ALL_SETTINGS}; do
  setting "$key"
  merge $key $SEEDS ca_etc         eval_runs/figures/$key
  merge $key $SEEDS ca_etc_central eval_runs/figures_central_ca_etc/$key
done

if [ $# -eq 0 ]; then
  # RR-ETC alone at T = 60,000. Prints the first period with a committed match.
  $PY graphs/make_gt_pdfs.py --baseline_dir eval_runs/rr_etc_asym_100x100_T60k \
      --baseline rretc --out_dir eval_runs/figures/rr_etc_100x100_T60k \
      --grid_pdf rr_etc_100x100_T60k_grid.pdf

  # Learning curves, from the *_learning_curve.npz files the trainers wrote.
  $PY graphs/make_learning_curve_grids.py --out_dir eval_runs/figures/learning_curves

  # Final-regret tables: seed-level t-tests with the Holm correction.
  $PY graphs/final_regret_sig_tests.py --fig_root eval_runs/figures \
      --out_json eval_runs/figures/final_regret_tests.json \
      | tee eval_runs/figures/final_regret_tests.txt
fi
