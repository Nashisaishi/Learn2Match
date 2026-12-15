#!/bin/bash
# Check of the RR-ETC port (Appendix C): RR-ETC against CA-ETC in a 5x5 market
# with a preference-gap floor and shared utilities, T = 150,000, 10 paired
# seeds. Writes the two regret CSVs and PDFs into
# eval_runs/rr_etc_vs_ca_etc_5x5/.
#
#   bash reproduce/05_rr_etc_5x5.sh
set -euo pipefail
cd "$(dirname "$0")/.."
. reproduce/common.sh
OUT=$PWD/eval_runs/rr_etc_vs_ca_etc_5x5
WB="--no-wandb"; [ "${USE_WANDB:-0}" = 1 ] && WB=""

$PY "Decentralized Two-Sided Bandit Learning in Matching Market/rr-etc-hirerl/compare_rr_vs_ca.py" \
    --gap-floor --num-seeds 10 --horizon ${HORIZON:-150000} \
    --sigma-interview 0.6 --sigma-match 0.2 --T0 ${T0:-1500} --gamma 0.25 \
    $WB --outdir "$OUT"
$PY graphs/make_rr_etc_vs_ca_etc_pdfs.py --csv_dir "$OUT"
