"""Final-period table for one comparison on the asymmetric-preference env.

One row per method at the last period, committed gauge, every method on the
same 32 eval markets:

  regret               cumulative ground-truth regret, mean of the two sides
  regret_w, regret_f   the worker side and the firm side
  friction, execution  its two parts (side means): regret = friction + execution
  sw_true, sw_frac     ground-truth welfare (both sides) and its share of the
                       DA reference welfare
  two_v_per_period     DA reference welfare per period, the market-pairing
                       check: every row must print the same value

MARL rows are means over train seeds, each seed itself a mean over the 32
markets, with the std over seeds and the per-seed regrets. Baseline rows are
one run over the same 32 markets.

    python learn2match/asym-pref-hirerl/compile_asym_summary.py \
        --marl "IPPO=eval_runs/ippo_asym_20x20:6" \
        --marl "MAPPO=eval_runs/mappo_asym_20x20:6" \
        --baseline "CA-TS=eval_runs/cats_asym_20x20" \
        --out_dir eval_runs/figures/20x20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# (key, csv file, MARL column, baseline column). The MARL runs record only the
# committed gauge, under the unsuffixed names; the baselines record both
# gauges, and their cumulative_sides.csv is committed throughout.
COLUMNS = [
    ("regret", "cumulative_regret_welfare.csv",
     "cum_regret_true_mean", "cum_regret_true_committed_mean"),
    ("regret_w", "cumulative_sides.csv",
     "cum_regret_true_w_mean", "cum_regret_true_w_mean"),
    ("regret_f", "cumulative_sides.csv",
     "cum_regret_true_f_mean", "cum_regret_true_f_mean"),
    ("friction", "cumulative_friction.csv",
     "cum_friction_loss_mean", "cum_friction_loss_mean"),
    ("execution", "cumulative_regret_welfare.csv",
     "cum_execution_loss_mean", "cum_execution_loss_committed_mean"),
    ("sw_true", "cumulative_regret_welfare.csv",
     "cum_social_welfare_true_mean", "cum_social_welfare_true_committed_mean"),
]


def final_values(d: Path, marl: bool) -> dict:
    """Last-period value of every COLUMNS key in one eval dir, plus T."""
    last = {csv: pd.read_csv(d / csv).iloc[-1] for _, csv, _, _ in COLUMNS}
    out = {key: float(last[csv][marl_col if marl else base_col])
           for key, csv, marl_col, base_col in COLUMNS}
    out["T"] = int(last["cumulative_regret_welfare.csv"]["t"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--marl", action="append", default=[],
                        help='"LABEL=ROOT:N", repeatable: ROOT/seed{i}/, i < N.')
    parser.add_argument("--baseline", action="append", default=[],
                        help='"LABEL=DIR", repeatable: a flat ETC or bandit output dir.')
    parser.add_argument("--out_dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for spec in args.marl:
        label, rest = spec.split("=", 1)
        root, n = rest.rsplit(":", 1)
        seeds = pd.DataFrame([final_values(Path(root) / f"seed{i}", marl=True)
                              for i in range(int(n))])
        row = {"method": label, "kind": "marl", "seeds": len(seeds)}
        row.update(seeds.mean().to_dict())
        row["T"] = int(seeds["T"].iloc[0])
        row["regret_std"] = float(seeds["regret"].std(ddof=1))
        row["regret_per_seed"] = " / ".join(f"{v:,.0f}" for v in seeds["regret"])
        row["source"] = root
        rows.append(row)
    for spec in args.baseline:
        label, d = spec.split("=", 1)
        rows.append({"method": label, "kind": "baseline", "seeds": 0,
                     **final_values(Path(d), marl=False), "source": d})

    summary = pd.DataFrame(rows)
    da_ref = summary["sw_true"] + 2 * summary["regret"]
    summary["sw_frac"] = summary["sw_true"] / da_ref
    summary["two_v_per_period"] = da_ref / summary["T"]
    summary = summary[["method", "kind", "seeds", "T", "regret", "regret_std",
                       "regret_per_seed", "regret_w", "regret_f", "friction",
                       "execution", "sw_true", "sw_frac", "two_v_per_period",
                       "source"]]
    summary.to_csv(args.out_dir / "summary_final.csv", index=False)
    print(f"  saved {args.out_dir / 'summary_final.csv'}\n")

    show = ["regret", "regret_std", "regret_w", "regret_f", "friction",
            "execution", "sw_frac", "two_v_per_period"]
    print(f"At t = {int(summary['T'].iloc[0])} (committed gauge):")
    print(summary.set_index("method")[show].round(3).to_string())


if __name__ == "__main__":
    main()
