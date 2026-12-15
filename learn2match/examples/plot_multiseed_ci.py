"""Aggregate multi-seed PPO eval into 4 plots with training-variance CI.

For each of ``num_seeds`` independently trained PPO policies, reads its eval
CSVs from ``{ppo_eval_root}/seed{i}/``. The eval CSVs already store a 32-env
mean (the ``*_mean`` columns from ``save_batched_cumulative_csvs``), so each
seed contributes ONE point per market period; the aggregation here is across
the ``num_seeds`` train seeds, producing **mean ± 95% t-CI** that reflects
**training variance** (re-train the same recipe with a different RNG ->
how much does the resulting policy's metric change?).

Optionally overlays the CA-ETC baseline as a **mean line only** (no CI band)
read from ``--ca_etc_dir``. CA-ETC has no training-time RNG (it's a fixed
algorithm), so its CI would mean something different (env sampling variance
across the 32 eval envs); plotting only the mean keeps the figure's CI band
unambiguously about PPO training stability.

Outputs
-------
``{out_dir}/`` contains:
* ``cumulative_worker_regret.png``  + ``.csv``
* ``cumulative_firm_regret.png``    + ``.csv``
* ``cumulative_friction_loss.png``  + ``.csv``
* ``cumulative_social_welfare.png`` + ``.csv``
* ``cumulative_regret_true.png``         + ``.csv``
* ``cumulative_execution_loss.png``      + ``.csv``
* ``cumulative_social_welfare_true.png`` + ``.csv``
* ``cumulative_worker_regret_true.png``  + ``.csv``   (asymmetric runs only)
* ``cumulative_firm_regret_true.png``    + ``.csv``   (asymmetric runs only)
* ``friction_loss_per_period.png``       + ``.csv``

Each CSV has columns ``t, ppo_mean, ppo_ci_lo, ppo_ci_hi[, caetc_mean]``.

Inputs (per PPO seed)
---------------------
* ``cumulative_regret_welfare.csv``  -> ``cum_regret_{w,f}_mean``
* ``cumulative_friction.csv``        -> ``cum_friction_loss_mean``
* ``cumulative_social_welfare.csv``  -> ``cum_actual_mean``  (PPO native gauge
                                          is already committed-side)
* ``cumulative_regret_welfare.csv``  -> ``cum_regret_true_mean``,
                                        ``cum_execution_loss_mean``,
                                        ``cum_social_welfare_true_mean``

* ``cumulative_sides.csv``           -> ``cum_regret_true_{w,f}_mean``
                                        (written by the asym-pref-hirerl
                                        runners only)
* ``friction_loss.csv``              -> ``friction_loss_mean`` (per period,
                                        not cumulative)

The first four panels evaluate the executed matching at the agents' beliefs
(worker/firm regret and SW), so they mix scales; the next three evaluate it at
``<x_i, y_j>`` throughout.  ``friction_loss`` has been ground-truth since it
was introduced and needs no twin.

The two ``*_regret_true`` panels are the per-side ground-truth regret under
asymmetric preferences (worker side at ``<u_i, y_j>``, firm side at
``<x_i, v_j>``); their mean is ``cumulative_regret_true``. They are drawn only
when the PPO seeds carry ``cumulative_sides.csv`` and ``--gauge committed`` is
in force, because that file holds the committed gauge only. Under the shared
model both sides equal ``cumulative_regret_true``, so nothing is lost there.

Inputs (CA-ETC, optional)
-------------------------
* same files. For SW, picks ``cum_committed_mean`` if ``--gauge committed``
  and the column is present, else ``cum_actual_mean``. For regret w/f, picks
  ``cum_regret_{w,f}_committed_mean`` if available under committed gauge.
  Friction is gauge-independent.

Example
-------
    python learn2match/examples/plot_multiseed_ci.py \\
        --ppo_eval_root ./eval_runs/ppo_multiseed \\
        --num_seeds 10 \\
        --ca_etc_dir ./eval_runs/ca_etc \\
        --gauge committed \\
        --out_dir ./eval_runs/ppo_multiseed/aggregated
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _t_critical_975(n: int) -> float:
    """Two-sided 95% t critical value for ``df = n - 1``.

    Uses scipy if available; otherwise falls back to a hard-coded table for
    small n and the normal-approx 1.96 for n >= 30.
    """
    if n < 2:
        return float("nan")
    try:
        from scipy.stats import t  # type: ignore
        return float(t.ppf(0.975, n - 1))
    except Exception:
        table = {
            2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
            7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228,
            12: 2.201, 13: 2.179, 14: 2.160, 15: 2.145, 20: 2.093,
            25: 2.060, 30: 2.045,
        }
        if n in table:
            return table[n]
        if n >= 30:
            return 1.96
        keys = sorted(table)
        nearest = min(keys, key=lambda k: abs(k - n))
        return table[nearest]


def _aggregate_t_ci(arr_NT: np.ndarray) -> Dict[str, np.ndarray]:
    """Mean +/- 95% t-CI across the leading (N) axis. Returns dict of (T,)."""
    n = arr_NT.shape[0]
    mean = arr_NT.mean(axis=0)
    if n < 2:
        zeros = np.zeros_like(mean)
        return {"mean": mean, "std": zeros, "ci_lo": mean.copy(), "ci_hi": mean.copy()}
    std = arr_NT.std(axis=0, ddof=1)
    sem = std / math.sqrt(n)
    half = _t_critical_975(n) * sem
    return {"mean": mean, "std": std, "ci_lo": mean - half, "ci_hi": mean + half}


def _read_seed_column(
    eval_root: Path,
    num_seeds: int,
    csv_name: str,
    column: str,
) -> Optional[Tuple[np.ndarray, np.ndarray, List[int]]]:
    """Stack ``column`` across seed{0..N-1}/csv_name into an (N, T) array.

    Returns ``(t, arr_NT, used_seeds)`` where ``used_seeds`` lists the seed
    indices that actually contributed (missing files are skipped with a
    warning). Returns ``None`` if no seed has the file/column.
    """
    rows: List[np.ndarray] = []
    used: List[int] = []
    t_ref: Optional[np.ndarray] = None
    for i in range(num_seeds):
        p = eval_root / f"seed{i}" / csv_name
        if not p.is_file():
            print(f"  [warn] seed {i}: missing {p}")
            continue
        df = pd.read_csv(p)
        if column not in df.columns:
            print(f"  [warn] seed {i}: {p} lacks column {column}")
            continue
        if t_ref is None:
            t_ref = df["t"].to_numpy()
        elif len(df) != len(t_ref):
            print(f"  [warn] seed {i}: {p} has T={len(df)} != {len(t_ref)}; skipping")
            continue
        rows.append(df[column].to_numpy())
        used.append(i)
    if not rows or t_ref is None:
        return None
    return t_ref, np.stack(rows, axis=0), used


def _read_ppo_refs(
    eval_root: Path,
    num_seeds: int,
    columns: Tuple[str, ...] = ("cum_da_ref_mean", "cum_planner_mean"),
    paired_check_atol: float = 1e-6,
) -> Dict[str, np.ndarray]:
    """Read policy-independent reference series (DA ref / planner) from a PPO
    seed's ``cumulative_social_welfare.csv``.

    These series depend only on ``(x, y)``, which is identical across all train
    seeds under paired-eval design (single shared ``--eval_seed`` for every
    train policy). So one seed's values are authoritative; we additionally
    cross-check against the next available seed and warn on max-abs diff above
    ``paired_check_atol`` -- a sentinel for accidentally unpaired eval.

    Returns a dict mapping requested column name -> (T,) array, plus key ``"t"``
    if any column was found.
    """
    primary: Optional[pd.DataFrame] = None
    primary_seed = -1
    out: Dict[str, np.ndarray] = {}
    for i in range(num_seeds):
        p = eval_root / f"seed{i}" / "cumulative_social_welfare.csv"
        if not p.is_file():
            continue
        df = pd.read_csv(p)
        if primary is None:
            primary = df
            primary_seed = i
            out["t"] = df["t"].to_numpy()
            for col in columns:
                if col in df.columns:
                    out[col] = df[col].to_numpy()
                else:
                    print(f"  [warn] refs: column {col} absent in seed{i} CSV")
            continue
        for col in columns:
            if col in df.columns and col in out:
                if len(df) != len(out[col]):
                    continue
                diff = float(np.abs(df[col].to_numpy() - out[col]).max())
                if diff > paired_check_atol:
                    print(f"  [warn] refs: {col} differs between seed{primary_seed} "
                          f"and seed{i} (max |Δ|={diff:.4g}); paired eval may be off")
        break
    return out


def _read_caetc_mean(
    caetc_dir: Path,
    csv_name: str,
    column: str,
    fallback_column: Optional[str] = None,
    label: str = "CA-ETC",
) -> Optional[Tuple[np.ndarray, np.ndarray, str]]:
    """Read one mean series from a single-directory baseline (CA-ETC, RR-ETC).

    ``label`` only tags the warnings; both baselines write the same flat CSV
    schema, so the gauge column selection in ``caetc_column_for`` applies
    unchanged to either.
    """
    p = caetc_dir / csv_name
    if not p.is_file() and csv_name == "friction_loss.csv":
        # run_bandit.py (UCB-D4, CA-TS) writes only the cumulative file.
        # Differencing its mean column gives the per-period mean exactly: the
        # mean over markets commutes with the sum over periods. Under
        # --friction_every N the run holds each value for N periods, and so
        # does this.
        cum = caetc_dir / "cumulative_friction.csv"
        if cum.is_file():
            df = pd.read_csv(cum)
            if "cum_friction_loss_mean" in df.columns:
                per_period = np.diff(df["cum_friction_loss_mean"].to_numpy(),
                                     prepend=0.0)
                return (df["t"].to_numpy(), per_period,
                        "cum_friction_loss_mean, differenced")
    if not p.is_file():
        print(f"  [warn] {label}: missing {p}")
        return None
    df = pd.read_csv(p)
    chosen = column
    if column not in df.columns:
        if fallback_column and fallback_column in df.columns:
            print(f"  [warn] {label}: column {column} absent in {p}; "
                  f"falling back to {fallback_column}")
            chosen = fallback_column
        else:
            print(f"  [warn] {label}: column {column} absent in {p}")
            return None
    return df["t"].to_numpy(), df[chosen].to_numpy(), chosen


class ExtraBaseline(NamedTuple):
    """One more single-line baseline to overlay, with no CI band.

    ``--ca_etc_dir`` and ``--rr_etc_dir`` each have their own parameter
    threaded through plotting and CSV writing. Rather than copying that for
    every further baseline, additional ones arrive as a list of these: the
    draw and write steps iterate, so a new baseline costs one entry in the
    table in ``main`` and nothing else.

    ``slug`` is the CSV column prefix and is given explicitly rather than
    derived from ``label``, so the column names stay predictable alongside the
    existing ``rretc_mean`` / ``caetc_mean`` (a derived slug would turn
    "UCB-D4" into the hyphenated "ucb-d4").
    """

    t: np.ndarray
    mean: np.ndarray
    label: str
    color: str
    linestyle: str
    slug: str


# Legend label of the worker-proposing DA reference on every figure.
WOSM_LABEL = "Worker-Optimal Stable Matching"

# A reference series: (t, values, label, color, slug). ``slug`` names the CSV
# column ``<slug>_mean``; a None label writes the CSV column without drawing.
RefSeries = Tuple[np.ndarray, np.ndarray, Optional[str], Optional[str], str]


def _plot_single_metric(
    t: np.ndarray,
    ppo_stats: Dict[str, np.ndarray],
    n_used: int,
    title: str,
    ylabel: str,
    ppo_label: str,
    caetc: Optional[Tuple[np.ndarray, np.ndarray, str]] = None,
    refs: Optional[List[RefSeries]] = None,
    mappo: Optional[Tuple[np.ndarray, Dict[str, np.ndarray], str]] = None,
    rr_etc: Optional[Tuple[np.ndarray, np.ndarray, str]] = None,
    extra_baselines: Optional[List[ExtraBaseline]] = None,
) -> plt.Figure:
    """``refs``: list of ``(t, values, label, color, slug)`` reference series
    drawn as dotted lines without a CI band. Use for policy-independent
    quantities (the worker-optimal stable matching) whose cross-train-seed
    variance is exactly 0 in paired eval. An entry whose label is None goes to
    the CSV only and is not drawn.

    ``mappo``: optional ``(t, stats, label)`` second multi-seed series, drawn
    like the PPO one (mean + CI band) since its band carries the same meaning
    -- training variance across independently trained seeds.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    line, = ax.plot(t, ppo_stats["mean"], label=ppo_label, color="C1", linewidth=1.6)
    ax.fill_between(
        t, ppo_stats["ci_lo"], ppo_stats["ci_hi"],
        color=line.get_color(), alpha=0.18,
        label=f"_{ppo_label} 95% CI",
    )
    if mappo is not None:
        t_map, stats_map, label_map = mappo
        ax.plot(t_map, stats_map["mean"], label=label_map, color="C4",
                linewidth=1.6, linestyle="--")
        ax.fill_between(
            t_map, stats_map["ci_lo"], stats_map["ci_hi"],
            color="C4", alpha=0.18, linewidth=0,
            label=f"_{label_map} 95% CI",
        )
    if caetc is not None:
        t_cae, mean_cae, label_cae = caetc
        ax.plot(t_cae, mean_cae, label=label_cae, color="C0",
                linewidth=1.6, linestyle="--")
    if rr_etc is not None:
        t_rr, mean_rr, label_rr = rr_etc
        ax.plot(t_rr, mean_rr, label=label_rr, color="C5",
                linewidth=1.6, linestyle="-.")
    for extra in (extra_baselines or []):
        ax.plot(extra.t, extra.mean, label=extra.label, color=extra.color,
                linewidth=1.6, linestyle=extra.linestyle)
    for t_ref, vals_ref, label_ref, color_ref, _ in (refs or []):
        if label_ref is None:
            continue
        ax.plot(t_ref, vals_ref, label=label_ref, color=color_ref,
                linewidth=1.4, linestyle=":")
    band_note = (
        f"(bands = mean ± 95% t-CI across train seeds)"
        if mappo is not None else
        f"(PPO band = mean ± 95% t-CI across {n_used} train seeds)"
    )
    ax.set_title(f"{title}\n{band_note}")
    ax.set_xlabel("market period")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="best")
    fig.tight_layout()
    return fig


def _save_metric_csv(
    path: Path,
    t: np.ndarray,
    ppo_stats: Dict[str, np.ndarray],
    caetc: Optional[Tuple[np.ndarray, np.ndarray, str]],
    refs: Optional[List[RefSeries]] = None,
    mappo: Optional[Tuple[np.ndarray, Dict[str, np.ndarray], str]] = None,
    rr_etc: Optional[Tuple[np.ndarray, np.ndarray, str]] = None,
    extra_baselines: Optional[List[ExtraBaseline]] = None,
) -> None:
    cols = {
        "t": t,
        "ppo_mean":  ppo_stats["mean"],
        "ppo_std":   ppo_stats["std"],
        "ppo_ci_lo": ppo_stats["ci_lo"],
        "ppo_ci_hi": ppo_stats["ci_hi"],
    }
    if mappo is not None:
        t_map, stats_map, _ = mappo
        if len(t_map) == len(t) and np.allclose(t_map, t):
            cols["mappo_mean"]  = stats_map["mean"]
            cols["mappo_std"]   = stats_map["std"]
            cols["mappo_ci_lo"] = stats_map["ci_lo"]
            cols["mappo_ci_hi"] = stats_map["ci_hi"]
        else:
            print("  [warn] MAPPO t grid differs from PPO; omitting from CSV")
    if rr_etc is not None:
        t_rr, mean_rr, _ = rr_etc
        if len(t_rr) == len(t) and np.allclose(t_rr, t):
            cols["rretc_mean"] = mean_rr
        else:
            print("  [warn] RR-ETC t grid differs from PPO; omitting from CSV")
    # Added before the CA-ETC block because that block can return early (when
    # its t grid differs and the frames have to be merged), and anything not
    # yet in `cols` at that point would be dropped.
    for extra in (extra_baselines or []):
        if len(extra.t) == len(t) and np.allclose(extra.t, t):
            cols[f"{extra.slug}_mean"] = extra.mean
        else:
            print(f"  [warn] {extra.label} t grid differs from PPO; "
                  f"omitting from CSV")
    if caetc is not None:
        t_cae, mean_cae, _ = caetc
        if len(t_cae) == len(t) and np.allclose(t_cae, t):
            cols["caetc_mean"] = mean_cae
        else:
            df_cae = pd.DataFrame({"t": t_cae, "caetc_mean": mean_cae})
            df_ppo = pd.DataFrame(cols)
            for t_ref, vals_ref, _, _, slug in (refs or []):
                if len(t_ref) == len(t) and np.allclose(t_ref, t):
                    df_ppo[f"{slug}_mean"] = vals_ref
                else:
                    df_ppo = df_ppo.merge(
                        pd.DataFrame({"t": t_ref, f"{slug}_mean": vals_ref}),
                        on="t", how="outer",
                    )
            pd.merge(df_ppo, df_cae, on="t", how="outer").sort_values("t").to_csv(
                path, index=False
            )
            return
    for t_ref, vals_ref, _, _, slug in (refs or []):
        if len(t_ref) == len(t) and np.allclose(t_ref, t):
            cols[f"{slug}_mean"] = vals_ref
    pd.DataFrame(cols).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--ppo_eval_root", required=True, type=Path,
                        help="Root containing seed0/, seed1/, ... each with "
                             "the eval CSVs from eval_and_plot.py.")
    parser.add_argument("--num_seeds", type=int, default=10,
                        help="Number of seed{i} subdirs to look for.")
    parser.add_argument("--out_dir", required=True, type=Path,
                        help="Where to write the 4 PNG/CSV pairs.")
    parser.add_argument("--mappo_eval_root", type=Path, default=None,
                        help="Optional second multi-seed source, same layout as "
                             "--ppo_eval_root (seed0/, seed1/, ... from "
                             "eval_and_plot.py). Drawn as a dashed line with its "
                             "own 95%% CI band, since its band means the same "
                             "thing as PPO's: variance across independently "
                             "trained seeds. Omit to keep the original "
                             "PPO-vs-CA-ETC figure unchanged.")
    parser.add_argument("--mappo_num_seeds", type=int, default=None,
                        help="Seeds under --mappo_eval_root (default: --num_seeds).")
    parser.add_argument("--mappo_label", default="MAPPO",
                        help="Legend label for the --mappo_eval_root series.")
    parser.add_argument("--rr_etc_dir", type=Path, default=None,
                        help="Optional Round-Robin ETC baseline directory, "
                             "written by rr-etc-hirerl/plot_batched_rr_etc_"
                             "baseline.py. Same flat-CSV schema as "
                             "--ca_etc_dir and read with the same --gauge, so "
                             "all baselines share one ruler. Drawn as a "
                             "dash-dot mean line with no CI band (no training "
                             "RNG). NOTE under --gauge committed this reads 0 "
                             "for as long as RR-ETC is still exploring.")
    parser.add_argument("--rr_etc_label", default="RR-ETC",
                        help="Legend label for the --rr_etc_dir series.")
    parser.add_argument("--ca_etc_dir", type=Path, default=None,
                        help="Optional CA-ETC eval out_dir. If set, overlay "
                             "its mean (no CI) as a comparison line.")
    parser.add_argument("--ucbd4_dir", type=Path, default=None,
                        help="Optional UCB-D4 baseline directory, written by "
                             "adaptive-bandit-hirerl/run_bandit.py --algo "
                             "ucb_d4. Same flat-CSV schema as --ca_etc_dir "
                             "and read with the same --gauge, so every "
                             "baseline shares one ruler. Drawn as a mean line "
                             "with no CI band (no training RNG); its CSV "
                             "column is ucbd4_mean. Point it at the strict-"
                             "occupancy run for the head-to-head figure and "
                             "at the oracle-poaching run for the occupancy "
                             "ablation.")
    parser.add_argument("--ucbd4_label", default="UCB-D4",
                        help="Legend label for the --ucbd4_dir series.")
    parser.add_argument("--cats_dir", type=Path, default=None,
                        help="Optional Gaussian CA-TS baseline directory, "
                             "written by adaptive-bandit-hirerl/run_bandit.py "
                             "--algo ca_ts. See --ucbd4_dir; its CSV column "
                             "is cats_mean.")
    parser.add_argument("--cats_label", default="CA-TS",
                        help="Legend label for the --cats_dir series.")
    parser.add_argument("--gauge", choices=["effective", "committed"],
                        default="committed",
                        help="CA-ETC gauge for SW + cumulative regret. PPO is "
                             "always committed-side; 'committed' gives "
                             "apples-to-apples mean comparison.")
    parser.add_argument("--ppo_label", default="PPO",
                        help="Legend label for the PPO band line.")
    parser.add_argument("--caetc_label", default="CA-ETC",
                        help="Legend label for the CA-ETC mean line.")
    parser.add_argument("--original_panels_only", action="store_true",
                        help="Draw only the four original panels (worker and "
                             "firm regret, friction loss, social welfare) and "
                             "skip the three ground-truth ones.")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Skip W&B upload; just save PNGs/CSVs locally.")
    parser.add_argument("--wandb_entity", default=None)
    parser.add_argument("--wandb_project", default="hireRL")
    parser.add_argument("--run_name", default=None,
                        help="W&B run name; defaults to "
                             "multiseed_<out_dir basename>_<ts>.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # PPO-side aggregation specs.
    # Each item: (logical_name, csv_filename, column_in_csv, ylabel, title)
    metrics = [
        (
            "cumulative_worker_regret",
            "cumulative_regret_welfare.csv", "cum_regret_w_mean",
            "cumulative worker regret", "Cumulative worker regret",
        ),
        (
            "cumulative_firm_regret",
            "cumulative_regret_welfare.csv", "cum_regret_f_mean",
            "cumulative firm regret", "Cumulative firm regret",
        ),
        (
            "cumulative_friction_loss",
            "cumulative_friction.csv", "cum_friction_loss_mean",
            "cumulative friction loss", "Cumulative friction loss",
        ),
        (
            "cumulative_social_welfare",
            "cumulative_social_welfare.csv", "cum_actual_mean",
            "cumulative social welfare", "Cumulative social welfare",
        ),
        # Ground-truth panels, all three off cumulative_regret_welfare.csv:
        #   Regret^GT      = sum_t [ V(M*) - V(M^executed(s_t)) ]
        #   Execution Loss = sum_t [ V(M*(s_t)) - V(M^executed(s_t)) ]
        #   SW^GT          = 2 * sum_t V(M^executed(s_t))
        # with V(M) = sum_{(i,j) in M} <x_i, y_j> and, at every t,
        #   Regret^GT = friction_loss + execution_loss.
        # friction_loss is already on this scale, so it keeps its one panel
        # above and is not repeated here.
        (
            "cumulative_regret_true",
            "cumulative_regret_welfare.csv", "cum_regret_true_mean",
            "cumulative ground-truth regret",
            "Cumulative ground-truth regret",
        ),
        (
            "cumulative_execution_loss",
            "cumulative_regret_welfare.csv", "cum_execution_loss_mean",
            "cumulative execution loss", "Cumulative execution loss",
        ),
        (
            "cumulative_social_welfare_true",
            "cumulative_regret_welfare.csv", "cum_social_welfare_true_mean",
            "cumulative ground-truth social welfare",
            "Cumulative ground-truth social welfare",
        ),
        # Per-side ground-truth regret, from the asymmetric runners'
        # cumulative_sides.csv (committed gauge for every method).
        (
            "cumulative_worker_regret_true",
            "cumulative_sides.csv", "cum_regret_true_w_mean",
            "cumulative ground-truth worker regret",
            "Cumulative ground-truth worker regret",
        ),
        (
            "cumulative_firm_regret_true",
            "cumulative_sides.csv", "cum_regret_true_f_mean",
            "cumulative ground-truth firm regret",
            "Cumulative ground-truth firm regret",
        ),
        # The one panel that is NOT cumulative: friction loss in each period,
        # i.e. the slope of cumulative_friction_loss.
        (
            "friction_loss_per_period",
            "friction_loss.csv", "friction_loss_mean",
            "friction loss per period", "Friction loss per period",
        ),
    ]
    if args.original_panels_only:
        metrics = metrics[:4]
    has_sides = any(
        (args.ppo_eval_root / f"seed{i}" / "cumulative_sides.csv").is_file()
        for i in range(args.num_seeds)
    )
    if not (has_sides and args.gauge == "committed"):
        metrics = [m for m in metrics if m[1] != "cumulative_sides.csv"]

    # CA-ETC column choice per metric (gauge-aware).
    def caetc_column_for(logical_name: str) -> Tuple[str, str, Optional[str]]:
        """Returns (csv_filename, column, fallback_column)."""
        if logical_name == "cumulative_worker_regret":
            if args.gauge == "committed":
                return ("cumulative_regret_welfare.csv",
                        "cum_regret_w_committed_mean",
                        "cum_regret_w_mean")
            return ("cumulative_regret_welfare.csv", "cum_regret_w_mean", None)
        if logical_name == "cumulative_firm_regret":
            if args.gauge == "committed":
                return ("cumulative_regret_welfare.csv",
                        "cum_regret_f_committed_mean",
                        "cum_regret_f_mean")
            return ("cumulative_regret_welfare.csv", "cum_regret_f_mean", None)
        if logical_name == "cumulative_friction_loss":
            return ("cumulative_friction.csv", "cum_friction_loss_mean", None)
        if logical_name == "friction_loss_per_period":
            # Gauge-independent, like its cumulative twin.
            return ("friction_loss.csv", "friction_loss_mean", None)
        # cumulative_sides.csv is committed-gauge throughout and uses the same
        # column names for the baselines as for the RL runs.
        if logical_name == "cumulative_worker_regret_true":
            return ("cumulative_sides.csv", "cum_regret_true_w_mean", None)
        if logical_name == "cumulative_firm_regret_true":
            return ("cumulative_sides.csv", "cum_regret_true_f_mean", None)
        # Ground-truth panels. The ETC and bandit baselines write a committed
        # twin of each (the RL side only ever writes the committed gauge), so
        # under --gauge committed prefer the twin and fall back to the
        # effective-gauge column for runs predating it.
        gt_base = {
            "cumulative_regret_true": "cum_regret_true_mean",
            "cumulative_execution_loss": "cum_execution_loss_mean",
            "cumulative_social_welfare_true": "cum_social_welfare_true_mean",
        }.get(logical_name)
        if gt_base is not None:
            if args.gauge == "committed":
                return ("cumulative_regret_welfare.csv",
                        gt_base.replace("_mean", "_committed_mean"), gt_base)
            return ("cumulative_regret_welfare.csv", gt_base, None)
        if logical_name == "cumulative_social_welfare":
            if args.gauge == "committed":
                return ("cumulative_social_welfare.csv",
                        "cum_committed_mean",
                        "cum_actual_mean")
            return ("cumulative_social_welfare.csv", "cum_actual_mean", None)
        raise KeyError(logical_name)

    print("=" * 72)
    print(f"Multi-seed CI plot | ppo_eval_root={args.ppo_eval_root}")
    print(f"  num_seeds   = {args.num_seeds}")
    if args.mappo_eval_root is not None:
        print(f"  mappo_root  = {args.mappo_eval_root} "
              f"(n={args.mappo_num_seeds or args.num_seeds})")
    print(f"  ca_etc_dir  = {args.ca_etc_dir}")
    print(f"  gauge       = {args.gauge}")
    print(f"  out_dir     = {args.out_dir}")
    print("=" * 72)

    figs: Dict[str, plt.Figure] = {}

    for logical_name, csv_name, ppo_col, ylabel, title in metrics:
        print(f"\n[{logical_name}]")
        ppo_data = _read_seed_column(
            args.ppo_eval_root, args.num_seeds, csv_name, ppo_col,
        )
        if ppo_data is None:
            print(f"  [skip] no seed produced {csv_name}:{ppo_col}")
            continue
        t, arr_NT, used = ppo_data
        n_used = len(used)
        print(f"  PPO: aggregated across {n_used} seeds {used}")
        ppo_stats = _aggregate_t_ci(arr_NT)

        mappo: Optional[Tuple[np.ndarray, Dict[str, np.ndarray], str]] = None
        if args.mappo_eval_root is not None:
            n_map_req = (args.mappo_num_seeds if args.mappo_num_seeds is not None
                         else args.num_seeds)
            map_data = _read_seed_column(
                args.mappo_eval_root, n_map_req, csv_name, ppo_col,
            )
            if map_data is None:
                print(f"  [warn] MAPPO: no seed produced {csv_name}:{ppo_col}")
            else:
                t_map, arr_map, used_map = map_data
                print(f"  MAPPO: aggregated across {len(used_map)} seeds {used_map}")
                mappo = (t_map, _aggregate_t_ci(arr_map),
                         f"{args.mappo_label} (n={len(used_map)})")

        caetc: Optional[Tuple[np.ndarray, np.ndarray, str]] = None
        if args.ca_etc_dir is not None:
            cae_csv, cae_col, cae_fallback = caetc_column_for(logical_name)
            cae = _read_caetc_mean(args.ca_etc_dir, cae_csv, cae_col, cae_fallback)
            if cae is not None:
                t_cae, mean_cae, used_col = cae
                tag = (f"{args.caetc_label} (committed)"
                       if args.gauge == "committed" and "committed" in used_col
                       else args.caetc_label)
                caetc = (t_cae, mean_cae, tag)
                print(f"  CA-ETC: read {cae_csv}:{used_col}")

        rr_etc: Optional[Tuple[np.ndarray, np.ndarray, str]] = None
        if args.rr_etc_dir is not None:
            rr_csv, rr_col, rr_fallback = caetc_column_for(logical_name)
            rr = _read_caetc_mean(args.rr_etc_dir, rr_csv, rr_col, rr_fallback,
                                  label=args.rr_etc_label)
            if rr is not None:
                t_rr, mean_rr, used_col = rr
                tag = (f"{args.rr_etc_label} (committed)"
                       if args.gauge == "committed" and "committed" in used_col
                       else args.rr_etc_label)
                rr_etc = (t_rr, mean_rr, tag)
                print(f"  {args.rr_etc_label}: read {rr_csv}:{used_col}")

        # Adaptive-bandit baselines, written by
        # adaptive-bandit-hirerl/run_bandit.py. They use the same flat-CSV
        # schema as the ETC baselines, so the same gauge-aware column choice
        # applies unchanged. Adding a further baseline means one more row here.
        extra_baselines: List[ExtraBaseline] = []
        for src_dir, lab, slug, color, style in (
            # C0-C5 are taken (CA-ETC, PPO, the stable-matching reference,
            # C3 formerly the planner, MAPPO, RR-ETC).
            # C7 is matplotlib's gray, which reads as a secondary reference
            # line; these are primary baselines, so skip it.
            (args.ucbd4_dir, args.ucbd4_label, "ucbd4", "C6", "--"),
            (args.cats_dir, args.cats_label, "cats", "C9", "-."),
        ):
            if src_dir is None:
                continue
            x_csv, x_col, x_fallback = caetc_column_for(logical_name)
            got = _read_caetc_mean(src_dir, x_csv, x_col, x_fallback, label=lab)
            if got is None:
                continue
            t_x, mean_x, used_col = got
            tag = (f"{lab} (committed)"
                   if args.gauge == "committed" and "committed" in used_col
                   else lab)
            extra_baselines.append(
                ExtraBaseline(t_x, mean_x, tag, color, style, slug))
            print(f"  {lab}: read {x_csv}:{used_col}")

        # The policy-independent reference line (the worker-optimal stable
        # matching) only makes sense on the cumulative SW figure. Identical
        # across all train seeds under paired eval, so it is one line (no CI
        # band). The planner's first best is written to the CSV but not drawn.
        # The slugs fix the CSV column names (da_ref_mean,
        # planner_first-best_mean), which graphs/make_gt_pdfs.py reads.
        refs: Optional[List[RefSeries]] = None
        if logical_name in ("cumulative_social_welfare",
                            "cumulative_social_welfare_true"):
            ref_dict = _read_ppo_refs(args.ppo_eval_root, args.num_seeds)
            refs_list: List[RefSeries] = []
            t_ref = ref_dict.get("t", t)
            if "cum_da_ref_mean" in ref_dict:
                refs_list.append((t_ref, ref_dict["cum_da_ref_mean"],
                                  WOSM_LABEL, "C2", "da_ref"))
                print("  refs: read cum_da_ref_mean from PPO seed CSV")
            if "cum_planner_mean" in ref_dict:
                refs_list.append((t_ref, ref_dict["cum_planner_mean"],
                                  None, None, "planner_first-best"))
                print("  refs: read cum_planner_mean from PPO seed CSV (CSV only)")
            if refs_list:
                refs = refs_list

        fig = _plot_single_metric(
            t=t, ppo_stats=ppo_stats, n_used=n_used,
            title=title, ylabel=ylabel,
            ppo_label=f"{args.ppo_label} (n={n_used})",
            caetc=caetc, refs=refs, mappo=mappo, rr_etc=rr_etc,
            extra_baselines=extra_baselines or None,
        )
        png_path = args.out_dir / f"{logical_name}.png"
        fig.savefig(png_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        figs[logical_name] = png_path
        print(f"  saved {png_path}")

        csv_path = args.out_dir / f"{logical_name}.csv"
        _save_metric_csv(csv_path, t, ppo_stats, caetc, refs=refs,
                         mappo=mappo, rr_etc=rr_etc,
                         extra_baselines=extra_baselines or None)
        print(f"  saved {csv_path}")

    print(f"\nAll multi-seed CI figures written to {args.out_dir}")

    if not args.no_wandb and figs:
        try:
            import wandb
        except ImportError:
            print("  [warn] wandb not installed; skipping upload")
            return
        run_name = args.run_name or (
            f"multiseed_{args.out_dir.name}_{datetime.now():%Y%m%d-%H%M%S}"
        )
        wandb.init(
            entity=args.wandb_entity,
            project=args.wandb_project,
            name=run_name,
            config={
                "kind": "multiseed_ci",
                "ppo_eval_root": str(args.ppo_eval_root),
                "num_seeds_requested": args.num_seeds,
                "mappo_eval_root": (str(args.mappo_eval_root)
                                    if args.mappo_eval_root else None),
                "mappo_num_seeds_requested": (args.mappo_num_seeds
                                              if args.mappo_eval_root else None),
                "ca_etc_dir": str(args.ca_etc_dir) if args.ca_etc_dir else None,
                "rr_etc_dir": str(args.rr_etc_dir) if args.rr_etc_dir else None,
                "ucbd4_dir": str(args.ucbd4_dir) if args.ucbd4_dir else None,
                "cats_dir": str(args.cats_dir) if args.cats_dir else None,
                "gauge": args.gauge,
            },
        )
        for name, png_path in figs.items():
            wandb.log({f"plot/{name}": wandb.Image(str(png_path))})
            print(f"  uploaded {png_path.name} -> wandb")
        for csv_path in sorted(args.out_dir.glob("*.csv")):
            wandb.save(str(csv_path), base_path=str(args.out_dir), policy="now")
        wandb.finish()
        print("W&B run finished.")


if __name__ == "__main__":
    main()
