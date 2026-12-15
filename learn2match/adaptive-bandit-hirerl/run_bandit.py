"""CLI for the oracle-assisted adaptive-bandit baselines (UCB-D4 / CA-TS).

Writes a baseline directory in exactly the schema ``plot_multiseed_ci.py``
reads, so a run can be dropped straight into the comparison figure next to
CA-ETC, RR-ETC, IPPO and MAPPO:

    cumulative_regret_welfare.csv   cum_regret_{w,f}[_committed]_{mean,...},
                                    cum_regret_true[_committed],
                                    cum_execution_loss[_committed]
    cumulative_friction.csv         cum_friction_loss_{mean,...}
    cumulative_social_welfare.csv   cum_actual_*, cum_committed_*
    per_period.csv                  the raw seed-mean per-period series
    diagnostics.csv                 estimator-bias / ranking-agreement trace
    summary.json                    config, counters, final estimator state

Examples
--------
    # 20x20 paper regime, both occupancy modes
    python run_bandit.py --algo ucb_d4 --Nw 20 --Nf 20 --d 3 \
        --num_periods 4000 --sigma_interview 1 --sigma_match 0.6 \
        --lambda_reveal 1 --non_negative_features --outside_option=-1e9 \
        --interview_mode capacity_limited --num_seeds 32 --seed 1 \
        --unified_seeds --occupancy strict \
        --out_dir ./eval_runs/ucbd4_20x20_strict

    # 5x5 bandit-fair regime, Thompson Sampling, oracle poaching
    python run_bandit.py --algo ca_ts --Nw 5 --Nf 5 --d 5 \
        --num_periods 8000 --sigma_interview 0.08 --sigma_match 0.02 \
        --non_negative_features --num_seeds 10 --occupancy oracle_poach \
        --out_dir ./eval_runs/cats_5x5_poach
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "learn2match"), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax

from hirerl.config import HireRLConfig
from hirerl.env import HireRLEnv

from bandit_core import (
    HORIZON_BUFFER,
    OCCUPANCY_POACH,
    OCCUPANCY_STRICT,
    SAMPLE_BOTH,
    SAMPLE_FORMATION,
    SAMPLE_RETENTION,
    BanditCoreConfig,
    BanditDriver,
)
from ca_ts import CATSConfig, CATSPolicy
from ucb_d4 import UCBD4Config, UCBD4Policy


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _stats(arr_ST: np.ndarray) -> Dict[str, np.ndarray]:
    """Seed-aggregated mean / median / 95% normal-approx CI on the seed-mean.

    Statistics are taken on the cumulative per-seed traces, not on the cumsum
    of per-period statistics, so the band reflects the real cross-seed spread
    of the cumulative series. Same convention as ``plot_helpers``.
    """
    n = arr_ST.shape[0]
    m = arr_ST.mean(axis=0)
    sem = arr_ST.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(m)
    half = 1.96 * sem
    return {"mean": m, "median": np.median(arr_ST, axis=0),
            "ci_lo": m - half, "ci_hi": m + half}


def _write_series_csv(path: Path, t: np.ndarray, series: List) -> None:
    header = ["t"] + [f"{name}_{s}" for name, _ in series
                      for s in ("mean", "median", "ci_lo", "ci_hi")]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(len(t)):
            row = [t[i]]
            for _, st in series:
                row.extend([st["mean"][i], st["median"][i],
                            st["ci_lo"][i], st["ci_hi"][i]])
            w.writerow(row)


def write_outputs(history: Dict, out_dir: Path, args) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t = np.asarray(history["t"])

    def cum(key):
        return np.cumsum(np.asarray(history[key]), axis=1)

    # -- cumulative_regret_welfare.csv -- the file plot_multiseed_ci.py reads
    # for worker / firm regret under either gauge. The ground-truth columns
    # (hirerl.metrics.ground_truth_metrics) follow under the names
    # save_batched_cumulative_csvs gives the ETC and PPO / MAPPO runs, so a
    # decomposition figure reads every method alike. Within one gauge,
    # cum_regret_true = cum_friction_loss + cum_execution_loss.
    ground_truth = [
        ("cum_regret_true", "regret_true_total"),
        ("cum_regret_true_committed", "regret_true_total_committed"),
        ("cum_execution_loss", "execution_loss"),
        ("cum_execution_loss_committed", "execution_loss_committed"),
        ("cum_social_welfare_true", "social_welfare_true"),
        ("cum_social_welfare_true_committed", "social_welfare_true_committed"),
    ]
    _write_series_csv(
        out_dir / "cumulative_regret_welfare.csv", t,
        [
            ("cum_regret_w", _stats(cum("regret_w_total"))),
            ("cum_regret_f", _stats(cum("regret_f_total"))),
            ("cum_social_welfare", _stats(cum("social_welfare"))),
            ("cum_regret_w_committed", _stats(cum("regret_w_total_committed"))),
            ("cum_regret_f_committed", _stats(cum("regret_f_total_committed"))),
        ] + [(name, _stats(cum(key))) for name, key in ground_truth
             if key in history],
    )

    # -- cumulative_friction.csv -- friction is gauge-independent.
    _write_series_csv(
        out_dir / "cumulative_friction.csv", t,
        [("cum_friction_loss", _stats(cum("friction_loss")))],
    )

    # -- cumulative_social_welfare.csv -- `cum_committed` is the column the
    # comparison plotter picks under `--gauge committed`; `cum_actual` is the
    # effective-gauge fallback it uses otherwise.
    _write_series_csv(
        out_dir / "cumulative_social_welfare.csv", t,
        [
            ("cum_actual", _stats(cum("social_welfare"))),
            ("cum_committed", _stats(cum("social_welfare_committed"))),
            ("cum_true_committed", _stats(cum("social_welfare_true_committed"))),
        ],
    )

    # -- per_period.csv -- raw seed-means, for any plot not covered above
    # (match duration and dissolutions are the evidence for the churn story).
    per_keys = [k for k in sorted(history) if isinstance(history[k], np.ndarray)
                and np.asarray(history[k]).ndim == 2]
    with (out_dir / "per_period.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + [f"{k}_mean" for k in per_keys])
        means = {k: np.asarray(history[k]).mean(axis=0) for k in per_keys}
        for i in range(len(t)):
            w.writerow([t[i]] + [means[k][i] for k in per_keys])

    # -- diagnostics.csv -- the estimator-distortion trace
    diag = history.get("diagnostics") or []
    if diag:
        keys = sorted({k for d in diag for k in d})
        with (out_dir / "diagnostics.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys)
            for d in diag:
                w.writerow([d.get(k, "") for k in keys])

    summary = {
        "args": {k: (str(v) if isinstance(v, Path) else v)
                 for k, v in vars(args).items()},
        "policy": history["policy"],
        "occupancy": history["occupancy"],
        "num_seeds": int(history["num_seeds"]),
        "Nw": int(history["Nw"]),
        "Nf": int(history["Nf"]),
        "market_periods": int(history["market_periods"]),
        "wall_seconds": float(history["wall_seconds"]),
        "counters": {k: float(v) for k, v in history["counters"].items()},
        "final_estimator": {k: float(v)
                            for k, v in history["final_estimator"].items()},
        "final_cum_regret_w_committed_mean": float(
            np.cumsum(np.asarray(history["regret_w_total_committed"]),
                      axis=1)[:, -1].mean()),
        "final_match_rate_mean": float(
            np.asarray(history["match_rate"])[:, -1].mean()),
        "final_mean_match_duration": float(
            np.asarray(history["mean_match_duration"])[:, -1].mean()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def plot_quicklook(history: Dict, out_dir: Path) -> None:
    """One four-panel PNG for eyeballing a run. Not a paper figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.asarray(history["t"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    for key, lab in (("regret_w_total_committed", "worker (committed)"),
                     ("regret_f_total_committed", "firm (committed)")):
        ax.plot(t, np.cumsum(np.asarray(history[key]), axis=1).mean(axis=0),
                lw=1.2, label=lab)
    ax.set_title("Cumulative regret")
    ax.set_xlabel("market period")
    ax.legend()

    ax = axes[0, 1]
    ax.plot(t, np.asarray(history["social_welfare_committed"]).mean(axis=0),
            lw=0.8, label="belief")
    ax.plot(t, np.asarray(history["social_welfare_true_committed"]).mean(axis=0),
            lw=0.8, alpha=0.7, label="true")
    ax.set_title("Per-period social welfare (committed)")
    ax.set_xlabel("market period")
    ax.legend()

    ax = axes[1, 0]
    ax.plot(t, np.asarray(history["mean_match_duration"]).mean(axis=0), lw=1.0)
    ax.set_title("Mean duration of live matches")
    ax.set_xlabel("market period")

    ax = axes[1, 1]
    ax.plot(t, np.asarray(history["match_rate"]).mean(axis=0), lw=1.0,
            label="match rate")
    ax.plot(t, np.asarray(history["dissolutions"]).mean(axis=0), lw=0.6,
            alpha=0.6, label="dissolutions")
    ax.set_title("Matching activity")
    ax.set_xlabel("market period")
    ax.legend()

    fig.suptitle(f"{history['policy']} / {history['occupancy']} "
                 f"({history['Nw']}x{history['Nf']}, "
                 f"{history['num_seeds']} seeds)")
    fig.tight_layout()
    fig.savefig(out_dir / "quicklook.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--algo", choices=["ucb_d4", "ca_ts"], required=True)

    # Environment. Flag names mirror eval_and_plot.py / run_multiseed.py so a
    # bandit run and a MARL run can be launched from the same config block.
    ap.add_argument("--Nw", type=int, default=20)
    ap.add_argument("--Nf", type=int, default=20)
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--num_periods", type=int, default=4000,
                    help="market periods actually driven; the env horizon is "
                         f"this + {HORIZON_BUFFER} so its auto-reset never "
                         "fires mid-run and the final settled snapshot "
                         "survives (same trick as eval_and_plot.py)")
    ap.add_argument("--sigma_interview", type=float, default=1.0)
    ap.add_argument("--sigma_match", type=float, default=0.6)
    ap.add_argument("--lambda_reveal", type=float, default=1.0)
    ap.add_argument("--revelation_model", default="scaled_noisy",
                    choices=["scaled_noisy", "shrinking_noise", "carryover"],
                    help="the env's post-retention observation model, as in "
                         "train_hirerl_ippo.py. The retention samples are the "
                         "env's rewards, so this must match the MARL runs "
                         "being compared. Default scaled_noisy is the "
                         "submitted model.")
    ap.add_argument("--sigma_reveal", type=float, default=3.0,
                    help="tenure-zero noise scale under shrinking_noise; "
                         "ignored by the other two models")
    ap.add_argument("--outside_option", type=float, default=-1e9)
    ap.add_argument("--interview_mode", default="capacity_limited",
                    choices=["exclusive_role", "capacity_limited"])
    ap.add_argument("--non_negative_features", action="store_true")
    ap.add_argument("--allow_on_the_job_search", action="store_true",
                    help="let matched agents interview alternatives while "
                         "employed; match switching still needs dissolution, "
                         "so this only relaxes information gathering")

    # Seeds / markets
    ap.add_argument("--num_seeds", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--unified_seeds", action="store_true",
                    help="derive per-seed markets the way eval_and_plot.py "
                         "does, which makes them bit-identical to the PPO / "
                         "MAPPO evaluation. Required for any comparison "
                         "against those; without it markets match the default "
                         "CA-ETC / RR-ETC derivation instead")

    # Shared core
    ap.add_argument("--occupancy", default=OCCUPANCY_STRICT,
                    choices=[OCCUPANCY_STRICT, OCCUPANCY_POACH],
                    help="strict = a matched firm cannot be taken (the env's "
                         "own constraint, and what MARL faces); oracle_poach "
                         "= an occupied firm is told who would apply and may "
                         "release its incumbent, restoring the original "
                         "papers' information structure")
    ap.add_argument("--sample_source", default=SAMPLE_BOTH,
                    choices=[SAMPLE_FORMATION, SAMPLE_RETENTION, SAMPLE_BOTH])
    ap.add_argument("--firm_policy", default="oracle",
                    choices=["oracle", "empirical"])
    ap.add_argument("--sigma_source", default="interview",
                    choices=["interview", "match"])
    ap.add_argument("--quit_only_if_attainable", action="store_true")
    ap.add_argument("--friction_every", type=int, default=1,
                    help="compute friction_loss every N periods (1 = exact). "
                         "The DA solve it needs is the only per-period cost "
                         "that cannot be parallelized over time; at 100x100 "
                         "set 25 for a ~25x cut with negligible error")
    ap.add_argument("--no_diagnostics", action="store_true")
    ap.add_argument("--quiet", action="store_true")

    # UCB-D4
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=None,
                    help="local-deletion rate; default 1/(2*Nf)")
    ap.add_argument("--c_radius", type=float, default=1.0)
    ap.add_argument("--phase_scale", type=int, default=1)

    # CA-TS
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--c_post", type=float, default=1.0)
    ap.add_argument("--unit_variance", action="store_true",
                    help="use the paper's literal N(mu, 1/n) posterior "
                         "(ablation; badly mis-scaled for HireRL rewards)")
    ap.add_argument("--prior_mean_mode", default="running",
                    choices=["running", "zero"])
    ap.add_argument("--prior_sd", type=float, default=1.0)
    ap.add_argument("--no_plausible_set", action="store_true")

    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--no_plots", action="store_true")
    return ap


def main() -> None:
    args = build_parser().parse_args()

    env_cfg = HireRLConfig(
        Nw=args.Nw, Nf=args.Nf, d=args.d,
        horizon=args.num_periods + HORIZON_BUFFER,
        sigma_interview=args.sigma_interview,
        sigma_match=args.sigma_match,
        lambda_reveal=args.lambda_reveal,
        revelation_model=args.revelation_model,
        sigma_reveal=args.sigma_reveal,
        outside_option=args.outside_option,
        non_negative_features=args.non_negative_features,
        allow_on_the_job_search=args.allow_on_the_job_search,
        interview_mode=args.interview_mode,
        # We compute our own metrics once per period on the settled snapshot.
        # Leaving this on would make the env run three deferred-acceptance
        # solves at every one of the five phases and throw them away -- 15 per
        # period, the dominant cost at Nw = Nf = 100.
        compute_settled_metrics=False,
    )
    env = HireRLEnv(env_cfg)

    core = BanditCoreConfig(
        occupancy=args.occupancy,
        sample_source=args.sample_source,
        firm_policy=args.firm_policy,
        sigma_source=args.sigma_source,
        quit_only_if_attainable=args.quit_only_if_attainable,
        friction_every=args.friction_every,
        record_diagnostics=not args.no_diagnostics,
        verbose=not args.quiet,
    )

    if args.algo == "ucb_d4":
        policy = UCBD4Policy(UCBD4Config(
            gamma=args.gamma, beta=args.beta, c_radius=args.c_radius,
            phase_scale=args.phase_scale,
        ))
    else:
        policy = CATSPolicy(CATSConfig(
            lam=args.lam, c_post=args.c_post,
            use_unit_variance=args.unit_variance,
            prior_mean_mode=args.prior_mean_mode, prior_sd=args.prior_sd,
            use_plausible_set=not args.no_plausible_set,
        ))

    print(f"[{args.algo}] {args.Nw}x{args.Nf} d={args.d} "
          f"T={args.num_periods} seeds={args.num_seeds} "
          f"sigma_int={args.sigma_interview} occupancy={args.occupancy} "
          f"samples={args.sample_source} reveal={args.revelation_model}")

    driver = BanditDriver(
        env, num_seeds=args.num_seeds,
        base_rng=jax.random.PRNGKey(args.seed),
        policy=policy, core=core,
        num_periods=args.num_periods,
        unified_seeds=args.unified_seeds,
    )
    history = driver.run()

    T = history["market_periods"]
    wall = history["wall_seconds"]
    print(f"[{args.algo}] done in {wall:.1f}s "
          f"({args.num_seeds * T / max(wall, 1e-9):.0f} seed-periods/s)")
    fe = history["final_estimator"]
    print(f"[{args.algo}] estimator: mu_bias={fe['mu_bias']:+.4f} "
          f"abs_err={fe['mu_abs_err']:.4f} "
          f"rank_agreement={fe['rank_agree']:.3f} "
          f"sampled={fe['frac_sampled']:.3f}")
    c = history["counters"]
    print(f"[{args.algo}] counters: quits={c['n_quits']:.0f} "
          f"releases={c['n_poach_releases']:.0f} "
          f"blocked_aims={c['n_blocked_aims']:.0f} "
          f"sched_misses={c['sched_misses']:.0f} "
          f"oracle_calls={c['oracle_calls']:.0f}")
    if c["sched_misses"] > 0:
        print(f"[{args.algo}] WARNING: {c['sched_misses']:.0f} accepted pairs "
              f"never appeared in tentative_matched -- an emitted action was "
              f"voided by the env. This is an encoding bug, not a market "
              f"outcome; run test_bandit_core.py.")

    if args.out_dir:
        out_dir = Path(args.out_dir)
        write_outputs(history, out_dir, args)
        if not args.no_plots:
            plot_quicklook(history, out_dir)
        print(f"[{args.algo}] outputs written to {out_dir}/")


if __name__ == "__main__":
    main()
