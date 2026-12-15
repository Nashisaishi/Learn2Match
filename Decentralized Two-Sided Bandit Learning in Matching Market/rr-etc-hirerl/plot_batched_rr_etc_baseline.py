"""Batched Round-Robin ETC runner that writes CA-ETC-compatible CSVs.

Counterpart to ``learn2match/ca-etc-hirerl/plot_batched_ca_etc_baseline.py``:
same underscore-style CLI, same output schema, so an RR-ETC run drops into the
existing figure pipeline next to CA-ETC / PPO / MAPPO.

Unlike ``compare_rr_vs_ca.py`` (which runs BOTH baselines on paired markets and
emits its own ``rr_mean`` / ``ca_mean`` columns), this script runs RR-ETC alone
and emits the standard set consumed by ``plot_multiseed_ci.py``:

    cumulative_regret_welfare.csv   cum_regret_{w,f}[_committed], cum_social_welfare
    cumulative_friction.csv         cum_friction_loss
    cumulative_social_welfare.csv   per-period SW (+ committed_* columns)

Both gauges are written. ``--gauge committed`` downstream reads the
``*_committed`` columns, which count ``state.matched`` only and therefore read
0 while RR-ETC explores -- the same convention CA-ETC follows, so the two
baselines are measured with one ruler.

Example (100x100, matching the CA-ETC baseline command):

    JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=1 \\
    python "Decentralized Two-Sided Bandit Learning in Matching Market/rr-etc-hirerl/plot_batched_rr_etc_baseline.py" \\
        --Nw 100 --Nf 100 --d 3 --horizon 800 --num_seeds 32 \\
        --sigma_interview 1 --sigma_match 0.6 --lambda_reveal 1 \\
        --non_negative_features --outside_option=-1e9 \\
        --seed 1 --run_name rr_etc_100x100_cap \\
        --out_dir ./eval_runs/rr_etc_100x100_cap

NOTE Round-Robin ETC requires ``Nw <= Nf``.

NOTE on ``--unified_seeds``: without it, per-seed markets are derived the way
``BatchedCAETCBaseline`` does *by default*, which differs from the derivation
``eval_and_plot.py`` uses for PPO / MAPPO. Pass the flag (and pass it to the
CA-ETC runner too) to make all four methods see bit-identical markets --
required for any paired-across-markets test.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import jax
import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "learn2match")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hirerl.config import HireRLConfig
from hirerl.env import HireRLEnv

from examples.plot_helpers import save_batched_cumulative_csvs

from batched_rr_etc import BatchedRoundRobinETC
from rr_etc_baseline import RRETCConfig

# The env must outlive the baseline's last recorded period; CA-ETC's runner
# uses the same buffer so an off-by-a-few horizon never truncates the tail.
HORIZON_BUFFER = 5

# (panel slug, effective history key, committed history key or None, title)
# friction_loss has no committed twin -- it depends only on ref_matched and the
# belief-induced matching, so both gauges give the identical number.
PANELS = [
    ("cumulative_worker_regret", "regret_w_total", "regret_w_total_committed",
     "Cumulative Worker Regret"),
    ("cumulative_firm_regret", "regret_f_total", "regret_f_total_committed",
     "Cumulative Firm Regret"),
    ("cumulative_social_welfare", "social_welfare", "social_welfare_committed",
     "Cumulative Social Welfare"),
    ("cumulative_friction_loss", "friction_loss", None,
     "Cumulative Friction Loss"),
]


def _cum_stats(arr_ST: np.ndarray):
    """Cumulative-over-t, then seed mean and 95% normal-approx CI band."""
    cum = np.cumsum(np.asarray(arr_ST, dtype=np.float64), axis=1)   # (S, T)
    n = cum.shape[0]
    mean = cum.mean(axis=0)
    half = 1.96 * cum.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    return mean, mean - half, mean + half


def make_gauge_figures(history, gauge: str, out_dir: Path) -> list:
    """Write one figure per metric, showing the requested gauge(s).

    ``gauge`` is ``effective``, ``committed`` or ``both``. Round-Robin ETC
    NOOPs RETENTION while exploring, so the committed curve sits at 0 until
    the commit transition; plotting both makes that phase boundary visible
    instead of leaving a flat line unexplained.
    """
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size":         45,
        "axes.titlesize":    35,
        "axes.labelsize":    12,
        "xtick.labelsize":   25,
        "ytick.labelsize":   25,
        "legend.fontsize":   20,
    })

    t = np.asarray(history["t"])
    want = ("effective", "committed") if gauge == "both" else (gauge,)
    written = []

    for slug, eff_key, comm_key, title in PANELS:
        series = []
        if comm_key is None:
            # Gauge-independent metric (friction loss): identical under either
            # gauge, so draw it as a single line whatever --gauge asked for.
            # Gating it on `want` would silently drop the panel under
            # --gauge committed, since there is no *_committed column to find.
            if eff_key in history:
                series.append(
                    (_cum_stats(history[eff_key]), "gauge-independent", "C1", "-"))
        else:
            if "effective" in want and eff_key in history:
                series.append((_cum_stats(history[eff_key]), "effective", "C1", "-"))
            if "committed" in want and comm_key in history:
                series.append((_cum_stats(history[comm_key]), "committed", "C0", "--"))
        if not series:
            print(f"  [skip] {slug}: no data for gauge={gauge}")
            continue

        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        for (mean, lo, hi), label, colour, ls in series:
            ax.plot(t, mean, label=label, color=colour, linewidth=1.8, linestyle=ls)
            ax.fill_between(t, lo, hi, color=colour, alpha=0.18, linewidth=0,
                            label=f"_{label} 95% CI")
        ax.set_title(title)
        ax.set_xlabel("market period")
        ax.set_ylabel(title.replace("Cumulative ", "cumulative ").lower())
        # tight_layout shrinks the axes at these font sizes; pin the tick count
        # so the curve maximum always carries a label.
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
        ax.grid(alpha=0.3)
        ax.legend(loc="best")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            p = out_dir / f"{slug}.{ext}"
            fig.savefig(p, format=ext, bbox_inches="tight",
                        **({"dpi": 120} if ext == "png" else {}))
            written.append(p)
        plt.close(fig)
        finals = ", ".join(f"{lbl}={st[0][-1]:,.0f}" for st, lbl, _, _ in series)
        print(f"  plotted {slug}  ({finals})")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # --- market ---------------------------------------------------------
    parser.add_argument("--Nw", type=int, default=5)
    parser.add_argument("--Nf", type=int, default=5)
    parser.add_argument("--d", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--num_seeds", type=int, default=32,
                        help="Number of parallel seeds (= leading vmap dim).")
    parser.add_argument("--seed", type=int, default=0,
                        help="Base PRNG seed (each parallel seed gets a derived sub-key).")
    parser.add_argument("--sigma_interview", type=float, default=0.3)
    parser.add_argument("--sigma_match", type=float, default=0.1)
    parser.add_argument("--lambda_reveal", type=float, default=1.0)
    parser.add_argument(
        "--revelation_model", choices=["scaled_noisy", "shrinking_noise", "carryover"],
        default="scaled_noisy",
        help="How the post-retention belief depends on tenure. 'scaled_noisy' (default, unchanged) uses sigmoid(lambda*tau)*x + N(0, sigma_match): biased at low tenure, and the noise never shrinks so beliefs do not converge. 'shrinking_noise' uses x + exp(-lambda*tau)*N(0, sigma_reveal): unbiased at every tenure with variance going to zero, so beliefs converge to the latent profile and expected reward stops growing with tenure on its own. Must match between training and eval.",
    )
    parser.add_argument(
        "--sigma_reveal", type=float, default=3.0,
        help="Tenure-zero noise scale under --revelation_model shrinking_noise. Ignored under scaled_noisy, which uses --sigma_match instead.",
    )
    parser.add_argument(
        "--outside_option", type=float, default=0.0,
        help="Reservation utility threshold used by reference_match and "
             "belief_induced_match. Pass a very negative value (e.g. -1e9) to "
             "disable, matching the original paper's no-outside-option setup.")
    parser.add_argument(
        "--non_negative_features", action="store_true",
        help="Sample x and y as half-normal (|N(0, 1)|) so every pair has "
             "x.y >= 0.")

    # --- RR-ETC algorithm knobs ----------------------------------------
    parser.add_argument("--L", type=float, default=1.0,
                        help="Exploration granularity multiplier.")
    parser.add_argument("--c_radius", type=float, default=1.0,
                        help="Multiplier on the calibrated confidence radius.")
    parser.add_argument("--eps_w", type=float, default=0.0,
                        help="Worker-side indifference tolerance.")
    parser.add_argument("--eps_f", type=float, default=0.0,
                        help="Firm-side gate significance.")
    parser.add_argument("--no_gate", action="store_true",
                        help="Disable the arm-readiness gate on commits.")
    parser.add_argument("--no_strict", action="store_true",
                        help="Do not raise on a commit that mismatches the "
                             "true stable matching.")
    parser.add_argument("--no_friction", action="store_true",
                        help="Skip friction_loss (one DA per period). Leaves "
                             "cumulative_friction.csv unwritten.")

    # --- output ---------------------------------------------------------
    parser.add_argument("--out_dir", type=str, required=True,
                        help="Directory for the CSVs and figures.")
    parser.add_argument("--gauge", choices=["both", "effective", "committed"],
                        default="both",
                        help="Which gauge(s) to draw. 'both' (default) overlays "
                             "them so the exploration phase -- where committed "
                             "reads 0 because RR-ETC NOOPs RETENTION -- is "
                             "visible rather than an unexplained flat line. "
                             "Both gauges are always written to the CSVs "
                             "regardless of this flag.")
    parser.add_argument("--no_plots", action="store_true",
                        help="Write CSVs only.")
    parser.add_argument("--unified_seeds", action="store_true",
                        help="Derive per-seed markets the way eval_and_plot.py "
                             "does, so the 32 markets are bit-identical to the "
                             "PPO / MAPPO evaluation (and to CA-ETC run with "
                             "the same flag). Required for paired-across-market "
                             "comparisons; off by default to keep older runs "
                             "reproducible.")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--wandb_entity", default=None)
    parser.add_argument("--wandb_project", default="hireRL")
    parser.add_argument("--run_name", default=None)
    args = parser.parse_args()

    if args.Nw > args.Nf:
        raise SystemExit(
            f"Round-Robin ETC requires Nw <= Nf; got Nw={args.Nw}, Nf={args.Nf}.")

    env_horizon = args.horizon + HORIZON_BUFFER
    config = HireRLConfig(
        Nw=args.Nw, Nf=args.Nf, d=args.d, horizon=env_horizon,
        sigma_interview=args.sigma_interview,
        sigma_match=args.sigma_match,
        lambda_reveal=args.lambda_reveal,
        outside_option=args.outside_option,
        non_negative_features=args.non_negative_features,
        revelation_model=args.revelation_model,
        sigma_reveal=args.sigma_reveal,
    )
    env = HireRLEnv(config)

    rr_cfg = RRETCConfig(
        L=args.L, c_radius=args.c_radius,
        eps_w=args.eps_w, eps_f=args.eps_f,
        gate_enabled=not args.no_gate,
        strict_checks=not args.no_strict,
        compute_friction=not args.no_friction,
        verbose=not args.quiet,
    )

    use_wandb = not args.no_wandb
    if use_wandb:
        import wandb
        run_name = args.run_name or (
            f"rr-etc-batched-{args.Nw}x{args.Nf}-h{args.horizon}-N{args.num_seeds}-"
            f"seed{args.seed}-{datetime.now():%Y%m%d-%H%M%S}"
        )
        wandb.init(
            entity=args.wandb_entity, project=args.wandb_project, name=run_name,
            config={
                "algorithm": "rr_etc_batched",
                "num_seeds": args.num_seeds,
                "Nw": args.Nw, "Nf": args.Nf, "d": args.d,
                "baseline_horizon": args.horizon,
                "env_horizon": env_horizon,
                "seed": args.seed,
                "sigma_interview": args.sigma_interview,
                "sigma_match": args.sigma_match,
                "lambda_reveal": args.lambda_reveal,
                "outside_option": float(config.outside_option),
                "non_negative_features": args.non_negative_features,
                "L": args.L, "c_radius": args.c_radius,
                "eps_w": args.eps_w, "eps_f": args.eps_f,
                "gate_enabled": rr_cfg.gate_enabled,
            },
        )

    print(f"Batched RR-ETC: N={args.num_seeds} seeds, Nw={args.Nw}, Nf={args.Nf}, "
          f"d={args.d}, horizon={args.horizon}, L={args.L}, c_radius={args.c_radius}")

    baseline = BatchedRoundRobinETC(
        env=env,
        num_seeds=args.num_seeds,
        base_rng=jax.random.PRNGKey(args.seed),
        cfg=rr_cfg,
        unified_seeds=args.unified_seeds,
    )

    t0 = time.perf_counter()
    history = baseline.run()

    # BatchedRoundRobinETC takes its period count from ``env.horizon``, which
    # carries HORIZON_BUFFER, so it records a few periods past the requested
    # --horizon. CA-ETC's driver takes an explicit horizon and stops at
    # exactly --horizon; trim to match, otherwise the two baselines land on
    # different t grids and plot_multiseed_ci.py drops RR-ETC from the merged
    # CSV ("t grid differs from PPO").
    _T_req = int(args.horizon)
    if len(np.asarray(history["t"])) > _T_req:
        for _k, _v in list(history.items()):
            _a = np.asarray(_v) if not np.isscalar(_v) else None
            if _a is None or _a.ndim == 0:
                continue
            if _k == "t" and _a.ndim == 1:
                history[_k] = _a[:_T_req]
            elif _a.ndim == 2 and _a.shape[1] > _T_req:
                history[_k] = _a[:, :_T_req]
    # Block until the device is done so timing reflects compute, not dispatch.
    jax.block_until_ready(history["regret_w_total"])
    elapsed = time.perf_counter() - t0
    T = int(np.asarray(history["regret_w_total"]).shape[1])
    print(f"Completed in {elapsed:.1f}s (market_periods={T}, "
          f"num_seeds={args.num_seeds}). "
          f"Throughput: {args.num_seeds * T / elapsed:.0f} seed-periods/sec.")
    print(f"  all-settled seeds: {history['n_all_settled']}/{args.num_seeds}, "
          f"matching the true stable matching: {history['n_correct']}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_paths = save_batched_cumulative_csvs(history, out_dir)
    for name, path in csv_paths.items():
        print(f"  saved {name}: {path}")

    fig_paths = []
    if not args.no_plots:
        fig_paths = make_gauge_figures(history, args.gauge, out_dir)

    if use_wandb:
        import wandb
        cum_reg_w = np.cumsum(np.asarray(history["regret_w_total"]), axis=1)
        cum_reg_f = np.cumsum(np.asarray(history["regret_f_total"]), axis=1)
        for idx, t in enumerate(np.asarray(history["t"])):
            log = {"market_period": int(t)}
            for key in ("regret_w_total", "regret_f_total",
                        "social_welfare", "match_rate"):
                if key in history:
                    arr = np.asarray(history[key])[:, idx]
                    log[f"agg/{key}_mean"] = float(arr.mean())
                    log[f"agg/{key}_std"] = float(arr.std())
            for key, arr in (("cum_regret_w", cum_reg_w), ("cum_regret_f", cum_reg_f)):
                log[f"cum/{key}_mean"] = float(arr[:, idx].mean())
                log[f"cum/{key}_std"] = float(arr[:, idx].std())
            wandb.log(log)
        for p in fig_paths:
            if p.suffix == ".png":
                wandb.log({f"plot/{p.stem}": wandb.Image(str(p))})
        for path in list(csv_paths.values()) + fig_paths:
            wandb.save(str(path), base_path=str(out_dir), policy="now")
        wandb.finish()

    print(f"\nAll RR-ETC outputs written to {out_dir}")


if __name__ == "__main__":
    main()
