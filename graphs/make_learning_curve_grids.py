"""Learning-curve grids for the IPPO / MAPPO training runs.

One figure per market size, all on the asymmetric-preference environment:

    20x20,   T=600, 6 train seeds:  no noise | sigmoid | shrinking noise
    100x100, T=800, 5 train seeds:             sigmoid | shrinking noise

Columns are the feedback settings, rows are the five metrics of the evaluation
figures (worker regret, firm regret, friction loss, execution loss, social
welfare), and every panel holds IPPO and MAPPO. The long-horizon figures have
no learning curve: they evaluate the T=800 policies without retraining.

Data: the ``*_learning_curve.npz`` each trainer writes. At every checkpoint
the trainer evaluates the current policy on 16 markets and stores each metric
per market and per period, shape (checkpoints, 16, T). A point on a curve is
the total over the T periods of an episode, averaged over the 16 markets, so
its scale is that of the right edge of the evaluation figures (which use 32
other markets, so the two do not coincide). Bands are 95% Student-t intervals
across train seeds.

    friction_loss, execution_loss, social_welfare_true, social_welfare_da_ref
        valued at the true pair values, as in the evaluation figures;
        friction + execution = regret_true_total at every period.
    regret_w_total, regret_f_total
        the only per-side regret the trainer logs. It values a held match at
        the reward the agent observed, not at the true pair value. With no
        noise the two are the same number; under shrinking noise the observed
        reward is unbiased; under the sigmoid model it is scaled down at low
        tenure, so this regret is a little above the true-value one. The
        script prints the gap, measured on the mean of the two sides against
        regret_true_total, for every setting.

Usage (from the repo root, after the five training runs):
    python graphs/make_learning_curve_grids.py

Reads ``<runs_root>/examples/plots/ippo_asym_*_learning_curve.npz`` and
``<runs_root>/mappo-hirerl/plots/mappo_asym_*_learning_curve.npz``
(``--runs_root`` defaults to ``learn2match``, where the trainers write them).

Writes into ``eval_runs/figures/learning_curves/`` (``--out_dir``):
    learning_curves_20x20_grid.pdf     learning_curves_20x20.csv
    learning_curves_100x100_grid.pdf   learning_curves_100x100.csv

Dependencies: numpy, scipy, pandas, matplotlib.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

# The font block of graphs/make_gt_pdfs.py, so these grids match the
# evaluation grids they sit next to. fonttype 42 keeps Type 3 fonts out of the
# PDF, which the AAAI author kit rejects.
mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size":         45,
    "axes.titlesize":    35,
    "axes.labelsize":    25,
    "xtick.labelsize":   25,
    "ytick.labelsize":   25,
    "legend.fontsize":   20,
})

# Each trainer writes <run_name>_learning_curve.npz into the plots/ folder
# next to its own script; --runs_root is the folder that holds both.
IPPO_DIR, MAPPO_DIR = "examples/plots", "mappo-hirerl/plots"

# size -> [(setting key, column title, run-name stem)]
SETTINGS: Dict[str, List[Tuple[str, str, str]]] = {
    "20x20": [
        ("no_noise", "Low Noise", "asym_nonoise_20x20"),
        ("sigmoid", "Sigmoid Revelation", "asym_20x20"),
        ("shrinking_noise", "Shrinking Noise", "asym_shrink_20x20"),
    ],
    "100x100": [
        ("sigmoid", "Sigmoid Revelation", "asym_100x100"),
        ("shrinking_noise", "Shrinking Noise", "asym_shrink_100x100"),
    ],
}
EXPECTED_SEEDS = {"20x20": 6, "100x100": 5}

# (metric key, npz key, y label, basis)
METRICS = [
    ("worker_regret", "regret_w_total", "worker regret", "observed reward"),
    ("firm_regret", "regret_f_total", "firm regret", "observed reward"),
    ("friction_loss", "friction_loss", "friction loss", "true value"),
    ("execution_loss", "execution_loss", "execution loss", "true value"),
    ("social_welfare", "social_welfare_true", "social welfare", "true value"),
]

# Colours and line styles of make_gt_pdfs.py; the markers sit on checkpoints
# and keep the two methods apart without colour.
METHODS = [
    ("ippo", "IPPO", IPPO_DIR, "C1", "-", "o"),
    ("mappo", "MAPPO", MAPPO_DIR, "C4", "--", "s"),
]
REF_LABEL = "Worker-Optimal Stable Matching"
# Width of every grid in inches; see _plot.
FIG_WIDTH = 16.0


def _load_group(pattern: str, want_seeds: int) -> Dict[str, np.ndarray]:
    """Per-seed episode totals for one method in one setting.

    Returns ``env_steps`` (checkpoints,) and, for each npz key used, an array
    (seeds, checkpoints): the sum over the T periods, averaged over the 16
    evaluation markets."""
    files = sorted(glob.glob(pattern))
    if len(files) != want_seeds:
        raise SystemExit(f"{pattern}: {len(files)} files, expected {want_seeds}")
    keys = [m[1] for m in METRICS] + ["regret_true_total", "social_welfare_da_ref"]
    out: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    steps = None
    for path in files:
        with np.load(path) as z:
            s = np.asarray(z["env_steps"], dtype=np.int64)
            if steps is None:
                steps = s
            elif not np.array_equal(steps, s):
                raise SystemExit(f"{path}: checkpoint grid differs from the first seed")
            for k in keys:
                a = np.asarray(z[k], dtype=np.float64)      # (checkpoints, markets, T)
                out[k].append(a.sum(axis=2).mean(axis=1))
    result = {k: np.stack(v) for k, v in out.items()}
    result["env_steps"] = steps
    return result


def _mean_ci(per_seed: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean, sample std and the 95% Student-t interval across seeds (axis 0)."""
    n = per_seed.shape[0]
    mean = per_seed.mean(axis=0)
    std = per_seed.std(axis=0, ddof=1)
    half = stats.t.ppf(0.975, n - 1) * std / np.sqrt(n)
    return mean, std, mean - half, mean + half


def _collect(size: str, root: str) -> pd.DataFrame:
    """Long table of every curve of one market size."""
    rows = []
    for setting, title, stem in SETTINGS[size]:
        groups = {}
        for key, _label, folder, *_ in METHODS:
            groups[key] = _load_group(
                f"{root}/{folder}/{key}_{stem}_s*_learning_curve.npz", EXPECTED_SEEDS[size])
        steps = groups["ippo"]["env_steps"]
        if not np.array_equal(steps, groups["mappo"]["env_steps"]):
            raise SystemExit(f"{size} {setting}: IPPO and MAPPO checkpoint grids differ")
        # Both methods are evaluated on the same 16 markets, so the stable
        # matching's welfare is one number per setting.
        ref = groups["ippo"]["social_welfare_da_ref"]
        if not np.allclose(ref, groups["mappo"]["social_welfare_da_ref"].mean(), rtol=1e-4):
            raise SystemExit(f"{size} {setting}: IPPO and MAPPO evaluation markets differ")
        ref_value = float(ref.mean())

        for key, label, *_ in METHODS:
            g = groups[key]
            side_mean = (g["regret_w_total"] + g["regret_f_total"]) / 2.0
            gap = (side_mean.mean(axis=0) - g["regret_true_total"].mean(axis=0)) \
                / g["regret_true_total"].mean(axis=0)
            print(f"  {size:8s} {setting:16s} {label:5s} per-side regret vs true-value regret: "
                  f"{gap[0]:+.2%} first checkpoint, {gap[-1]:+.2%} last, "
                  f"{np.abs(gap).max():.2%} largest")

        for metric, npz_key, _ylabel, basis in METRICS:
            for i, step in enumerate(steps):
                row = {"size": size, "setting": setting, "metric": metric, "basis": basis,
                       "env_steps": int(step)}
                for key, *_ in METHODS:
                    mean, std, lo, hi = _mean_ci(groups[key][npz_key])
                    row.update({f"{key}_mean": mean[i], f"{key}_std": std[i],
                                f"{key}_ci_lo": lo[i], f"{key}_ci_hi": hi[i]})
                if metric == "social_welfare":
                    row["da_ref_mean"] = ref_value
                rows.append(row)
    return pd.DataFrame(rows)


def _plot(size: str, table: pd.DataFrame, legend_fontsize: float) -> plt.Figure:
    settings = SETTINGS[size]
    n_rows, n_cols = len(METRICS), len(settings)
    # Every grid is FIG_WIDTH wide whatever its number of columns, so that at
    # \linewidth in a single text column the text comes out at the size it has
    # in the evaluation grids (14.8 in wide). Two columns give cells as wide
    # as a one-panel figure (8 in); three give 5.3 in. Only the top row
    # carries a title and only the bottom row an x label, so the cells can be
    # a little flatter than a one-panel figure.
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(FIG_WIDTH, 4.3 * n_rows),
                             sharex=True, sharey="row", squeeze=False)
    handles: Dict[str, object] = {}
    for c, (setting, title, _stem) in enumerate(settings):
        for r, (metric, _npz_key, ylabel, _basis) in enumerate(METRICS):
            ax = axes[r][c]
            df = table[(table.setting == setting) & (table.metric == metric)]
            x = df["env_steps"].to_numpy() / 1e6
            # A marker on every checkpoint when there are few, else every fifth.
            every = 1 if len(x) <= 12 else 5
            for key, label, _folder, color, linestyle, marker in METHODS:
                line, = ax.plot(x, df[f"{key}_mean"].to_numpy(), label=label, color=color,
                                linewidth=1.8, linestyle=linestyle, marker=marker,
                                markersize=8, markevery=every)
                ax.fill_between(x, df[f"{key}_ci_lo"].to_numpy(), df[f"{key}_ci_hi"].to_numpy(),
                                color=color, alpha=0.18, linewidth=0, label=f"_{label} 95% CI")
                handles.setdefault(label, line)
            if metric == "social_welfare":
                ref = ax.axhline(float(df["da_ref_mean"].iloc[0]), color="green",
                                 linewidth=1.8, linestyle="-", label=REF_LABEL)
                handles.setdefault(REF_LABEL, ref)
            if r == 0:
                ax.set_title(title)
            if r == n_rows - 1:
                ax.set_xlabel("environment steps (millions)")
            if c == 0:
                ax.set_ylabel(ylabel)
            ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
            ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
            ax.grid(alpha=0.3)
    fig.align_ylabels(axes[:, 0])
    # tight_layout pads are multiples of font.size (45): the default outer pad
    # of 1.08 would leave two thirds of an inch between the x labels and the
    # legend below them.
    fig.tight_layout(pad=0.4, h_pad=0.5, w_pad=0.5)
    # One legend for the whole figure, under the bottom row. Thicker, longer
    # handles keep the dash patterns apart, as in the evaluation grids.
    legend = fig.legend(list(handles.values()), list(handles.keys()), loc="upper center",
                        bbox_to_anchor=(0.5, 0.0), ncol=len(handles), fontsize=legend_fontsize,
                        handlelength=2.6, borderpad=0.5, columnspacing=1.5)
    for line in legend.get_lines():
        line.set_linewidth(3.0)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs_root", default="learn2match",
                        help="Folder holding examples/plots/ and mappo-hirerl/plots/ "
                             "with the trainers' *_learning_curve.npz files.")
    parser.add_argument("--out_dir", type=Path,
                        default=Path("eval_runs/figures/learning_curves"))
    parser.add_argument("--sizes", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    parser.add_argument("--legend_fontsize", type=float, default=28.0,
                        help="Legend text size; 28 is what the evaluation grids ended up with.")
    parser.add_argument("--png", action="store_true",
                        help="Also save a PNG of each grid, for a quick look.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        table = _collect(size, args.runs_root)
        csv_path = args.out_dir / f"learning_curves_{size}.csv"
        table.to_csv(csv_path, index=False)
        fig = _plot(size, table, args.legend_fontsize)
        pdf_path = args.out_dir / f"learning_curves_{size}_grid.pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
        if args.png:
            fig.savefig(pdf_path.with_suffix(".png"), bbox_inches="tight", dpi=40)
        width, height = fig.get_size_inches()
        plt.close(fig)
        print(f"  wrote {pdf_path} ({width:.0f} x {height:.1f} in before the tight crop) and {csv_path}")


if __name__ == "__main__":
    main()
