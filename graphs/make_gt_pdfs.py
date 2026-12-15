"""Render the ground-truth-metric PDFs from one plot_multiseed_ci.py output.

Reads the CSVs written by ``learn2match/examples/plot_multiseed_ci.py`` in
``--csv_dir``:

    cumulative_regret_true.csv           Regret_actual
    cumulative_friction_loss.csv         Friction Loss
    cumulative_execution_loss.csv        Execution Loss
    cumulative_social_welfare_true.csv   SW_actual
    cumulative_worker_regret_true.csv    Worker Regret   (asymmetric runs only)
    cumulative_firm_regret_true.csv      Firm Regret     (asymmetric runs only)
    friction_loss_per_period.csv         Friction Loss in each period

All of them value the executed matching at the true pair values, so
Regret_actual = Friction Loss + Execution Loss at every period. Under
asymmetric preferences Regret_actual, Friction Loss and Execution Loss are the
mean of the worker side and the firm side, and the two ``*_regret_true`` files
are those two sides of Regret_actual. The belief-valued panels the same run
also writes (``cumulative_worker_regret.csv`` / ``cumulative_firm_regret.csv``
/ belief SW) are left out on purpose. A file that is missing is skipped, so a
shared-preference directory still gives its four PDFs.

Columns: ``t, ppo_mean, ppo_std, ppo_ci_lo, ppo_ci_hi``, plus ``mappo_*`` when
``plot_multiseed_ci.py`` ran with ``--mappo_eval_root``, ``caetc_mean`` /
``rretc_mean`` with ``--ca_etc_dir`` / ``--rr_etc_dir``, ``ucbd4_mean`` /
``cats_mean`` with ``--ucbd4_dir`` / ``--cats_dir``, and ``da_ref_mean`` on
the SW one. Every series is drawn only when its column is present.

NOTE these values are ALREADY cumulative over market periods -- each row is
the running total up to period ``t`` -- so there is no ``x num_periods``
rescaling. The exception is ``friction_loss_per_period``: each row is that
period's loss, the slope of the cumulative friction curve.

PPO and MAPPO each get a 95% CI band across train seeds. The baselines (CA-ETC,
RR-ETC, UCB-D4, CA-TS) get a bare mean line: they have no training RNG, so a
band there would measure env sampling variance instead and would not be
comparable.

Usage (from the repo root):
    python3 graphs/make_gt_pdfs.py --csv_dir eval_runs/figures/20x20
    python3 graphs/make_gt_pdfs.py --csv_dir DIR --out_dir /tmp/pdfs

One baseline on its own (no PPO / MAPPO series), straight from its run
directory, e.g. RR-ETC at a horizon long enough for it to commit:
    python3 graphs/make_gt_pdfs.py --baseline_dir eval_runs/rr_etc_asym_100x100_T60k \
        --baseline rretc --out_dir eval_runs/figures/rr_etc_100x100_T60k
This reads the committed-gauge columns the run wrote, saves the same per-panel
CSVs into ``--out_dir`` and prints the first period with a committed match.

All five ground-truth panels of one figure on one page, two per row over three
rows, with a single legend in the bottom-right cell:
    python3 graphs/make_gt_pdfs.py --csv_dir eval_runs/figures/20x20 \
        --mappo_label MAPPO --grid_pdf 20x20_grid.pdf --grid_only
``--grid_only`` leaves the one-panel PDFs already in the directory untouched.

Dependencies: pandas, matplotlib.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

# Times New Roman everywhere with serif fallbacks if the font is unavailable on
# the system. mathtext.fontset = 'stix' keeps math glyphs visually consistent
# with Times. The sizes are the same in every figure script, so panels line
# up across the paper.
# fonttype 42 embeds the text as TrueType. matplotlib's default (3) embeds
# Type 3 fonts, which the AAAI author kit rejects, figures included.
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

# (csv_filename, pdf_filename, ylabel, title) -- kept in plot order.
# The y labels drop the "cumulative" the titles already carry: at
# axes.labelsize 25, "cumulative execution loss" is taller than the axes, and
# savefig's tight bbox cut its last letter off.
SPECS = [
    (
        "cumulative_regret_true.csv",
        "cumulative_regret_true.pdf",
        "regret",
        "Cumulative Regret",
    ),
    (
        "cumulative_friction_loss.csv",
        "cumulative_friction_loss.pdf",
        "friction loss",
        "Cumulative Friction Loss",
    ),
    (
        "cumulative_execution_loss.csv",
        "cumulative_execution_loss.pdf",
        "execution loss",
        "Cumulative Execution Loss",
    ),
    (
        "cumulative_social_welfare_true.csv",
        "cumulative_social_welfare_true.pdf",
        "social welfare",
        "Cumulative Social Welfare",
    ),
    (
        "cumulative_worker_regret_true.csv",
        "cumulative_worker_regret_true.pdf",
        "worker regret",
        "Cumulative Worker Regret",
    ),
    (
        "cumulative_firm_regret_true.csv",
        "cumulative_firm_regret_true.pdf",
        "firm regret",
        "Cumulative Firm Regret",
    ),
    (
        "friction_loss_per_period.csv",
        "friction_loss_per_period.pdf",
        "friction loss",
        "Friction Loss per Period",
    ),
]

# --baseline_dir mode: where each panel's series sits in ONE baseline run
# directory, as (csv file, column). Committed gauge throughout, i.e. what
# plot_multiseed_ci.py --gauge committed picks for the baselines.
BASELINE_SOURCES = {
    "cumulative_regret_true.csv":
        ("cumulative_regret_welfare.csv", "cum_regret_true_committed_mean"),
    "cumulative_friction_loss.csv":
        ("cumulative_friction.csv", "cum_friction_loss_mean"),
    "cumulative_execution_loss.csv":
        ("cumulative_regret_welfare.csv", "cum_execution_loss_committed_mean"),
    "cumulative_social_welfare_true.csv":
        ("cumulative_regret_welfare.csv", "cum_social_welfare_true_committed_mean"),
    "cumulative_worker_regret_true.csv":
        ("cumulative_sides.csv", "cum_regret_true_w_mean"),
    "cumulative_firm_regret_true.csv":
        ("cumulative_sides.csv", "cum_regret_true_f_mean"),
    "friction_loss_per_period.csv":
        ("friction_loss.csv", "friction_loss_mean"),
}


# --grid_pdf: the five panels, row by row; the sixth cell holds the legend.
GRID_ORDER = [
    "cumulative_worker_regret_true.csv", "cumulative_firm_regret_true.csv",
    "cumulative_friction_loss.csv", "cumulative_execution_loss.csv",
    "cumulative_social_welfare_true.csv",
]


def _baseline_frame(run_dir: Path, slug: str, csv_name: str) -> Optional[pd.DataFrame]:
    """One panel's frame (``t``, ``<slug>_mean``) for a single baseline run."""
    src_csv, src_col = BASELINE_SOURCES[csv_name]
    src = run_dir / src_csv
    if not src.is_file():
        return None
    raw = pd.read_csv(src)
    if src_col not in raw.columns:
        return None
    df = pd.DataFrame({"t": raw["t"], f"{slug}_mean": raw[src_col]})
    if csv_name == "cumulative_social_welfare_true.csv":
        # The worker-optimal stable matching's welfare, which the run stores
        # as SW + regret_w + regret_f: the same number in either gauge.
        ref = run_dir / "cumulative_social_welfare.csv"
        if ref.is_file():
            ref_df = pd.read_csv(ref)
            if "cum_da_ref_mean" in ref_df.columns and len(ref_df) == len(df):
                df["da_ref_mean"] = ref_df["cum_da_ref_mean"].to_numpy()
        held = df[f"{slug}_mean"].to_numpy() > 0
        if held.any():
            print(f"  first period with a committed match: t = {int(df['t'][held.argmax()])}")
        else:
            print("  no committed match in any period")
    return df


def _draw_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    title: str,
    ylabel: str,
    refs: Optional[List[Tuple[str, str, str, str]]] = None,
    ppo_label: str = "IPPO",
    mappo_label: str = "MAPPO",
    caetc_label: str = "CA-ETC",
    rretc_label: str = "RR-ETC",
    ucbd4_label: str = "UCB-D4",
    cats_label: str = "CA-TS",
) -> None:
    """Draw one panel's series, title, labels and grid on ``ax``; no legend.

    ``refs``: list of ``(column_name, label, color, linestyle)`` for
    reference lines (no CI band). Used only on the SW plot.
    """
    t = df["t"].to_numpy()

    # Absent only in --baseline_dir mode, which draws one baseline alone.
    if "ppo_mean" in df.columns:
        line, = ax.plot(t, df["ppo_mean"].to_numpy(), label=ppo_label,
                        color="C1", linewidth=1.8)
        ax.fill_between(
            t,
            df["ppo_ci_lo"].to_numpy(),
            df["ppo_ci_hi"].to_numpy(),
            color=line.get_color(), alpha=0.18,
            label=f"_{ppo_label} 95% CI",
        )

    if "mappo_mean" in df.columns:
        ax.plot(t, df["mappo_mean"].to_numpy(), label=mappo_label,
                color="C4", linewidth=1.8, linestyle="--")
        if {"mappo_ci_lo", "mappo_ci_hi"} <= set(df.columns):
            ax.fill_between(
                t,
                df["mappo_ci_lo"].to_numpy(),
                df["mappo_ci_hi"].to_numpy(),
                color="C4", alpha=0.18, linewidth=0,
                label=f"_{mappo_label} 95% CI",
            )

    if "caetc_mean" in df.columns:
        ax.plot(t, df["caetc_mean"].to_numpy(),
                label=caetc_label, color="C0",
                linewidth=1.8, linestyle="--")

    # C5 dash-dot: the same colour/linestyle plot_multiseed_ci.py gives RR-ETC.
    if "rretc_mean" in df.columns:
        ax.plot(t, df["rretc_mean"].to_numpy(),
                label=rretc_label, color="C5",
                linewidth=1.8, linestyle="-.")

    # C6 dashed / C9 dash-dot: what plot_multiseed_ci.py gives UCB-D4 / CA-TS.
    for col, label, color, linestyle in (("ucbd4_mean", ucbd4_label, "C6", "--"),
                                         ("cats_mean", cats_label, "C9", "-.")):
        if col in df.columns:
            ax.plot(t, df[col].to_numpy(), label=label, color=color,
                    linewidth=1.8, linestyle=linestyle)

    for col, label, color, linestyle in (refs or []):
        if col in df.columns:
            ax.plot(t, df[col].to_numpy(),
                    label=label, color=color,
                    linewidth=1.8, linestyle=linestyle)

    ax.set_title(f"{title}")
    ax.set_xlabel("market period")
    ax.set_ylabel(ylabel)
    # At these font sizes tight_layout shrinks the axes enough that the default
    # MaxNLocator(nbins='auto') drops to two y labels, leaving the curve
    # maximum unreadable. Pin the bin count instead.
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
    ax.grid(alpha=0.3)


def _plot_one(
    df: pd.DataFrame,
    title: str,
    ylabel: str,
    refs: Optional[List[Tuple[str, str, str, str]]] = None,
    legend_outside: bool = False,
    **labels: str,
) -> plt.Figure:
    """One panel as its own figure. ``legend_outside`` hangs the legend off the
    right edge of the axes instead of placing it inside them."""
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    _draw_panel(ax, df, title, ylabel, refs=refs, **labels)
    if legend_outside:
        # Five or more series do not fit inside the axes at legend.fontsize 20:
        # the box covers the curves and can run into the title. Lay the axes
        # out first, so they come out the same size as an inside-legend panel,
        # then hang the legend off the right edge; savefig's tight bbox grows
        # to take it in. (set_in_layout(False) would not do: the tight bbox
        # skips such artists, and the legend is cropped away.)
        fig.tight_layout()
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    else:
        ax.legend(loc="best")
        fig.tight_layout()
    return fig


def _plot_grid(
    panels: List[Tuple[pd.DataFrame, str, str, Optional[List[Tuple[str, str, str, str]]]]],
    legend_fontsize: float,
    **labels: str,
) -> Tuple[plt.Figure, float]:
    """Up to five panels, two per row over three rows, each cell the size of a
    one-panel figure. No panel carries a legend: the bottom-right cell holds
    the only one, with every series that appears in any panel. Returns the
    figure and the legend text size that fitted."""
    fig, axes = plt.subplots(3, 2, figsize=(16.0, 15.0))
    cells = list(axes.flat)
    handles, names = [], []
    for ax, (df, title, ylabel, refs) in zip(cells, panels):
        _draw_panel(ax, df, title, ylabel, refs=refs, **labels)
        for handle, name in zip(*ax.get_legend_handles_labels()):
            if name not in names:
                handles.append(handle)
                names.append(name)
    for ax in cells[len(panels):]:
        ax.axis("off")
    renderer = fig.canvas.get_renderer()
    fig.draw_without_rendering()
    # A y axis in the millions prints its "1e6" above the top-left corner of
    # the axes. matplotlib lifts the title over it only when the two overlap,
    # so a title that starts just right of it stays on the same line and the
    # two read as one word. Lift every such title the same way.
    for ax in cells[:len(panels)]:
        offset = ax.yaxis.get_offset_text()
        if offset.get_text():
            rise = offset.get_window_extent(renderer).ymax - ax.bbox.ymax
            ax.set_title(ax.get_title(), y=1.0,
                         pad=mpl.rcParams["axes.titlepad"] + rise * 72.0 / fig.dpi)
    # tight_layout pads are multiples of font.size (45): the default 1.08
    # leaves two thirds of an inch between cells.
    fig.tight_layout(h_pad=0.5, w_pad=0.5)
    fig.draw_without_rendering()

    # The legend's cell: as tall as the panel beside it and as wide as the
    # panels above it, titles and axis labels included.
    beside = cells[-2].get_tightbbox(renderer)
    above = [ax.get_tightbbox(renderer) for ax in cells[1:len(panels):2]]
    x0, x1 = min(b.x0 for b in above), max(b.x1 for b in above)
    to_fig = fig.transFigure.inverted()
    (fx0, fy0), (fx1, fy1) = to_fig.transform((x0, beside.y0)), to_fig.transform((x1, beside.y1))
    # It has that cell to itself, so its text can be larger than the in-panel
    # legend.fontsize; thicker, longer handles keep the dash patterns apart.
    # Step the size down until the box stays inside the cell.
    size = legend_fontsize
    while True:
        legend = cells[-1].legend(
            handles, names, loc="center", fontsize=size,
            bbox_to_anchor=(fx0, fy0, fx1 - fx0, fy1 - fy0),
            bbox_transform=fig.transFigure,
            handlelength=2.6, borderpad=0.5, labelspacing=0.4)
        for line in legend.get_lines():
            line.set_linewidth(3.0)
        box = legend.get_window_extent(renderer)
        if size <= 12 or (box.height <= beside.height and box.width <= x1 - x0):
            break
        size -= 1
    return fig, size


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv_dir", type=Path, default=None,
                        help="Directory containing the ground-truth CSVs "
                             "written by plot_multiseed_ci.py.")
    parser.add_argument("--baseline_dir", type=Path, default=None,
                        help="Instead of --csv_dir: ONE baseline run directory "
                             "(RR-ETC, CA-ETC, UCB-D4 or CA-TS). Draws that "
                             "baseline alone, committed gauge, and writes the "
                             "per-panel CSVs to --out_dir.")
    parser.add_argument("--baseline", default="rretc",
                        choices=["rretc", "caetc", "ucbd4", "cats"],
                        help="Which baseline --baseline_dir holds; sets its "
                             "line style and CSV column.")
    parser.add_argument("--out_dir", type=Path, default=None,
                        help="Where to write the PDFs (default: same as --csv_dir).")
    parser.add_argument("--ppo_label", default="IPPO")
    parser.add_argument("--mappo_label", default="MAPPO (strict critic)")
    parser.add_argument("--per_period_window", type=int, default=1,
                        help="Centred rolling-mean window, in market periods, "
                             "for friction_loss_per_period only (1 = raw). A "
                             "single period's friction is an average over the "
                             "32 eval markets and is noisy, so six raw lines "
                             "overlap; 25 reads well at T = 600-800. The mean "
                             "line is the exact rolling mean; the band is the "
                             "rolling mean of the CI bounds, which is never "
                             "narrower than the CI of the smoothed series. "
                             "State the window in the caption.")
    parser.add_argument("--legend_outside", action="store_true",
                        help="Put the legend to the right of the axes; for "
                             "figures with five or more series.")
    parser.add_argument("--grid_pdf", default=None,
                        help="Also write this file to --out_dir: worker regret, "
                             "firm regret, friction, execution and social "
                             "welfare, two per row over three rows, with one "
                             "legend in the bottom-right cell.")
    parser.add_argument("--grid_only", action="store_true",
                        help="With --grid_pdf: write only that file and leave "
                             "the one-panel PDFs alone.")
    parser.add_argument("--grid_legend_fontsize", type=float, default=30.0,
                        help="Largest text size of the --grid_pdf legend; "
                             "it is stepped down until the legend fits its "
                             "cell. The legend has that cell to itself, so "
                             "the default is above the in-panel "
                             "legend.fontsize of 20.")
    args = parser.parse_args()

    if args.grid_only and args.grid_pdf is None:
        parser.error("--grid_only needs --grid_pdf")
    if (args.csv_dir is None) == (args.baseline_dir is None):
        parser.error("give exactly one of --csv_dir and --baseline_dir")
    if args.baseline_dir is not None and args.out_dir is None:
        parser.error("--baseline_dir needs --out_dir")
    csv_dir = args.csv_dir
    out_dir = args.out_dir or csv_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Wrapped onto two lines: at legend.fontsize 20 the one-line version is
    # wide enough to push the legend box across most of the plot area.
    sw_refs = [
        ("da_ref_mean", "Worker-Optimal\nStable Matching", "green", "-"),
    ]

    grid_panels = {}
    for csv_name, pdf_name, ylabel, title in SPECS:
        if args.baseline_dir is not None:
            df = _baseline_frame(args.baseline_dir, args.baseline, csv_name)
            if df is None:
                print(f"  [skip] {csv_name}: not in {args.baseline_dir}")
                continue
            df.to_csv(out_dir / csv_name, index=False)
        else:
            csv_path = csv_dir / csv_name
            if not csv_path.is_file():
                print(f"  [skip] missing {csv_path}")
                continue
            df = pd.read_csv(csv_path)
        if csv_name == "friction_loss_per_period.csv" and args.per_period_window > 1:
            value_cols = [c for c in df.columns if c != "t" and not c.endswith("_std")]
            df[value_cols] = df[value_cols].rolling(
                args.per_period_window, center=True, min_periods=1).mean()
            # Not added to the title: at titlesize 35 it would run past the
            # axes. The CSV on disk stays unsmoothed.
            print(f"  {csv_name}: drawn as a {args.per_period_window}-period "
                  f"centred rolling mean")
        refs = sw_refs if csv_name == "cumulative_social_welfare_true.csv" else None
        if csv_name in GRID_ORDER:
            grid_panels[csv_name] = (df, title, ylabel, refs)
        if args.grid_only:
            continue
        fig = _plot_one(df, title=title, ylabel=ylabel, refs=refs,
                        ppo_label=args.ppo_label, mappo_label=args.mappo_label,
                        legend_outside=args.legend_outside)
        pdf_path = out_dir / pdf_name
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        finals = ", ".join(
            f"{c.replace('_mean', '').upper()}={df[c].iloc[-1]:,.0f}"
            for c in ("ppo_mean", "mappo_mean", "caetc_mean", "rretc_mean",
                      "ucbd4_mean", "cats_mean")
            if c in df.columns)
        print(f"  saved {pdf_path}  (final {finals})")

    if args.grid_pdf is not None:
        missing = [name for name in GRID_ORDER if name not in grid_panels]
        if missing:
            print(f"  [skip] {args.grid_pdf}: no {', '.join(missing)}")
            return
        fig, legend_size = _plot_grid(
            [grid_panels[name] for name in GRID_ORDER],
            legend_fontsize=args.grid_legend_fontsize,
            ppo_label=args.ppo_label, mappo_label=args.mappo_label)
        grid_path = out_dir / args.grid_pdf
        fig.savefig(grid_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {grid_path}  (3 x 2: five panels and the legend, "
              f"legend text {legend_size:g} pt)")


if __name__ == "__main__":
    main()
