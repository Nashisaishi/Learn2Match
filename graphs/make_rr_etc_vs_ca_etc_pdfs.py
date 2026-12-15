"""Render the RR-ETC vs CA-ETC cumulative-regret PDFs of the 5x5 comparison.

Reads, from ``--csv_dir`` (written by rr-etc-hirerl/compare_rr_vs_ca.py):
    cumulative_worker_regret.csv
    cumulative_firm_regret.csv

Each CSV has columns ``t, rr_mean, rr_std, ca_mean, ca_std`` (aggregates over
paired seeds). Writes a ``.pdf`` next to each ``.csv``: RR-ETC mean as a solid
line, CA-ETC mean as a dashed line, each with a mean +/- 1 std band.

Long horizons are downsampled to --max-points for plotting (default 4000) so
the vector PDFs stay small and responsive; pass --max-points 0 to disable.

Usage (from the repo root):
    python graphs/make_rr_etc_vs_ca_etc_pdfs.py --csv_dir eval_runs/rr_etc_vs_ca_etc_5x5

Dependencies: pandas, numpy, matplotlib.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent

# Same figure style as the other graphs/ folders: Times with serif fallbacks,
# stix mathtext for consistent glyphs.
mpl.rcParams.update({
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

# (csv_filename, pdf_filename, ylabel, title)
SPECS = [
    (
        "cumulative_worker_regret.csv",
        "cumulative_worker_regret.pdf",
        "cumulative worker regret",
        "Cumulative Worker Regret",
    ),
    (
        "cumulative_firm_regret.csv",
        "cumulative_firm_regret.pdf",
        "cumulative firm regret",
        "Cumulative Firm Regret",
    ),
]


def _downsample(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    if max_points <= 0 or len(df) <= max_points:
        return df
    stride = max(1, len(df) // max_points)
    idx = list(range(0, len(df), stride))
    if idx[-1] != len(df) - 1:
        idx.append(len(df) - 1)
    return df.iloc[idx]


def _plot_one(df: pd.DataFrame, title: str, ylabel: str,
              rr_label: str = "Round-Robin ETC",
              ca_label: str = "CA-ETC") -> plt.Figure:
    t = df["t"].to_numpy()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))

    rr_m = df["rr_mean"].to_numpy()
    rr_s = df["rr_std"].to_numpy()
    line, = ax.plot(t, rr_m, label=rr_label, color="C1", linewidth=1.8)
    ax.fill_between(t, rr_m - rr_s, rr_m + rr_s,
                    color=line.get_color(), alpha=0.18,
                    label=f"_{rr_label} band")

    ca_m = df["ca_mean"].to_numpy()
    ca_s = df["ca_std"].to_numpy()
    line, = ax.plot(t, ca_m, label=ca_label, color="C0",
                    linewidth=1.8, linestyle="--")
    ax.fill_between(t, ca_m - ca_s, ca_m + ca_s,
                    color=line.get_color(), alpha=0.15,
                    label=f"_{ca_label} band")

    ax.set_title(title)
    ax.set_xlabel("market period")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv_dir", type=Path, default=_HERE,
                        help="Directory containing the CSVs (default: this script's dir).")
    parser.add_argument("--out_dir", type=Path, default=None,
                        help="Where to write the PDFs (default: same as --csv_dir).")
    parser.add_argument("--max-points", type=int, default=4000,
                        help="Downsample curves to at most this many points "
                             "for plotting (0 = keep every period).")
    args = parser.parse_args()

    csv_dir = args.csv_dir
    out_dir = args.out_dir or csv_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for csv_name, pdf_name, ylabel, title in SPECS:
        csv_path = csv_dir / csv_name
        if not csv_path.is_file():
            print(f"  [skip] missing {csv_path}")
            continue
        df = _downsample(pd.read_csv(csv_path), args.max_points)
        fig = _plot_one(df, title=title, ylabel=ylabel)
        pdf_path = out_dir / pdf_name
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {pdf_path}")


if __name__ == "__main__":
    main()
