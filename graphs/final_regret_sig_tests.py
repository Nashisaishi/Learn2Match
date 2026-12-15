"""Significance tests for the two final-regret tables.

Unit of replication: one independently trained policy (training seed). Each
policy's score is its cumulative true-value regret at t = T, averaged over the
32 evaluation markets (last row of the seed's cumulative_sides.csv).

  * MARL vs baseline: two-sided one-sample t-test of the per-seed scores
    against the baseline's mean regret on the same 32 markets.
  * IPPO vs MAPPO: two-sided Welch t-test.
  * Holm correction within each setting (table block).

Reads the figure folders that reproduce/04_figures.sh writes: for every
setting, FIG_ROOT/<setting>/summary_final.csv names the IPPO and MAPPO run
folders (relative to REPO_ROOT), and the two *_regret_true.csv files hold the
baselines' regret. Prints the table of tests and, with --out_json, saves it.

usage (from the repo root):
    python graphs/final_regret_sig_tests.py [--fig_root eval_runs/figures]
        [--repo_root .] [--out_json FILE]
"""
import argparse
import csv
import json
import math
import os

import numpy as np
from scipy import stats

_ap = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--repo_root", default=".")
_ap.add_argument("--fig_root", default="eval_runs/figures",
                 help="Folder with one figure folder per setting, relative to --repo_root.")
_ap.add_argument("--out_json", default=None)
_args = _ap.parse_args()
REPO = _args.repo_root
OUT = _args.out_json
FIGROOT = os.path.join(REPO, _args.fig_root)

BLOCKS = [
    ("T1", "T=600, low noise", "nonoise_20x20"),
    ("T1", "T=600, sigmoid", "20x20"),
    ("T1", "T=600, shrinking noise", "shrink_20x20"),
    ("T2", "T=800, sigmoid", "100x100"),
    ("T2", "T=800, shrinking noise", "shrink_100x100"),
    ("T2", "T=20,000, sigmoid", "100x100_T20k"),
    ("T2", "T=20,000, shrinking noise", "shrink_100x100_T20k"),
]
BASE = [("rretc", "RR-ETC"), ("caetc", "CA-ETC"), ("ucbd4", "UCB-D4"), ("cats", "CA-TS")]
SIDES = [("w", "cumulative_worker_regret_true.csv", "cum_regret_true_w_mean"),
         ("f", "cumulative_firm_regret_true.csv", "cum_regret_true_f_mean")]


def last_row(path):
    with open(path) as fh:
        rd = csv.DictReader(fh)
        row = None
        for row in rd:
            pass
    return row


def resolve(src):
    c = os.path.join(REPO, src)
    if os.path.isdir(c) and any(n.startswith("seed") for n in os.listdir(c)):
        return c
    raise FileNotFoundError(src)


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def fmt(x):
    return "{:,.0f}".format(x)


results = []
for tab, label, fig in BLOCKS:
    summ = {}
    with open(os.path.join(FIGROOT, fig, "summary_final.csv")) as fh:
        for row in csv.DictReader(fh):
            summ[row["method"]] = row
    T = int(summ["IPPO"]["T"])
    seeds = {}
    for meth in ("IPPO", "MAPPO"):
        d = resolve(summ[meth]["source"])
        n = int(summ[meth]["seeds"])
        vals = {"w": [], "f": []}
        for s in range(n):
            row = last_row(os.path.join(d, "seed%d" % s, "cumulative_sides.csv"))
            assert int(float(row["t"])) == T, (d, s, row["t"])
            vals["w"].append(float(row["cum_regret_true_w_mean"]))
            vals["f"].append(float(row["cum_regret_true_f_mean"]))
        extra = [x for x in os.listdir(d) if x.startswith("seed")]
        assert len(extra) == n, (d, extra)
        seeds[meth] = {k: np.array(v) for k, v in vals.items()}
        seeds[meth]["dir"] = os.path.relpath(d, REPO)
    figend = {s: last_row(os.path.join(FIGROOT, fig, f)) for s, f, _ in SIDES}

    print("=" * 110)
    print("%s  %s  [%s]" % (tab, label, fig))
    block = {"table": tab, "label": label, "fig": fig, "marl": {}, "base": {}, "tests": [], "ippo_vs_mappo": {}}
    for meth, key in (("IPPO", "ppo"), ("MAPPO", "mappo")):
        print("  %s seeds from %s" % (meth, seeds[meth]["dir"]))
        block["marl"][meth] = {}
        for s, _, _ in SIDES:
            v = seeds[meth][s]
            n = len(v)
            m = v.mean()
            half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)
            fm = float(figend[s][key + "_mean"])
            flo = float(figend[s][key + "_ci_lo"])
            fhi = float(figend[s][key + "_ci_hi"])
            ok = abs(m - fm) < 0.5 and abs(m - half - flo) < 0.5 and abs(m + half - fhi) < 0.5
            print("    %s %s: n=%d mean %s CI [%s, %s]  figure CSV %s [%s, %s]  %s   seeds: %s" % (
                meth, s, n, fmt(m), fmt(m - half), fmt(m + half), fmt(fm), fmt(flo), fmt(fhi),
                "MATCH" if ok else "*** MISMATCH ***", " / ".join(fmt(x) for x in v)))
            block["marl"][meth][s] = {"n": n, "mean": float(m), "lo": float(m - half), "hi": float(m + half), "seeds": v.tolist(), "match": bool(ok)}
    for b, bname in BASE:
        block["base"][bname] = {s: float(figend[s][b + "_mean"]) for s, _, _ in SIDES}

    # MARL vs baseline
    tests = []
    for meth in ("IPPO", "MAPPO"):
        for b, bname in BASE:
            for s, _, _ in SIDES:
                v = seeds[meth][s]
                c = block["base"][bname][s]
                t, p = stats.ttest_1samp(v, c)
                below = int((v < c).sum())
                tests.append({"marl": meth, "base": bname, "side": s, "t": float(t), "p": float(p),
                              "diff": float(v.mean() - c), "below": below, "n": len(v)})
    adj = holm(np.array([x["p"] for x in tests]))
    for x, a in zip(tests, adj):
        x["p_holm"] = float(a)
    block["tests"] = tests
    print("  MARL vs baseline (two-sided one-sample t over seeds; Holm over the %d tests of the block)" % len(tests))
    print("    %-6s %-7s %-4s %14s %8s %10s %10s  %-9s %s" % ("marl", "base", "side", "diff", "t", "p", "p_holm", "seeds<b", "verdict"))
    for x in tests:
        raw = x["p"] < 0.05
        hm = x["p_holm"] < 0.05
        verdict = "sig" if hm else ("sig raw only" if raw else "n.s.")
        direction = "MARL lower" if x["diff"] < 0 else "MARL HIGHER"
        print("    %-6s %-7s %-4s %14s %8.2f %10.2g %10.2g  %d/%d       %s, %s" % (
            x["marl"], x["base"], x["side"], fmt(x["diff"]), x["t"], x["p"], x["p_holm"], x["below"], x["n"], verdict, direction))

    # IPPO vs MAPPO
    print("  IPPO vs MAPPO (two-sided Welch t)")
    ps = []
    for s, _, _ in SIDES:
        a, bb = seeds["IPPO"][s], seeds["MAPPO"][s]
        t, p = stats.ttest_ind(a, bb, equal_var=False)
        u = stats.mannwhitneyu(a, bb, alternative="two-sided", method="exact")
        ps.append(p)
        block["ippo_vs_mappo"][s] = {"t": float(t), "p": float(p), "diff": float(a.mean() - bb.mean()), "p_mwu": float(u.pvalue)}
    adj2 = holm(np.array(ps))
    for (s, _, _), a2 in zip(SIDES, adj2):
        r = block["ippo_vs_mappo"][s]
        r["p_holm"] = float(a2)
        print("    side %s: IPPO - MAPPO = %s  t=%.2f  p=%.3g  p_holm(2)=%.3g  [Mann-Whitney exact p=%.3g]  %s" % (
            s, fmt(r["diff"]), r["t"], r["p"], r["p_holm"], r["p_mwu"], "sig" if r["p_holm"] < 0.05 else ("sig raw only" if r["p"] < 0.05 else "n.s.")))
    results.append(block)

if OUT:
    with open(OUT, "w") as fh:
        json.dump(results, fh, indent=1)

print()
print("#" * 110)
print("SUMMARY of MARL-vs-baseline comparisons not significant at 5% after Holm:")
for blk in results:
    for x in blk["tests"]:
        if x["p_holm"] >= 0.05:
            print("  %-28s %-6s vs %-7s %s  diff %14s  p=%.3g  p_holm=%.3g  seeds below %d/%d" % (
                blk["label"], x["marl"], x["base"], x["side"], fmt(x["diff"]), x["p"], x["p_holm"], x["below"], x["n"]))
print("Comparisons where raw p<0.05 but Holm p>=0.05:")
for blk in results:
    for x in blk["tests"]:
        if x["p"] < 0.05 <= x["p_holm"]:
            print("  %-28s %-6s vs %-7s %s  p=%.3g  p_holm=%.3g" % (blk["label"], x["marl"], x["base"], x["side"], x["p"], x["p_holm"]))
print("Significant comparisons where MARL is HIGHER than the baseline:")
for blk in results:
    for x in blk["tests"]:
        if x["p_holm"] < 0.05 and x["diff"] > 0:
            print("  %-28s %-6s vs %-7s %s  diff %s p_holm=%.3g" % (blk["label"], x["marl"], x["base"], x["side"], fmt(x["diff"]), x["p_holm"]))
print("all means/CIs reproduce the figure CSVs:", all(v[s]["match"] for blk in results for v in blk["marl"].values() for s in ("w", "f")))
