"""How much do the two sides' preferences conflict under each taste model?

The asymmetric-preference experiment separates what an agent IS from what it
WANTS:

    worker i: type x_i, taste u_i  -> values firm j at <u_i, y_j>
    firm   j: type y_j, taste v_j  -> values worker i at <x_i, v_j>

The submitted model is the special case u = x, v = y, where both sides value a
pair identically and the stable matching is unique. The point of the new model
is a market in which the worker-optimal and firm-optimal stable matchings
differ, so this script measures that directly, before any training, for each
candidate way of drawing (u, v). Types keep the submitted distribution,
x, y ~ |N(0, I_d)|.

Per scheme and market size it reports, over the markets:
  * differ   share of markets whose worker- and firm-optimal stable
             matchings differ (0 means no conflict at all);
  * moved    share of workers whose partner differs between the two;
  * w_gap    workers' utility loss from their optimal to their pessimal stable
             matching, as a share of their optimal utility;
  * within   mean Spearman correlation between two workers' rankings of the
             firms (1 = everyone wants the same firms);
  * across   correlation between the two sides' pair values <u_i,y_j> and
             <x_i,v_j> (1 = the submitted shared-utility model).

Usage:
    python learn2match/asym-pref-hirerl/diagnose_conflict.py --num_markets 32
"""

from __future__ import annotations

import argparse
from typing import Callable, Dict, Tuple

import numpy as np


def deferred_acceptance(prop_val: np.ndarray, recv_val: np.ndarray) -> np.ndarray:
    """Proposer-optimal stable matching for complete strict preferences.

    prop_val[p, r]: proposer p's value for receiver r.
    recv_val[p, r]: receiver r's value for proposer p.
    Returns match[p] = receiver index (square market, everyone acceptable).
    """
    n = prop_val.shape[0]
    order = np.argsort(-prop_val, axis=1)
    next_idx = np.zeros(n, dtype=int)
    held = -np.ones(n, dtype=int)            # receiver -> proposer it holds
    free = list(range(n))
    while free:
        p = free.pop()
        r = order[p, next_idx[p]]
        next_idx[p] += 1
        q = held[r]
        if q < 0:
            held[r] = p
        elif recv_val[p, r] > recv_val[q, r]:
            held[r] = p
            free.append(q)
        else:
            free.append(p)
    match = np.empty(n, dtype=int)
    match[held] = np.arange(n)
    return match


def _halfnormal(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    return np.abs(rng.standard_normal((n, d)))


# Each scheme maps (rng, x, y) -> (u, v).
SCHEMES: Dict[str, Callable[[np.random.Generator, np.ndarray, np.ndarray],
                            Tuple[np.ndarray, np.ndarray]]] = {
    # The submitted model.
    "shared (u=x, v=y)": lambda rng, x, y: (x, y),
    # Tastes drawn like types but independently of them.
    "independent |N(0,I)|": lambda rng, x, y: (
        _halfnormal(rng, *x.shape), _halfnormal(rng, *y.shape)),
    # Halfway: taste = own type plus an independent draw.
    "half own type": lambda rng, x, y: (
        (x + _halfnormal(rng, *x.shape)) / np.sqrt(2),
        (y + _halfnormal(rng, *y.shape)) / np.sqrt(2)),
    # Signed tastes: some agents dislike a feature. Values can turn negative.
    "independent N(0,I), signed": lambda rng, x, y: (
        rng.standard_normal(x.shape), rng.standard_normal(y.shape)),
}


def _spearman_rows(m: np.ndarray, rng: np.random.Generator, pairs: int = 200) -> float:
    ranks = np.argsort(np.argsort(m, axis=1), axis=1).astype(float)
    i = rng.integers(0, m.shape[0], pairs)
    j = rng.integers(0, m.shape[0], pairs)
    keep = i != j
    a, b = ranks[i[keep]], ranks[j[keep]]
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return float(np.mean(np.sum(a * b, axis=1) /
                         np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num_markets", type=int, default=32)
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 100])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"{'scheme':30s} {'N':>4s} {'differ':>7s} {'moved':>6s} {'w_gap':>6s} "
          f"{'within':>7s} {'across':>7s} {'min val':>8s}")
    for name, draw in SCHEMES.items():
        for n in args.sizes:
            rng = np.random.default_rng(args.seed)
            differ, moved, gap, within, across, vmin = [], [], [], [], [], []
            for _ in range(args.num_markets):
                x, y = _halfnormal(rng, n, args.d), _halfnormal(rng, n, args.d)
                u, v = draw(rng, x, y)
                Uw = u @ y.T                   # worker i's value of firm j
                Uf = x @ v.T                   # firm j's value of worker i
                w_opt = deferred_acceptance(Uw, Uf)
                f_opt_f = deferred_acceptance(Uf.T, Uw.T)     # firm -> worker
                f_opt = np.empty(n, dtype=int)
                f_opt[f_opt_f] = np.arange(n)                # worker -> firm
                rows = np.arange(n)
                differ.append(np.any(w_opt != f_opt))
                moved.append(np.mean(w_opt != f_opt))
                best = Uw[rows, w_opt].sum()
                gap.append((best - Uw[rows, f_opt].sum()) / abs(best))
                within.append(_spearman_rows(Uw, rng))
                across.append(np.corrcoef(Uw.ravel(), Uf.ravel())[0, 1])
                vmin.append(min(Uw.min(), Uf.min()))
            print(f"{name:30s} {n:4d} {np.mean(differ):7.0%} {np.mean(moved):6.1%} "
                  f"{np.mean(gap):6.1%} {np.mean(within):7.2f} {np.mean(across):7.2f} "
                  f"{np.min(vmin):8.2f}")


if __name__ == "__main__":
    main()
