"""UCB-D4 adapted to HireRL, with the oracle standing in for communication.

Original algorithm
------------------
Basu, Sankararaman & Sinha, "Beyond log^2(T) Regret for Decentralized Bandits
in Matching Markets", ICML 2021 -- Algorithm 2 (UCB-D4).

What is kept
------------
The four pieces that make UCB-D4 what it is:

  * phased schedule, phase ``e`` running ``2**e`` rounds,
  * UCB index over the active arm set,
  * **local deletion**: an arm that has rejected you at least
    ``ceil(beta * 2**e)`` times within the current phase leaves your active set
    for the rest of the phase,
  * **phase-end global deletion**: using every player's phase favourite
    ``O_k(e)``, player i deletes the arms that are "spoken for" by a player the
    arm prefers over i.

What the oracle replaces
------------------------
  * ``INDEX-ESTIMATION`` and ``COMMUNICATION`` become free oracle calls. The
    global deletion set is computed directly from the true firm rankings,
    ``G_i(e) = { O_k(e) : firm O_k(e) truly ranks k above i }``, instead of
    being inferred through rounds of deliberate collisions. This is the same
    predicate the protocol certifies, at zero market-period cost, and it is the
    single biggest reason this baseline is stronger than the paper's algorithm
    rather than weaker.
  * Firm acceptances use the true firm ranking (handled in ``bandit_core``).
  * ``Index(i)`` is used only to stagger which never-pulled arm a worker tries
    first, so the opening sweep is collision-free. No preference information.

Consequently this implementation does **not** inherit the paper's regret
bound, and the paper reports no result for this information structure.

Calibration deviations, and why they are necessary
--------------------------------------------------
The paper assumes 1-subgaussian rewards. A HireRL worker-side sample is
``x_i . hat_y`` whose noise is ``x_i . eps`` with ``eps ~ N(0, sigma^2 I_d)``,
so its exact scale is ``||x_i|| * sigma``. The confidence radius here is

    c_radius * ||x_i|| * sigma * sqrt(2 * gamma * log(max(t, 2)) / n_ij)

Using the generic constant instead would inflate the radius by roughly
``1 / (||x_i|| sigma)`` -- about 6x in the low-noise regime -- and the algorithm
would never stop exploring inside a realistic horizon. ``RoundRobinETC``
already sets this precedent.

A never-pulled arm gets an infinite index, so the first ``Nf`` periods are a
forced sweep. At Nf = 100 with T = 800 that alone is 12.5% of the horizon --
expected, and worth reporting rather than tuning away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from bandit_core import MarketContext

#: Index value for a never-pulled arm. Any finite UCB must stay below
#: ``_BIG - Nf`` so the staggered tie-break among unpulled arms cannot be
#: outranked by a sampled arm.
_BIG = 1e12


@dataclass
class UCBD4Config:
    """Algorithm knobs. Defaults follow the paper where a value exists."""

    #: Exploration constant in the radius. Paper uses gamma = 2.
    gamma: float = 2.0

    #: Local-deletion rate: the threshold in phase ``e`` is
    #: ``ceil(beta * 2**e)`` rejections. Paper uses ``beta = 1 / (2K)``;
    #: ``None`` resolves to that given the market size.
    beta: Optional[float] = None

    #: Multiplier on the calibrated radius. 1.0 is the honest Hoeffding width;
    #: smaller values commit on less data.
    c_radius: float = 1.0

    #: Phase ``e`` lasts ``phase_scale * 2**e`` market periods. The paper's
    #: value is 1. Raising it stretches the schedule when the horizon is long
    #: relative to the market; lowering it makes global deletion fire sooner.
    phase_scale: int = 1

    #: Keep global deletions from the previous phase when the active set would
    #: otherwise be empty. The report's fallback ladder: drop the local
    #: deletions first (they are within-phase and recoverable), only then the
    #: global ones. Every fallback is counted and reported.
    fallback_keeps_global: bool = True


class UCBD4Policy:
    """Per-period UCB-D4 target selection, batched over seeds.

    Selection is a pure array expression over ``(S, Nw, Nf)``: there is no
    per-seed control flow, because the phase schedule is global (every seed is
    on the same period) and deletion sets are per-entry masks. That is what
    lets 32 seeds cost about the same as one.
    """

    name = "ucb_d4"

    def __init__(self, cfg: Optional[UCBD4Config] = None):
        self.cfg = cfg or UCBD4Config()

    # -- lifecycle ---------------------------------------------------------

    def reset(self, ctx: MarketContext) -> None:
        self.ctx = ctx
        S, Nw, Nf = ctx.S, ctx.Nw, ctx.Nf

        self.beta = (self.cfg.beta if self.cfg.beta is not None
                     else 1.0 / (2.0 * max(Nf, 1)))

        #: Rejections accumulated inside the current phase. Reset at each phase
        #: boundary, exactly as in the paper.
        self.C = np.zeros((S, Nw, Nf), dtype=np.int64)
        #: Global deletion set produced at the end of the previous phase and
        #: in force for the current one.
        self.G = np.zeros((S, Nw, Nf), dtype=bool)

        #: Phase favourite bookkeeping: the report defines ``O_k(e)`` as the
        #: firm worker k was most successfully matched to during the phase.
        self.retained_in_phase = np.zeros((S, Nw, Nf), dtype=np.int64)
        self.attempts_in_phase = np.zeros((S, Nw, Nf), dtype=np.int64)

        self.e = 1
        self.phase_len = self.cfg.phase_scale * (2 ** self.e)
        self.phase_t = 0

        self._last_ucb = np.zeros((S, Nw, Nf))
        self.n_fallback_local = 0
        self.n_fallback_global = 0
        self.n_noop = 0
        self.n_phases = 0

    # -- selection ---------------------------------------------------------

    def _ucb(self, t: int) -> np.ndarray:
        """(S, Nw, Nf) UCB index; never-pulled arms get a staggered +inf."""
        ctx = self.ctx
        n = ctx.store.n_w
        mu = ctx.store.mu_w
        radius = (self.cfg.c_radius * ctx.sigma_w[:, :, None]
                  * np.sqrt(2.0 * self.cfg.gamma * math.log(max(t, 2))
                            / np.maximum(n, 1)))
        ucb = mu + radius

        # Never-pulled arms dominate everything sampled. Among them, prefer the
        # slot at this worker's own Index(i) offset, then the next one, so the
        # opening sweep is a diagonal instead of every worker piling onto firm 0.
        stagger = (np.arange(ctx.Nf)[None, None, :]
                   - ctx.oracle.index[:, :, None]) % ctx.Nf
        return np.where(n > 0, ucb, _BIG - stagger.astype(np.float64))

    def select_targets(self, t: int, feasible: np.ndarray,
                       prev_matched: np.ndarray,
                       rng: np.random.Generator) -> np.ndarray:
        ucb = self._ucb(t)
        self._last_ucb = ucb

        # Local deletion: the threshold grows with the phase, so an arm that
        # rejected you a few times early is not written off forever.
        threshold = math.ceil(self.beta * (2 ** self.e))
        L = self.C >= threshold

        active = feasible & ~self.G & ~L

        # Fallback ladder. An empty active set would mean "do nothing", which
        # stalls the worker for a whole period; the report prescribes dropping
        # the within-phase local deletions first and keeping the global ones.
        empty = ~active.any(axis=2)
        if empty.any():
            self.n_fallback_local += int(empty.sum())
            relaxed = feasible & ~self.G
            active = np.where(empty[:, :, None], relaxed, active)
            if self.cfg.fallback_keeps_global:
                empty = ~active.any(axis=2)
                if empty.any():
                    self.n_fallback_global += int(empty.sum())
                    active = np.where(empty[:, :, None], feasible, active)
            else:
                active = np.where(empty[:, :, None], feasible, active)

        score = np.where(active, ucb, -np.inf)
        targets = np.where(active.any(axis=2), score.argmax(axis=2), -1)
        self.n_noop += int(np.sum(targets < 0))
        return targets

    # -- feedback ----------------------------------------------------------

    def consume(self, t: int, targets: np.ndarray, attempted: np.ndarray,
                rejected: np.ndarray, retained: np.ndarray) -> None:
        self.C += rejected.astype(np.int64)
        self.attempts_in_phase += attempted.astype(np.int64)
        self.retained_in_phase += retained.astype(np.int64)

        self.phase_t += 1
        if self.phase_t >= self.phase_len:
            self._close_phase()

    def _close_phase(self) -> None:
        """Phase boundary: compute global deletions, then reset phase state."""
        self.G = self._global_deletion(self._phase_favourites())
        self.C[:] = 0
        self.retained_in_phase[:] = 0
        self.attempts_in_phase[:] = 0
        self.e += 1
        self.phase_len = self.cfg.phase_scale * (2 ** self.e)
        self.phase_t = 0
        self.n_phases += 1

    def _phase_favourites(self) -> np.ndarray:
        """(S, Nw) ``O_k(e)``: the firm worker k held for the most periods.

        A worker that was never retained during the phase has no "most
        successfully matched" firm, so its favourite falls back to the top of
        its own UCB ranking -- the arm it would have taken, which is what the
        paper's phase favourite means.
        """
        held = self.retained_in_phase
        best_held = held.argmax(axis=2)
        ever_held = held.max(axis=2) > 0
        ucb_best = self._last_ucb.argmax(axis=2)
        return np.where(ever_held, best_held, ucb_best)

    def _global_deletion(self, O: np.ndarray) -> np.ndarray:
        """``G_i(e) = { O_k(e) : firm O_k(e) truly ranks k above i }``.

        This is where the oracle does its work: the predicate is read straight
        off the true firm rankings instead of being certified through rounds of
        deliberate collisions. It deletes an arm only because some *other*
        worker is both claiming it and preferred on it -- the true stable
        partner is never used directly.
        """
        ctx = self.ctx
        U = ctx.U
        S, Nw, Nf = ctx.S, ctx.Nw, ctx.Nf
        G = np.zeros((S, Nw, Nf), dtype=bool)
        ctx.oracle.calls += 1

        # S is small (<= 32) and the inner work is vectorized over (Nw, Nw), so
        # a python loop over seeds stays readable without costing anything.
        for s in range(S):
            js = O[s]                                   # (Nw,) claimed firm
            keep = js >= 0
            ks = np.nonzero(keep)[0]
            if ks.size == 0:
                continue
            cols = js[ks]                               # (K,) firm per claimant
            claimant_u = U[s, ks, cols]                 # (K,)
            # worker i loses firm `cols[m]` iff the firm prefers claimant ks[m]
            beaten = claimant_u[None, :] > U[s][:, cols]     # (Nw, K)
            beaten[ks, np.arange(ks.size)] = False      # a claimant keeps its own
            rows = np.broadcast_to(np.arange(Nw)[:, None], beaten.shape)
            # `cols` can repeat when two workers claim the same firm, so scatter
            # with logical_or.at rather than plain fancy assignment (which would
            # keep only the last write).
            np.logical_or.at(G[s], (rows, np.broadcast_to(cols[None, :], beaten.shape)),
                             beaten)
        return G

    # -- reporting ---------------------------------------------------------

    def diagnostics(self) -> Dict[str, float]:
        return {
            "phase": float(self.e),
            "phases_completed": float(self.n_phases),
            "local_deletion_threshold": float(math.ceil(self.beta * (2 ** self.e))),
            "active_global_deletions": float(self.G.sum()),
            "fallback_local": float(self.n_fallback_local),
            "fallback_global": float(self.n_fallback_global),
            "noop_periods": float(self.n_noop),
        }
