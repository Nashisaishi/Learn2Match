"""Gaussian CA-TS adapted to HireRL, with the oracle supplying market status.

Original algorithm
------------------
Kong, Li & others, "Thompson Sampling for Bandit Learning in Matching
Markets", IJCAI 2022 -- Appendix C, Algorithm 2 (Gaussian CA-TS).

What is kept
------------
  * Gaussian posterior sampling per (worker, firm) pair.
  * The **plausible set**: a worker only aims at firms it could plausibly win,
    i.e. firms that were unmatched last period or that truly prefer it to their
    previous partner.
  * The **conflict-avoidance** rule: with probability ``lam`` repeat the arm
    attempted last period instead of re-sampling, which stops two workers from
    colliding on the same firm forever.

What the oracle replaces
------------------------
The previous matching and the true firm rankings -- both of which the original
paper already assumes are public -- are read directly instead of being probed.
Firm acceptances use the true ranking (handled in ``bandit_core``).

What the plausible set actually buys here
-----------------------------------------
Less than in the original paper, and the difference is worth stating plainly.

HireRL's action masks require both sides to be unmatched for a match proposal,
so under ``OCCUPANCY_STRICT`` a matched firm receives no proposals at all. The
predicate "firm j truly prefers me to its incumbent" therefore cannot *enable*
anything: even when it holds, the takeover is impossible. What the plausible
set still does in strict mode is prune aims that were futile anyway, which is a
real change in behaviour -- a pruned aim is a period not spent idling and a
rejection not recorded -- but it cannot move a worker into an occupied firm.

Only under ``OCCUPANCY_POACH`` does the predicate gate an actual transfer,
which is one of the reasons both occupancy modes are implemented. Running with
``use_plausible_set=False`` in each mode measures exactly this gap.

The ``lam``-repeat rule, by contrast, matters in both modes, because unmatched
workers still contest the same free firms.

Calibration deviations, and why they are necessary
--------------------------------------------------
The paper's posterior is ``N(mu_hat, 1/n)``, which assumes unit-variance
rewards. A HireRL worker-side sample has noise scale ``||x_i|| * sigma``:
roughly 1.6 in the paper's noisy regimes and 0.16 in the low-noise one, while
the spread of ``mu`` across firms is about 0.94. Using ``1/n`` would therefore
be about 6x too wide in the low-noise regime and Thompson Sampling would never
settle inside a realistic horizon. The default posterior is

    N(mu_hat, (c_post * ||x_i|| * sigma)^2 / n)

and ``use_unit_variance=True`` recovers the paper's literal form as an
ablation.

The prior for a never-sampled pair matters just as much. Under the half-normal
features used in the paper regimes ``E[mu_ij] ~= 1.89``, so the paper's
``N(0, sigma_0^2)`` is a strongly pessimistic prior: once any pair has a
positive sample, a zero-centred prior means the remaining firms are never
tried. The default centres the prior on the worker's *own running sample mean*
-- data-driven, and it never touches ground truth. ``prior_mean_mode="zero"``
restores the paper's form.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from bandit_core import MarketContext, incumbent_of_firm


@dataclass
class CATSConfig:
    """Algorithm knobs. See the module docstring for the two calibrations."""

    #: Probability of repeating last period's attempted firm instead of
    #: re-sampling (the paper's conflict-avoidance coin).
    lam: float = 0.5

    #: Multiplier on the calibrated posterior standard deviation.
    c_post: float = 1.0

    #: ``True`` reproduces the paper's literal ``N(mu_hat, 1/n)``. Kept as an
    #: ablation; see the module docstring for why it is not the default.
    use_unit_variance: bool = False

    #: ``"running"`` centres a never-sampled pair's prior on the worker's own
    #: running sample mean; ``"zero"`` is the paper's form.
    prior_mean_mode: str = "running"

    #: Prior standard deviation for a never-sampled pair. Must be wide enough
    #: that an unsampled firm can out-draw a well-sampled good one, or the
    #: market never explores.
    prior_sd: float = 1.0

    #: Disable to measure what the plausible set actually buys (expected:
    #: nothing under strict occupancy -- see the module docstring).
    use_plausible_set: bool = True


class CATSPolicy:
    """Per-period Gaussian CA-TS target selection, batched over seeds.

    As with UCB-D4, selection is a single array expression over
    ``(S, Nw, Nf)``; there is no per-seed control flow.
    """

    name = "ca_ts"

    def __init__(self, cfg: Optional[CATSConfig] = None):
        self.cfg = cfg or CATSConfig()

    # -- lifecycle ---------------------------------------------------------

    def reset(self, ctx: MarketContext) -> None:
        self.ctx = ctx
        if self.cfg.prior_mean_mode not in ("running", "zero"):
            raise ValueError(
                f"prior_mean_mode must be 'running' or 'zero', "
                f"got {self.cfg.prior_mean_mode!r}"
            )
        #: Last period's attempted firm per worker, for the lam-repeat rule.
        #: The paper repeats the last *attempted* arm, not the last successful
        #: match, so this is updated whether or not the attempt landed.
        self.last_target = np.full((ctx.S, ctx.Nw), -1, dtype=np.int64)

        self.n_repeat = 0
        self.n_fallback_plausible = 0
        self.n_noop = 0
        self.n_prior_draws = 0

    # -- posterior ---------------------------------------------------------

    def _prior_mean(self) -> np.ndarray:
        """(S, Nw, 1) prior centre for never-sampled pairs."""
        if self.cfg.prior_mean_mode == "zero":
            return np.zeros((self.ctx.S, self.ctx.Nw, 1))
        store = self.ctx.store
        cnt = store.n_w.sum(axis=2)                      # (S, Nw)
        tot = store.sum_w.sum(axis=2)
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)[:, :, None]

    def _sample_theta(self, rng: np.random.Generator) -> np.ndarray:
        """(S, Nw, Nf) one posterior draw per pair."""
        ctx = self.ctx
        n = ctx.store.n_w
        mu = ctx.store.mu_w
        seen = n > 0

        if self.cfg.use_unit_variance:
            sd_seen = 1.0 / np.sqrt(np.maximum(n, 1))
        else:
            sd_seen = (self.cfg.c_post * ctx.sigma_w[:, :, None]
                       / np.sqrt(np.maximum(n, 1)))

        mean = np.where(seen, mu, self._prior_mean())
        sd = np.where(seen, sd_seen, self.cfg.prior_sd)
        self.n_prior_draws += int(np.sum(~seen))
        return mean + sd * rng.standard_normal(mu.shape)

    # -- plausible set -----------------------------------------------------

    def _plausible(self, prev_matched: np.ndarray) -> np.ndarray:
        """(S, Nw, Nf): firm was free last period, or truly prefers me to its
        previous partner.

        Both inputs are public in the original paper; here the oracle hands
        them over directly. Note this is a statement about the *previous*
        matching, as in the paper -- not about who is free right now, which the
        feasibility mask in ``bandit_core`` handles separately.
        """
        ctx = self.ctx
        S, Nw, Nf = ctx.S, ctx.Nw, ctx.Nf
        ctx.oracle.calls += 1

        prev_inc = incumbent_of_firm(prev_matched)                 # (S, Nf)
        prev_free = prev_inc < 0
        sgrid = np.arange(S)[:, None]
        fgrid = np.arange(Nf)[None, :]
        inc_u = ctx.U[sgrid, np.clip(prev_inc, 0, None), fgrid]    # (S, Nf)
        beats_incumbent = ctx.U >= inc_u[:, None, :]
        return prev_free[:, None, :] | beats_incumbent

    # -- selection ---------------------------------------------------------

    def select_targets(self, t: int, feasible: np.ndarray,
                       prev_matched: np.ndarray,
                       rng: np.random.Generator) -> np.ndarray:
        theta = self._sample_theta(rng)

        allowed = feasible
        if self.cfg.use_plausible_set:
            allowed = feasible & self._plausible(prev_matched)
            # An empty plausible set would idle the worker for a period; the
            # report prescribes falling back to the whole feasible set and
            # counting the event.
            empty = ~allowed.any(axis=2)
            if empty.any():
                self.n_fallback_plausible += int(empty.sum())
                allowed = np.where(empty[:, :, None], feasible, allowed)

        score = np.where(allowed, theta, -np.inf)
        targets = np.where(allowed.any(axis=2), score.argmax(axis=2), -1)

        # Conflict avoidance: stick with last period's attempt with probability
        # lam, provided it is still allowed. Repeating a *losing* attempt is
        # intentional -- it is what lets the pair of workers contesting one firm
        # desynchronize instead of both re-drawing and colliding again.
        coin = rng.random(targets.shape) < self.cfg.lam
        has_last = self.last_target >= 0
        last_ok = np.take_along_axis(
            allowed, np.clip(self.last_target, 0, None)[:, :, None], axis=2
        )[:, :, 0]
        repeat = coin & has_last & last_ok
        targets = np.where(repeat, self.last_target, targets)
        self.n_repeat += int(repeat.sum())

        self.last_target = targets.copy()
        self.n_noop += int(np.sum(targets < 0))
        return targets

    # -- feedback ----------------------------------------------------------

    def consume(self, t: int, targets: np.ndarray, attempted: np.ndarray,
                rejected: np.ndarray, retained: np.ndarray) -> None:
        # CA-TS carries no per-arm state beyond the posterior, which lives in
        # the shared SampleStore. Nothing to accumulate here -- the method
        # exists so both algorithms satisfy the same protocol.
        return None

    # -- reporting ---------------------------------------------------------

    def diagnostics(self) -> Dict[str, float]:
        return {
            "repeats": float(self.n_repeat),
            "fallback_plausible": float(self.n_fallback_plausible),
            "prior_draws": float(self.n_prior_draws),
            "noop_periods": float(self.n_noop),
        }
