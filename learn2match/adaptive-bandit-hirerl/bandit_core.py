"""Shared machinery for the oracle-assisted *adaptive* bandit baselines on HireRL.

Why this module exists
----------------------
UCB-D4 (Basu et al., ICML 2021) and Gaussian CA-TS (Kong et al., IJCAI 2022)
differ in exactly one thing: how a worker picks which firm to aim at this
market period. Everything else is identical between them --

  * translating "worker i aims at firm j" into the five phases of legal HireRL
    actions,
  * the firm-side preference oracle that arbitrates competing proposals,
  * the shared switch rule (same target as the current partner -> retain;
    different target -> dissolve, then re-propose next period),
  * the reward-sample bookkeeping and what counts as a sample at all,
  * the occupancy mode (strict vs oracle poaching),
  * the metrics kernel and the CSV schema the repo's plotters expect.

Those shared parts are where the subtle bugs live: an illegal action is
*silently voided* by the environment rather than raising, and a mis-specified
sample rule double-counts observations. Writing them twice would mean a bug in
one copy shows up as "CA-TS mysteriously underperforms UCB-D4", which reads
like an algorithmic finding instead of a defect. So they live here once, and
each algorithm is a thin policy object implementing :class:`PerPeriodPolicy`.

Bandit <-> HireRL mapping
-------------------------
    player / agent          <-> worker i (side W)
    arm                     <-> firm j (side F)
    one bandit round        <-> one market period = 5 phase-level env.step calls
    a "pull" of arm j       <-> interview (if needed) + match proposal to firm j
    arm accepts one player  <-> firm accepts one proposer at MATCH_RESPOND
    rejection               <-> the attempted pair is absent from
                                ``state.tentative_matched``
    occupied arm            <-> a pair held in ``state.matched``; the env's
                                action masks make such a firm reject everyone

Reward samples, and why their bias is the point of the experiment
-----------------------------------------------------------------
A pair (i, j) can produce two statistically *different* kinds of worker-side
observation in HireRL:

  formation sample  (read post-MATCH_RESPOND, after a fresh interview)
      hat_y[i, j] = y_j + eps_interview
      ->  value = mu_ij + x_i . eps,      UNBIASED,  sd = ||x_i|| * sigma_interview

  retention sample  (the reward the env actually pays at RETENTION)
      hat_y[i, j] = sigmoid(lambda * tenure) * y_j + eps_match
      ->  value = sigmoid(lambda * tenure) * mu_ij + x_i . eps,
          BIASED LOW,                     sd = ||x_i|| * sigma_match

with mu_ij = <x_i, y_j>. At lambda = 1 the factor is 0.731 at tenure 1, 0.881
at 2, 0.953 at 3. So in the paper's noisy regimes the first few retention
samples sit roughly half a noise-sd below the truth, and that bias does NOT
average away while the noise does. The consequence is counter-intuitive and is
exactly what these baselines are built to measure: **under a stationary sample
average, committing to a pair makes it look worse than dropping it after one
try.** UCB and Thompson Sampling assume stationary rewards, so they are
pushed toward churn.

A second, subtler asymmetry: ``transitions.py`` masks the interview belief
update with ``ever_matched = cumulative_tenure > 0``. Once a pair has been
retained even once it can never obtain a fresh unbiased interview observation
again -- only retention samples. Pairs that formed and immediately dissolved
keep ``cumulative_tenure == 0`` and can be re-interviewed freely. This is why
:func:`consume_period` records a formation sample only for pairs that were
*newly interviewed this period*: re-reading ``hat_y`` for an already-
interviewed pair would re-record a realization that is already in the average.

Following the project spec, a pure interview with no resulting match does NOT
produce a sample (matching the existing CA-ETC / RR-ETC baselines). Note that
the RL agents *do* observe ``hat_y`` without matching, so this is a disclosed
handicap for the bandit side; ``BanditCoreConfig.sample_source`` exposes the
alternatives.

Oracle powers (and their limits)
--------------------------------
Granted, and disclosed in the paper:
  * firm true preference ranking -- used for every firm-side acceptance
    decision and for UCB-D4's global deletion set,
  * market status -- the previous matching, occupancy, interview eligibility,
  * coordination indices ``Index(i)`` -- used only to stagger which arm an
    agent tries first among never-pulled arms (no preference information).

Never granted: a worker's own arm selection never reads ground-truth utility.
Worker estimates come only from the samples above. If that line were crossed
the benchmark would stop measuring what adaptive bandits do under temporally
extended feedback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np

import jax
import jax.numpy as jnp

from hirerl.constants import (
    INTERVIEW_PROPOSE,
    INTERVIEW_RESPOND,
    MATCH_PROPOSE,
    MATCH_RESPOND,
    RETENTION,
)
from hirerl.metrics import ground_truth_metrics, worker_proposing_da

NUM_PHASES = 5

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

#: Occupancy mode (a): a matched firm simply cannot be taken. This is the
#: environment's own constraint, unmodified, and it is the same constraint the
#: MARL policies face -- so it is the mode for the head-to-head figure.
OCCUPANCY_STRICT = "strict"

#: Occupancy mode (b): an occupied firm is told who *would* apply and may
#: release its incumbent for a truly better challenger. This restores the
#: information structure of the original papers, where every player proposes
#: every round and each arm sees all proposers. The firm still decides with its
#: own true preferences and never observes worker utilities or estimates. Mode
#: (a) vs (b) isolates how much of the bandit's loss comes from HireRL's
#: persistence constraint rather than from the learning problem.
OCCUPANCY_POACH = "oracle_poach"

#: Record only the unbiased post-interview observation.
SAMPLE_FORMATION = "formation"
#: Record only the tenure-biased reward the env pays at RETENTION.
SAMPLE_RETENTION = "retention"
#: Record both (the project spec's default).
SAMPLE_BOTH = "both"

#: Firms act on their true ranking (the spec's main setting).
FIRM_ORACLE = "oracle"
#: Firms act on their own empirical means, as in the RR-ETC baseline. Kept so
#: that firm-side regret can be compared on equal terms with RR-ETC, whose
#: firms are empirical-leaders rather than true-leaders.
FIRM_EMPIRICAL = "empirical"


@dataclass
class BanditCoreConfig:
    """Knobs shared by both algorithms. Algorithm-specific knobs live in
    ``UCBD4Config`` / ``CATSConfig``."""

    occupancy: str = OCCUPANCY_STRICT
    sample_source: str = SAMPLE_BOTH
    firm_policy: str = FIRM_ORACLE

    #: Which noise scale calibrates the confidence radius / posterior width.
    #: Formation samples carry sigma_interview, retention samples the smaller
    #: sigma_match. The spec forbids variance weighting, so a single scale is
    #: used; "interview" is the conservative choice.
    sigma_source: str = "interview"

    #: Whether a worker may *aspire* to a currently occupied firm. True means
    #: the optimistic index ranks all firms and the environment refuses the
    #: occupied ones, which is the "occupied arm rejects" semantics the other
    #: baselines document -- and it is what makes a rejection observable at
    #: all, so UCB-D4's local deletion and CA-TS's plausible set have something
    #: to act on.
    #:
    #: Setting this False (pre-filtering occupied firms out of the choice set)
    #: looks tidier and is badly wrong: in a balanced market the first staggered
    #: sweep matches every worker, after which no firm is free, every worker's
    #: choice set collapses to its own partner, and the market freezes at t = 1
    #: on an arbitrary assignment. ``test_noiseless_convergence`` reproduces
    #: that failure, so the flag is kept rather than deleted.
    aspire_to_occupied: bool = True

    #: A matched worker whose target differs from its partner dissolves this
    #: period -- the literal switch rule from the spec, and the default.
    #:
    #: With this flag set it instead only dissolves when the target is really
    #: attainable (free now, or being released for it under poaching). That
    #: sounds strictly better and in a balanced market it is strictly worse:
    #: under strict occupancy nobody ever quits, so no firm ever frees up, and
    #: the market is frozen again. Speculative quitting is the *only* source of
    #: mobility the environment leaves when firms cannot be poached, which is
    #: why the spec's seemingly self-destructive rule is the right one here.
    #: Keep it as the variant that demonstrates the freeze.
    quit_only_if_attainable: bool = False

    #: Compute ``friction_loss`` (one extra deferred-acceptance solve) every
    #: ``friction_every`` periods, holding the previous value in between. The
    #: DA solve is the only per-period cost that cannot be parallelized across
    #: time; at Nw = Nf = 100 its loop runs 410 iterations. The cumulative
    #: curve is a sum of a smooth aggregate, so subsampling is negligible.
    #: 1 = exact.
    friction_every: int = 1

    #: Emit the per-period estimator diagnostics (bias of mu_hat against the
    #: true mu, Kendall-tau of the induced ranking). These are the direct
    #: evidence for the tenure-bias mechanism described in the module
    #: docstring, and they cost one host-side pass over an (S, Nw, Nf) array.
    record_diagnostics: bool = True

    verbose: bool = True

    def validate(self) -> None:
        if self.occupancy not in (OCCUPANCY_STRICT, OCCUPANCY_POACH):
            raise ValueError(f"unknown occupancy mode {self.occupancy!r}")
        if self.sample_source not in (SAMPLE_FORMATION, SAMPLE_RETENTION, SAMPLE_BOTH):
            raise ValueError(f"unknown sample_source {self.sample_source!r}")
        if self.firm_policy not in (FIRM_ORACLE, FIRM_EMPIRICAL):
            raise ValueError(f"unknown firm_policy {self.firm_policy!r}")
        if self.sigma_source not in ("interview", "match"):
            raise ValueError(f"unknown sigma_source {self.sigma_source!r}")
        if self.friction_every < 1:
            raise ValueError("friction_every must be >= 1")


# ---------------------------------------------------------------------------
# Small array helpers. Everything is batched over S seeds; shapes are stated
# because mixing up (S, Nw, Nf) and (S, Nf, Nw) is the easiest mistake here.
# ---------------------------------------------------------------------------


def partner_of_worker(matched: np.ndarray) -> np.ndarray:
    """(S, Nw) firm id each worker is matched to, or -1. Capacity is 1."""
    return np.where(matched.any(axis=2), matched.argmax(axis=2), -1)


def incumbent_of_firm(matched: np.ndarray) -> np.ndarray:
    """(S, Nf) worker id each firm is matched to, or -1."""
    return np.where(matched.any(axis=1), matched.argmax(axis=1), -1)


def _onehot_targets(targets: np.ndarray, Nf: int) -> np.ndarray:
    """(S, Nw) target ids (-1 = NOOP) -> (S, Nw, Nf) bool "aims at"."""
    S, Nw = targets.shape
    want = np.zeros((S, Nw, Nf), dtype=bool)
    s_idx, w_idx = np.nonzero(targets >= 0)
    want[s_idx, w_idx, targets[s_idx, w_idx]] = True
    return want


def _gather_sf(arr_sf: np.ndarray, idx_sw: np.ndarray) -> np.ndarray:
    """(S, Nf) array sampled at (S, Nw) firm indices; -1 indices read slot 0.

    Callers must mask the result wherever ``idx_sw < 0``.
    """
    S = arr_sf.shape[0]
    return arr_sf[np.arange(S)[:, None], np.clip(idx_sw, 0, None)]


# ---------------------------------------------------------------------------
# The oracle
# ---------------------------------------------------------------------------


class MarketOracle:
    """Everything the baselines are allowed to know for free.

    HireRL utilities are shared across the two sides (``U[i, j] = <x_i, y_j>``
    for both worker and firm), so one matrix is both sides' true ranking and
    the stable matching is unique (assortative). The algorithms never use that
    fact; it only makes ``reference_match`` an unambiguous ground truth.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, outside: float,
                 sigma_interview: float, sigma_match: float,
                 sigma_source: str = "interview"):
        # x: (S, Nw, d)   y: (S, Nf, d)
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.S, self.Nw, self.d = self.x.shape
        self.Nf = self.y.shape[1]
        self.outside = float(outside)

        #: (S, Nw, Nf) true pair utility, the firm-side ranking the oracle serves.
        self.U = np.einsum("sid,sjd->sij", self.x, self.y)

        # Exact sub-gaussian scale of one worker-side sample: the observation
        # noise enters as x_i . eps with eps ~ N(0, sigma^2 I_d), hence
        # Var = ||x_i||^2 sigma^2. The generic "1-subgaussian" constant the
        # papers assume would be badly mis-scaled here (see README).
        sigma = sigma_interview if sigma_source == "interview" else sigma_match
        self.sigma_w = np.linalg.norm(self.x, axis=2) * sigma      # (S, Nw)
        self.sigma_f = np.linalg.norm(self.y, axis=2) * sigma      # (S, Nf)

        #: Coordination index. Used only to stagger which never-pulled arm an
        #: agent tries first, so the forced-exploration sweep is collision-free
        #: instead of every worker piling onto firm 0. Carries no preference
        #: information -- it is the report's ``Index(i)``.
        self.index = np.broadcast_to(np.arange(self.Nw), (self.S, self.Nw)).copy()

        self.ref_matched = np.asarray(
            jax.vmap(lambda u: worker_proposing_da(u, u, outside=self.outside))(
                jnp.asarray(self.U, jnp.float32)
            )
        )                                                           # (S, Nw, Nf)

        #: Every oracle consultation is counted so the paper can report the
        #: coordination budget these baselines were given for free.
        self.calls = 0

    # -- firm-side acceptance ------------------------------------------------

    def best_proposer(self, bids: np.ndarray,
                      firm_scores: Optional[np.ndarray] = None) -> np.ndarray:
        """Resolve each firm's competing proposals to a single winner.

        ``bids``: (S, Nw, Nf) bool, the proposals the firm can legally accept.
        ``firm_scores``: (S, Nw, Nf) ranking to use; defaults to the oracle's
        true ``U`` (``FIRM_ORACLE``). Pass the firm's empirical means for
        ``FIRM_EMPIRICAL``.

        Returns (S, Nf) winning worker id, or -1 where nobody bid. Ties resolve
        to the lowest worker id, which keeps runs reproducible (exact ties have
        measure zero under continuous features).
        """
        self.calls += 1
        scores = self.U if firm_scores is None else firm_scores
        masked = np.where(bids, scores, -np.inf)
        winner = masked.argmax(axis=1)
        return np.where(bids.any(axis=1), winner, -1)

    # -- occupancy mode (b) --------------------------------------------------

    def poach_releases(self, targets: np.ndarray,
                       matched: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Which occupied firms release their incumbent, and for whom.

        A matched firm receives no proposals in HireRL -- ``MATCH_PROPOSE``
        requires both sides unmatched -- so an occupied firm can never *see* a
        challenger. This tells it who would apply; the firm then compares with
        its own true preferences. It never learns a worker's utility or
        estimate, so the leak is "who is interested", which is precisely what
        an arm observes every round in the original papers.

        Returns ``(release, winner)``, both (S, Nf): ``release[s, j]`` is True
        when firm j plays "do not retain" this period, and ``winner[s, j]`` is
        the challenger it releases for (-1 where it does not).
        """
        self.calls += 1
        S, Nw, Nf = matched.shape
        incumbent = incumbent_of_firm(matched)                      # (S, Nf)
        occupied = incumbent >= 0

        want = _onehot_targets(targets, Nf)
        # Drop the incumbent's own aim so "challenger" always means someone else.
        s_o, f_o = np.nonzero(occupied)
        want[s_o, incumbent[s_o, f_o], f_o] = False

        masked = np.where(want, self.U, -np.inf)
        best = masked.argmax(axis=1)                                # (S, Nf)
        has_challenger = want.any(axis=1)

        sgrid = np.arange(S)[:, None]
        fgrid = np.arange(Nf)[None, :]
        inc_u = self.U[sgrid, np.clip(incumbent, 0, None), fgrid]
        best_u = self.U[sgrid, best, fgrid]

        release = occupied & has_challenger & (best_u > inc_u)
        return release, np.where(release, best, -1)


# ---------------------------------------------------------------------------
# Sample bookkeeping
# ---------------------------------------------------------------------------


class SampleStore:
    """Running counts and arithmetic means of the observed reward samples.

    Deliberately a plain arithmetic average of the raw signals: no division by
    the sigmoid reveal factor, no variance weighting, no attempt to back out
    the latent mu. That choice is the object of study, not an oversight -- see
    the module docstring.
    """

    def __init__(self, S: int, Nw: int, Nf: int):
        self.n_w = np.zeros((S, Nw, Nf), dtype=np.int64)
        self.sum_w = np.zeros((S, Nw, Nf), dtype=np.float64)
        self.n_f = np.zeros((S, Nf, Nw), dtype=np.int64)
        self.sum_f = np.zeros((S, Nf, Nw), dtype=np.float64)
        #: How many samples came from each channel, for the paper's table.
        self.n_formation = 0
        self.n_retention = 0

    @property
    def mu_w(self) -> np.ndarray:
        """(S, Nw, Nf) worker-side empirical mean; 0 where never sampled."""
        return np.where(self.n_w > 0, self.sum_w / np.maximum(self.n_w, 1), 0.0)

    @property
    def mu_f(self) -> np.ndarray:
        """(S, Nf, Nw) firm-side empirical mean; 0 where never sampled."""
        return np.where(self.n_f > 0, self.sum_f / np.maximum(self.n_f, 1), 0.0)

    def add_worker(self, mask: np.ndarray, values: np.ndarray) -> int:
        """Add one worker-side sample for every True entry of ``mask`` (S,Nw,Nf)."""
        self.sum_w += np.where(mask, values, 0.0)
        self.n_w += mask.astype(np.int64)
        return int(mask.sum())

    def add_firm(self, mask_wf: np.ndarray, values_wf: np.ndarray) -> int:
        """Same, given (S, Nw, Nf)-shaped mask / values (transposed on store)."""
        self.sum_f += np.where(mask_wf, values_wf, 0.0).transpose(0, 2, 1)
        self.n_f += mask_wf.astype(np.int64).transpose(0, 2, 1)
        return int(mask_wf.sum())


# ---------------------------------------------------------------------------
# Context handed to a policy
# ---------------------------------------------------------------------------


@dataclass
class MarketContext:
    """Immutable-per-episode facts plus the shared sample store.

    A policy keeps a reference to this and reads ``store.mu_w`` / ``store.n_w``
    rather than owning estimates itself, so both algorithms are guaranteed to
    learn from exactly the same sample stream.
    """

    S: int
    Nw: int
    Nf: int
    horizon: int
    oracle: MarketOracle
    store: SampleStore
    core: BanditCoreConfig

    @property
    def sigma_w(self) -> np.ndarray:          # (S, Nw)
        return self.oracle.sigma_w

    @property
    def U(self) -> np.ndarray:                # (S, Nw, Nf) -- oracle only
        return self.oracle.U


class PerPeriodPolicy(Protocol):
    """The only thing the two algorithms do differently.

    ``select_targets`` returns (S, Nw) int32 firm ids, -1 meaning "no action
    this period". Everything downstream -- legality, contests, retention,
    sampling -- is handled by this module.
    """

    name: str

    def reset(self, ctx: MarketContext) -> None:
        ...

    def select_targets(
        self,
        t: int,
        feasible: np.ndarray,          # (S, Nw, Nf) bool
        prev_matched: np.ndarray,      # (S, Nw, Nf) bool, last period's matching
        rng: np.random.Generator,
    ) -> np.ndarray:
        ...

    def consume(
        self,
        t: int,
        targets: np.ndarray,           # (S, Nw)
        attempted: np.ndarray,         # (S, Nw, Nf) bool, a real pull was made
        rejected: np.ndarray,          # (S, Nw, Nf) bool, the pull was refused
        retained: np.ndarray,          # (S, Nw, Nf) bool, post-RETENTION matching
    ) -> None:
        ...

    def diagnostics(self) -> Dict[str, float]:
        ...


# ---------------------------------------------------------------------------
# Feasibility, contests and action encoding
# ---------------------------------------------------------------------------


def feasible_firms(matched: np.ndarray, occupancy: str,
                   aspire_to_occupied: bool = True) -> np.ndarray:
    """(S, Nw, Nf) bool: firms a worker may *aim at* this period.

    This is an aspiration mask, not an attainability mask, and the distinction
    is the single most consequential modelling choice in this module.

    With ``aspire_to_occupied`` (the default) every firm is a legal aim in both
    occupancy modes. An aim at an occupied firm simply produces no proposal and
    is recorded as a rejection -- the "occupied arm rejects" semantics the
    RR-ETC baseline documents. That rejection is what UCB-D4's local deletion
    counts and what tells CA-TS its plausible set was wrong, so without it both
    algorithms lose the feedback channel they are built around.

    Pre-filtering the occupied firms out instead (``aspire_to_occupied=False``)
    freezes a balanced market at ``t = 1``: the opening staggered sweep matches
    everybody, no firm is free afterwards, so every worker's choice set is just
    its own partner and the arbitrary first assignment is permanent. See the
    note on :attr:`BanditCoreConfig.aspire_to_occupied`.

    Staying with the current partner is always available regardless, since the
    retention action needs no proposal.
    """
    if aspire_to_occupied or occupancy == OCCUPANCY_POACH:
        return np.ones_like(matched, dtype=bool)
    firm_free = ~matched.any(axis=1)                                # (S, Nf)
    feas = np.broadcast_to(firm_free[:, None, :], matched.shape).copy()
    feas |= matched
    return feas


@dataclass
class PeriodPlan:
    """The decoded plan for one market period, kept for the consume step."""

    w5: np.ndarray            # (5, S, Nw) int32 worker actions per phase
    f5: np.ndarray            # (5, S, Nf) int32 firm actions per phase
    attempted: np.ndarray     # (S, Nw, Nf) a real match proposal went out
    blocked: np.ndarray       # (S, Nw, Nf) aimed at an occupied firm that kept
                              # its incumbent -- a rejection in effect
    winner_of_firm: np.ndarray  # (S, Nf) who each firm accepts, -1 if nobody
    n_quits: int
    n_poach_releases: int


def encode_period_actions(
    targets: np.ndarray,
    matched: np.ndarray,
    interviewed: np.ndarray,
    oracle: MarketOracle,
    cfg: BanditCoreConfig,
    firm_scores: Optional[np.ndarray] = None,
) -> PeriodPlan:
    """Turn "worker i aims at firm j" into five phases of *legal* actions.

    Action encoding (see ``hirerl/env.py``): choice 0 is NOOP; a worker picking
    firm j sends ``j + 1``; a firm picking worker i sends ``i + 1``; at
    RETENTION choice 1 means retain.

    The five phases of one market period are INTERVIEW_PROPOSE,
    INTERVIEW_RESPOND, MATCH_PROPOSE, MATCH_RESPOND, RETENTION. Three env facts
    drive the whole encoding:

    1. ``MATCH_PROPOSE`` requires both sides unmatched *and* the pair to have
       interviewed before. ``interviewed`` is sticky, so the interview is paid
       once per pair, ever.
    2. Interview and match can complete inside one period -- ``interviewed`` is
       written at phase 1 and read at phase 2 -- so a brand-new pair needs no
       warm-up period.
    3. Dissolution only happens at RETENTION (phase 5), and re-matching needs
       both sides free at phase 3. So switching partners costs exactly one
       period of unemployment. That is the friction ``friction_loss`` measures.

    One invariant keeps this testable: **at most one winner per firm per
    period**. All contenders send their proposal (so their rejection is real
    and observable), the firm accepts only the winner, and the winner's
    interview-accept and match-accept go to the same worker -- otherwise the
    match would fail for want of ``interviewed`` and the env would void it
    silently.
    """
    S, Nw, Nf = matched.shape
    w5 = np.zeros((NUM_PHASES, S, Nw), dtype=np.int32)
    f5 = np.zeros((NUM_PHASES, S, Nf), dtype=np.int32)

    worker_free = ~matched.any(axis=2)                              # (S, Nw)
    firm_free = ~matched.any(axis=1)                                 # (S, Nf)
    partner = partner_of_worker(matched)                            # (S, Nw)

    # -- occupancy arbitration (mode b only) -------------------------------
    if cfg.occupancy == OCCUPANCY_POACH:
        release, poach_winner = oracle.poach_releases(targets, matched)
    else:
        release = np.zeros((S, Nf), dtype=bool)
        poach_winner = np.full((S, Nf), -1, dtype=np.int64)

    has_target = targets >= 0
    tgt_free = _gather_sf(firm_free, targets) & has_target
    tgt_release = _gather_sf(release, targets) & has_target
    tgt_poach_for_me = tgt_release & (
        _gather_sf(poach_winner, targets) == np.arange(Nw)[None, :]
    )
    # "Attainable" = the target can actually be entered, now or next period.
    attainable = tgt_free | tgt_poach_for_me

    # -- contests for free firms -------------------------------------------
    # Only an unmatched worker can propose, and only to a currently free firm.
    bids = _onehot_targets(np.where(worker_free & has_target, targets, -1), Nf)
    bids &= firm_free[:, None, :]
    winner_of_firm = oracle.best_proposer(bids, firm_scores=firm_scores)

    is_winner = np.zeros((S, Nw, Nf), dtype=bool)
    s_idx, f_idx = np.nonzero(winner_of_firm >= 0)
    is_winner[s_idx, winner_of_firm[s_idx, f_idx], f_idx] = True

    # -- phase 1 / 2: interviews -------------------------------------------
    # Every contender that has never interviewed this pair proposes, so that a
    # loss is observed as a genuine rejection. The firm accepts the winner's
    # interview (and only the winner's), keeping the one-winner invariant.
    needs_interview = bids & ~interviewed
    s_i, w_i, f_i = np.nonzero(needs_interview)
    w5[INTERVIEW_PROPOSE][s_i, w_i] = f_i + 1

    winner_needs_interview = is_winner & needs_interview
    s_i, w_i, f_i = np.nonzero(winner_needs_interview)
    f5[INTERVIEW_RESPOND][s_i, f_i] = w_i + 1

    # -- phase 3 / 4: match ------------------------------------------------
    # A contender can only match-propose when the pair will be interviewed by
    # the end of phase 1: either it already was, or it is this firm's winner.
    can_match = bids & (interviewed | winner_needs_interview)
    s_i, w_i, f_i = np.nonzero(can_match)
    w5[MATCH_PROPOSE][s_i, w_i] = f_i + 1

    match_accept = is_winner & can_match
    s_i, w_i, f_i = np.nonzero(match_accept)
    f5[MATCH_RESPOND][s_i, f_i] = w_i + 1

    # -- phase 5: retention ------------------------------------------------
    # Workers: keep the current partner when it is still the target; a winner
    # keeps the pair it just formed. Anything else means "quit", encoded as the
    # NOOP that the env reads as "do not retain".
    stay = matched & _onehot_targets(targets, Nf)                    # target == partner
    worker_keeps = stay.any(axis=2) | match_accept.any(axis=2)
    if cfg.quit_only_if_attainable:
        # Hold on to the job unless the intended destination is really open.
        worker_keeps |= (~worker_free) & ~attainable
    w5[RETENTION][worker_keeps] = 1

    # Firms: retain whatever they hold or just accepted, unless they are
    # releasing the incumbent for a better challenger (mode b).
    firm_holds = stay.any(axis=1) | match_accept.any(axis=1)         # (S, Nf)
    firm_keeps = firm_holds & ~release
    f5[RETENTION][firm_keeps] = 1

    # Count what the market paid for: a quit is a worker giving up a match it
    # held; a release is a firm ejecting one.
    quits = int(np.sum((~worker_free) & ~worker_keeps))
    blocked = _onehot_targets(targets, Nf) & ~firm_free[:, None, :] & ~matched

    return PeriodPlan(
        w5=w5, f5=f5,
        attempted=can_match,
        blocked=blocked,
        winner_of_firm=winner_of_firm,
        n_quits=quits,
        n_poach_releases=int(release.sum()),
    )


# ---------------------------------------------------------------------------
# Sample extraction
# ---------------------------------------------------------------------------


def consume_period(
    store: SampleStore,
    cfg: BanditCoreConfig,
    x: np.ndarray,                 # (S, Nw, d)
    y: np.ndarray,                 # (S, Nf, d)
    interviewed_before: np.ndarray,  # (S, Nw, Nf)
    post_match: Dict[str, np.ndarray],
    settled: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, int]:
    """Record this period's samples; return (retained, n_new_samples).

    ``post_match`` carries ``interviewed``, ``tentative_matched``, ``hat_x``,
    ``hat_y`` read after MATCH_RESPOND. ``settled`` carries ``matched``,
    ``rew_w``, ``rew_f`` read after RETENTION.
    """
    tentative = post_match["tentative_matched"]
    retained = settled["matched"]
    n_new = 0

    if cfg.sample_source in (SAMPLE_FORMATION, SAMPLE_BOTH):
        # Only pairs interviewed *this* period carry fresh interview noise. For
        # an already-interviewed pair hat_y still holds the previous draw, so
        # reading it again would duplicate a sample already in the average --
        # see the module docstring on the ever_matched mask.
        fresh = post_match["interviewed"] & ~interviewed_before
        mask = fresh & tentative
        if mask.any():
            w_val = np.einsum("sid,sijd->sij", x, post_match["hat_y"])
            f_val = np.einsum("sijd,sjd->sij", post_match["hat_x"], y)
            n_new += store.add_worker(mask, w_val)
            store.add_firm(mask, f_val)
            store.n_formation += int(mask.sum())

    if cfg.sample_source in (SAMPLE_RETENTION, SAMPLE_BOTH):
        # The retention sample is literally the reward the environment paid, so
        # the algorithm only ever learns from money it actually received.
        if retained.any():
            w_val = np.broadcast_to(settled["rew_w"][:, :, None], retained.shape)
            f_val = np.broadcast_to(settled["rew_f"][:, None, :], retained.shape)
            n_new += store.add_worker(retained, w_val)
            store.add_firm(retained, f_val)
            store.n_retention += int(retained.sum())

    return retained, n_new


def estimator_diagnostics(store: SampleStore, U: np.ndarray) -> Dict[str, float]:
    """How badly has the stationary average been distorted?

    These are the direct evidence for the tenure-bias mechanism: ``mu_bias`` is
    the mean signed error of the sample average on sampled pairs (expected to
    be negative, because retention samples are scaled by sigmoid(lambda*tau)),
    and ``rank_agree`` is the fraction of sampled pairs a worker orders the
    same way the truth does.
    """
    n = store.n_w
    seen = n > 0
    if not seen.any():
        return {"mu_bias": 0.0, "mu_abs_err": 0.0, "rank_agree": 0.0,
                "frac_sampled": 0.0}
    mu = store.mu_w
    err = np.where(seen, mu - U, 0.0)
    out = {
        "mu_bias": float(err.sum() / seen.sum()),
        "mu_abs_err": float(np.abs(err).sum() / seen.sum()),
        "frac_sampled": float(seen.mean()),
    }
    # Pairwise ranking agreement per worker, over its own sampled firms.
    agree = 0
    total = 0
    S, Nw, Nf = U.shape
    for s in range(S):
        for i in range(Nw):
            js = np.nonzero(seen[s, i])[0]
            if len(js) < 2:
                continue
            du = U[s, i, js][:, None] - U[s, i, js][None, :]
            dm = mu[s, i, js][:, None] - mu[s, i, js][None, :]
            iu = np.triu_indices(len(js), k=1)
            agree += int(np.sum(np.sign(du[iu]) == np.sign(dm[iu])))
            total += len(iu[0])
    out["rank_agree"] = float(agree / total) if total else 0.0
    return out


# ---------------------------------------------------------------------------
# Metrics kernel
# ---------------------------------------------------------------------------


def build_metrics_fn(compute_friction: bool):
    """Per-seed per-period metrics, in both gauges. ``jit(vmap(...))`` it.

    Two gauges are emitted side by side so a figure never mixes rulers:

    * **committed** (``*_committed``) -- the post-RETENTION ``state.matched``,
      which is what ``hirerl/metrics.py`` and therefore the PPO / MAPPO eval
      report. This is the natural gauge here, because unlike CA-ETC and RR-ETC
      these algorithms actually retain their matches.
    * **effective** (unsuffixed) -- ``matched | tentative_matched`` read after
      MATCH_RESPOND, which is the gauge CA-ETC and RR-ETC report. Emitted so a
      comparison against those two stays apples-to-apples.

    ``friction_loss`` depends only on the reference and belief-induced
    matchings, so it is gauge-independent and has no twin.

    ``ref_matched`` is passed in because x and y are fixed for an episode, so
    the reference matching is computed once at reset instead of once per period.
    """

    def _metrics(settled, post_match, ref_matched, outside):
        U = jnp.einsum("id,jd->ij", settled.x, settled.y)
        ref = ref_matched.astype(jnp.float32)
        ref_true = jnp.sum(ref * U)

        cm = settled.matched.astype(jnp.float32)
        Uw_c = jnp.sum(settled.x[:, None, :] * settled.hat_y, axis=-1)
        Uf_c = jnp.sum(settled.hat_x * settled.y[None, :, :], axis=-1)

        eff = (post_match.matched | post_match.tentative_matched).astype(jnp.float32)
        Uw_e = jnp.sum(post_match.x[:, None, :] * post_match.hat_y, axis=-1)
        Uf_e = jnp.sum(post_match.hat_x * post_match.y[None, :, :], axis=-1)

        Nw, Nf = settled.matched.shape
        norm = jnp.float32(max(min(Nw, Nf), 1))
        n_matched = jnp.sum(cm)

        out = {
            # effective gauge (CA-ETC / RR-ETC ruler)
            "regret_w_total": ref_true - jnp.sum(eff * Uw_e),
            "regret_f_total": ref_true - jnp.sum(eff * Uf_e),
            "social_welfare": jnp.sum(eff * (Uw_e + Uf_e)),
            # committed gauge (PPO / MAPPO ruler)
            "regret_w_total_committed": ref_true - jnp.sum(cm * Uw_c),
            "regret_f_total_committed": ref_true - jnp.sum(cm * Uf_c),
            "social_welfare_committed": jnp.sum(cm * (Uw_c + Uf_c)),
            # true-utility views: insensitive to belief noise, and the
            # positive-part variant catches an unstable matching whose
            # aggregate value happens to equal the stable one.
            "social_welfare_true_committed": 2.0 * jnp.sum(cm * U),
            "regret_true_pos_total": jnp.sum(
                jnp.maximum(jnp.sum(ref * U, axis=1) - jnp.sum(cm * U, axis=1), 0.0)
            ),
            "match_rate": n_matched / norm,
            # Mean spell length of the live matches: the headline evidence for
            # whether a stationary estimator can hold a match together.
            "mean_match_duration": jnp.sum(cm * settled.current_tenure)
            / jnp.maximum(n_matched, 1.0),
            "dissolutions": settled.dissolutions_this_period.astype(jnp.float32),
        }
        if compute_friction:
            # friction_loss and execution_loss both need the belief-induced
            # matching, so --no_friction drops the decomposition along with it.
            # Within each gauge, regret_true = friction_loss + execution_loss.
            bi = worker_proposing_da(Uw_c, Uf_c, outside)
            gt_eff = ground_truth_metrics(
                U, ref, bi, post_match.matched | post_match.tentative_matched
            )
            gt_com = ground_truth_metrics(U, ref, bi, settled.matched)
            out["friction_loss"] = gt_eff["friction_loss"]   # gauge-independent
            out["regret_true_total"] = gt_eff["regret_true_total"]
            out["execution_loss"] = gt_eff["execution_loss"]
            out["social_welfare_true"] = gt_eff["social_welfare_true"]
            out["regret_true_total_committed"] = gt_com["regret_true_total"]
            out["execution_loss_committed"] = gt_com["execution_loss"]
        return out

    return _metrics


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

#: Extra episode length handed to the env so its horizon auto-reset never
#: fires mid-run. ``env._step_impl`` replaces the state with a fresh reset once
#: ``market_t >= horizon``, which would hand us a brand-new market instead of
#: the final settled snapshot. ``eval_and_plot.py`` uses the same +10 trick.
HORIZON_BUFFER = 10


class BanditDriver:
    """Runs ``S`` seeds of one policy in lockstep on a single ``BatchedEnv``.

    Every seed consumes exactly one market period per iteration, so the batch
    stays aligned on the time axis and the environment work is one vmapped
    dispatch per phase. Unlike the explore-then-commit baselines these
    algorithms have no block structure -- selection is a pure array expression
    over (S, Nw, Nf) -- so there is no per-seed state machine and S = 1 is just
    the degenerate case of the same code path.
    """

    def __init__(self, env, num_seeds: int, base_rng, policy: PerPeriodPolicy,
                 core: Optional[BanditCoreConfig] = None,
                 num_periods: Optional[int] = None,
                 unified_seeds: bool = False,
                 x_override: Optional[np.ndarray] = None,
                 y_override: Optional[np.ndarray] = None):
        from jax_pbt.env.batched_env import BatchedEnv

        self.core = core or BanditCoreConfig()
        self.core.validate()

        self.env_single = env
        self.S = int(num_seeds)
        self.Nw, self.Nf = int(env.Nw), int(env.Nf)
        self.policy = policy
        self.outside = float(env.config.outside_option)

        # The env is built with a horizon buffer (see HORIZON_BUFFER), so the
        # number of periods we actually drive is tracked separately.
        self.T = int(num_periods if num_periods is not None
                     else env.horizon - HORIZON_BUFFER)
        if self.T <= 0:
            raise ValueError(
                f"num_periods must be positive (got {self.T}); build the env "
                f"with horizon = num_periods + {HORIZON_BUFFER}."
            )

        self.bench = BatchedEnv(env, num_envs=self.S)
        self.const_batch = self.bench.default_const

        # Two market derivations. The default matches BatchedCAETCBaseline and
        # BatchedRoundRobinETC, so the same base_rng gives bit-identical
        # per-seed markets across all the bandit baselines. ``unified_seeds``
        # instead mirrors eval_and_plot.py's per-seed derivation, which is what
        # pairs the markets with the PPO / MAPPO evaluation -- required for any
        # comparison against them.
        if unified_seeds:
            seed_rngs = jax.random.split(base_rng, self.S)
            rst_keys = jax.vmap(lambda k: jax.random.split(k)[1])(seed_rngs)
            self.state, _ = jax.vmap(self.env_single.reset)(rst_keys, self.const_batch)
            self.rng = base_rng
        else:
            self.rng, rst_rng = jax.random.split(base_rng)
            self.state, _ = self.bench.reset(rst_rng, self.const_batch)

        if x_override is not None or y_override is not None:
            self.state = self.state.replace(
                x=_broadcast_seeds(x_override, self.S, self.state.x),
                y=_broadcast_seeds(y_override, self.S, self.state.y),
            )

        self.oracle = MarketOracle(
            np.asarray(self.state.x), np.asarray(self.state.y),
            outside=self.outside,
            sigma_interview=float(env.config.sigma_interview),
            sigma_match=float(env.config.sigma_match),
            sigma_source=self.core.sigma_source,
        )
        self.store = SampleStore(self.S, self.Nw, self.Nf)
        self.ctx = MarketContext(
            S=self.S, Nw=self.Nw, Nf=self.Nf, horizon=self.T,
            oracle=self.oracle, store=self.store, core=self.core,
        )
        self.policy.reset(self.ctx)

        self._ref_batch = jnp.asarray(self.oracle.ref_matched)
        self._np_rng = np.random.default_rng(
            int(jax.random.randint(base_rng, (), 0, 2 ** 31 - 1))
        )

        self._build_kernels()
        self._init_records()

        self.market_period = 0
        self.n_quits = 0
        self.n_poach_releases = 0
        self.n_blocked = 0
        self.sched_misses = 0

    # -- setup -------------------------------------------------------------

    def _build_kernels(self):
        bench, const = self.bench, self.const_batch

        def _step(rng, state, w_act, f_act):
            return bench.step(rng, const, state,
                              [{"choice": w_act}, {"choice": f_act}])

        self._step_jit = jax.jit(_step)

        metrics_fn = build_metrics_fn(compute_friction=True)
        probe_keys = sorted(
            metrics_fn(
                jax.tree_util.tree_map(lambda a: a[0], self.state),
                jax.tree_util.tree_map(lambda a: a[0], self.state),
                jnp.zeros((self.Nw, self.Nf), bool), self.outside,
            ).keys()
        )
        self._rec_keys = probe_keys

        def _stacked(settled, post_match, ref, outside):
            out = jax.vmap(metrics_fn, in_axes=(0, 0, 0, None))(
                settled, post_match, ref, outside)
            return jnp.stack([out[k] for k in probe_keys])          # (n_keys, S)

        self._metrics_jit = jax.jit(_stacked)

        # The cheap kernel skips the extra deferred-acceptance solve, which
        # costs it the whole ground-truth decomposition, not just
        # friction_loss: regret_true_total, execution_loss and
        # social_welfare_true all need the belief-induced matching too. So the
        # key set is probed from the cheap kernel itself rather than filtered
        # by name -- otherwise adding a term to that block silently breaks
        # every --friction_every > 1 run.
        cheap_fn = build_metrics_fn(compute_friction=False)
        cheap_keys = sorted(
            cheap_fn(
                jax.tree_util.tree_map(lambda a: a[0], self.state),
                jax.tree_util.tree_map(lambda a: a[0], self.state),
                jnp.zeros((self.Nw, self.Nf), bool), self.outside,
            ).keys()
        )
        self._cheap_keys = cheap_keys
        #: Keys only the full kernel produces; held at their last computed
        #: value on the periods in between.
        self._held_keys = [k for k in probe_keys if k not in set(cheap_keys)]

        def _stacked_cheap(settled, post_match, ref, outside):
            out = jax.vmap(cheap_fn, in_axes=(0, 0, 0, None))(
                settled, post_match, ref, outside)
            return jnp.stack([out[k] for k in cheap_keys])
        self._metrics_cheap_jit = jax.jit(_stacked_cheap)

    def _init_records(self):
        # Preallocated (S, T) host buffers. Stacking T per-period device arrays
        # instead would build a single op with T operands at materialize time,
        # which is fine at 1k periods and pathological at 100k.
        self._buf = {k: np.zeros((self.S, self.T), dtype=np.float32)
                     for k in self._rec_keys}
        self._diag: List[Dict[str, float]] = []

    # -- main loop ---------------------------------------------------------

    def run(self) -> Dict:
        import time
        t_start = time.time()

        # Seeded as zeros so a run whose very first period is a held one (any
        # --friction_every > 1) has something to carry forward.
        held = {k: np.zeros((self.S,), dtype=np.float32) for k in self._held_keys}

        for t in range(1, self.T + 1):
            matched = np.asarray(self.state.matched)
            interviewed_before = np.asarray(self.state.interviewed)
            prev_matched = np.asarray(self.state.prev_matched)

            feasible = feasible_firms(matched, self.core.occupancy,
                                      self.core.aspire_to_occupied)
            targets = self.policy.select_targets(
                t, feasible, prev_matched, self._np_rng)
            targets = np.asarray(targets, dtype=np.int64)

            firm_scores = None
            if self.core.firm_policy == FIRM_EMPIRICAL:
                # (S, Nf, Nw) -> (S, Nw, Nf) so it lines up with `bids`.
                firm_scores = self.store.mu_f.transpose(0, 2, 1)

            plan = encode_period_actions(
                targets, matched, interviewed_before,
                self.oracle, self.core, firm_scores=firm_scores,
            )

            post_match, settled, rew_w, rew_f = self._run_phases(plan)

            retained, _ = consume_period(
                self.store, self.core,
                self.oracle.x, self.oracle.y,
                interviewed_before,
                post_match={
                    "interviewed": np.asarray(post_match.interviewed),
                    "tentative_matched": np.asarray(post_match.tentative_matched),
                    "hat_x": np.asarray(post_match.hat_x),
                    "hat_y": np.asarray(post_match.hat_y),
                },
                settled={
                    "matched": np.asarray(settled.matched),
                    "rew_w": np.asarray(rew_w),
                    "rew_f": np.asarray(rew_f),
                },
            )

            tentative = np.asarray(post_match.tentative_matched)
            # A rejection is an attempted pull the firm refused, plus (mode b)
            # an aim at an occupied firm that kept its incumbent. In strict mode
            # the latter never happens, because feasibility excluded it.
            rejected = (plan.attempted & ~tentative) | plan.blocked
            self.policy.consume(t, targets, plan.attempted, rejected, retained)

            # The one-winner invariant says every accepted pair must appear in
            # tentative_matched. A miss means an action was voided by the env,
            # which is always a bug in the encoding -- never a market outcome.
            accepted = np.zeros_like(tentative)
            s_i, f_i = np.nonzero(plan.winner_of_firm >= 0)
            accepted[s_i, plan.winner_of_firm[s_i, f_i], f_i] = True
            accepted &= plan.attempted
            self.sched_misses += int(np.sum(accepted & ~tentative))

            self.n_quits += plan.n_quits
            self.n_poach_releases += plan.n_poach_releases
            self.n_blocked += int(plan.blocked.sum())

            # -- metrics ---------------------------------------------------
            do_friction = (t % self.core.friction_every == 0) or (t == self.T)
            if do_friction:
                rec = np.asarray(self._metrics_jit(
                    settled, post_match, self._ref_batch, self.outside))
                for ki, k in enumerate(self._rec_keys):
                    self._buf[k][:, t - 1] = rec[ki]
                held = {k: self._buf[k][:, t - 1].copy() for k in self._held_keys}
            else:
                rec = np.asarray(self._metrics_cheap_jit(
                    settled, post_match, self._ref_batch, self.outside))
                for ki, k in enumerate(self._cheap_keys):
                    self._buf[k][:, t - 1] = rec[ki]
                # Hold the whole decomposition, not just friction_loss, so the
                # identity regret_true = friction_loss + execution_loss still
                # reads consistently on a held period.
                for k, v in held.items():
                    self._buf[k][:, t - 1] = v

            self.market_period = t

            if self.core.record_diagnostics and (t % max(self.T // 20, 1) == 0):
                d = estimator_diagnostics(self.store, self.oracle.U)
                d["t"] = t
                d.update({f"policy/{k}": v
                          for k, v in self.policy.diagnostics().items()})
                self._diag.append(d)

            if self.core.verbose and t % max(self.T // 10, 1) == 0:
                mr = float(self._buf["match_rate"][:, t - 1].mean())
                md = float(self._buf["mean_match_duration"][:, t - 1].mean())
                print(f"  [t={t:>6}/{self.T}] match_rate={mr:.3f} "
                      f"mean_duration={md:7.2f} "
                      f"quits={self.n_quits} releases={self.n_poach_releases}")

        return self._materialize(time.time() - t_start)

    def _run_phases(self, plan: PeriodPlan):
        """Advance all seeds through the five phases of one market period."""
        post_match = None
        rew_w = rew_f = None
        state = self.state
        for ph in range(NUM_PHASES):
            self.rng, sub = jax.random.split(self.rng)
            state, _obs, rew, _done, _info = self._step_jit(
                sub, state,
                jnp.asarray(plan.w5[ph]), jnp.asarray(plan.f5[ph]),
            )
            if ph == MATCH_RESPOND:
                post_match = state
            if ph == RETENTION:
                rew_w, rew_f = rew[0], rew[1]
        self.state = state
        return post_match, state, rew_w, rew_f

    # -- output ------------------------------------------------------------

    def _materialize(self, wall: float) -> Dict:
        T = self.market_period
        history = {k: v[:, :T] for k, v in self._buf.items()}
        history["t"] = np.arange(1, T + 1, dtype=np.int32)
        history["num_seeds"] = self.S
        history["Nw"] = self.Nw
        history["Nf"] = self.Nf
        history["market_periods"] = T
        history["wall_seconds"] = wall
        history["policy"] = self.policy.name
        history["occupancy"] = self.core.occupancy
        history["diagnostics"] = self._diag
        history["counters"] = {
            "oracle_calls": self.oracle.calls,
            "n_quits": self.n_quits,
            "n_poach_releases": self.n_poach_releases,
            "n_blocked_aims": self.n_blocked,
            "sched_misses": self.sched_misses,
            "samples_formation": self.store.n_formation,
            "samples_retention": self.store.n_retention,
            **{f"policy/{k}": v for k, v in self.policy.diagnostics().items()},
        }
        history["final_estimator"] = estimator_diagnostics(
            self.store, self.oracle.U)
        return history


def _broadcast_seeds(arr, S: int, fallback):
    """Test hook: accept (N, d) to share one market across seeds, or (S, N, d)."""
    if arr is None:
        return fallback
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        a = np.broadcast_to(a, (S, *a.shape))
    return jnp.asarray(a)
