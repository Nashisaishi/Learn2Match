"""HireRL with asymmetric two-sided preferences.

The submitted environment gives both sides of a pair the same value,
<x_i, y_j>. Here an agent's TYPE (what the other side values in it) and its
TASTE (what it values in the other side) are separate draws:

    worker i: type x_i, taste u_i   values firm j   at <u_i, y_j>
    firm   j: type y_j, taste v_j   values worker i at <x_i, v_j>

so the two sides' pair values are independent and the worker- and firm-optimal
stable matchings can differ (diagnose_conflict.py: 34% of 20x20 and 75% of
100x100 markets). u = x, v = y recovers the submitted model.

What does NOT change: the types x, y are drawn exactly as before (same rng
chain, so a seed gives the same types as in the submitted runs), and agents
still learn the other side's TYPE from the same interview and tenure
observations. Tastes are drawn like types -- |N(0, I_d)| under
non_negative_features -- independently of them (fold_in(rng, 11) and
fold_in(rng, 12)), and every agent knows its own.

Three things change, all here and none in hirerl/:
  * rewards: worker <u_i, hat_y_ij>, firm <hat_x_ij, v_j> (were <x_i, hat_y_ij>
    and <hat_x_ij, y_j>);
  * observations: one extra per-candidate field, ``belief_value``, the agent's
    own valuation of each candidate under its current belief (worker
    <u_i, hat_y_ij>, firm <hat_x_ij, v_j>). It is what an agent that knows its
    taste and its beliefs can compute. Without it the per-candidate scorer in
    hirerl/model.py would have to learn a bilinear form in a taste it is never
    shown;
  * metrics: true values U_w = <u_i, y_j>, U_f = <x_i, v_j>, and the
    worker-proposing DA solved on the pair (U_w, U_f), i.e. the worker-optimal,
    firm-pessimal stable matching.

Metric keys keep the submitted names so every downstream script reads them
unchanged. The ground-truth ones (regret_true_total, friction_loss,
execution_loss, regret_true_pos_total) are the MEAN of the worker-side and the
firm-side value, which equals the submitted per-side value when u = x, v = y;
the per-side values are added as *_w / *_f. social_welfare_true and
social_welfare_da_ref sum both sides, so

    social_welfare_true = social_welfare_da_ref - 2 * regret_true_total

still holds exactly, and so does the 2V(M*)/T market-pairing check.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from jax_pbt.env.spaces import ContinuousSpace

from hirerl import HireRLConfig, HireRLEnv
from hirerl import metrics as hm
from hirerl.constants import RETENTION
from hirerl.state import HireRLState

# fold_in tags for the two taste draws. hirerl/env.py uses 1 and 2 for
# noisy_hat_init, so these leave every existing rng stream untouched.
TASTE_TAG_W = 11
TASTE_TAG_F = 12

# Per-side ground-truth keys added on top of hirerl.metrics.compute_all_metrics.
SIDE_KEYS = (
    "regret_true_w", "regret_true_f",
    "friction_loss_w", "friction_loss_f",
    "execution_loss_w", "execution_loss_f",
)

#: For the scripted baselines, which record both gauges: cumulative_sides.csv
#: column -> history key. Committed gauge throughout, to match the MARL runs'
#: cumulative_sides.csv (friction does not depend on the gauge).
SIDE_COLUMNS = (
    ("cum_regret_true_w", "regret_true_w_committed"),
    ("cum_regret_true_f", "regret_true_f_committed"),
    ("cum_friction_loss_w", "friction_loss_w"),
    ("cum_friction_loss_f", "friction_loss_f"),
    ("cum_execution_loss_w", "execution_loss_w_committed"),
    ("cum_execution_loss_f", "execution_loss_f_committed"),
)


class AsymHireRLState(HireRLState):
    u: jax.Array            # (Nw, d) worker tastes
    v: jax.Array            # (Nf, d) firm tastes


def true_values(state: AsymHireRLState) -> tuple[jax.Array, jax.Array]:
    """(U_w, U_f), both (Nw, Nf): worker i's value of firm j, firm j's of worker i."""
    U_w = jnp.einsum("id,jd->ij", state.u, state.y)
    U_f = jnp.einsum("id,jd->ij", state.x, state.v)
    return U_w, U_f


def belief_values(state: AsymHireRLState) -> tuple[jax.Array, jax.Array]:
    """The same two values under the agents' current beliefs about types."""
    B_w = jnp.sum(state.u[:, None, :] * state.hat_y, axis=-1)
    B_f = jnp.sum(state.hat_x * state.v[None, :, :], axis=-1)
    return B_w, B_f


def _side_terms(U, ref_f, bi_f, exec_f, axis: int) -> dict:
    """One side's ground-truth terms; ``axis`` sums over that side's partners."""
    ref, bi, ex = jnp.sum(ref_f * U), jnp.sum(bi_f * U), jnp.sum(exec_f * U)
    per_ref = jnp.sum(ref_f * U, axis=axis)
    per_exec = jnp.sum(exec_f * U, axis=axis)
    return {
        "regret": ref - ex,
        "pos": jnp.sum(jnp.maximum(per_ref - per_exec, 0.0)),
        "friction": ref - bi,
        "execution": bi - ex,
    }


def asym_compute_all_metrics(state: AsymHireRLState, outside: float) -> dict:
    """Counterpart of hirerl.metrics.compute_all_metrics; see module docstring."""
    U_w, U_f = true_values(state)
    B_w, B_f = belief_values(state)
    ref = hm.worker_proposing_da(U_w, U_f, outside=outside)
    bi = hm.worker_proposing_da(B_w, B_f, outside=outside)
    ref_f = ref.astype(jnp.float32)
    bi_f = bi.astype(jnp.float32)
    mat_f = state.matched.astype(jnp.float32)
    w = _side_terms(U_w, ref_f, bi_f, mat_f, axis=1)
    f = _side_terms(U_f, ref_f, bi_f, mat_f, axis=0)
    return {
        "social_welfare":        jnp.sum(mat_f * (B_w + B_f)),
        "social_welfare_da_ref": jnp.sum(ref_f * (U_w + U_f)),
        "worker_regret":         jnp.sum(ref_f * U_w) - jnp.sum(mat_f * B_w),
        "firm_regret":           jnp.sum(ref_f * U_f) - jnp.sum(mat_f * B_f),
        "match_rate":            hm.match_rate(state),
        "interview_rate":        hm.interview_rate(state),
        "dissolution_rate":      hm.dissolution_rate(state),
        "regret_true_total":     0.5 * (w["regret"] + f["regret"]),
        "regret_true_pos_total": 0.5 * (w["pos"] + f["pos"]),
        "friction_loss":         0.5 * (w["friction"] + f["friction"]),
        "execution_loss":        0.5 * (w["execution"] + f["execution"]),
        "social_welfare_true":   jnp.sum(mat_f * (U_w + U_f)),
        "regret_true_w":         w["regret"],
        "regret_true_f":         f["regret"],
        "friction_loss_w":       w["friction"],
        "friction_loss_f":       f["friction"],
        "execution_loss_w":      w["execution"],
        "execution_loss_f":      f["execution"],
    }


def asym_compute_all_metrics_zero() -> dict:
    """Zero pytree with exactly the keys of :func:`asym_compute_all_metrics`."""
    z = jnp.float32(0.0)
    return {**hm.compute_all_metrics_zero(), **{k: z for k in SIDE_KEYS}}


@jax.jit
def asym_compute_per_agent_metrics(state: AsymHireRLState, outside: float) -> dict:
    """Counterpart of hirerl.metrics.compute_per_agent_metrics (same keys)."""
    U_w, U_f = true_values(state)
    B_w, B_f = belief_values(state)
    ref = hm.worker_proposing_da(U_w, U_f, outside=outside)
    ref_f = ref.astype(jnp.float32)
    mat_f = state.matched.astype(jnp.float32)
    return {
        "ref_matched": ref,
        "per_worker_regret": jnp.sum(ref_f * U_w, axis=1) - jnp.sum(mat_f * B_w, axis=1),
        "per_firm_regret": jnp.sum(ref_f * U_f, axis=0) - jnp.sum(mat_f * B_f, axis=0),
        "per_worker_information_loss": hm.per_worker_information_loss(state),
        "per_firm_information_loss": hm.per_firm_information_loss(state),
    }


def asym_planner_welfare(xu: np.ndarray, yv: np.ndarray) -> np.ndarray:
    """First-best two-sided welfare, max over matchings of sum(U_w + U_f).

    ``xu`` stacks (x, u) and ``yv`` stacks (y, v), each (num_seeds, 2, n, d) --
    what the vmapped asymmetric rollout returns in place of the bare (x, y)
    that eval_and_plot.compute_planner_welfare receives.
    """
    from scipy.optimize import linear_sum_assignment

    x, u = xu[:, 0], xu[:, 1]
    y, v = yv[:, 0], yv[:, 1]
    out = np.empty(x.shape[0], dtype=np.float64)
    for s in range(x.shape[0]):
        W = u[s] @ y[s].T + x[s] @ v[s].T
        rows, cols = linear_sum_assignment(-W)
        out[s] = W[rows, cols].sum()
    return out


def write_side_csv(history, out_dir) -> None:
    """cumulative_sides.csv for a baseline history of (num_seeds, T) arrays."""
    import pandas as pd
    from pathlib import Path

    cols = {"t": np.asarray(history["t"])}
    for name, key in SIDE_COLUMNS:
        if key not in history:
            continue
        cum = np.cumsum(np.asarray(history[key]), axis=1)
        n = cum.shape[0]
        mean = cum.mean(axis=0)
        half = 1.96 * cum.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
        cols[f"{name}_mean"] = mean
        cols[f"{name}_median"] = np.median(cum, axis=0)
        cols[f"{name}_ci_lo"] = mean - half
        cols[f"{name}_ci_hi"] = mean + half
    pd.DataFrame(cols).to_csv(Path(out_dir) / "cumulative_sides.csv", index=False)


class AsymHireRLEnv(HireRLEnv):
    """HireRLEnv with private tastes; see the module docstring."""

    def __init__(self, config: HireRLConfig | None = None) -> None:
        super().__init__(config)
        self._worker_obs_space["belief_value"] = ContinuousSpace(
            (self.Nf,), low=-1e6, high=1e6)
        self._firm_obs_space["belief_value"] = ContinuousSpace(
            (self.Nw,), low=-1e6, high=1e6)

    def _initial_state(self, rng: jax.Array) -> AsymHireRLState:
        base = super()._initial_state(rng)
        u = jax.random.normal(jax.random.fold_in(rng, TASTE_TAG_W), (self.Nw, self.d))
        v = jax.random.normal(jax.random.fold_in(rng, TASTE_TAG_F), (self.Nf, self.d))
        if self.config.non_negative_features:
            u, v = jnp.abs(u), jnp.abs(v)
        fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
        return AsymHireRLState(**fields, u=u.astype(jnp.float32), v=v.astype(jnp.float32))

    def _phase_dispatch(self, rng, const, state, worker_act, firm_act):
        # The submitted RETENTION branch pays <x_i, hat_y_ij> / <hat_x_ij, y_j>
        # on the retained pairs and leaves new_state.matched = retained and
        # hat_x / hat_y = this period's fresh observations, so the asymmetric
        # payment can be recomputed from new_state alone. Every other phase
        # pays nothing in either model.
        new_state, rew_w, rew_f = super()._phase_dispatch(
            rng, const, state, worker_act, firm_act)
        is_ret = state.phase == jnp.int32(RETENTION)
        B_w, B_f = belief_values(new_state)
        held = new_state.matched.astype(jnp.float32)
        rew_w = jnp.where(is_ret, jnp.sum(held * B_w, axis=1), rew_w)
        rew_f = jnp.where(is_ret, jnp.sum(held * B_f, axis=0), rew_f)
        new_state = new_state.replace(
            last_reward_w=jnp.where(is_ret, rew_w, new_state.last_reward_w),
            last_reward_f=jnp.where(is_ret, rew_f, new_state.last_reward_f),
        )
        return new_state, rew_w, rew_f

    def _build_obs_lst(self, state: AsymHireRLState):
        worker_obs, firm_obs = super()._build_obs_lst(state)
        B_w, B_f = belief_values(state)
        worker_obs["belief_value"] = B_w            # (Nw, Nf)
        firm_obs["belief_value"] = B_f.T            # (Nf, Nw)
        return [worker_obs, firm_obs]

    def _step_impl(self, rng, const, state, action):
        # Same as HireRLEnv._step_impl except that the settled metrics come
        # from asym_compute_all_metrics.
        worker_act = action[0]["choice"].astype(jnp.int32)
        firm_act = action[1]["choice"].astype(jnp.int32)

        rng, rng_phase = jax.random.split(rng)
        new_state, rew_w, rew_f = self._phase_dispatch(rng_phase, const, state, worker_act, firm_act)

        was_retention = hm.is_settled_transition(state.phase)
        done = was_retention & (new_state.market_t >= self.horizon)

        if self._compute_settled_metrics:
            raw_metrics = asym_compute_all_metrics(new_state, self._outside_option)
            settled_metrics = jax.tree_util.tree_map(
                lambda v: jnp.where(was_retention, v, jnp.zeros_like(v)),
                raw_metrics,
            )
        else:
            settled_metrics = asym_compute_all_metrics_zero()

        rng, rng_reset = jax.random.split(rng)
        reset_state = self._initial_state(rng_reset)
        final_state = jax.tree_util.tree_map(
            lambda new, reset: jax.lax.select(done, reset, new),
            new_state, reset_state,
        )

        obs_lst = self._build_obs_lst(final_state)
        done_w = jnp.broadcast_to(done, (self.Nw,))
        done_f = jnp.broadcast_to(done, (self.Nf,))
        info = {
            "phase": new_state.phase,
            "market_t": new_state.market_t,
            "interviews_this_period": new_state.interviews_this_period,
            "matches_formed_this_period": new_state.matches_formed_this_period,
            "dissolutions_this_period": new_state.dissolutions_this_period,
            "is_settled": was_retention,
            "settled_metrics": settled_metrics,
        }
        return final_state, obs_lst, [rew_w, rew_f], [done_w, done_f], info
