"""CA-ETC (ca-etc-hirerl) under asymmetric preferences.

CA-ETC touches the market in three places; each is re-pointed here and nothing
in ca-etc-hirerl/ is edited:

  * The exploration kernel scores every pulled pair by each side's own
    belief-based value, worker <u_i, hat_y_ij> and firm <hat_x_ij, v_j> (was
    <x_i, hat_y_ij> and <hat_x_ij, y_j>). The exploitation kernel never scores
    pairs and is unchanged.
  * The per-period metrics: same keys as batched_ca_etc_baseline's, with
    values and ground truth defined as in asym_env (side means under the
    submitted names), plus per-side committed-gauge terms.
  * The planner value needs the tastes as well as the types, so it is computed
    once per market after the run instead of from per-period x_snap / y_snap
    (which the records no longer carry).

The env is AsymHireRLEnv, so the rewards it pays on retention are already
asymmetric.
"""

from __future__ import annotations

from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np

import batched_ca_etc_baseline as etc
from hirerl.metrics import worker_proposing_da

from asym_env import (
    _side_terms,
    asym_planner_welfare,
    belief_values,
    true_values,
    write_side_csv,
)


def _asym_metrics_single(state, outside: float) -> Dict[str, jax.Array]:
    """batched_ca_etc_baseline._effective_metrics_single for the asymmetric env."""
    effective = state.matched | state.tentative_matched
    eff = effective.astype(jnp.float32)
    cm = state.matched.astype(jnp.float32)

    U_w, U_f = true_values(state)
    B_w, B_f = belief_values(state)
    ref = worker_proposing_da(U_w, U_f, outside).astype(jnp.float32)
    bi = worker_proposing_da(B_w, B_f, outside).astype(jnp.float32)

    reward_w_per = jnp.sum(eff * B_w, axis=1)
    reward_f_per = jnp.sum(eff * B_f, axis=0)
    regret_w_per = jnp.sum(ref * U_w, axis=1) - reward_w_per
    regret_f_per = jnp.sum(ref * U_f, axis=0) - reward_f_per

    # Errors in the estimated TYPES, which is still what the observations reveal.
    diff_y_sq = jnp.sum((state.hat_y - state.y[None, :, :]) ** 2, axis=-1)
    diff_x_sq = jnp.sum((state.hat_x - state.x[:, None, :]) ** 2, axis=-1)
    info_loss_w_per = jnp.sum(eff * diff_y_sq, axis=1)
    info_loss_f_per = jnp.sum(eff * diff_x_sq, axis=0)

    we = _side_terms(U_w, ref, bi, eff, axis=1)
    fe = _side_terms(U_f, ref, bi, eff, axis=0)
    wc = _side_terms(U_w, ref, bi, cm, axis=1)
    fc = _side_terms(U_f, ref, bi, cm, axis=0)

    Nw, Nf = effective.shape
    norm = jnp.float32(max(min(Nw, Nf), 1))

    return {
        "matched_matrix": effective,
        "reward_w_per_agent": reward_w_per,
        "reward_f_per_agent": reward_f_per,
        "regret_w_per_agent": regret_w_per,
        "regret_f_per_agent": regret_f_per,
        "info_loss_w_per_agent": info_loss_w_per,
        "info_loss_f_per_agent": info_loss_f_per,
        "reward_w_total": jnp.sum(reward_w_per),
        "reward_f_total": jnp.sum(reward_f_per),
        "regret_w_total": jnp.sum(regret_w_per),
        "regret_f_total": jnp.sum(regret_f_per),
        "info_loss_w_total": jnp.sum(info_loss_w_per),
        "info_loss_f_total": jnp.sum(info_loss_f_per),
        "social_welfare": jnp.sum(eff * (B_w + B_f)),
        "social_welfare_committed": jnp.sum(cm * (B_w + B_f)),
        "regret_w_total_committed": jnp.sum(ref * U_w) - jnp.sum(cm * B_w),
        "regret_f_total_committed": jnp.sum(ref * U_f) - jnp.sum(cm * B_f),
        "match_rate": jnp.sum(eff) / norm,
        # Ground truth, effective gauge (side means; friction is gauge-free).
        "regret_true_total": 0.5 * (we["regret"] + fe["regret"]),
        "regret_true_pos_total": 0.5 * (we["pos"] + fe["pos"]),
        "friction_loss": 0.5 * (we["friction"] + fe["friction"]),
        "execution_loss": 0.5 * (we["execution"] + fe["execution"]),
        "social_welfare_true": jnp.sum(eff * (U_w + U_f)),
        # Ground truth, committed gauge.
        "regret_true_total_committed": 0.5 * (wc["regret"] + fc["regret"]),
        "regret_true_pos_total_committed": 0.5 * (wc["pos"] + fc["pos"]),
        "execution_loss_committed": 0.5 * (wc["execution"] + fc["execution"]),
        "social_welfare_true_committed": jnp.sum(cm * (U_w + U_f)),
        # Per side, committed gauge (cumulative_sides.csv).
        "regret_true_w_committed": wc["regret"],
        "regret_true_f_committed": fc["regret"],
        "friction_loss_w": wc["friction"],
        "friction_loss_f": fc["friction"],
        "execution_loss_w_committed": wc["execution"],
        "execution_loss_f_committed": fc["execution"],
    }


def _asym_vmapped_metrics(state_batch, outside: float) -> Dict[str, jax.Array]:
    return jax.vmap(_asym_metrics_single, in_axes=(0, None))(state_batch, outside)


def _asym_build_explore_period(bench, const_batch, Nw: int, Nf: int, N: int, outside: float):
    """batched_ca_etc_baseline._build_explore_period with each pulled pair scored
    by the side's own taste. Everything else is the submitted kernel."""

    @jax.jit
    def kernel(rng, state, w_means, w_counts, f_means, f_counts, schedule):
        # worker_action[n, i] = schedule[i] + 1 if scheduled, else 0 (NOOP);
        # firm_action[n, j] = i + 1 iff schedule[i] == j.
        scheduled_mask_w = schedule >= 0
        worker_act_single = jnp.where(scheduled_mask_w, schedule + 1, 0).astype(jnp.int32)
        sched_2d = (schedule[:, None] == jnp.arange(Nf)[None, :])     # (Nw, Nf)
        worker_id_plus_one = jnp.arange(Nw, dtype=jnp.int32) + 1
        firm_act_single = jnp.sum(sched_2d.astype(jnp.int32) * worker_id_plus_one[:, None], axis=0)
        firm_act_single = firm_act_single.astype(jnp.int32)

        zeros_w = jnp.zeros((N, Nw), dtype=jnp.int32)
        zeros_f = jnp.zeros((N, Nf), dtype=jnp.int32)
        wa_b = jnp.broadcast_to(worker_act_single, (N, Nw))
        fa_b = jnp.broadcast_to(firm_act_single, (N, Nf))

        rng_p1, rng_p2, rng_p3, rng_p4, rng_p5 = jax.random.split(rng, 5)

        # INTERVIEW_PROPOSE, INTERVIEW_RESPOND, MATCH_PROPOSE, MATCH_RESPOND.
        state, _, _, _, _ = bench.step(rng_p1, const_batch, state,
                                       [{"choice": wa_b}, {"choice": zeros_f}])
        state, _, _, _, _ = bench.step(rng_p2, const_batch, state,
                                       [{"choice": zeros_w}, {"choice": fa_b}])
        state, _, _, _, _ = bench.step(rng_p3, const_batch, state,
                                       [{"choice": wa_b}, {"choice": zeros_f}])
        state, _, _, _, _ = bench.step(rng_p4, const_batch, state,
                                       [{"choice": zeros_w}, {"choice": fa_b}])

        # A pair is pulled iff scheduled AND it landed in tentative_matched.
        sched_2d_b = jnp.broadcast_to(sched_2d, (N, Nw, Nf))
        pulled = state.tentative_matched & sched_2d_b                  # (N, Nw, Nf)
        pulled_int = pulled.astype(jnp.int32)

        # The one change: worker <u_i, hat_y_ij>, firm <hat_x_ij, v_j>.
        w_reward = jnp.sum(state.u[:, :, None, :] * state.hat_y, axis=-1)        # (N, Nw, Nf)
        f_reward = jnp.sum(state.hat_x * state.v[:, None, :, :], axis=-1)        # (N, Nw, Nf)

        new_w_counts = w_counts + pulled_int
        new_w_means = jnp.where(
            pulled,
            (w_means * w_counts.astype(jnp.float32) + w_reward)
                / jnp.maximum(new_w_counts, 1).astype(jnp.float32),
            w_means,
        )
        pulled_t = pulled.transpose(0, 2, 1)                             # (N, Nf, Nw)
        f_reward_t = f_reward.transpose(0, 2, 1)                         # (N, Nf, Nw)
        new_f_counts = f_counts + pulled_t.astype(jnp.int32)
        new_f_means = jnp.where(
            pulled_t,
            (f_means * f_counts.astype(jnp.float32) + f_reward_t)
                / jnp.maximum(new_f_counts, 1).astype(jnp.float32),
            f_means,
        )

        record = _asym_vmapped_metrics(state, outside)

        # RETENTION: NOOP, which releases everything for the next round.
        state, _, _, _, _ = bench.step(rng_p5, const_batch, state,
                                       [{"choice": zeros_w}, {"choice": zeros_f}])

        return state, new_w_means, new_w_counts, new_f_means, new_f_counts, record

    return kernel


class AsymBatchedCAETCBaseline(etc.BatchedCAETCBaseline):
    """BatchedCAETCBaseline that also reports the asymmetric first best.

    Types and tastes never change during a run, so the planner value is one
    number per market, read off the final state.
    """

    def run(self) -> Dict[str, np.ndarray]:
        history = super().run()
        st = self.state
        history["social_welfare_planner"] = asym_planner_welfare(
            np.stack([np.asarray(st.x), np.asarray(st.u)], axis=1),
            np.stack([np.asarray(st.y), np.asarray(st.v)], axis=1),
        )
        return history


def install(plot_mod) -> None:
    """Patch plot_batched_ca_etc_baseline (and the module it drives)."""
    from asym_env import AsymHireRLEnv

    # Both kernels look these up as module globals when they are first traced.
    etc._vmapped_metrics = _asym_vmapped_metrics
    etc._build_explore_period = _asym_build_explore_period
    plot_mod.HireRLEnv = AsymHireRLEnv
    plot_mod.BatchedCAETCBaseline = AsymBatchedCAETCBaseline
    orig_save = plot_mod.save_batched_cumulative_csvs

    def save_batched_cumulative_csvs(history, out_dir):
        paths = orig_save(history, out_dir)
        write_side_csv(history, out_dir)
        return paths

    plot_mod.save_batched_cumulative_csvs = save_batched_cumulative_csvs
