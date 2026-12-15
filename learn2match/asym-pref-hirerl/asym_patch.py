"""Point the submitted training and eval scripts at the asymmetric env.

train_hirerl_ippo.py and eval_and_plot.py look up their env class and metric
functions as module globals at call time, so swapping those globals is enough
to run them unchanged on asym_env.AsymHireRLEnv: same flags, same checkpoint
format, same CSV schema. Nothing under hirerl/ or examples/ is edited.

The one function replaced wholesale is eval_and_plot.build_rollout_fn, because
its per-period record lists its keys explicitly: the asymmetric copy below adds
the per-side ground-truth keys and returns (x, u) / (y, v) instead of (x, y),
which asym_planner_welfare needs. Everything else in it is the submitted code.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from jax_pbt.env.spaces import Action

from asym_env import (
    SIDE_KEYS,
    AsymHireRLEnv,
    asym_compute_all_metrics,
    asym_compute_per_agent_metrics,
    asym_planner_welfare,
    true_values,
)

STEPS_PER_PERIOD = 5


def asym_build_rollout_fn(env, policy_step, init_agent_state, num_market_steps,
                          compute_true_matched_welfare: bool = False,
                          slim_history: bool = False):
    """eval_and_plot.build_rollout_fn for the asymmetric env (same contract)."""
    const = env.default_const
    outside = float(env.config.outside_option)

    def step_phase(carry, _):
        rng, env_state, obs_lst, agent_state = carry
        rng, sub = jax.random.split(rng)
        (w_choice, f_choice), next_agent_state, rng = policy_step(rng, obs_lst, agent_state)
        action = [
            Action({"choice": jnp.asarray(w_choice, dtype=jnp.int32)}),
            Action({"choice": jnp.asarray(f_choice, dtype=jnp.int32)}),
        ]
        next_env_state, next_obs_lst, rew_lst, _, info = env.step(sub, const, env_state, action)
        return (rng, next_env_state, next_obs_lst, next_agent_state), (rew_lst, info)

    def step_market_period(carry, _):
        carry, (rew_seq, info_seq) = jax.lax.scan(
            step_phase, carry, xs=None, length=STEPS_PER_PERIOD,
        )
        _rng, env_state, _obs_lst, _agent_state = carry
        rew_w_settled = rew_seq[0][-1]
        rew_f_settled = rew_seq[1][-1]
        sm = jax.tree.map(lambda x: x[-1], info_seq["settled_metrics"])

        per = asym_compute_per_agent_metrics(env_state, outside)
        record = {
            "t": env_state.market_t,
            "reward_w_total":    jnp.sum(rew_w_settled),
            "reward_f_total":    jnp.sum(rew_f_settled),
            "regret_w_total":    jnp.sum(per["per_worker_regret"]),
            "regret_f_total":    jnp.sum(per["per_firm_regret"]),
            "info_loss_w_total": jnp.sum(per["per_worker_information_loss"]),
            "info_loss_f_total": jnp.sum(per["per_firm_information_loss"]),
            "social_welfare":    sm["social_welfare"],
            "social_welfare_da_ref": sm["social_welfare_da_ref"],
            "friction_loss":     sm["friction_loss"],
            "match_rate":        sm["match_rate"],
            "regret_true_total":     sm["regret_true_total"],
            "regret_true_pos_total": sm["regret_true_pos_total"],
            "execution_loss":        sm["execution_loss"],
            "social_welfare_true":   sm["social_welfare_true"],
            **{k: sm[k] for k in SIDE_KEYS},
            "reward_w_per_agent":    rew_w_settled,
            "reward_f_per_agent":    rew_f_settled,
            "regret_w_per_agent":    per["per_worker_regret"],
            "regret_f_per_agent":    per["per_firm_regret"],
            "info_loss_w_per_agent": per["per_worker_information_loss"],
            "info_loss_f_per_agent": per["per_firm_information_loss"],
        }
        if not slim_history:
            record.update({
                "matched_matrix":     env_state.matched,
                "interviewed_matrix": env_state.interviewed,
                "cumulative_tenure":  env_state.cumulative_tenure,
            })
        if compute_true_matched_welfare:
            U_w, U_f = true_values(env_state)
            record["true_matched_welfare"] = jnp.sum(
                env_state.matched.astype(jnp.float32) * (U_w + U_f)
            )
        return carry, record

    def rollout_fn(rng):
        rng, rng_reset = jax.random.split(rng)
        env_state, obs_lst = env.reset(rng_reset, const)
        agent_state = init_agent_state()
        init_carry = (rng, env_state, obs_lst, agent_state)
        _, history = jax.lax.scan(
            step_market_period, init_carry, xs=None, length=num_market_steps,
        )
        return (history,
                jnp.stack([env_state.x, env_state.u]),
                jnp.stack([env_state.y, env_state.v]))

    return rollout_fn


def _with_side_csv(save_csvs):
    """Wrap save_batched_cumulative_csvs: also write cumulative_sides.csv."""
    def save(history, out_dir):
        paths = save_csvs(history, out_dir)
        cols = {"t": np.asarray(history["t"])}
        for key in SIDE_KEYS:
            if key not in history:
                continue
            cum = np.cumsum(np.asarray(history[key]), axis=1)     # (N, T)
            n = cum.shape[0]
            mean = cum.mean(axis=0)
            half = 1.96 * cum.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
            cols[f"cum_{key}_mean"] = mean
            cols[f"cum_{key}_median"] = np.median(cum, axis=0)
            cols[f"cum_{key}_ci_lo"] = mean - half
            cols[f"cum_{key}_ci_hi"] = mean + half
        path = Path(out_dir) / "cumulative_sides.csv"
        pd.DataFrame(cols).to_csv(path, index=False)
        paths["cumulative_sides"] = path
        return paths
    return save


def _nan_planner(x, y):
    # The training-time eval rollout returns types only, and the asymmetric
    # first best needs the tastes too. It is a logged reference, not a
    # training signal, so it is reported as NaN rather than as a wrong number.
    return np.full(np.asarray(x).shape[0], np.nan)


def install_train(train_mod, eval_mod) -> None:
    train_mod.HireRLEnv = AsymHireRLEnv
    train_mod.compute_all_metrics = asym_compute_all_metrics
    train_mod.compute_planner_welfare = _nan_planner
    # build_stateful_rollout_fn (the training-time eval) reads this global.
    eval_mod.compute_per_agent_metrics = asym_compute_per_agent_metrics


def install_eval(eval_mod) -> None:
    eval_mod.HireRLEnv = AsymHireRLEnv
    eval_mod.compute_per_agent_metrics = asym_compute_per_agent_metrics
    eval_mod.build_rollout_fn = asym_build_rollout_fn
    eval_mod.compute_planner_welfare = asym_planner_welfare
    eval_mod.save_batched_cumulative_csvs = _with_side_csv(eval_mod.save_batched_cumulative_csvs)
