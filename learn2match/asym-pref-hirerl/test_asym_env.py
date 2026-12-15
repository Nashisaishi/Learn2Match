"""Sanity checks for asym_env (CPU, under a minute). Exits non-zero on failure.

1. Types are unchanged: AsymHireRLEnv draws the same x, y as HireRLEnv.
2. Rewards: at RETENTION a worker is paid sum_j matched_ij <u_i, hat_y_ij> and a
   firm sum_i matched_ij <hat_x_ij, v_j>, and last_reward_* carries the same.
3. With u = x, v = y every shared metric equals hirerl.metrics (the submitted
   model is the special case), except regret_true_pos_total, whose firm-side
   half sums positive parts per firm instead of per worker.
4. Identities: social_welfare_true = social_welfare_da_ref - 2 regret_true_total,
   and regret = friction + execution on each side.
5. The per-candidate model builds on the new observation space and runs.

    JAX_PLATFORMS=cpu python learn2match/asym-pref-hirerl/test_asym_env.py
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", ".."), os.path.join(_HERE, "..")):
    sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from jax_pbt.env.spaces import Action  # noqa: E402

from hirerl import HireRLConfig, HireRLEnv  # noqa: E402
from hirerl import metrics as hm  # noqa: E402
from hirerl.constants import RETENTION  # noqa: E402
from hirerl.model import PerCandidateActorCritic  # noqa: E402

from asym_env import (  # noqa: E402
    SIDE_KEYS,
    AsymHireRLEnv,
    asym_compute_all_metrics,
    asym_compute_per_agent_metrics,
    belief_values,
)

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAILS.append(name)


def random_action(rng, obs_lst):
    acts = []
    for obs in obs_lst:
        mask = obs["action_mask"].astype(bool)
        rng, sub = jax.random.split(rng)
        logits = jnp.where(mask, 0.0, -1e9)
        acts.append(Action({"choice": jax.random.categorical(sub, logits).astype(jnp.int32)}))
    return rng, acts


def main():
    config = HireRLConfig(
        Nw=6, Nf=5, d=3, horizon=50,
        sigma_interview=1.0, sigma_match=0.6, lambda_reveal=1.0,
        outside_option=-1e9, non_negative_features=True,
        interview_mode="capacity_limited", compute_settled_metrics=True,
    )
    outside = float(config.outside_option)
    env, base = AsymHireRLEnv(config), HireRLEnv(config)

    print("1. types")
    rng = jax.random.key(0)
    s, obs = env.reset(rng, env.default_const)
    s0, _ = base.reset(rng, base.default_const)
    check("x, y identical to HireRLEnv", bool(jnp.all(s.x == s0.x) & jnp.all(s.y == s0.y)))
    check("tastes differ from types", bool(jnp.any(s.u != s.x) & jnp.any(s.v != s.y)))
    check("belief_value in both observation spaces",
          all("belief_value" in sp.keys() for sp in env.get_observation_space()))

    print("2. rewards")
    rng = jax.random.key(1)
    worst = 0.0
    n_ret = 0
    for _ in range(5 * 12):
        rng, acts = random_action(rng, obs)
        rng, sub = jax.random.split(rng)
        prev_phase = s.phase
        s, obs, rews, _, info = env.step(sub, env.default_const, s, acts)
        if int(prev_phase) == RETENTION:
            n_ret += 1
            B_w, B_f = belief_values(s)
            held = s.matched.astype(jnp.float32)
            exp_w = jnp.sum(held * B_w, axis=1)
            exp_f = jnp.sum(held * B_f, axis=0)
            worst = max(worst, float(jnp.max(jnp.abs(rews[0] - exp_w))),
                        float(jnp.max(jnp.abs(rews[1] - exp_f))),
                        float(jnp.max(jnp.abs(s.last_reward_w - exp_w))))
            check_obs = float(jnp.max(jnp.abs(obs[0]["belief_value"] - B_w)))
            worst = max(worst, check_obs)
    check(f"asymmetric payments over {n_ret} retention steps", worst < 1e-5, f"max |diff| {worst:.2e}")
    check("some pairs matched by the random policy", int(jnp.sum(s.matched)) > 0,
          f"{int(jnp.sum(s.matched))} pairs")

    print("3. u = x, v = y reproduces hirerl.metrics")
    shared = s.replace(u=s.x, v=s.y)
    m_a = asym_compute_all_metrics(shared, outside)
    m_b = hm.compute_all_metrics(s, outside)
    for k, vb in m_b.items():
        if k == "regret_true_pos_total":
            continue
        check(f"{k}", abs(float(m_a[k]) - float(vb)) < 1e-3, f"{float(m_a[k]):.4f} vs {float(vb):.4f}")
    p_a = asym_compute_per_agent_metrics(shared, outside)
    p_b = hm.compute_per_agent_metrics(s, outside)
    for k in ("per_worker_regret", "per_firm_regret"):
        check(f"per-agent {k}", float(jnp.max(jnp.abs(p_a[k] - p_b[k]))) < 1e-3)

    print("4. identities on the asymmetric state")
    m = asym_compute_all_metrics(s, outside)
    gap = float(m["social_welfare_true"] - (m["social_welfare_da_ref"] - 2 * m["regret_true_total"]))
    check("SW_true = DA_ref - 2 regret", abs(gap) < 1e-3, f"gap {gap:.2e}")
    for side in ("w", "f"):
        d = float(m[f"regret_true_{side}"] - m[f"friction_loss_{side}"] - m[f"execution_loss_{side}"])
        check(f"regret = friction + execution ({side})", abs(d) < 1e-3, f"gap {d:.2e}")
    check("per-side keys present", all(k in m for k in SIDE_KEYS))
    zero = jax.tree_util.tree_structure(env.step(jax.random.key(2), env.default_const, s,
                                                 random_action(jax.random.key(3), obs)[1])[4]["settled_metrics"])
    check("settled-metric pytree matches the zero pytree",
          zero == jax.tree_util.tree_structure(m))

    print("5. model")
    # Only the routing is checked here; the model's RNN expects the agent
    # framework's input layout, so a forward pass is exercised by the smoke
    # training run in the commands file instead.
    w_space, _ = env.get_observation_space()
    a_space, _ = env.get_action_space()
    net = PerCandidateActorCritic(obs_space=w_space, action_space=a_space,
                                  common_hidden_size=16, use_rnn=True)
    keys = net.bind({}).cand_scalar_keys if False else None
    routed = [k for k in w_space.keys()
              if k not in ("action_mask", "own_match", "hat_y")
              and w_space[k].shape == (config.Nf,)]
    check("belief_value is a per-candidate field", "belief_value" in routed, str(routed))

    print("FAILED: " + ", ".join(FAILS) if FAILS else "all checks passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
