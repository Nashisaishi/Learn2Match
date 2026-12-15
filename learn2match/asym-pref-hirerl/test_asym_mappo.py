"""Checks for the asymmetric MAPPO port (asym_mappo.py).

  1. With tastes set to the types (u = x, v = y), the asymmetric env and critic
     inputs reproduce the submitted critic inputs on the submitted env, plus
     one more pair channel equal to their last (x_i . y_j).
  2. On an asymmetric draw the two privileged channels are the worker's value
     <u_i, y_j> and the firm's value <x_i, v_j>, and they differ.
  3. The spec's widths match the inputs, and the critic runs on them.
  4. End-to-end MAPPO training cycles on the asymmetric env move all three
     train states (actor RNN off and on).
  5. --critic_mode strict is refused; the default (privileged) is accepted.

    JAX_PLATFORMS=cpu python learn2match/asym-pref-hirerl/test_asym_mappo.py
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", ".."),
           os.path.join(_HERE, ".."),
           os.path.join(_HERE, "..", "examples"),
           os.path.join(_HERE, "..", "mappo-hirerl")):
    sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import central_critic as cc  # noqa: E402
import eval_and_plot  # noqa: E402
import mappo_trainer  # noqa: E402
import train_hirerl_ippo  # noqa: E402
import train_hirerl_mappo  # noqa: E402
from hirerl import HireRLConfig, HireRLEnv  # noqa: E402
from test_mappo_smoke import _rolled_state, _train_args  # noqa: E402

import asym_mappo  # noqa: E402
from asym_env import AsymHireRLEnv  # noqa: E402
from asym_patch import install_train  # noqa: E402

NW, NF, D, H = 3, 4, 2, 8
CFG = HireRLConfig(Nw=NW, Nf=NF, d=D, horizon=H, sigma_interview=0.3,
                   sigma_match=0.1, non_negative_features=True,
                   compute_settled_metrics=False)
FAILED = []


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAILED.append(name)


class SharedTasteEnv(AsymHireRLEnv):
    """u = x, v = y: the submitted model, run through the asymmetric code."""

    def _initial_state(self, rng):
        st = super()._initial_state(rng)
        return st.replace(u=st.x, v=st.y)


def critic_inputs(env_cls, spec_cls, extras_fn, build_fn, privileged=True):
    env = env_cls(CFG)
    state, wobs, fobs = _rolled_state(env, CFG, jax.random.key(0))
    space, _ = env.get_observation_space()
    spec = spec_cls.from_spaces(space, Nw=NW, Nf=NF, d=D, horizon=H,
                                privileged=privileged)
    extras = extras_fn(state, H) if privileged else None
    return spec, state, build_fn(spec, wobs, fobs, extras)


SUBMITTED = (cc.CriticInputSpec, cc.privileged_extras_from_state, cc.build_critic_inputs)
PORTED = (asym_mappo.AsymCriticInputSpec, asym_mappo.asym_privileged_extras_from_state,
          asym_mappo.asym_build_critic_inputs)

# --- 1. u = x reproduces the submitted critic inputs --------------------------
spec_s, _, sub = critic_inputs(HireRLEnv, *SUBMITTED)
spec_p, _, same = critic_inputs(SharedTasteEnv, *PORTED)
check("u=x: pair = submitted pair + a copy of its last channel",
      bool(jnp.array_equal(same["pair"][..., :-1], sub["pair"]))
      and bool(jnp.array_equal(same["pair"][..., -1], sub["pair"][..., -1])),
      f"pair {tuple(same['pair'].shape)} vs submitted {tuple(sub['pair'].shape)}")
check("u=x: worker / firm / global context unchanged",
      all(bool(jnp.array_equal(same[k], sub[k]))
          for k in ("worker_ctx", "firm_ctx", "global_ctx")))

# --- 2. the two channels on an asymmetric draw --------------------------------
spec_a, st, asym = critic_inputs(AsymHireRLEnv, *PORTED)
U_w = jnp.einsum("...id,...jd->...ij", st.u, st.y)
U_f = jnp.einsum("...id,...jd->...ij", st.x, st.v)
check("worker channel is <u_i, y_j>", bool(jnp.allclose(asym["pair"][..., -2], U_w)))
check("firm channel is <x_i, v_j>", bool(jnp.allclose(asym["pair"][..., -1], U_f)))
check("the two channels differ", not bool(jnp.allclose(U_w, U_f)))

# --- 3. widths and a critic forward -------------------------------------------
check("privileged pair_dim = submitted + 1", spec_a.pair_dim == spec_s.pair_dim + 1,
      f"{spec_a.pair_dim} vs {spec_s.pair_dim}")
strict_s, _, _ = critic_inputs(HireRLEnv, *SUBMITTED, privileged=False)
strict_p, _, _ = critic_inputs(AsymHireRLEnv, *PORTED, privileged=False)
check("strict pair_dim unchanged", strict_p.pair_dim == strict_s.pair_dim)
zero = spec_a.zero_inputs((1,))
check("inputs have the spec's shapes", all(zero[k].shape == asym[k].shape for k in zero))
critic = cc.PairGridCritic(hidden_size=16)
v_w, v_f = critic.apply(critic.init_params(jax.random.key(1), spec_a), **asym)
check("critic emits every agent's value", v_w.shape == (1, NW) and v_f.shape == (1, NF))

# --- 4. training cycles on the asymmetric env ---------------------------------
install_train(train_hirerl_ippo, eval_and_plot)
asym_mappo.install(train_hirerl_mappo, mappo_trainer)
for use_rnn in (False, True):
    tag = f"use_rnn={use_rnn}"
    ctrl = train_hirerl_mappo.HireRLMAPPOController(
        _train_args(use_rnn=use_rnn, non_negative_features=True))
    space, _ = ctrl.batched_env.get_observation_space()
    check(f"[{tag}] env is the asymmetric one", "belief_value" in space.keys())
    run_state = ctrl.init_run_state(jax.random.key(0))
    check(f"[{tag}] critic spec is the ported one",
          isinstance(ctrl.critic_spec, asym_mappo.AsymCriticInputSpec)
          and ctrl.critic_spec.privileged)
    const_seq = ctrl.get_train_env_const_seq()
    before = run_state[1]
    for _ in range(2):
        run_state, train_info, optim_info = ctrl.training_cycle(run_state, const_seq)
    after = run_state[1]
    finite = all(bool(jnp.all(jnp.isfinite(v))) for oi in optim_info for v in oi.values())
    check(f"[{tag}] optimizer stats finite", finite)
    for i, name in enumerate(("worker actor", "firm actor", "critic")):
        moved = not all(bool(jnp.allclose(a, b))
                        for a, b in zip(jax.tree_util.tree_leaves(before[i]),
                                        jax.tree_util.tree_leaves(after[i])))
        check(f"[{tag}] {name} params moved", moved)

# --- 5. only the privileged critic is accepted --------------------------------
argv = sys.argv
try:
    sys.argv = ["train_asym_mappo.py", "--critic_mode", "strict"]
    try:
        train_hirerl_mappo.get_args()
        refused = False
    except SystemExit as e:
        refused = "privileged critic" in str(e.code)
    check("--critic_mode strict is refused", refused)
    sys.argv = ["train_asym_mappo.py"]
    check("default critic is accepted",
          train_hirerl_mappo.get_args().critic_mode == "privileged")
finally:
    sys.argv = argv

print("\nALL PASSED" if not FAILED else f"\nFAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
