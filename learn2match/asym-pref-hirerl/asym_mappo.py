"""MAPPO (mappo-hirerl) under asymmetric preferences, with the paper's critic.

The submitted ("privileged") critic sees the role observations plus two
training-time extras: the true pair utility x_i . y_j and market_t / horizon.
Under asymmetric preferences the two sides value a pair differently, so the
critic is given both true values in place of the one shared value:

  * the pair channel that held x_i . y_j holds the worker's value <u_i, y_j>;
  * one more pair channel holds the firm's value <x_i, v_j>.

With u = x, v = y both channels equal x_i . y_j, so the inputs are the
submitted ones plus a copy of their last channel (test_asym_mappo.py).
Nothing else in the critic, the trainer or the actors changes; the env,
rewards and metrics come from asym_patch.install_train, as for IPPO.

Only the privileged critic is ported. The strict critic reads a fixed list of
observation fields written before belief_value existed, so it would silently
leave that field out; train_asym_mappo.py refuses --critic_mode strict rather
than run it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

import central_critic as cc


class AsymCriticInputSpec(cc.CriticInputSpec):
    """CriticInputSpec with one more privileged pair channel (the firm's value)."""

    @property
    def pair_dim(self) -> int:
        return super().pair_dim + (1 if self.privileged else 0)


def asym_privileged_extras_from_state(env_state, horizon: int) -> dict[str, jax.Array]:
    """central_critic.privileged_extras_from_state with both sides' true values."""
    extras = cc.privileged_extras_from_state(env_state, horizon)
    extras["xy"] = jnp.einsum("...id,...jd->...ij", env_state.u, env_state.y)
    extras["xy_f"] = jnp.einsum("...id,...jd->...ij", env_state.x, env_state.v)
    return extras


def asym_build_critic_inputs(spec, worker_obs, firm_obs, extras=None):
    """central_critic.build_critic_inputs plus the firm-value pair channel."""
    inputs = cc.build_critic_inputs(spec, worker_obs, firm_obs, extras)
    if spec.privileged:
        inputs["pair"] = jnp.concatenate(
            [inputs["pair"], extras["xy_f"][..., None]], axis=-1)
    return inputs


def install(mappo_train_mod, trainer_mod) -> None:
    """Patch train_hirerl_mappo and mappo_trainer; run after asym_patch.install_train.

    Both modules look these names up as globals when the critic is built and
    when the rollout / update functions are traced.
    """
    mappo_train_mod.CriticInputSpec = AsymCriticInputSpec
    trainer_mod.privileged_extras_from_state = asym_privileged_extras_from_state
    trainer_mod.build_critic_inputs = asym_build_critic_inputs

    orig_get_args = mappo_train_mod.get_args

    def get_args():
        args = orig_get_args()
        if args.critic_mode != "privileged":
            raise SystemExit(
                "train_asym_mappo.py ports only the paper's privileged critic; "
                f"--critic_mode {args.critic_mode} is not supported (asym_mappo.py)."
            )
        return args

    mappo_train_mod.get_args = get_args
