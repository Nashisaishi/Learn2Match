"""Round-Robin ETC (rr-etc-hirerl) under asymmetric preferences.

RR-ETC touches the market in three places; each is re-pointed here and nothing
in rr-etc-hirerl/ is edited:

  * The samples. A worker scores a pulled firm at its own belief-based value,
    <u_i, hat_y_ij>, and a firm scores the worker at <hat_x_ij, v_j> (were
    <x_i, hat_y_ij> and <hat_x_ij, y_j>). The worker's confidence radius
    scales with ||u_i|| * sigma_interview, the noise of its own sample.
  * The oracle. The arm-readiness gate and the influence safe set both read
    the firms' TRUE ranking of the workers, which is now <x_i, v_j>. The
    reference matching is the worker-proposing DA on (U_w, U_f), as in
    asym_env.
  * The per-period metrics: same keys as rr_etc_baseline.build_metrics_fn,
    with values and ground truth defined as in asym_env (side means under the
    submitted names), plus per-side committed-gauge terms.

The env is AsymHireRLEnv, so the rewards it pays on retention are already
asymmetric. With u = x and v = y every piece reduces to the submitted RR-ETC
(test_asym_rr_etc.py).
"""

from __future__ import annotations

from typing import Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np

import batched_rr_etc as rr
from hirerl.metrics import worker_proposing_da

from asym_env import (
    _side_terms,
    asym_planner_welfare,
    belief_values,
    true_values,
    write_side_csv,
)


def asym_build_metrics_fn(compute_friction: bool):
    """rr_etc_baseline.build_metrics_fn for the asymmetric env.

    Same keys and the same two gauges (effective unsuffixed, committed
    ``*_committed``). The ground-truth keys hold the mean of the two sides;
    under ``compute_friction`` the per-side committed terms that
    cumulative_sides.csv needs are added.
    """

    def _metrics(state, ref_matched, outside):
        eff = (state.matched | state.tentative_matched).astype(jnp.float32)
        cm = state.matched.astype(jnp.float32)
        ref = ref_matched.astype(jnp.float32)

        U_w, U_f = true_values(state)
        B_w, B_f = belief_values(state)
        ref_w = jnp.sum(ref * U_w)
        ref_f = jnp.sum(ref * U_f)

        # Without the belief-induced matching only the regret terms are
        # defined, so the friction slot of _side_terms is fed the reference.
        we = _side_terms(U_w, ref, ref, eff, axis=1)
        fe = _side_terms(U_f, ref, ref, eff, axis=0)

        out = {
            "regret_true_total": 0.5 * (we["regret"] + fe["regret"]),
            "regret_true_pos_total": 0.5 * (we["pos"] + fe["pos"]),
            "regret_w_total": ref_w - jnp.sum(eff * B_w),
            "regret_f_total": ref_f - jnp.sum(eff * B_f),
            "social_welfare": jnp.sum(eff * (B_w + B_f)),
            "social_welfare_true": jnp.sum(eff * (U_w + U_f)),
            "match_rate": jnp.sum(eff) / jnp.float32(max(min(eff.shape), 1)),
            "regret_w_total_committed": ref_w - jnp.sum(cm * B_w),
            "regret_f_total_committed": ref_f - jnp.sum(cm * B_f),
            "social_welfare_committed": jnp.sum(cm * (B_w + B_f)),
        }
        if compute_friction:
            bi = worker_proposing_da(B_w, B_f, outside).astype(jnp.float32)
            we = _side_terms(U_w, ref, bi, eff, axis=1)
            fe = _side_terms(U_f, ref, bi, eff, axis=0)
            wc = _side_terms(U_w, ref, bi, cm, axis=1)
            fc = _side_terms(U_f, ref, bi, cm, axis=0)
            # Friction does not depend on the gauge, so it has no twin.
            out["friction_loss"] = 0.5 * (we["friction"] + fe["friction"])
            out["execution_loss"] = 0.5 * (we["execution"] + fe["execution"])
            out["regret_true_total_committed"] = 0.5 * (wc["regret"] + fc["regret"])
            out["regret_true_pos_total_committed"] = 0.5 * (wc["pos"] + fc["pos"])
            out["execution_loss_committed"] = 0.5 * (wc["execution"] + fc["execution"])
            out["social_welfare_true_committed"] = jnp.sum(cm * (U_w + U_f))
            # Per side, committed gauge (cumulative_sides.csv).
            out["regret_true_w_committed"] = wc["regret"]
            out["regret_true_f_committed"] = fc["regret"]
            out["friction_loss_w"] = wc["friction"]
            out["friction_loss_f"] = fc["friction"]
            out["execution_loss_w_committed"] = wc["execution"]
            out["execution_loss_f_committed"] = fc["execution"]
        return out

    return _metrics


class _AsymSeedAlgo(rr._SeedAlgo):
    """_SeedAlgo whose samples use the tastes and whose oracle uses <x_i, v_j>.

    The parent multiplies beliefs by ``_x`` / ``_y`` and sets the worker's
    radius from ``||_x[i]||``, so it is handed the tastes in those slots. Its
    ``U`` is only ever read by the gate and the safe set as the firms' true
    ranking of the workers, so it becomes U_f.
    """

    def __init__(self, sid: int, Nw: int, Nf: int, horizon: int, cfg,
                 x: np.ndarray, u: np.ndarray, v: np.ndarray,
                 sigma_interview: float, outside: float, ref_np: np.ndarray):
        super().__init__(sid, Nw, Nf, horizon, cfg, u, v,
                         sigma_interview, outside, ref_np)
        self.U = x.astype(np.float64) @ v.astype(np.float64).T


class AsymBatchedRoundRobinETC(rr.BatchedRoundRobinETC):
    """BatchedRoundRobinETC on AsymHireRLEnv.

    The parent __init__ builds the reference matching and the per-seed
    algorithms from <x_i, y_j>; both are rebuilt here once the reset state
    (which carries u, v) exists. Its metrics kernel is already asymmetric
    because rr.build_metrics_fn is patched before construction (see install).
    """

    def __init__(self, env, num_seeds: int, base_rng: jax.Array,
                 cfg: Optional[rr.RRETCConfig] = None,
                 x_override: Optional[np.ndarray] = None,
                 y_override: Optional[np.ndarray] = None,
                 unified_seeds: bool = False):
        super().__init__(env, num_seeds, base_rng, cfg=cfg,
                         x_override=x_override, y_override=y_override,
                         unified_seeds=unified_seeds)
        st = self.state
        x, y, u, v = (np.asarray(a) for a in (st.x, st.y, st.u, st.v))
        U_w = np.einsum("sid,sjd->sij", u, y)
        U_f = np.einsum("sid,sjd->sij", x, v)
        self.ref_batch = jax.vmap(
            lambda a, b: worker_proposing_da(a, b, outside=self.outside)
        )(jnp.asarray(U_w, jnp.float32), jnp.asarray(U_f, jnp.float32))
        ref_np = np.asarray(self.ref_batch)
        sigma_interview = float(env.config.sigma_interview)
        self.seeds = [
            _AsymSeedAlgo(s, self.Nw, self.Nf, self.horizon, self.cfg,
                          x[s], u[s], v[s], sigma_interview, self.outside,
                          ref_np[s])
            for s in range(self.S)
        ]
        # Kept from the reset state. The driver runs env.horizon periods, so
        # the env auto-resets at the end of the last one and self.state then
        # holds a new market.
        self._xu = np.stack([x, u], axis=1)
        self._yv = np.stack([y, v], axis=1)

    def run(self) -> Dict:
        history = super().run()
        # Types and tastes never change during a run: one value per market.
        history["social_welfare_planner"] = asym_planner_welfare(self._xu, self._yv)
        return history


def install(plot_mod) -> None:
    """Patch plot_batched_rr_etc_baseline (and the module it drives)."""
    from asym_env import AsymHireRLEnv

    # BatchedRoundRobinETC.__init__ looks this up as a module global.
    rr.build_metrics_fn = asym_build_metrics_fn
    plot_mod.HireRLEnv = AsymHireRLEnv
    plot_mod.BatchedRoundRobinETC = AsymBatchedRoundRobinETC
    orig_save = plot_mod.save_batched_cumulative_csvs

    def save_batched_cumulative_csvs(history, out_dir):
        paths = orig_save(history, out_dir)
        write_side_csv(history, out_dir)
        return paths

    plot_mod.save_batched_cumulative_csvs = save_batched_cumulative_csvs
