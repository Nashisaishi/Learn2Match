"""UCB-D4 and CA-TS (adaptive-bandit-hirerl) under asymmetric preferences.

The bandit core touches the market in four places; each is re-pointed here and
nothing in adaptive-bandit-hirerl/ is edited:

  * MarketOracle. The firm-side ranking it serves (best_proposer,
    poach_releases, and ctx.U in both policies) becomes U_f = <x_i, v_j>; the
    reference matching is DA on (U_w, U_f) with U_w = <u_i, y_j>; and the
    sub-gaussian scales follow the tastes, since a worker's interview sample is
    <u_i, y_j + eps> with sd ||u_i|| sigma (was ||x_i|| sigma). consume_period
    multiplies hat_y by ``oracle.x`` and hat_x by ``oracle.y``, i.e. by the
    tastes, so on this oracle those two attributes hold u and v.
  * The metrics kernel: same keys as bandit_core.build_metrics_fn, with values
    and ground truth defined as in asym_env (side means under the submitted
    names), plus per-side committed-gauge terms.
  * estimator_diagnostics compares the worker-side estimates with U_w.
  * The env is AsymHireRLEnv, so the retention samples -- the rewards it pays --
    are already asymmetric.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

import bandit_core as bc
from hirerl.metrics import worker_proposing_da

from asym_env import _side_terms, belief_values, true_values, write_side_csv

# The worker-side truth for the diagnostics of the driver being run. One driver
# per process, so a module-level slot is enough.
_CURRENT_UW = {"U_w": None}
_orig_estimator_diagnostics = bc.estimator_diagnostics


class AsymMarketOracle(bc.MarketOracle):
    def __init__(self, x, y, u, v, outside: float, sigma_interview: float,
                 sigma_match: float, sigma_source: str = "interview"):
        x, y, u, v = (np.asarray(a, dtype=np.float64) for a in (x, y, u, v))
        self.S, self.Nw, self.d = x.shape
        self.Nf = y.shape[1]
        self.outside = float(outside)

        #: (S, Nw, Nf) worker i's true value of firm j.
        self.U_w = np.einsum("sid,sjd->sij", u, y)
        #: (S, Nw, Nf) firm j's true value of worker i: the ranking the oracle serves.
        self.U = np.einsum("sid,sjd->sij", x, v)

        sigma = sigma_interview if sigma_source == "interview" else sigma_match
        self.sigma_w = np.linalg.norm(u, axis=2) * sigma      # (S, Nw)
        self.sigma_f = np.linalg.norm(v, axis=2) * sigma      # (S, Nf)

        self.index = np.broadcast_to(np.arange(self.Nw), (self.S, self.Nw)).copy()
        self.ref_matched = np.asarray(
            jax.vmap(lambda a, b: worker_proposing_da(a, b, outside=self.outside))(
                jnp.asarray(self.U_w, jnp.float32), jnp.asarray(self.U, jnp.float32)
            )
        )
        self.calls = 0

        # What consume_period multiplies beliefs by: the tastes.
        self.x, self.y = u, v
        self.types = (x, y)


def asym_build_metrics_fn(compute_friction: bool):
    """bandit_core.build_metrics_fn for the asymmetric env (same key set + per side)."""

    def _metrics(settled, post_match, ref_matched, outside):
        U_w, U_f = true_values(settled)
        ref = ref_matched.astype(jnp.float32)
        ref_w = jnp.sum(ref * U_w)
        ref_f = jnp.sum(ref * U_f)

        cm = settled.matched.astype(jnp.float32)
        Bw_c, Bf_c = belief_values(settled)
        eff_b = post_match.matched | post_match.tentative_matched
        eff = eff_b.astype(jnp.float32)
        Bw_e, Bf_e = belief_values(post_match)

        Nw, Nf = settled.matched.shape
        norm = jnp.float32(max(min(Nw, Nf), 1))
        n_matched = jnp.sum(cm)

        pos_w = jnp.sum(jnp.maximum(jnp.sum(ref * U_w, axis=1) - jnp.sum(cm * U_w, axis=1), 0.0))
        pos_f = jnp.sum(jnp.maximum(jnp.sum(ref * U_f, axis=0) - jnp.sum(cm * U_f, axis=0), 0.0))

        out = {
            "regret_w_total": ref_w - jnp.sum(eff * Bw_e),
            "regret_f_total": ref_f - jnp.sum(eff * Bf_e),
            "social_welfare": jnp.sum(eff * (Bw_e + Bf_e)),
            "regret_w_total_committed": ref_w - jnp.sum(cm * Bw_c),
            "regret_f_total_committed": ref_f - jnp.sum(cm * Bf_c),
            "social_welfare_committed": jnp.sum(cm * (Bw_c + Bf_c)),
            "social_welfare_true_committed": jnp.sum(cm * (U_w + U_f)),
            "regret_true_pos_total": 0.5 * (pos_w + pos_f),
            "match_rate": n_matched / norm,
            "mean_match_duration": jnp.sum(cm * settled.current_tenure)
            / jnp.maximum(n_matched, 1.0),
            "dissolutions": settled.dissolutions_this_period.astype(jnp.float32),
        }
        if compute_friction:
            bi = worker_proposing_da(Bw_c, Bf_c, outside).astype(jnp.float32)
            we = _side_terms(U_w, ref, bi, eff, axis=1)
            fe = _side_terms(U_f, ref, bi, eff, axis=0)
            wc = _side_terms(U_w, ref, bi, cm, axis=1)
            fc = _side_terms(U_f, ref, bi, cm, axis=0)
            out["friction_loss"] = 0.5 * (we["friction"] + fe["friction"])
            out["regret_true_total"] = 0.5 * (we["regret"] + fe["regret"])
            out["execution_loss"] = 0.5 * (we["execution"] + fe["execution"])
            out["social_welfare_true"] = jnp.sum(eff * (U_w + U_f))
            out["regret_true_total_committed"] = 0.5 * (wc["regret"] + fc["regret"])
            out["execution_loss_committed"] = 0.5 * (wc["execution"] + fc["execution"])
            out["regret_true_w_committed"] = wc["regret"]
            out["regret_true_f_committed"] = fc["regret"]
            out["friction_loss_w"] = wc["friction"]
            out["friction_loss_f"] = fc["friction"]
            out["execution_loss_w_committed"] = wc["execution"]
            out["execution_loss_f_committed"] = fc["execution"]
        return out

    return _metrics


def asym_estimator_diagnostics(store, U):
    U_w = _CURRENT_UW["U_w"]
    return _orig_estimator_diagnostics(store, U if U_w is None else U_w)


class AsymBanditDriver(bc.BanditDriver):
    """BanditDriver whose oracle, context and reference come from the tastes.

    The parent __init__ builds everything from the shared-model oracle; this
    rebuilds the three pieces that depend on it once the reset state (which
    carries u, v) exists. The metrics kernels are already asymmetric because
    bc.build_metrics_fn is patched before construction (see install).
    """

    def __init__(self, env, num_seeds, base_rng, policy, core=None,
                 num_periods=None, unified_seeds=False,
                 x_override=None, y_override=None):
        super().__init__(env, num_seeds, base_rng, policy, core=core,
                         num_periods=num_periods, unified_seeds=unified_seeds,
                         x_override=x_override, y_override=y_override)
        st = self.state
        self.oracle = AsymMarketOracle(
            np.asarray(st.x), np.asarray(st.y), np.asarray(st.u), np.asarray(st.v),
            outside=self.outside,
            sigma_interview=float(env.config.sigma_interview),
            sigma_match=float(env.config.sigma_match),
            sigma_source=self.core.sigma_source,
        )
        self.ctx = bc.MarketContext(
            S=self.S, Nw=self.Nw, Nf=self.Nf, horizon=self.T,
            oracle=self.oracle, store=self.store, core=self.core,
        )
        self.policy.reset(self.ctx)
        self._ref_batch = jnp.asarray(self.oracle.ref_matched)
        _CURRENT_UW["U_w"] = self.oracle.U_w


def install(run_bandit_mod) -> None:
    from asym_env import AsymHireRLEnv

    bc.build_metrics_fn = asym_build_metrics_fn
    bc.estimator_diagnostics = asym_estimator_diagnostics
    run_bandit_mod.HireRLEnv = AsymHireRLEnv
    run_bandit_mod.BanditDriver = AsymBanditDriver
    orig_write = run_bandit_mod.write_outputs

    def write_outputs(history, out_dir, args):
        orig_write(history, out_dir, args)
        write_side_csv(history, out_dir)

    run_bandit_mod.write_outputs = write_outputs
