"""Checks for the asymmetric CA-ETC port (asym_ca_etc.py).

  1. With tastes set to the types (u = x, v = y), the port reproduces the
     submitted CA-ETC on every metric the two share.
  2. On a real asymmetric draw: regret = friction + execution per side, the
     side-mean columns are the means of the sides, and the welfare identities
     SW + regret_w + regret_f = DA ref (beliefs) and SW_true + 2 regret_true =
     DA ref (ground truth) hold in both gauges.
  3. Exploration scores the pulled pairs with the tastes: with u = 2x and
     v = 3y, one exploration period gives the submitted kernel's means times 2
     (workers) and 3 (firms), on the same pulls.

Runs on CPU in a few seconds (the server's CPU jaxlib cannot compile CA-ETC;
use the Mac .venv or a GPU):
    JAX_PLATFORMS=cpu python learn2match/asym-pref-hirerl/test_asym_ca_etc.py
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", ".."),
           os.path.join(_HERE, ".."),
           os.path.join(_HERE, "..", "ca-etc-hirerl")):
    sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import batched_ca_etc_baseline as etc  # noqa: E402
from hirerl import HireRLConfig, HireRLEnv  # noqa: E402

import asym_ca_etc  # noqa: E402
from asym_env import AsymHireRLEnv  # noqa: E402

N, NW, NF, T = 4, 5, 5, 40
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


class ScaledTasteEnv(AsymHireRLEnv):
    def _initial_state(self, rng):
        st = super()._initial_state(rng)
        return st.replace(u=2.0 * st.x, v=3.0 * st.y)


CONFIG = HireRLConfig(Nw=NW, Nf=NF, d=3, horizon=T + 10,
                      sigma_interview=1.0, sigma_match=0.6, lambda_reveal=1.0,
                      outside_option=-1e9, non_negative_features=True)


def build(env_cls, baseline_cls):
    return baseline_cls(env=env_cls(CONFIG), num_seeds=N,
                        base_rng=jax.random.PRNGKey(0), Nw=NW, Nf=NF,
                        horizon=T, unified_seeds=True)


def run(env_cls, baseline_cls):
    return build(env_cls, baseline_cls).run()


# The submitted run goes first: the patch below rebinds module globals that its
# kernels would otherwise pick up when they are traced.
submitted_build_explore = etc._build_explore_period
ref = run(HireRLEnv, etc.BatchedCAETCBaseline)
etc._vmapped_metrics = asym_ca_etc._asym_vmapped_metrics
etc._build_explore_period = asym_ca_etc._asym_build_explore_period
same = run(SharedTasteEnv, asym_ca_etc.AsymBatchedCAETCBaseline)
asym = run(AsymHireRLEnv, asym_ca_etc.AsymBatchedCAETCBaseline)

# --- 1. u = x reproduces the submitted CA-ETC --------------------------------
# regret_true_pos_* is the one deliberate difference: the port averages the
# worker- and firm-side positive parts, the submitted code reports the worker
# side only. x_snap / y_snap are no longer recorded.
skip = {"x_snap", "y_snap", "regret_true_pos_total", "regret_true_pos_total_committed",
        "epoch_log"}
shared_keys = sorted(k for k in ref if k in same and k not in skip
                     and isinstance(ref[k], np.ndarray))
worst = 0.0
for k in shared_keys:
    a = np.asarray(ref[k], dtype=np.float64)
    b = np.asarray(same[k], dtype=np.float64)
    if a.shape != b.shape:
        check(f"u=x shape {k}", False, f"{a.shape} vs {b.shape}")
        continue
    err = float(np.max(np.abs(a - b))) if a.size else 0.0
    worst = max(worst, err / max(1.0, float(np.max(np.abs(a))) if a.size else 1.0))
check("u=x reproduces the submitted CA-ETC", worst < 1e-5,
      f"{len(shared_keys)} keys, worst relative error {worst:.2e}")

# --- 2. identities on a real asymmetric draw ---------------------------------
h = {k: np.asarray(v, dtype=np.float64) for k, v in asym.items()
     if isinstance(v, np.ndarray)}
da_ref = h["social_welfare"] + h["regret_w_total"] + h["regret_f_total"]
check("DA ref is constant over time", np.allclose(da_ref, da_ref[:, :1], atol=1e-3))
da_c = h["social_welfare_committed"] + h["regret_w_total_committed"] + h["regret_f_total_committed"]
check("belief identity, committed gauge", np.allclose(da_c, da_ref, atol=1e-3))
check("GT identity, effective gauge",
      np.allclose(h["social_welfare_true"] + 2 * h["regret_true_total"], da_ref, atol=1e-3))
check("GT identity, committed gauge",
      np.allclose(h["social_welfare_true_committed"] + 2 * h["regret_true_total_committed"],
                  da_ref, atol=1e-3))
check("side mean, committed regret",
      np.allclose(h["regret_true_total_committed"],
                  0.5 * (h["regret_true_w_committed"] + h["regret_true_f_committed"]), atol=1e-4))
for s in ("w", "f"):
    check(f"regret = friction + execution ({s})",
          np.allclose(h[f"regret_true_{s}_committed"],
                      h[f"friction_loss_{s}"] + h[f"execution_loss_{s}_committed"], atol=1e-3))
check("worker and firm sides differ", not np.allclose(h["regret_true_w_committed"],
                                                      h["regret_true_f_committed"]))
planner = np.asarray(asym["social_welfare_planner"])
check("planner >= DA ref", bool(np.all(planner[:, None] >= da_ref - 1e-3)),
      f"planner {planner.mean():.2f} vs DA ref {da_ref[:, 0].mean():.2f}")

# --- 3. exploration scores use the tastes ------------------------------------
b = build(ScaledTasteEnv, asym_ca_etc.AsymBatchedCAETCBaseline)
zw, zf = jnp.zeros((N, NW, NF)), jnp.zeros((N, NF, NW))
args = (jax.random.PRNGKey(1), b.state, zw, zw.astype(jnp.int32), zf,
        zf.astype(jnp.int32), jnp.asarray(etc._round_robin_schedule(0, NW, NF)))
_, wm_a, wc_a, fm_a, fc_a, _ = b._explore_period(*args)
submitted = submitted_build_explore(b.bench, b.const_batch, NW, NF, N, b.outside_option)
_, wm_s, wc_s, fm_s, fc_s, _ = submitted(*args)
wc_a, fc_a = np.asarray(wc_a), np.asarray(fc_a)
check("exploration pulls are unchanged", int(wc_a.sum()) > 0
      and np.array_equal(wc_a, np.asarray(wc_s)) and np.array_equal(fc_a, np.asarray(fc_s)),
      f"{int(wc_a.sum())} pulls")
check("worker scores are <u_i, hat_y_ij>",
      np.allclose(np.asarray(wm_a)[wc_a > 0], 2.0 * np.asarray(wm_s)[wc_a > 0], rtol=1e-5))
check("firm scores are <hat_x_ij, v_j>",
      np.allclose(np.asarray(fm_a)[fc_a > 0], 3.0 * np.asarray(fm_s)[fc_a > 0], rtol=1e-5))

print("\nALL PASSED" if not FAILED else f"\nFAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
