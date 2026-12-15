"""Checks for the asymmetric RR-ETC port (asym_rr_etc.py).

  1. With tastes set to the types (u = x, v = y), the port reproduces the
     submitted RR-ETC: every metric the two share, and each seed's commits.
  2. On a real asymmetric draw: regret = friction + execution per side, the
     side-mean columns are the means of the sides, and the welfare identities
     SW + regret_w + regret_f = DA ref (beliefs) and SW_true + 2 regret_true =
     DA ref (ground truth) hold in both gauges.
  3. Samples and oracle use the tastes: with u = 2x and v = 3y the empirical
     means are the submitted ones times 2 (workers) and 3 (firms) on the same
     pulls, the worker radius scale doubles, and the oracle's U is <x_i, v_j>.
  4. Without noise the port commits, and every settled pair is in the
     worker-optimal stable matching of (U_w, U_f).

Runs on CPU in well under a minute:
    JAX_PLATFORMS=cpu python learn2match/asym-pref-hirerl/test_asym_rr_etc.py
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", ".."),
           os.path.join(_HERE, ".."),
           os.path.join(_HERE, "..", "..",
                        "Decentralized Two-Sided Bandit Learning in Matching Market",
                        "rr-etc-hirerl")):
    sys.path.insert(0, _p)

import jax  # noqa: E402
import numpy as np  # noqa: E402

import batched_rr_etc as rr  # noqa: E402
from hirerl import HireRLConfig, HireRLEnv  # noqa: E402
from rr_etc_baseline import RRETCConfig  # noqa: E402

import asym_rr_etc  # noqa: E402
from asym_env import AsymHireRLEnv  # noqa: E402

N, NW, NF, T = 4, 5, 5, 400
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


def config(sigma_interview=1.0, sigma_match=0.6, lambda_reveal=1.0):
    return HireRLConfig(Nw=NW, Nf=NF, d=3, horizon=T,
                        sigma_interview=sigma_interview, sigma_match=sigma_match,
                        lambda_reveal=lambda_reveal,
                        outside_option=-1e9, non_negative_features=True)


def build(env_cls, driver_cls, cfg_env=None, **rr_kwargs):
    # eps > 0 so that some seeds commit inside T and the commit path is
    # compared too, not only exploration.
    rr_cfg = RRETCConfig(eps_w=1.5, eps_f=1.5, verbose=False, **rr_kwargs)
    return driver_cls(env_cls(cfg_env or config()), num_seeds=N,
                      base_rng=jax.random.PRNGKey(0), cfg=rr_cfg,
                      unified_seeds=True)


def arrays(history):
    return {k: np.asarray(v, dtype=np.float64) for k, v in history.items()
            if isinstance(v, np.ndarray) and v.ndim == 2}


# The submitted run goes first: the patch below rebinds a module global that
# BatchedRoundRobinETC.__init__ reads.
submitted_metrics_fn = rr.build_metrics_fn
ref_driver = build(HireRLEnv, rr.BatchedRoundRobinETC)
ref = ref_driver.run()
rr.build_metrics_fn = asym_rr_etc.asym_build_metrics_fn
same_driver = build(SharedTasteEnv, asym_rr_etc.AsymBatchedRoundRobinETC)
same = same_driver.run()
asym_driver = build(AsymHireRLEnv, asym_rr_etc.AsymBatchedRoundRobinETC)
asym = asym_driver.run()

# --- 1. u = x reproduces the submitted RR-ETC --------------------------------
# regret_true_pos_* is the one deliberate difference: the port averages the
# worker- and firm-side positive parts, the submitted code reports the worker
# side only.
skip = {"regret_true_pos_total", "regret_true_pos_total_committed"}
a_ref, a_same = arrays(ref), arrays(same)
shared_keys = sorted(k for k in a_ref if k in a_same and k not in skip)
worst = 0.0
for k in shared_keys:
    a, b = a_ref[k], a_same[k]
    if a.shape != b.shape:
        check(f"u=x shape {k}", False, f"{a.shape} vs {b.shape}")
        continue
    err = float(np.max(np.abs(a - b))) if a.size else 0.0
    worst = max(worst, err / max(1.0, float(np.max(np.abs(a))) if a.size else 1.0))
check("u=x reproduces the submitted RR-ETC", len(shared_keys) >= 14 and worst < 1e-5,
      f"{len(shared_keys)} keys, worst relative error {worst:.2e}")
settled_ref = [s["settled"] for s in ref["seed_summaries"]]
settled_same = [s["settled"] for s in same["seed_summaries"]]
check("u=x gives the same commits", settled_ref == settled_same,
      f"{sum(len(s) for s in settled_ref)} settled workers over {N} seeds")
check("the comparison includes commits", sum(len(s) for s in settled_ref) > 0)

# --- 2. identities on a real asymmetric draw ---------------------------------
h = arrays(asym)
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
check("side mean, friction",
      np.allclose(h["friction_loss"], 0.5 * (h["friction_loss_w"] + h["friction_loss_f"]),
                  atol=1e-4))
for s in ("w", "f"):
    check(f"regret = friction + execution ({s})",
          np.allclose(h[f"regret_true_{s}_committed"],
                      h[f"friction_loss_{s}"] + h[f"execution_loss_{s}_committed"], atol=1e-3))
check("worker and firm sides differ", not np.allclose(h["regret_true_w_committed"],
                                                      h["regret_true_f_committed"]))
planner = np.asarray(asym["social_welfare_planner"])
check("planner >= DA ref", bool(np.all(planner[:, None] >= da_ref - 1e-3)),
      f"planner {planner.mean():.2f} vs DA ref {da_ref[:, 0].mean():.2f}")
check("--no_friction keeps the regret keys",
      {"regret_true_total", "regret_w_total_committed", "social_welfare_true"}
      <= set(asym_rr_etc.asym_build_metrics_fn(False)(
          jax.tree_util.tree_map(lambda a: a[0], asym_driver.state),
          asym_driver.ref_batch[0], -1e9)))

# --- 3. samples and oracle use the tastes ------------------------------------
# Exploration only (eps = 0 never commits here), so the pulls are the
# round-robin schedule in both runs and the noise draws are the same.
rr.build_metrics_fn = submitted_metrics_fn
plain = rr.BatchedRoundRobinETC(
    HireRLEnv(config()), num_seeds=N, base_rng=jax.random.PRNGKey(0),
    cfg=RRETCConfig(verbose=False, record_metrics=False), unified_seeds=True)
plain.horizon = 40
plain.run()
rr.build_metrics_fn = asym_rr_etc.asym_build_metrics_fn
scaled = asym_rr_etc.AsymBatchedRoundRobinETC(
    ScaledTasteEnv(config()), num_seeds=N, base_rng=jax.random.PRNGKey(0),
    cfg=RRETCConfig(verbose=False, record_metrics=False), unified_seeds=True)
scaled.horizon = 40
scaled.run()
ok_counts = ok_w = ok_f = ok_sigma = ok_U = True
pulls = 0
for p, q in zip(plain.seeds, scaled.seeds):
    ok_counts &= np.array_equal(p.w_counts, q.w_counts) and np.array_equal(p.f_counts, q.f_counts)
    pulls += int(p.w_counts.sum())
    ok_w &= np.allclose(q.w_means, 2.0 * p.w_means, rtol=1e-5, atol=1e-6)
    ok_f &= np.allclose(q.f_means, 3.0 * p.f_means, rtol=1e-5, atol=1e-6)
    ok_sigma &= np.allclose(q.sigma_w, 2.0 * p.sigma_w, rtol=1e-6)
    # Oracle U: firm j's true value of worker i, <x_i, v_j> = 3 <x_i, y_j>.
    ok_U &= np.allclose(q.U, 3.0 * p.U, rtol=1e-5)
check("exploration pulls are unchanged", ok_counts and pulls > 0, f"{pulls} pulls")
check("worker samples are <u_i, hat_y_ij>", ok_w)
check("firm samples are <hat_x_ij, v_j>", ok_f)
check("worker radius scales with ||u_i||", ok_sigma)
check("oracle ranking is <x_i, v_j>", ok_U)

# --- 4. without noise it commits to the worker-optimal stable matching -------
quiet = asym_rr_etc.AsymBatchedRoundRobinETC(
    AsymHireRLEnv(config(sigma_interview=1e-6, sigma_match=0.0, lambda_reveal=100.0)),
    num_seeds=N, base_rng=jax.random.PRNGKey(0),
    cfg=RRETCConfig(verbose=False), unified_seeds=True)
quiet.horizon = 120
hist = quiet.run()
check("no noise: every seed settles on the reference matching",
      hist["n_all_settled"] == N and hist["n_correct"] == N,
      f"settled {hist['n_all_settled']}/{N}, correct {hist['n_correct']}/{N}")
tail = np.asarray(hist["regret_true_total_committed"])[:, -1]
check("no noise: committed regret reaches 0", bool(np.allclose(tail, 0.0, atol=1e-3)),
      f"last-period regret {tail.round(4).tolist()}")

print("\nALL PASSED" if not FAILED else f"\nFAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
