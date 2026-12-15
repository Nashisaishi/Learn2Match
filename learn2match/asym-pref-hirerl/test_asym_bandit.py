"""Checks for the asymmetric UCB-D4 / CA-TS port (asym_bandit.py).

  1. With tastes set to the types (u = x, v = y), the port reproduces the
     submitted bandit runs on every metric the two share.
  2. On a real asymmetric draw: the welfare identities hold, the side-mean
     columns are the means of the sides, and regret = friction + execution per
     side.

    JAX_PLATFORMS=cpu python learn2match/asym-pref-hirerl/test_asym_bandit.py
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", ".."),
           os.path.join(_HERE, ".."),
           os.path.join(_HERE, "..", "adaptive-bandit-hirerl")):
    sys.path.insert(0, _p)

import jax  # noqa: E402
import numpy as np  # noqa: E402

import bandit_core as bc  # noqa: E402
from ca_ts import CATSConfig, CATSPolicy  # noqa: E402
from hirerl import HireRLConfig, HireRLEnv  # noqa: E402
from ucb_d4 import UCBD4Config, UCBD4Policy  # noqa: E402

import asym_bandit  # noqa: E402
from asym_env import AsymHireRLEnv  # noqa: E402

N, NW, NF, T = 4, 5, 5, 40
POLICIES = {"ucb_d4": lambda: UCBD4Policy(UCBD4Config()),
            "ca_ts": lambda: CATSPolicy(CATSConfig())}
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


def run(env_cls, driver_cls, algo):
    config = HireRLConfig(Nw=NW, Nf=NF, d=3, horizon=T + 10,
                          sigma_interview=1.0, sigma_match=0.6, lambda_reveal=1.0,
                          outside_option=-1e9, non_negative_features=True,
                          interview_mode="capacity_limited",
                          compute_settled_metrics=False)
    core = bc.BanditCoreConfig(occupancy="strict", verbose=False)
    driver = driver_cls(env_cls(config), num_seeds=N, base_rng=jax.random.PRNGKey(0),
                        policy=POLICIES[algo](), core=core, num_periods=T,
                        unified_seeds=True)
    hist = driver.run()
    return {k: np.asarray(v, dtype=np.float64) for k, v in hist.items()
            if isinstance(v, np.ndarray) and v.dtype != object}


# The submitted runs go first: install-style patches below rebind bandit_core
# globals that the drivers read when they are built.
ref = {algo: run(HireRLEnv, bc.BanditDriver, algo) for algo in POLICIES}
bc.build_metrics_fn = asym_bandit.asym_build_metrics_fn
bc.estimator_diagnostics = asym_bandit.asym_estimator_diagnostics

for algo in POLICIES:
    same = run(SharedTasteEnv, asym_bandit.AsymBanditDriver, algo)
    asym = run(AsymHireRLEnv, asym_bandit.AsymBanditDriver, algo)

    # --- 1. u = x reproduces the submitted run ---------------------------------
    # regret_true_pos_total is the one deliberate difference: the port averages
    # the worker- and firm-side positive parts, the submitted code reports the
    # worker side only. wall_seconds is timing.
    skip = {"regret_true_pos_total", "wall_seconds"}
    keys = sorted(k for k in ref[algo] if k in same and k not in skip)
    bad = []
    for k in keys:
        a, b = ref[algo][k], same[k]
        if a.shape != b.shape:
            bad.append(f"{k} shape {a.shape} vs {b.shape}")
            continue
        scale = max(1.0, float(np.max(np.abs(a)))) if a.size else 1.0
        err = float(np.max(np.abs(a - b))) / scale if a.size else 0.0
        if err > 1e-5:
            bad.append(f"{k} rel err {err:.2e}")
    check(f"{algo}: u=x reproduces the submitted run", not bad,
          f"{len(keys)} keys" + (f"; {bad[:4]}" if bad else ""))

    # --- 2. identities on a real asymmetric draw -------------------------------
    h = asym
    da_ref = h["social_welfare"] + h["regret_w_total"] + h["regret_f_total"]
    check(f"{algo}: DA ref is constant over time",
          np.allclose(da_ref, da_ref[:, :1], atol=1e-3))
    da_c = (h["social_welfare_committed"] + h["regret_w_total_committed"]
            + h["regret_f_total_committed"])
    check(f"{algo}: belief identity, committed gauge", np.allclose(da_c, da_ref, atol=1e-3))
    check(f"{algo}: GT identity, committed gauge",
          np.allclose(h["social_welfare_true_committed"]
                      + 2 * h["regret_true_total_committed"], da_ref, atol=1e-3))
    check(f"{algo}: side mean, committed regret",
          np.allclose(h["regret_true_total_committed"],
                      0.5 * (h["regret_true_w_committed"] + h["regret_true_f_committed"]),
                      atol=1e-4))
    for s in ("w", "f"):
        check(f"{algo}: regret = friction + execution ({s})",
              np.allclose(h[f"regret_true_{s}_committed"],
                          h[f"friction_loss_{s}"] + h[f"execution_loss_{s}_committed"],
                          atol=1e-3))

print("\nALL PASSED" if not FAILED else f"\nFAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
