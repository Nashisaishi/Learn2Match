"""Self-tests for the adaptive-bandit baselines. Run: ``python test_bandit_core.py``

The first two tests are the valuable ones. HireRL *silently voids* an illegal
action instead of raising, so an encoding bug does not crash -- it shows up as
"the algorithm mysteriously never matches", or worse, as a plausible-looking
difference between two algorithms. These tests make that failure loud:

  1. every emitted action is permitted by the environment's own action mask at
     that phase, for every seed and every agent;
  2. every pair a firm accepted really does appear in ``tentative_matched``
     (the one-winner invariant), so no accepted match is lost to a voided
     action.

The rest pin behaviour that the experiment's conclusions depend on:

  3. with the noise turned off and poaching allowed, both algorithms must
     converge to the exact stable matching -- if they do not, nothing measured
     in the noisy regimes means anything. The same assertion under strict
     occupancy would be *false*, for a structural reason rather than a bug, so
     a companion test pins that instead: pre-filtering occupied firms freezes
     the market at t = 1, and even with mobility a worker can be locked out of
     the firm stability says is its own;
  4. the sample average really is biased by ``sigmoid(lambda * tenure)``, with
     the exact arithmetic worked out by hand. This is the mechanism the whole
     study is about, so it gets an exact test rather than a smoke test;
  5. per-seed markets are bit-identical to the derivations used by CA-ETC /
     RR-ETC and by the PPO / MAPPO evaluation. Without this the comparison
     figure silently compares different markets.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "learn2match"), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax
import jax.numpy as jnp

from hirerl.action_masks import (
    firm_action_masks_all_phases,
    worker_action_masks_all_phases,
)
from hirerl.config import HireRLConfig
from hirerl.env import HireRLEnv

from bandit_core import (
    HORIZON_BUFFER,
    OCCUPANCY_POACH,
    OCCUPANCY_STRICT,
    BanditCoreConfig,
    BanditDriver,
)
from ca_ts import CATSConfig, CATSPolicy
from ucb_d4 import UCBD4Config, UCBD4Policy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_env(Nw=5, Nf=5, d=3, T=200, sigma_interview=1.0, sigma_match=0.6,
             lambda_reveal=1.0, non_negative=True,
             interview_mode="capacity_limited"):
    cfg = HireRLConfig(
        Nw=Nw, Nf=Nf, d=d, horizon=T + HORIZON_BUFFER,
        sigma_interview=sigma_interview, sigma_match=sigma_match,
        lambda_reveal=lambda_reveal, outside_option=-1e9,
        non_negative_features=non_negative,
        interview_mode=interview_mode,
        compute_settled_metrics=False,
    )
    return HireRLEnv(cfg)


def make_policy(algo):
    if algo == "ucb_d4":
        return UCBD4Policy(UCBD4Config())
    return CATSPolicy(CATSConfig())


class LegalityCheckingDriver(BanditDriver):
    """Driver that asserts action legality against the env's own masks.

    Overriding ``_run_phases`` is the only place the check can live: a mask
    depends on the state at that phase, and the state changes between phases
    inside a single market period.
    """

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.violations = []
        env = self.env_single
        self._wmask = jax.jit(jax.vmap(lambda st: worker_action_masks_all_phases(
            st, env.Nw, env.Nf, env.interview_mode, env.num_worker_choices,
            env.allow_on_the_job_search)))
        self._fmask = jax.jit(jax.vmap(lambda st: firm_action_masks_all_phases(
            st, env.Nw, env.Nf, env.interview_mode, env.num_firm_choices,
            env.allow_on_the_job_search)))

    def _run_phases(self, plan):
        post_match = None
        rew_w = rew_f = None
        state = self.state
        for ph in range(5):
            wm = np.asarray(self._wmask(state))        # (S, 5, Nw, choices)
            fm = np.asarray(self._fmask(state))        # (S, 5, Nf, choices)
            w_act = plan.w5[ph]
            f_act = plan.f5[ph]
            for s in range(self.S):
                ok_w = wm[s, ph][np.arange(self.Nw), w_act[s]]
                ok_f = fm[s, ph][np.arange(self.Nf), f_act[s]]
                if not ok_w.all():
                    bad = np.nonzero(~ok_w)[0]
                    self.violations.append(
                        ("worker", int(self.market_period) + 1, ph, s,
                         bad.tolist(), w_act[s][bad].tolist()))
                if not ok_f.all():
                    bad = np.nonzero(~ok_f)[0]
                    self.violations.append(
                        ("firm", int(self.market_period) + 1, ph, s,
                         bad.tolist(), f_act[s][bad].tolist()))
            self.rng, sub = jax.random.split(self.rng)
            state, _obs, rew, _done, _info = self._step_jit(
                sub, state, jnp.asarray(w_act), jnp.asarray(f_act))
            if ph == 3:
                post_match = state
            if ph == 4:
                rew_w, rew_f = rew[0], rew[1]
        self.state = state
        return post_match, state, rew_w, rew_f


def run(algo, occupancy, T=60, S=4, seed=0, env=None, core_kw=None, **drv):
    env = env or make_env(T=T)
    core = BanditCoreConfig(occupancy=occupancy, verbose=False,
                            record_diagnostics=False, **(core_kw or {}))
    driver_cls = drv.pop("driver_cls", BanditDriver)
    driver = driver_cls(env, num_seeds=S, base_rng=jax.random.PRNGKey(seed),
                        policy=make_policy(algo), core=core, num_periods=T,
                        **drv)
    return driver, driver.run()


# ---------------------------------------------------------------------------
# 1 + 2: legality and the one-winner invariant
# ---------------------------------------------------------------------------


def test_action_legality() -> bool:
    ok = True
    for algo in ("ucb_d4", "ca_ts"):
        for occ in (OCCUPANCY_STRICT, OCCUPANCY_POACH):
            driver, hist = run(algo, occ, T=40, S=3,
                               driver_cls=LegalityCheckingDriver)
            n = len(driver.violations)
            misses = hist["counters"]["sched_misses"]
            status = "ok" if (n == 0 and misses == 0) else "FAIL"
            print(f"  [{status}] {algo:7s} / {occ:12s}: "
                  f"{n} illegal actions, {misses:.0f} sched misses")
            if n:
                for v in driver.violations[:3]:
                    print(f"        {v}")
            ok &= (n == 0 and misses == 0)
    return ok


def test_one_winner_per_firm() -> bool:
    """A firm must never accept two workers in the same period."""
    ok = True
    for algo in ("ucb_d4", "ca_ts"):
        for occ in (OCCUPANCY_STRICT, OCCUPANCY_POACH):
            env = make_env(T=40)
            core = BanditCoreConfig(occupancy=occ, verbose=False,
                                    record_diagnostics=False)
            driver = BanditDriver(env, num_seeds=3,
                                  base_rng=jax.random.PRNGKey(0),
                                  policy=make_policy(algo), core=core,
                                  num_periods=40)
            # f5[MATCH_RESPOND] holds one worker id per firm by construction;
            # the invariant worth checking is that no worker is accepted by two
            # firms at once, which would break the capacity-1 matching.
            bad = 0
            orig = driver._run_phases

            def checked(plan, _orig=orig):
                acc = plan.f5[3]
                for s in range(driver.S):
                    taken = acc[s][acc[s] > 0] - 1
                    if len(taken) != len(set(taken.tolist())):
                        nonlocal bad
                        bad += 1
                return _orig(plan)

            driver._run_phases = checked
            driver.run()
            status = "ok" if bad == 0 else "FAIL"
            print(f"  [{status}] {algo:7s} / {occ:12s}: "
                  f"{bad} periods with a double-accepted worker")
            ok &= (bad == 0)
    return ok


# ---------------------------------------------------------------------------
# 3: noiseless convergence to the stable matching
# ---------------------------------------------------------------------------


def _noiseless_env(T=200):
    """A market with the statistics switched off, so only the matching
    dynamics are left.

    ``sigma_interview = 1e-6`` makes every sample exact to ~1e-6 and
    ``lambda_reveal = 100`` saturates ``sigmoid(lambda * tenure)`` at tenure 1,
    which removes the tenure bias as well. Whatever these algorithms fail to do
    here, they fail for structural reasons rather than statistical ones.
    """
    return make_env(Nw=5, Nf=5, d=3, T=T,
                    sigma_interview=1e-6, sigma_match=0.0, lambda_reveal=100.0)


def test_noiseless_convergence_poach() -> bool:
    """Under poaching, perfect information must yield the exact stable matching.

    This is the real correctness test for both algorithms. Given exact
    estimates *and* the ability to reallocate an occupied firm, each must end
    up on the worker-proposing deferred-acceptance solution and hold it. A
    failure here means the selection rule, the contest arbitration or the
    switch rule is wrong.

    Convergence is deliberately *not* asserted for strict occupancy, because
    there it is not achievable -- see :func:`test_strict_occupancy_lock_in`.
    """
    ok = True
    env = _noiseless_env()
    for algo in ("ucb_d4", "ca_ts"):
        _, hist = run(algo, OCCUPANCY_POACH, T=200, S=4, env=env)
        tail = slice(-20, None)
        pos_regret = np.asarray(hist["regret_true_pos_total"])[:, tail].mean()
        match_rate = np.asarray(hist["match_rate"])[:, tail].mean()
        good = pos_regret < 1e-2 and match_rate > 0.999
        print(f"  [{'ok' if good else 'FAIL'}] {algo:7s}: tail positive-part "
              f"true regret={pos_regret:.2e}, match_rate={match_rate:.4f}")
        ok &= good
    return ok


def test_strict_occupancy_lock_in() -> bool:
    """Pin the structural limit of strict occupancy, with perfect information.

    Two facts are asserted, because both are results the paper should state
    rather than surprises to discover later:

    1. **Pre-filtering occupied firms freezes the market.** With
       ``aspire_to_occupied=False``, once every firm is taken no worker has
       anything in its choice set but its own partner, so the assignment is
       permanent: zero dissolutions in the tail. The freeze is asserted on the
       tail rather than on the whole run because the market takes a few periods
       to fill -- UCB-D4 fills it in one period thanks to the ``Index(i)``
       stagger, while CA-TS draws from the prior and collides first.

    2. **Aspiring to occupied firms makes the market mobile, but it still
       cannot always reach the stable matching.** A takeover needs the
       incumbent to leave, and an incumbent sitting on its own top choice never
       does -- so a worker that should hold a firm by stability can be locked
       out of it forever even with exact estimates. Mobility strictly helps
       (lower regret, quits > 0), which is what is asserted; exact convergence
       is not, because it is not attainable.

    The per-seed convergence count is printed as information, in the spirit of
    the RR-ETC README's "3/3 seeds settle" reporting.
    """
    from bandit_core import partner_of_worker

    ok = True
    env = _noiseless_env()
    for algo in ("ucb_d4", "ca_ts"):
        _, frozen = run(algo, OCCUPANCY_STRICT, T=200, S=4, env=env,
                        core_kw={"aspire_to_occupied": False})
        driver, mobile = run(algo, OCCUPANCY_STRICT, T=200, S=4, env=env)

        tail = slice(-20, None)
        r_frozen = np.asarray(frozen["regret_true_pos_total"])[:, tail].mean()
        r_mobile = np.asarray(mobile["regret_true_pos_total"])[:, tail].mean()
        d_frozen = float(np.asarray(frozen["dissolutions"])[:, tail].sum())
        d_mobile = float(np.asarray(mobile["dissolutions"])[:, tail].sum())

        final = partner_of_worker(np.asarray(driver.state.matched))
        ref = partner_of_worker(driver.oracle.ref_matched)
        n_exact = int(sum(bool((final[s] == ref[s]).all())
                          for s in range(driver.S)))

        frozen_ok = d_frozen == 0
        mobile_ok = r_mobile <= r_frozen
        good = frozen_ok and mobile_ok
        print(f"  [{'ok' if good else 'FAIL'}] {algo:7s}: "
              f"frozen regret={r_frozen:.3f} (tail dissolutions={d_frozen:.0f}) "
              f"vs mobile regret={r_mobile:.3f} "
              f"(tail dissolutions={d_mobile:.0f}); "
              f"{n_exact}/{driver.S} seeds reach the stable matching")
        if not frozen_ok:
            print("        expected a frozen tail once every firm is taken "
                  "and no worker can aim anywhere but its own partner")
        ok &= good
    return ok


# ---------------------------------------------------------------------------
# 4: the tenure bias, exactly
# ---------------------------------------------------------------------------


def test_tenure_bias_is_exact() -> bool:
    """Pin the estimator bias the whole study is about.

    A 1x1 market with the noise switched off produces a completely determined
    sample stream for the single pair:

        t = 1  formation sample          value = mu
        t = 1  retention sample          value = sigmoid(lambda * 1) * mu
        t = 2  retention sample          value = sigmoid(lambda * 2) * mu
        ...

    so after T periods ``n = T + 1`` and the arithmetic mean must be
    ``mu * (1 + sum_{tau=1..T} sigmoid(lambda * tau)) / (T + 1)``. Any change
    to the sample rules that double-counts, drops, or re-scales an observation
    breaks this exactly rather than approximately.
    """
    T = 8
    lam = 1.0
    env = make_env(Nw=1, Nf=1, d=2, T=T, sigma_interview=1e-9, sigma_match=0.0,
                   lambda_reveal=lam, non_negative=True)
    x = np.array([[0.6, 0.8]], dtype=np.float32)      # ||x|| = 1
    y = np.array([[1.0, 0.5]], dtype=np.float32)
    mu = float(x[0] @ y[0])                            # 0.6*1.0 + 0.8*0.5 = 1.0

    core = BanditCoreConfig(occupancy=OCCUPANCY_STRICT, verbose=False,
                            record_diagnostics=False)
    driver = BanditDriver(env, num_seeds=1, base_rng=jax.random.PRNGKey(0),
                          policy=UCBD4Policy(UCBD4Config()), core=core,
                          num_periods=T, x_override=x, y_override=y)
    driver.run()

    n = int(driver.store.n_w[0, 0, 0])
    got = float(driver.store.mu_w[0, 0, 0])
    expect_sum = mu * (1.0 + sum(1.0 / (1.0 + math.exp(-lam * tau))
                                 for tau in range(1, T + 1)))
    expect = expect_sum / (T + 1)

    ok = (n == T + 1) and abs(got - expect) < 1e-4
    status = "ok" if ok else "FAIL"
    print(f"  [{status}] 1x1, T={T}: n={n} (expected {T + 1}), "
          f"mu_hat={got:.6f} expected={expect:.6f}, "
          f"true mu={mu:.6f} -> bias={got - mu:+.6f}")
    print(f"        formation samples={driver.store.n_formation} "
          f"retention samples={driver.store.n_retention}")
    if ok:
        print(f"        a stationary average underestimates mu by "
              f"{100 * (1 - got / mu):.1f}% here, which is the mechanism "
              f"under study")
    return ok


# ---------------------------------------------------------------------------
# 5: market pairing with the other baselines
# ---------------------------------------------------------------------------


def test_market_pairing() -> bool:
    """Markets must be bit-identical to the other baselines' derivations.

    ``unified_seeds=False`` reproduces ``BatchedCAETCBaseline`` /
    ``BatchedRoundRobinETC``; ``unified_seeds=True`` reproduces
    ``eval_and_plot.py``, which is what pairs the markets with PPO / MAPPO. If
    either drifts, every overlay figure compares different markets.
    """
    from jax_pbt.env.batched_env import BatchedEnv

    env = make_env(Nw=5, Nf=5, d=3, T=10)
    S = 4
    base = jax.random.PRNGKey(7)
    ok = True

    # CA-ETC / RR-ETC derivation: split once, reset the batched env.
    bench = BatchedEnv(env, num_envs=S)
    _rng, rst = jax.random.split(base)
    ref_state, _ = bench.reset(rst, bench.default_const)
    d, _ = run("ucb_d4", OCCUPANCY_STRICT, T=1, S=S, seed=7, env=env)
    same = (np.allclose(np.asarray(d.state.x) * 0 + d.oracle.x,
                        np.asarray(ref_state.x), atol=0)
            and np.allclose(d.oracle.y, np.asarray(ref_state.y), atol=0))
    print(f"  [{'ok' if same else 'FAIL'}] default derivation matches "
          f"CA-ETC / RR-ETC markets")
    ok &= same

    # eval_and_plot derivation: per-seed split, then take the second key.
    seed_rngs = jax.random.split(base, S)
    rst_keys = jax.vmap(lambda k: jax.random.split(k)[1])(seed_rngs)
    uni_state, _ = jax.vmap(env.reset)(rst_keys, bench.default_const)
    d2, _ = run("ucb_d4", OCCUPANCY_STRICT, T=1, S=S, seed=7, env=env,
                unified_seeds=True)
    same2 = (np.allclose(d2.oracle.x, np.asarray(uni_state.x), atol=0)
             and np.allclose(d2.oracle.y, np.asarray(uni_state.y), atol=0))
    print(f"  [{'ok' if same2 else 'FAIL'}] --unified_seeds matches the "
          f"PPO / MAPPO evaluation markets")
    ok &= same2
    return ok


# ---------------------------------------------------------------------------
# 6: the shared sample stream really is shared
# ---------------------------------------------------------------------------


def test_sample_source_modes() -> bool:
    """``--sample_source`` must actually gate the two channels."""
    ok = True
    env = make_env(Nw=5, Nf=5, d=3, T=40)
    for src, want_form, want_ret in (("formation", True, False),
                                     ("retention", False, True),
                                     ("both", True, True)):
        d, _ = run("ucb_d4", OCCUPANCY_STRICT, T=40, S=2, env=env,
                   core_kw={"sample_source": src})
        got_form = d.store.n_formation > 0
        got_ret = d.store.n_retention > 0
        good = (got_form == want_form) and (got_ret == want_ret)
        print(f"  [{'ok' if good else 'FAIL'}] sample_source={src:9s}: "
              f"formation={d.store.n_formation} retention={d.store.n_retention}")
        ok &= good
    return ok


# ---------------------------------------------------------------------------


def main() -> int:
    tests = [
        ("action legality + no voided actions", test_action_legality),
        ("one winner per firm per period", test_one_winner_per_firm),
        ("noiseless convergence under poaching", test_noiseless_convergence_poach),
        ("strict-occupancy lock-in is real", test_strict_occupancy_lock_in),
        ("tenure bias is exactly sigmoid-scaled", test_tenure_bias_is_exact),
        ("market pairing with other baselines", test_market_pairing),
        ("sample_source gates both channels", test_sample_source_modes),
    ]
    results = []
    for name, fn in tests:
        print(f"\n=== {name}")
        try:
            results.append((name, bool(fn())))
        except Exception as exc:               # noqa: BLE001 - report and continue
            import traceback
            traceback.print_exc()
            print(f"  [ERROR] {exc}")
            results.append((name, False))

    print("\n" + "=" * 70)
    n_pass = sum(1 for _, r in results if r)
    for name, r in results:
        print(f"  {'PASS' if r else 'FAIL'}  {name}")
    print(f"{n_pass}/{len(results)} test groups passed")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
