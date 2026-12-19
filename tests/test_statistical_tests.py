"""Regression tests for trading_rl.evaluation.statistical_tests orchestration."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from trading_rl.evaluation.statistical_tests import run_all_statistical_tests


def _config(tests: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        enabled=True,
        tests=tests,
        n_bootstrap_samples=200,
        n_permutations=200,
        confidence_level=0.95,
    )


def test_random_baseline_filters_non_finite_pairs_like_benchmark_loop():
    """The random-baseline branch must drop non-finite strategy/baseline pairs
    before testing, exactly as its comment claims it mirrors the per-benchmark
    loop — otherwise a single NaN silently propagates to p_value=nan and
    significant=False."""
    strategy_returns = np.array(
        [0.01, np.nan, 0.02, 0.015, 0.005, 0.01, 0.02, 0.015, 0.01, 0.005, 0.02]
    )
    random_trials = [np.zeros_like(strategy_returns) for _ in range(3)]

    result = run_all_statistical_tests(
        strategy_returns=strategy_returns,
        benchmarks=[],
        max_steps=len(strategy_returns),
        config=_config(["t_test"]),
        random_baseline_trials=random_trials,
    )

    random_result = result["baselines"][0]
    assert "error" not in random_result
    # The single NaN pair must be dropped, not passed through to scipy.
    assert random_result["n_strategy_samples"] == len(strategy_returns) - 1
    assert np.isfinite(random_result["t_test"]["p_value"])


def test_random_baseline_significance_test_uses_full_per_trial_variance():
    """Averaging trials pointwise before testing (np.mean(trials, axis=0))
    collapses the baseline's true variance by ~sqrt(n_trials), making a
    strategy with zero real edge look "significantly" better than random
    purely from the averaging artifact (issue #474). The significance test
    must instead see the flat concatenation of all trials, preserving their
    real per-trial variance."""
    rng = np.random.default_rng(0)
    n_steps = 200
    n_trials = 100

    # Strategy returns and each random trial are drawn from the exact same
    # distribution -- there is no real strategy edge here at all.
    strategy_returns = rng.normal(0.0, 0.01, n_steps)
    random_trials = [rng.normal(0.0, 0.01, n_steps) for _ in range(n_trials)]

    result = run_all_statistical_tests(
        strategy_returns=strategy_returns,
        benchmarks=[],
        max_steps=n_steps,
        config=_config(["t_test"]),
        random_baseline_trials=random_trials,
    )

    random_result = result["baselines"][0]
    assert "error" not in random_result
    # The baseline sample actually used for the test must reflect genuine
    # per-observation variance, not a pointwise-averaged pseudo-trajectory
    # with variance deflated by ~1/n_trials.
    assert random_result["n_baseline_samples"] == n_trials * n_steps
    # With no real edge and correct variance, p_value should be nowhere near
    # significant on a single random draw; the pre-fix pointwise-mean
    # baseline had variance ~100x too small and could spuriously flag
    # significance here.
    assert random_result["t_test"]["p_value"] > 0.05


def test_paired_tests_detect_a_constant_edge_over_the_market():
    """Issues #901/#902: a deterministic benchmark is observed on the same
    steps as the strategy, so the tests must be paired."""
    import numpy as np

    from trading_rl.evaluation.statistical_test_registry import (
        MannWhitneyTest,
        PermutationMeanTest,
        SharpeBootstrapTest,
        TTest,
    )

    rng = np.random.default_rng(0)
    market = rng.normal(0, 0.01, 2000)
    strategy = market + 0.0003 + rng.normal(0, 0.0005, 2000)
    kw = {"n_bootstrap": 300, "n_permutations": 300, "seed": 1}
    for test in (
        TTest(),
        MannWhitneyTest(),
        PermutationMeanTest(),
        SharpeBootstrapTest(),
    ):
        unpaired = test.run(strategy, market, **kw)
        paired = test.run(strategy, market, paired=True, **kw)
        assert unpaired["p_value"] > 0.1, test.name
        assert paired["p_value"] < 0.01 and paired["paired"], test.name


def test_permutation_p_value_is_never_zero():
    """Issue #927: (k + 1) / (B + 1)."""
    import numpy as np

    from trading_rl.evaluation.statistical_test_registry import PermutationMeanTest

    market = np.random.default_rng(0).normal(0, 0.01, 200)
    result = PermutationMeanTest().run(market + 1, market, n_permutations=200, seed=0)
    assert result["p_value"] == 1 / 201


def test_sortino_ignores_round_off_downside():
    """Issue #915: one -1e-16 'loss' must not make Sortino ~1e15."""
    import numpy as np

    from trading_rl.evaluation.statistical_test_registry import _sortino_ratio

    r = np.abs(np.random.default_rng(0).normal(0, 0.01, 100))
    r[5] = -1e-16
    assert np.isnan(_sortino_ratio(r))


def test_comparison_table_uses_the_agent_horizon():
    """Issue #921: benchmarks are cut to the agent's number of steps."""
    import numpy as np

    from trading_rl.evaluation.statistical_benchmarks import (
        build_benchmark_comparison_table,
    )

    rows = build_benchmark_comparison_table(
        np.full(100, 0.001), {"buy_and_hold": np.full(300, 0.001)}
    )
    assert rows[0]["total_return"] == rows[1]["total_return"]


def test_broker_returns_shift_benchmark_before_pairing():
    """Broker strategy return t+1 holds the move after action t, so an
    always-long agent is [0, b[:-1]]; pairing it with the unshifted benchmark
    compares different price moves (issue #954)."""
    from trading_rl.evaluation.benchmarks import BenchmarkSpec

    rng = np.random.default_rng(0)
    b = rng.normal(0.0, 0.01, 300)
    strategy = np.r_[0.0, b[:-1]]
    spec = BenchmarkSpec(name="buy_and_hold", compute_returns=lambda n: b[:n])

    def baseline_mean(broker: bool) -> float:
        out = run_all_statistical_tests(
            strategy_returns=strategy,
            benchmarks=[spec],
            max_steps=len(b),
            config=_config(["t_test"]),
            broker_returns=broker,
        )
        return out["baselines"][0]["t_test"]["baseline_mean"]

    assert baseline_mean(True) == np.mean(strategy)
    assert baseline_mean(False) == np.mean(b)


def test_parametric_tests_report_python_bool_significant():
    """numpy.bool_ is skipped by the MLflow logger and json default=str turns
    it into the truthy string "False" (issue #979)."""
    rng = np.random.default_rng(1)
    s = rng.normal(0.0, 0.01, 50)
    b = rng.normal(0.0, 0.01, 50)
    out = run_all_statistical_tests(
        strategy_returns=s,
        benchmarks=[],
        max_steps=50,
        config=_config(["t_test", "mann_whitney"]),
        random_baseline_trials=[b],
    )
    for name in ("t_test", "mann_whitney"):
        assert type(out["baselines"][0][name]["significant"]) is bool


def test_paired_round_off_differences_count_as_ties():
    """Issue #1264: 1e-16 round-off between strategy and benchmark is not a
    return difference; identical P&L must not be significant."""
    from trading_rl.evaluation.benchmarks import BenchmarkSpec

    rng = np.random.default_rng(0)
    b = rng.normal(0.0, 0.01, 300)
    strategy = b + rng.normal(0.0, 1e-16, 300)
    spec = BenchmarkSpec(name="buy_and_hold", compute_returns=lambda n: b[:n])
    out = run_all_statistical_tests(
        strategy_returns=strategy,
        benchmarks=[spec],
        max_steps=len(b),
        config=_config(["t_test"]),
    )
    t = out["baselines"][0]["t_test"]
    assert t["p_value"] == 1.0
    assert not t["significant"]


def test_paired_float32_reward_round_off_counts_as_ties():
    """Issue #1834: gym_trading_env log-return rewards are stored as float32,
    so a step whose P&L equals the benchmark's differs from it by ~3e-12.
    The paired tests must see the same input as with float64 rewards."""
    from trading_rl.evaluation.benchmarks import BenchmarkSpec

    rng = np.random.default_rng(0)
    # $100 stock, one-cent ticks, price moves on ~30% of steps.
    ticks = rng.integers(-2, 3, 3000) * (rng.random(3000) < 0.3)
    prices = 100.0 + 0.01 * np.r_[0, np.cumsum(ticks)]
    b = prices[1:] / prices[:-1] - 1.0
    long = rng.random(len(b)) < 0.8
    log_r = np.where(long, np.log(prices[1:] / prices[:-1]), 0.0)
    exact = np.expm1(log_r)
    via_f32 = np.expm1(log_r.astype(np.float32).astype(np.float64))
    assert np.max(np.abs(via_f32 - exact)) > 1e-12
    spec = BenchmarkSpec(name="buy_and_hold", compute_returns=lambda n: b[:n])

    def _p(strategy: np.ndarray) -> float:
        out = run_all_statistical_tests(
            strategy_returns=strategy,
            benchmarks=[spec],
            max_steps=len(b),
            config=_config(["mann_whitney"]),
        )
        return out["baselines"][0]["mann_whitney"]["p_value"]

    assert _p(via_f32) == _p(exact)


def test_empty_strategy_is_not_significant_against_random():
    """Issue #1339: no data means no verdict, never p = 1/(B+1)."""
    from trading_rl.evaluation.statistical_test_registry import PermutationMeanTest

    res = PermutationMeanTest().run(
        np.array([np.nan, np.nan]), np.array([0.1, 0.2]), n_permutations=99
    )
    assert np.isnan(res["p_value"]) and res["significant"] is False

    out = run_all_statistical_tests(
        strategy_returns=np.array([]),
        benchmarks=[],
        max_steps=50,
        config=_config(["permutation_test"]),
        random_baseline_trials=[np.zeros(50) for _ in range(2)],
    )
    assert out["baselines"][0]["error"] == "no finite strategy returns"


def test_all_nan_random_trials_are_not_tested_2042():
    out = run_all_statistical_tests(
        strategy_returns=np.array([0.01, -0.02, 0.03]),
        benchmarks=[],
        max_steps=3,
        config=_config(["t_test"]),
        random_baseline_trials=[np.full(3, np.nan) for _ in range(2)],
    )
    assert out["baselines"][0]["error"] == "no finite baseline returns"
    assert "t_test" not in out["baselines"][0]
