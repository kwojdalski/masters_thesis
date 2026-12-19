"""Statistical significance testing orchestration for trading strategies."""

from __future__ import annotations

from typing import Any

import numpy as np

from logger import get_logger
from trading_rl.constants import BenchmarkName
from trading_rl.evaluation.benchmarks import BenchmarkEngine, BenchmarkSpec
from trading_rl.evaluation.metrics import _RETURN_EPS
from trading_rl.evaluation.returns import (
    align_benchmark_to_broker_returns,
    align_benchmark_to_flat_start,
)
from trading_rl.evaluation.statistical_benchmarks import (
    build_benchmark_comparison_table,
    compute_buy_and_hold_returns,
    compute_random_baseline_returns,
    compute_random_returns_from_prices,
    compute_twap_returns,
    compute_vwap_returns,
    summarize_random_baseline_trials,
)
from trading_rl.evaluation.statistical_test_registry import (
    TEST_REGISTRY,
    BootstrapTest,
    MannWhitneyTest,
    PermutationMeanTest,
    PermutationTest,
    SharpeBootstrapTest,
    SortinoBootstrapTest,
    StatisticalTest,
    TTest,
    get_test,
    list_available_tests,
    mann_whitney_test,
    permutation_test,
    register_test,
    run_statistical_tests,
    sharpe_ratio_bootstrap_test,
    sortino_ratio_bootstrap_test,
    t_test_mean_returns,
)

logger = get_logger(__name__)

# Relative tie tolerance for paired tests: a few float32 ulps of the return.
_FLOAT32_TIE_RTOL = 4.0 * float(np.finfo(np.float32).eps)


def run_all_statistical_tests(
    strategy_returns: np.ndarray,
    benchmarks: list[BenchmarkSpec],
    max_steps: int,
    config: Any,
    *,
    random_baseline_trials: list[np.ndarray] | None = None,
    periods_per_year: int = 252,
    status_fn: Any | None = None,
    broker_returns: bool = False,
    flat_start: bool = False,
) -> dict[str, Any]:
    """Run all configured statistical significance tests against pre-built benchmarks.

    Args:
        strategy_returns: Strategy simple returns array.
        benchmarks: Pre-built ``BenchmarkSpec`` list from ``BenchmarkEngine.build()``.
            Each spec is a pure callable — no environment objects involved.
        max_steps: Number of steps used when computing benchmark returns.
        config: ``StatisticalTestingConfig`` instance.
        random_baseline_trials: Pre-computed random-action return trials (one array
            per trial), already in the strategy's timing (they are not shifted
            here).  Pass ``None`` to skip the random baseline.
        periods_per_year: Annualisation factor for the benchmark comparison table.
        broker_returns: Strategy returns come from broker values (tradingenv),
            which record each price move one step later; the benchmarks are then
            shifted to the same step before the paired tests. See
            ``align_benchmark_to_broker_returns``.
        flat_start: Strategy returns come from a gym_anytrading rollout, which
            starts flat; the benchmarks' first return is zeroed for the paired
            tests and the table row. See ``align_benchmark_to_flat_start``.

    Returns:
        Dict with all test results organised by baseline.
    """
    if not config.enabled:
        return {"enabled": False}

    def _status(msg: str) -> None:
        logger.info(msg)
        if status_fn is not None:
            status_fn(msg)

    n_baselines = len(benchmarks) + (1 if random_baseline_trials is not None else 0)
    n_bootstrap = getattr(config, "n_bootstrap_samples", "?")
    _status(
        f"statistical tests: {n_baselines} baselines × {n_bootstrap:,} bootstrap samples"
    )

    all_results: dict[str, Any] = {
        "enabled": True,
        "tests_configured": config.tests,
        "baselines": [],
    }
    benchmark_returns_map: dict[str, np.ndarray] = {}

    for i, spec in enumerate(benchmarks, 1):
        try:
            _status(f"  [{i}/{n_baselines}] {spec.name} ...")
            baseline_returns = spec.compute_returns(max_steps)
            if broker_returns:
                # Paired tests are only meaningful when both series hold the same
                # price move at the same index.
                baseline_returns = align_benchmark_to_broker_returns(baseline_returns)
            elif flat_start:
                baseline_returns = align_benchmark_to_flat_start(baseline_returns)
            # The table row uses the aligned series too (as build_bench_out does):
            # the unshifted one holds one more price move than the agent (#1646).
            benchmark_returns_map[spec.name] = baseline_returns

            # Align and clean before testing: scipy tests propagate NaN p-values
            # (never raising), so a single NaN strategy return would silently
            # yield significant=False; mismatched lengths would compare
            # non-contemporaneous horizons. Mirrors the random-baseline branch.
            n_pair = min(len(strategy_returns), len(baseline_returns))
            s_pair = np.asarray(strategy_returns, dtype=float)[:n_pair]
            b_pair = np.asarray(baseline_returns, dtype=float)[:n_pair]
            pair_mask = np.isfinite(s_pair) & np.isfinite(b_pair)
            if pair_mask.sum() < 2:
                all_results["baselines"].append(
                    {
                        "baseline": spec.name,
                        "error": "no overlapping finite returns",
                    }
                )
                _status(f"  [{i}/{n_baselines}] {spec.name} skipped (no overlap)")
                continue
            if int((~pair_mask).sum()):
                logger.warning(
                    "{}: dropped {} non-finite/unaligned return pairs",
                    spec.name,
                    int((~pair_mask).sum()),
                )
            # Broker returns carry ~1e-16 round-off; differences below
            # _RETURN_EPS are ties, not real return differences (#855, #1264).
            # gym_trading_env log-return rewards pass through a float32 reward
            # spec, which adds up to ~half a float32 ulp of the return itself
            # (~3e-12 at |r| ~ 1e-4), so the tolerance also scales with the
            # return (#1834).
            tie_tol = _RETURN_EPS + _FLOAT32_TIE_RTOL * np.abs(b_pair)
            s_pair = np.where(np.abs(s_pair - b_pair) <= tie_tol, b_pair, s_pair)
            # Same time steps as the strategy, so the tests are paired.
            baseline_results = run_statistical_tests(
                s_pair[pair_mask], b_pair[pair_mask], spec.name, config, paired=True
            )
            baseline_results.update(spec.metadata)
            if "volume_source" in spec.metadata:
                all_results["vwap_volume_source"] = spec.metadata["volume_source"]
            if "schedule" in spec.metadata:
                all_results["vwap_schedule"] = spec.metadata["schedule"]
            all_results["baselines"].append(baseline_results)
            _status(f"  [{i}/{n_baselines}] {spec.name} done")
        except Exception as e:
            logger.error("{} comparison failed err={}", spec.name, e)
            all_results["baselines"].append({"baseline": spec.name, "error": str(e)})

    if random_baseline_trials is not None:
        try:
            idx = n_baselines
            _status(f"  [{idx}/{n_baselines}] {BenchmarkName.RANDOM_ACTIONS} ...")
            trial_lens = [len(t) for t in random_baseline_trials]
            min_len = min(trial_lens)
            max_len = max(trial_lens)
            if min_len < max_len:
                n_short = sum(1 for n in trial_lens if n < max_len)
                logger.warning(
                    "random baseline: {}/{} trials shorter than max_len={}; truncating to min_len={}",
                    n_short,
                    len(random_baseline_trials),
                    max_len,
                    min_len,
                )
            # The pointwise mean across trials must not stand in for the random
            # policy, in a test or in the comparison table: averaging ~n_trials independent random draws before testing collapses the
            # baseline's true variance by ~sqrt(n_trials), making almost any
            # strategy look "significantly" better than random regardless of
            # actual skill (issue #474). Significance tests instead compare
            # against the flat concatenation of all trials, preserving
            # genuine per-trial variance -- none of t_test/mann_whitney/
            # permutation_test/sharpe_bootstrap/sortino_bootstrap require
            # equal-length strategy/baseline samples.
            # Cut to the agent's horizon too: an early-terminated rollout must
            # not be tested against random moves it never traded (#1483).
            horizon = min(min_len, len(strategy_returns))
            random_trials_cut = [
                np.asarray(t[:horizon], dtype=float) for t in random_baseline_trials
            ]
            random_returns_flat = np.concatenate(random_trials_cut)
            random_strategy_returns = np.asarray(strategy_returns, dtype=float)[
                :horizon
            ]
            strategy_finite_mask = np.isfinite(random_strategy_returns)
            baseline_finite_mask = np.isfinite(random_returns_flat)
            n_dropped = int((~strategy_finite_mask).sum()) + int(
                (~baseline_finite_mask).sum()
            )
            if n_dropped:
                logger.warning(
                    "{}: dropped {} non-finite strategy/baseline observations",
                    BenchmarkName.RANDOM_ACTIONS,
                    n_dropped,
                )
            n_finite = {
                "strategy": int(strategy_finite_mask.sum()),
                "baseline": int(baseline_finite_mask.sum()),
            }
            empty = next((side for side, n in n_finite.items() if n < 2), None)
            if empty is not None:
                all_results["baselines"].append(
                    {
                        "baseline": BenchmarkName.RANDOM_ACTIONS,
                        "error": f"no finite {empty} returns",
                    }
                )
                _status(f"  [{idx}/{n_baselines}] random skipped (no data)")
            else:
                random_results = run_statistical_tests(
                    random_strategy_returns[strategy_finite_mask],
                    random_returns_flat[baseline_finite_mask],
                    BenchmarkName.RANDOM_ACTIONS,
                    config,
                )
                random_results.update(
                    summarize_random_baseline_trials(
                        random_trials_cut, periods_per_year=periods_per_year
                    )
                )
                all_results["baselines"].append(random_results)
                _status(f"  [{idx}/{n_baselines}] {BenchmarkName.RANDOM_ACTIONS} done")
        except Exception as e:
            logger.error("random baseline comparison failed err={}", e)
            all_results["baselines"].append(
                {"baseline": BenchmarkName.RANDOM_ACTIONS, "error": str(e)}
            )

    all_results["benchmark_comparison_table"] = build_benchmark_comparison_table(
        strategy_returns=strategy_returns,
        benchmark_returns=benchmark_returns_map,
        periods_per_year=periods_per_year,
        risk_free_rate_annual=0.0,
        random_trials=random_baseline_trials,
    )

    _status("statistical tests complete")
    return all_results


__all__ = [
    "TEST_REGISTRY",
    # Benchmark types
    "BenchmarkEngine",
    "BenchmarkSpec",
    # Core classes (for advanced users/extensions)
    "BootstrapTest",
    "MannWhitneyTest",
    "PermutationMeanTest",
    "PermutationTest",
    "SharpeBootstrapTest",
    "SortinoBootstrapTest",
    "StatisticalTest",
    "TTest",
    "build_benchmark_comparison_table",
    # Baseline computation (kept for backward compatibility)
    "compute_buy_and_hold_returns",
    "compute_random_baseline_returns",
    "compute_random_returns_from_prices",
    "compute_twap_returns",
    "compute_vwap_returns",
    # Factory and registry
    "get_test",
    "list_available_tests",
    # Individual test functions (backward compatible)
    "mann_whitney_test",
    "permutation_test",
    "register_test",
    "run_all_statistical_tests",
    "run_statistical_tests",
    "sharpe_ratio_bootstrap_test",
    "sortino_ratio_bootstrap_test",
    "t_test_mean_returns",
]
