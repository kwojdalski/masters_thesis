"""Statistical test primitives, registry, and per-baseline execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy import stats

from logger import get_logger
from trading_rl.evaluation.metrics import _RETURN_EPS

logger = get_logger(__name__)


def _safe_div(numerator: float, denominator: float) -> float:
    """Safe division handling zero/nan denominators."""
    if denominator == 0 or np.isnan(denominator):
        return np.nan
    return numerator / denominator


# Above this fraction of degenerate (undefined-metric) bootstrap resamples the
# surviving draws are too conditioned to support a significance verdict, so
# BootstrapTest reports significant=False regardless of where the truncated
# interval falls. See issue #669.
_BOOTSTRAP_DEGENERATE_SIGNIFICANCE_LIMIT = 0.05

# Relative tolerance for counting permuted statistics as ties with the observed
# one. Far above float round-off of a mean, far below any lattice spacing of
# real return data. See issue #1830.
_PERMUTATION_TIE_RTOL = 1e-12


def _alpha(confidence_level: float) -> float:
    """Significance level without the round-off of ``1 - 0.95`` (> 0.05)."""
    return round(1 - confidence_level, 12)


def _two_sided_bootstrap_p_value(samples: np.ndarray) -> float:
    """Return the two-sided bootstrap probability of crossing zero.

    Uses the (k + 1) / (B + 1) finite-simulation correction (Phipson and
    Smyth 2010), as the permutation test does (#927): B draws cannot support
    a p-value of exactly zero (#1831).
    """
    n_le = int(np.sum(samples <= 0))
    n_ge = int(np.sum(samples >= 0))
    return min(1.0, 2.0 * (min(n_le, n_ge) + 1) / (samples.size + 1))


def _sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
    """Compute Sharpe ratio from returns."""
    if len(returns) == 0:
        return np.nan
    excess_returns = returns - risk_free_rate
    return _safe_div(
        float(np.mean(excess_returns)),
        float(np.std(excess_returns, ddof=1)),
    )


def _sortino_ratio(returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
    """Compute Sortino ratio from returns (uses downside deviation only)."""
    if len(returns) == 0:
        return np.nan
    excess_returns = returns - risk_free_rate
    # Standard target semideviation: sqrt(mean(min(r - target, 0)^2)).
    # Using std(negative_returns) is wrong — it centres around the loss mean
    # rather than zero, returning 0 when all losses are equal (NaN Sortino).
    downside = np.minimum(excess_returns, 0.0)
    # Broker round-off "losses" (~1e-16) are not downside: dividing by them
    # gave Sortino ratios near 1e15.
    downside[downside > -_RETURN_EPS] = 0.0
    downside_dev = float(np.sqrt(np.mean(np.square(downside))))
    return _safe_div(float(np.mean(excess_returns)), downside_dev)


class StatisticalTest(ABC):
    """Abstract base class for all statistical significance tests."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this test (used in config)."""

    @abstractmethod
    def run(
        self,
        strategy_returns: np.ndarray,
        baseline_returns: np.ndarray,
        **params,
    ) -> dict[str, Any]:
        """Run the statistical test."""


class BootstrapTest(StatisticalTest, ABC):
    """Template for bootstrap-based ratio tests."""

    @abstractmethod
    def compute_metric(self, returns: np.ndarray) -> float:
        """Compute the metric to bootstrap (e.g., Sharpe ratio, Sortino ratio)."""

    @property
    def metric_name(self) -> str:
        """Name of the metric (e.g., 'sharpe', 'sortino')."""
        return self.name.replace("_bootstrap", "")

    def run(
        self,
        strategy_returns: np.ndarray,
        baseline_returns: np.ndarray,
        n_bootstrap: int = 10000,
        confidence_level: float = 0.95,
        seed: int | None = None,
        paired: bool = False,
        **params,
    ) -> dict[str, Any]:
        """Run bootstrap test with confidence intervals.

        With ``paired`` the two series are the same time steps (a deterministic
        benchmark), so each draw takes the same indices from both: drawing them
        independently drops their covariance and widens the difference CI.
        """
        rng = np.random.default_rng(seed)
        paired = paired and len(strategy_returns) == len(baseline_returns)

        strategy_metric = self.compute_metric(strategy_returns)
        baseline_metric = self.compute_metric(baseline_returns)
        observed_diff = strategy_metric - baseline_metric
        self._validate_metrics(strategy_metric, baseline_metric)

        strategy_metrics = []
        baseline_metrics = []
        diff_metrics = []

        n_strategy = len(strategy_returns)
        # The random baseline pools many trials of the strategy's length. A draw
        # stands for one such trial, so it has that length too; redrawing the
        # whole pool was ten times slower and understated a trial's variation.
        n_baseline = min(len(baseline_returns), n_strategy)

        for _ in range(n_bootstrap):
            if paired:
                idx = rng.integers(0, n_strategy, n_strategy)
                strategy_sample = strategy_returns[idx]
                baseline_sample = baseline_returns[idx]
            else:
                strategy_sample = rng.choice(
                    strategy_returns, size=n_strategy, replace=True
                )
                baseline_sample = rng.choice(
                    baseline_returns, size=n_baseline, replace=True
                )

            s_metric = self.compute_metric(strategy_sample)
            b_metric = self.compute_metric(baseline_sample)

            strategy_metrics.append(s_metric)
            baseline_metrics.append(b_metric)
            diff_metrics.append(s_metric - b_metric)

        strategy_metrics = np.array(strategy_metrics)
        baseline_metrics = np.array(baseline_metrics)
        diff_metrics = np.array(diff_metrics)

        # A bootstrap ratio estimator is undefined on a degenerate resample: a
        # Sortino draw with no losing bar has zero downside deviation, a Sharpe
        # draw that is constant has zero standard deviation, and compute_metric
        # returns NaN for both. Simply dropping those draws (below) leaves a
        # distribution conditioned on "this resample had downside / variance",
        # which non-randomly truncates the optimistic tail and narrows the
        # interval. Count the attrition, expose it, and warn when it is
        # material so the CI and p-value can be read for what they are.
        # See issue #669.
        n_requested = int(n_bootstrap)
        n_valid = int(np.sum(np.isfinite(diff_metrics)))
        degenerate_fraction = 1.0 - n_valid / n_requested if n_requested else 0.0

        strategy_metrics = strategy_metrics[np.isfinite(strategy_metrics)]
        baseline_metrics = baseline_metrics[np.isfinite(baseline_metrics)]
        diff_metrics = diff_metrics[np.isfinite(diff_metrics)]

        if degenerate_fraction > 0:
            emit = logger.warning if degenerate_fraction > 0.01 else logger.debug
            emit(
                "{}: {}/{} bootstrap resamples ({:.1%}) produced an undefined "
                "{} and were dropped; the reported CI and p-value are "
                "conditional on excluding those draws, not the unconditional "
                "bootstrap distribution",
                self.name,
                n_requested - n_valid,
                n_requested,
                degenerate_fraction,
                self.metric_name,
            )

        alpha = 1 - confidence_level

        def _pct(values: np.ndarray, q: float) -> float:
            return float(np.percentile(values, q)) if values.size else float("nan")

        strategy_ci_lower = _pct(strategy_metrics, 100 * alpha / 2)
        strategy_ci_upper = _pct(strategy_metrics, 100 * (1 - alpha / 2))
        baseline_ci_lower = _pct(baseline_metrics, 100 * alpha / 2)
        baseline_ci_upper = _pct(baseline_metrics, 100 * (1 - alpha / 2))
        diff_ci_lower = _pct(diff_metrics, 100 * alpha / 2)
        diff_ci_upper = _pct(diff_metrics, 100 * (1 - alpha / 2))

        p_value = (
            _two_sided_bootstrap_p_value(diff_metrics)
            if diff_metrics.size
            else float("nan")
        )

        # A CI assembled from a heavily conditioned resample set does not
        # support a significance verdict; fall back to "not significant" rather
        # than let a truncated interval that happens to exclude zero — or a
        # NaN interval from an all-degenerate run — read as a positive result.
        ci_excludes_zero = (
            np.isfinite(diff_ci_lower)
            and np.isfinite(diff_ci_upper)
            and not (diff_ci_lower <= 0 <= diff_ci_upper)
        )
        significant = bool(
            ci_excludes_zero
            and degenerate_fraction <= _BOOTSTRAP_DEGENERATE_SIGNIFICANCE_LIMIT
        )
        metric = self.metric_name
        return {
            "test_name": self.name,
            # Resampled on the raw per-step series, not reporting bars: this
            # Sharpe is ~sqrt(steps_per_bar) below MetricReport.sharpe_ratio.
            f"{metric}_unit": "per_step",
            f"strategy_{metric}": float(strategy_metric),
            f"baseline_{metric}": float(baseline_metric),
            f"{metric}_difference": float(observed_diff),
            f"strategy_{metric}_ci_lower": strategy_ci_lower,
            f"strategy_{metric}_ci_upper": strategy_ci_upper,
            f"baseline_{metric}_ci_lower": baseline_ci_lower,
            f"baseline_{metric}_ci_upper": baseline_ci_upper,
            "difference_ci_lower": diff_ci_lower,
            "difference_ci_upper": diff_ci_upper,
            "p_value": float(p_value),
            "confidence_level": confidence_level,
            "n_bootstrap": n_requested,
            "n_bootstrap_valid": n_valid,
            "bootstrap_degenerate_fraction": float(degenerate_fraction),
            "paired": paired,
            "significant": significant,
        }

    def _validate_metrics(self, strategy_metric: float, baseline_metric: float) -> None:
        """Optional validation hook for subclasses."""


class PermutationTest(StatisticalTest, ABC):
    """Template for permutation-based tests."""

    @abstractmethod
    def compute_test_statistic(
        self,
        strategy_returns: np.ndarray,
        baseline_returns: np.ndarray,
    ) -> float:
        """Compute test statistic (e.g., difference in means)."""

    def run(
        self,
        strategy_returns: np.ndarray,
        baseline_returns: np.ndarray,
        n_permutations: int = 10000,
        seed: int | None = None,
        confidence_level: float = 0.95,
        paired: bool = False,
        **params,
    ) -> dict[str, Any]:
        """Run permutation test.

        With ``paired`` the null swaps strategy and baseline within each time
        step (a sign flip of their difference) instead of shuffling the pooled
        values, which would treat same-period series as independent.
        """
        rng = np.random.default_rng(seed)
        strategy_returns = np.asarray(strategy_returns, dtype=float)
        baseline_returns = np.asarray(baseline_returns, dtype=float)
        paired = paired and len(strategy_returns) == len(baseline_returns)

        observed_stat = self.compute_test_statistic(strategy_returns, baseline_returns)
        if (
            not np.isfinite(observed_stat)
            or len(strategy_returns) < 2
            or len(baseline_returns) < 2
        ):
            # No data means no verdict (a NaN statistic would otherwise give
            # the smallest possible p-value, #1339).
            return {
                "test_name": self.name,
                "observed_statistic": float(observed_stat),
                "p_value": float("nan"),
                "n_permutations": n_permutations,
                "paired": paired,
                "significant": False,
            }
        pooled = np.concatenate([strategy_returns, baseline_returns])
        n_strategy = len(strategy_returns)

        perm_stats = []
        for _ in range(n_permutations):
            if paired:
                swap = rng.random(n_strategy) < 0.5
                perm_strategy = np.where(swap, baseline_returns, strategy_returns)
                perm_baseline = np.where(swap, strategy_returns, baseline_returns)
            else:
                rng.shuffle(pooled)
                perm_strategy = pooled[:n_strategy]
                perm_baseline = pooled[n_strategy:]
            perm_stats.append(self.compute_test_statistic(perm_strategy, perm_baseline))

        perm_stats = np.array(perm_stats)
        # Tied return series put large atoms on the null distribution, and a
        # permuted statistic equal to the observed one in exact arithmetic
        # comes out an ulp smaller about half the time. Counting ties with a
        # relative tolerance (as scipy.stats.permutation_test does) keeps them
        # in the tail (#1830). The absolute part scales with the data, since
        # an observed statistic of ~0 carries round-off of the data's size.
        data_scale = float(np.max(np.abs(pooled))) if pooled.size else 0.0
        tie_tol = _PERMUTATION_TIE_RTOL * max(abs(float(observed_stat)), data_scale)
        # Count the observed arrangement as one of the permutations (Phipson &
        # Smyth 2010): a Monte Carlo p-value can never be exactly zero.
        n_extreme = int(np.sum(np.abs(perm_stats) >= np.abs(observed_stat) - tie_tol))
        p_value = (n_extreme + 1) / (n_permutations + 1)
        return {
            "test_name": self.name,
            "observed_statistic": float(observed_stat),
            "p_value": float(p_value),
            "n_permutations": n_permutations,
            "paired": paired,
            "significant": bool(p_value < _alpha(confidence_level)),
        }


TEST_REGISTRY: dict[str, type[StatisticalTest]] = {}


def register_test(test_class: type[StatisticalTest]) -> type[StatisticalTest]:
    """Decorator to register a StatisticalTest implementation.

    The name is derived from the class's ``name`` property.

    Example::

        @register_test
        class MyTest(StatisticalTest):
            @property
            def name(self) -> str:
                return "my_test"
    """
    instance = test_class()
    TEST_REGISTRY[instance.name] = test_class
    logger.debug("registered statistical test name={}", instance.name)
    return test_class


@register_test
class TTest(StatisticalTest):
    """Two-sample t-test for comparing mean returns."""

    @property
    def name(self) -> str:
        return "t_test"

    def run(
        self,
        strategy_returns: np.ndarray,
        baseline_returns: np.ndarray,
        confidence_level: float = 0.95,
        **params,
    ) -> dict[str, Any]:
        """Run a paired t-test, or Welch's t-test for unpaired samples."""
        paired = bool(params.get("paired")) and len(strategy_returns) == len(
            baseline_returns
        )
        if paired:
            t_stat, p_value = stats.ttest_rel(strategy_returns, baseline_returns)
            if np.isnan(p_value) and np.all(
                np.asarray(strategy_returns) == np.asarray(baseline_returns)
            ):
                # Identical series: zero differences, no evidence of a gap.
                t_stat, p_value = 0.0, 1.0
        else:
            t_stat, p_value = stats.ttest_ind(
                strategy_returns, baseline_returns, equal_var=False
            )
        return {
            "test_name": self.name,
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "paired": paired,
            "strategy_mean": float(np.mean(strategy_returns)),
            "baseline_mean": float(np.mean(baseline_returns)),
            "significant": bool(p_value < _alpha(confidence_level)),
        }


@register_test
class MannWhitneyTest(StatisticalTest):
    """Mann-Whitney U test for comparing distributions (non-parametric)."""

    @property
    def name(self) -> str:
        return "mann_whitney"

    def run(
        self,
        strategy_returns: np.ndarray,
        baseline_returns: np.ndarray,
        confidence_level: float = 0.95,
        **params,
    ) -> dict[str, Any]:
        """Run Mann-Whitney U, or the Wilcoxon signed-rank test when paired."""
        paired = bool(params.get("paired")) and len(strategy_returns) == len(
            baseline_returns
        )
        if paired:
            diff = np.asarray(strategy_returns, float) - np.asarray(
                baseline_returns, float
            )
            if np.all(diff == 0):
                statistic, p_value = 0.0, 1.0
            else:
                # Tick data has exact-zero differences on most steps (no price
                # move). zsplit keeps the full n(n+1)(2n+1)/24 null variance
                # for those ranks, so with ~88% zeros its p-values were far too
                # large: 0.3% size and 30% power in a 2000-step simulation.
                # Dropping zeros ("wilcox") gave 5.5% size and 88% power, and
                # beat "pratt" (6.5% size, 74% power), see #1832.
                statistic, p_value = stats.wilcoxon(
                    diff, zero_method="wilcox", alternative="two-sided"
                )
        else:
            statistic, p_value = stats.mannwhitneyu(
                strategy_returns,
                baseline_returns,
                alternative="two-sided",
            )
        return {
            # The registry key stays "mann_whitney"; name the test that ran.
            "test_name": "wilcoxon_signed_rank" if paired else self.name,
            "w_statistic" if paired else "u_statistic": float(statistic),
            "p_value": float(p_value),
            "paired": paired,
            "strategy_median": float(np.median(strategy_returns)),
            "baseline_median": float(np.median(baseline_returns)),
            "significant": bool(p_value < _alpha(confidence_level)),
        }


@register_test
class PermutationMeanTest(PermutationTest):
    """Permutation test for difference in means (distribution-free)."""

    @property
    def name(self) -> str:
        return "permutation_test"

    def compute_test_statistic(
        self,
        strategy_returns: np.ndarray,
        baseline_returns: np.ndarray,
    ) -> float:
        """Compute difference in means."""
        return np.mean(strategy_returns) - np.mean(baseline_returns)


@register_test
class SharpeBootstrapTest(BootstrapTest):
    """Bootstrap test for Sharpe ratio significance."""

    @property
    def name(self) -> str:
        return "sharpe_bootstrap"

    def compute_metric(self, returns: np.ndarray) -> float:
        """Compute Sharpe ratio."""
        return _sharpe_ratio(returns)

    def _validate_metrics(self, strategy_sharpe: float, baseline_sharpe: float) -> None:
        """Warn if Sharpe ratios are negative."""
        if strategy_sharpe < 0 and baseline_sharpe < 0:
            logger.warning(
                "Both Sharpe ratios are negative (strategy={:.6f}, baseline={:.6f}). "
                "Interpretation is problematic: higher volatility makes Sharpe less negative. "
                "Enable 'sortino_bootstrap' test for more robust comparison with negative returns.",
                strategy_sharpe,
                baseline_sharpe,
            )
        elif strategy_sharpe < 0:
            logger.warning(
                "Strategy Sharpe ratio is negative ({:.6f}). "
                "This indicates mean returns below risk-free rate. "
                "Enable 'sortino_bootstrap' test for more interpretable risk-adjusted metric.",
                strategy_sharpe,
            )


@register_test
class SortinoBootstrapTest(BootstrapTest):
    """Bootstrap test for Sortino ratio significance."""

    @property
    def name(self) -> str:
        return "sortino_bootstrap"

    def compute_metric(self, returns: np.ndarray) -> float:
        """Compute Sortino ratio."""
        return _sortino_ratio(returns)


def get_test(test_name: str) -> StatisticalTest | None:
    """Factory function to create test instances."""
    test_class = TEST_REGISTRY.get(test_name)
    if test_class:
        return test_class()
    return None


def list_available_tests() -> list[str]:
    """List all registered test names."""
    return list(TEST_REGISTRY.keys())


def run_statistical_tests(
    strategy_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    baseline_name: str,
    config: Any,
    paired: bool = False,
) -> dict[str, Any]:
    """Run configured statistical tests comparing strategy to one baseline.

    ``paired`` marks a baseline observed on the same time steps as the strategy.
    """
    results = {
        "baseline": baseline_name,
        "n_strategy_samples": len(strategy_returns),
        "n_baseline_samples": len(benchmark_returns),
    }

    for test_name in config.tests:
        test = get_test(test_name)
        if test is None:
            logger.warning(
                "Unknown test: {}. Available: {}",
                test_name,
                list(TEST_REGISTRY.keys()),
            )
            continue

        try:
            test_params = {
                "n_bootstrap": config.n_bootstrap_samples,
                "n_permutations": config.n_permutations,
                "confidence_level": config.confidence_level,
                "seed": getattr(config, "random_seed", None),
                "paired": paired,
            }
            results[test_name] = test.run(
                strategy_returns=strategy_returns,
                baseline_returns=benchmark_returns,
                **test_params,
            )
        except Exception as exc:
            logger.error(
                "Failed to run {} for {}: {}",
                test_name,
                baseline_name,
                exc,
            )
            results[test_name] = {"error": str(exc)}

    return results


def t_test_mean_returns(
    strategy_returns: np.ndarray,
    baseline_returns: np.ndarray,
) -> dict[str, float]:
    """Two-sample t-test for comparing mean returns."""
    return TTest().run(strategy_returns, baseline_returns)


def mann_whitney_test(
    strategy_returns: np.ndarray,
    baseline_returns: np.ndarray,
) -> dict[str, float]:
    """Mann-Whitney U test for comparing return distributions."""
    return MannWhitneyTest().run(strategy_returns, baseline_returns)


def permutation_test(
    strategy_returns: np.ndarray,
    baseline_returns: np.ndarray,
    n_permutations: int = 10000,
    seed: int | None = None,
) -> dict[str, float]:
    """Permutation test for comparing mean returns."""
    return PermutationMeanTest().run(
        strategy_returns,
        baseline_returns,
        n_permutations=n_permutations,
        seed=seed,
    )


def sharpe_ratio_bootstrap_test(
    strategy_returns: np.ndarray,
    baseline_returns: np.ndarray,
    n_bootstrap: int = 10000,
    confidence_level: float = 0.95,
    seed: int | None = None,
) -> dict[str, float]:
    """Bootstrap test for Sharpe ratio significance."""
    return SharpeBootstrapTest().run(
        strategy_returns,
        baseline_returns,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        seed=seed,
    )


def sortino_ratio_bootstrap_test(
    strategy_returns: np.ndarray,
    baseline_returns: np.ndarray,
    n_bootstrap: int = 10000,
    confidence_level: float = 0.95,
    seed: int | None = None,
) -> dict[str, float]:
    """Bootstrap test for Sortino ratio significance."""
    return SortinoBootstrapTest().run(
        strategy_returns,
        baseline_returns,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        seed=seed,
    )
