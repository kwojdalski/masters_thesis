"""Unit tests for trading_rl.evaluation.metrics."""

from __future__ import annotations

import numpy as np
import pytest

from trading_rl.evaluation.metrics import (
    _drawdown_series,
    _equity_curve,
    aggregate_to_reporting_frequency,
    build_metric_report,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PPY = 252  # periods per year for simple daily tests


def _report(returns, benchmark=None, ppy=PPY):
    return build_metric_report(
        strategy_simple_returns=np.asarray(returns, dtype=float),
        benchmark_simple_returns=np.asarray(benchmark, dtype=float)
        if benchmark is not None
        else None,
        actions=None,
        periods_per_year=ppy,
    )


# ---------------------------------------------------------------------------
# _equity_curve — must start from 1.0
# ---------------------------------------------------------------------------


class TestEquityCurve:
    def test_starts_at_one(self):
        curve = _equity_curve(np.array([0.01, -0.02, 0.03]))
        assert curve[0] == pytest.approx(1.0)

    def test_length_is_n_plus_one(self):
        r = np.array([0.01, 0.02, -0.01])
        assert len(_equity_curve(r)) == len(r) + 1

    def test_final_value_equals_compound_return(self):
        r = np.array([0.10, -0.05, 0.08])
        curve = _equity_curve(r)
        expected = (1.10) * (0.95) * (1.08)
        assert curve[-1] == pytest.approx(expected, rel=1e-10)

    def test_all_zeros_stays_flat(self):
        r = np.zeros(5)
        curve = _equity_curve(r)
        np.testing.assert_allclose(curve, 1.0)


# ---------------------------------------------------------------------------
# _drawdown_series — initial decline must be captured
# ---------------------------------------------------------------------------


class TestDrawdownSeries:
    def test_immediate_decline_is_captured(self):
        """First period decline from 1.0 must not be zero-masked."""
        r = np.array([-0.10, -0.05])
        equity = _equity_curve(r)
        dd = _drawdown_series(equity)
        # First drawdown (after period 1) should be -10 %
        assert dd[1] == pytest.approx(-0.10, rel=1e-6)

    def test_no_drawdown_all_ones(self):
        r = np.zeros(10)
        equity = _equity_curve(r)
        dd = _drawdown_series(equity)
        np.testing.assert_allclose(dd, 0.0, atol=1e-12)

    def test_recovery_resets_drawdown(self):
        r = np.array([-0.10, 0.20])  # -10 % then +20 % → above starting value
        equity = _equity_curve(r)
        dd = _drawdown_series(equity)
        assert dd[-1] == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# Total return
# ---------------------------------------------------------------------------


class TestTotalReturn:
    def test_zero_returns(self):
        r = [_report([0.0, 0.0, 0.0])["total_return"]]
        assert r[0] == pytest.approx(0.0, abs=1e-12)

    def test_single_positive_period(self):
        assert _report([0.05])["total_return"] == pytest.approx(0.05, rel=1e-9)

    def test_single_negative_period(self):
        assert _report([-0.05])["total_return"] == pytest.approx(-0.05, rel=1e-9)

    def test_compounding(self):
        # +10 % then -10 % → not zero
        r = _report([0.10, -0.10])["total_return"]
        assert r == pytest.approx((1.10 * 0.90) - 1.0, rel=1e-9)

    def test_consistent_with_equity_curve(self):
        returns = [0.01, -0.02, 0.03, -0.01, 0.02]
        report = _report(returns)
        equity_final = np.prod([1 + x for x in returns])
        assert report["total_return"] == pytest.approx(equity_final - 1.0, rel=1e-9)

    def test_subdaily_aggregation_keeps_final_partial_bar(self):
        """A return in the final partial reporting bar must not be discarded."""
        ppy = 252 * 390
        returns = np.zeros(19_999)
        returns[-1] = 0.01

        report = _report(returns, ppy=ppy)

        assert report["total_return"] == pytest.approx(0.01, rel=1e-12)
        assert report["n_bars"] == 51.0  # tail is not a ratio bar (#1318)


class TestAggregateToReportingFrequency:
    def test_drops_final_partial_chunk_from_ratio_sample(self):
        """#1318: every bar covers the same number of steps."""
        returns = np.zeros(151)
        returns[-1] = 0.01

        aggregated, ppy = aggregate_to_reporting_frequency(
            returns,
            periods_per_year=252 * 3,
        )

        assert ppy == 252
        assert len(aggregated) == 50
        assert np.all(aggregated == 0.0)

    def test_float32_input_matches_float64(self):
        """#1313: bars must not depend on the input dtype."""
        rng = np.random.default_rng(0)
        r64 = rng.normal(0, 1e-5, 20_000)
        a32, _ = aggregate_to_reporting_frequency(r64.astype(np.float32), 252 * 390)
        a64, _ = aggregate_to_reporting_frequency(
            r64.astype(np.float32).astype(float), 252 * 390
        )
        assert np.array_equal(a32, a64)


# ---------------------------------------------------------------------------
# CAGR
# ---------------------------------------------------------------------------


class TestCAGR:
    def test_flat_returns_cagr_is_zero(self):
        r = [0.0] * PPY
        assert _report(r)["annualized_return_cagr"] == pytest.approx(0.0, abs=1e-10)

    def test_one_full_year_cagr_equals_total_return(self):
        # Exactly PPY periods of constant return r_p → CAGR ≈ (1+r_p)^PPY - 1
        r_p = 0.001
        returns = [r_p] * PPY
        report = _report(returns)
        expected_total = (1 + r_p) ** PPY - 1
        assert report["total_return"] == pytest.approx(expected_total, rel=1e-6)
        # CAGR over exactly one year equals total return
        assert report["annualized_return_cagr"] == pytest.approx(
            expected_total, rel=1e-6
        )

    def test_cagr_annualizes_correctly_over_two_years(self):
        # Two years of 5 % annual growth: total_return ≈ 10.25 %, CAGR = 5 %
        r_per_period = (1.05) ** (1 / PPY) - 1
        returns = [r_per_period] * (2 * PPY)
        report = _report(returns)
        assert report["annualized_return_cagr"] == pytest.approx(0.05, rel=1e-4)

    def test_intraday_periods_skip_cagr_and_calmar(self):
        returns = [1e-6] * 1_000
        report = _report(returns, ppy=252 * 390)
        assert np.isnan(report["annualized_return_cagr"])
        assert np.isnan(report["calmar_ratio"])


# ---------------------------------------------------------------------------
# Max drawdown
# ---------------------------------------------------------------------------


class TestMaxDrawdown:
    def test_monotone_decline_equals_total_return(self):
        returns = [-0.01] * 10
        report = _report(returns)
        # max drawdown should approximately equal total return in a monotone decline
        total = report["total_return"]
        assert report["max_drawdown"] == pytest.approx(total, rel=1e-4)

    def test_immediate_decline_is_captured(self):
        """Regression: equity curve starting at (1+r[0]) caused drawdown[0]=0."""
        report = _report([-0.10])
        assert report["max_drawdown"] == pytest.approx(-0.10, rel=1e-6)

    def test_no_drawdown_for_rising_curve(self):
        returns = [0.01] * 20
        assert _report(returns)["max_drawdown"] == pytest.approx(0.0, abs=1e-10)

    def test_max_dd_negative_or_zero(self):
        returns = [0.01, -0.05, 0.02, -0.03, 0.04]
        assert _report(returns)["max_drawdown"] <= 0.0

    def test_max_dd_peak_to_trough(self):
        # +50 % then -40 % → drawdown from peak = -40 %
        report = _report([0.50, -0.40])
        assert report["max_drawdown"] == pytest.approx(-0.40, rel=1e-6)


# ---------------------------------------------------------------------------
# Sharpe ratio
# ---------------------------------------------------------------------------


class TestSharpeRatio:
    def test_zero_std_returns_extreme(self):
        # Constant returns → std ≈ 0 (floating-point noise), Sharpe blows up.
        # _safe_div only guards exact zero; near-zero sigma is not caught.
        returns = [0.001] * 100
        sr = _report(returns)["sharpe_ratio"]
        # Either NaN (exact zero sigma) or a very large finite number
        assert np.isnan(sr) or abs(sr) > 1e10

    def test_sign_positive_for_positive_excess_return(self):
        returns = [0.005] * 50 + [-0.001] * 50
        assert _report(returns)["sharpe_ratio"] > 0

    def test_sign_negative_for_negative_mean(self):
        # Varying negative returns → negative Sharpe
        rng = np.random.default_rng(5)
        returns = rng.normal(loc=-0.005, scale=0.01, size=100).tolist()
        assert _report(returns)["sharpe_ratio"] < 0

    def test_known_value(self):
        # Raw Sharpe = mean_excess / std; no frequency scaling
        rng = np.random.default_rng(42)
        r = rng.normal(loc=0.001, scale=0.01, size=500)
        mu = np.mean(r)
        sigma = np.std(r, ddof=1)
        expected = mu / sigma
        assert _report(r)["sharpe_ratio"] == pytest.approx(expected, rel=1e-6)


class TestBenchmarkRelativeMetrics:
    def test_subdaily_relative_metrics_require_paired_observations(self):
        strategy = np.full(100, np.nan)
        benchmark = np.full(100, np.nan)
        strategy[::2] = np.linspace(-0.01, 0.01, 50)
        benchmark[1::2] = np.linspace(0.02, -0.02, 50)

        report = build_metric_report(
            strategy_simple_returns=strategy,
            benchmark_simple_returns=benchmark,
            actions=None,
            periods_per_year=253,
        )

        assert np.isnan(report["beta"])
        assert np.isnan(report["alpha"])
        assert np.isnan(report["information_ratio"])
        assert np.isnan(report["tracking_error"])


# ---------------------------------------------------------------------------
# Sortino ratio
# ---------------------------------------------------------------------------


class TestSortinoRatio:
    def test_sortino_geq_sharpe_for_positive_skew(self):
        """With no downside returns Sortino is infinite (or NaN), otherwise >= Sharpe."""
        rng = np.random.default_rng(7)
        r = rng.normal(loc=0.002, scale=0.005, size=300)
        report = _report(r)
        sharpe = report["sharpe_ratio"]
        sortino = report["sortino_ratio"]
        if np.isfinite(sortino) and np.isfinite(sharpe):
            assert sortino >= sharpe

    def test_sign_matches_sharpe(self):
        rng = np.random.default_rng(99)
        r = rng.normal(loc=-0.001, scale=0.01, size=200)
        report = _report(r)
        sharpe = report["sharpe_ratio"]
        sortino = report["sortino_ratio"]
        if np.isfinite(sharpe) and np.isfinite(sortino):
            assert np.sign(sharpe) == np.sign(sortino)


# ---------------------------------------------------------------------------
# Win rate
# ---------------------------------------------------------------------------


class TestWinRate:
    def test_all_positive(self):
        assert _report([0.01] * 10)["win_rate"] == pytest.approx(1.0)

    def test_all_negative(self):
        assert _report([-0.01] * 10)["win_rate"] == pytest.approx(0.0)

    def test_half_half(self):
        returns = [0.01, -0.01] * 50
        assert _report(returns)["win_rate"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Profit factor
# ---------------------------------------------------------------------------


class TestProfitFactor:
    def test_all_wins_is_nan(self):
        # No losses → division by zero → NaN
        pf = _report([0.01] * 10)["profit_factor"]
        assert np.isnan(pf)

    def test_all_losses_is_zero(self):
        pf = _report([-0.01] * 10)["profit_factor"]
        assert pf == pytest.approx(0.0)

    def test_known_value(self):
        # 5 wins of 0.02 each, 5 losses of 0.01 each → PF = 0.10 / 0.05 = 2.0
        returns = [0.02] * 5 + [-0.01] * 5
        assert _report(returns)["profit_factor"] == pytest.approx(2.0, rel=1e-9)

    def test_above_one_means_profitable(self):
        returns = [0.03, -0.01, 0.02, -0.01, 0.04, -0.01]
        report = _report(returns)
        assert report["profit_factor"] > 1.0
        assert report["total_return"] > 0.0


# ---------------------------------------------------------------------------
# Beta / alpha / information ratio (benchmark metrics)
# ---------------------------------------------------------------------------


class TestBenchmarkMetrics:
    def test_beta_one_when_identical(self):
        rng = np.random.default_rng(0)
        b = rng.normal(0, 0.01, 200)
        report = _report(b, benchmark=b)
        assert report["beta"] == pytest.approx(1.0, abs=1e-9)

    def test_alpha_zero_when_identical(self):
        rng = np.random.default_rng(0)
        b = rng.normal(0, 0.01, 200)
        report = _report(b, benchmark=b)
        assert report["alpha"] == pytest.approx(0.0, abs=1e-9)

    def test_info_ratio_nan_when_no_benchmark(self):
        assert np.isnan(_report([0.01] * 10)["information_ratio"])

    def test_info_ratio_nan_when_identical(self):
        # When strategy == benchmark, active returns are all zero → std(active)=0
        # → _safe_div returns NaN (0/0 case)
        rng = np.random.default_rng(1)
        b = rng.normal(0, 0.01, 200)
        report = _report(b, benchmark=b)
        assert np.isnan(report["information_ratio"])

    def test_benchmark_metrics_align_after_filtering_non_finite_returns(self):
        strategy = [0.01, np.nan, 0.03]
        benchmark = [0.01, 0.02, 0.03]

        report = _report(strategy, benchmark=benchmark)

        assert report["beta"] == pytest.approx(1.0, abs=1e-12)
        # Two paired daily observations are too few to annualise (#1074).
        assert np.isnan(report["alpha"])
        assert np.isnan(report["tracking_error"])
        assert np.isnan(report["information_ratio"])


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_returns_all_nan(self):
        report = _report([])
        assert all(np.isnan(v) for v in report.to_dict().values())

    def test_single_return(self):
        report = _report([0.05])
        assert report["total_return"] == pytest.approx(0.05)
        assert report["max_drawdown"] == pytest.approx(0.0, abs=1e-10)

    def test_single_negative_return_max_dd(self):
        report = _report([-0.05])
        assert report["max_drawdown"] == pytest.approx(-0.05, rel=1e-6)

    def test_non_finite_returns_filtered(self):
        returns = [0.01, np.nan, 0.02, np.inf, -0.01]
        report = _report(returns)
        assert np.isfinite(report["total_return"])

    def test_flat_equity_curve_gives_nan_sharpe(self):
        # Constant tiny returns → annualised vol << 0.1% → Sharpe/Sortino must be NaN
        # to avoid the inflated-ratio bug (4000+) from near-zero sigma.
        tiny = 1e-7
        returns = [tiny] * 200
        report = _report(returns, ppy=98_280)
        assert np.isnan(report["sharpe_ratio"]), (
            "flat equity curve should produce NaN Sharpe"
        )
        assert np.isnan(report["sortino_ratio"]), (
            "flat equity curve should produce NaN Sortino"
        )
        # But total_return and max_drawdown should still be finite
        assert np.isfinite(report["total_return"])


class TestAlphaUsesPairedPeriodsPerYear:
    """When the paired strategy/benchmark series aggregates to a different
    ppy tier than the strategy-only series, alpha's risk-free deduction must
    use the paired tier's rf_per_period, not the outer-scope one."""

    def test_alpha_matches_paired_tier_risk_free_rate(self):
        rng = np.random.default_rng(1)
        orig_ppy = 98_280  # intraday raw-tick ppy
        # Long enough that the paired sample clears the minimum annualisation
        # window (#1074); otherwise alpha is NaN by design.
        n = 400_000
        strategy = rng.normal(0.0001, 0.001, n)
        # Benchmark is finite at only a sparse subset of rows, so the paired
        # mask yields far fewer points than the strategy-only mask and the
        # two series land on different rungs of the aggregation ladder.
        benchmark = np.full(n, np.nan)
        finite_idx = rng.choice(n, size=10_000, replace=False)
        benchmark[finite_idx] = rng.normal(0.00005, 0.001, 10_000)

        rf_annual = 0.05

        report = build_metric_report(
            strategy_simple_returns=strategy,
            benchmark_simple_returns=benchmark,
            actions=None,
            periods_per_year=orig_ppy,
            risk_free_rate_annual=rf_annual,
        )

        paired_mask = np.isfinite(strategy) & np.isfinite(benchmark)
        rs, ppy_paired = aggregate_to_reporting_frequency(
            strategy[paired_mask], orig_ppy
        )
        bs, _ = aggregate_to_reporting_frequency(benchmark[paired_mask], orig_ppy)
        n2 = min(rs.size, bs.size)
        rs, bs = rs[:n2], bs[:n2]
        cov = np.cov(rs, bs, ddof=1)
        beta = cov[0, 1] / cov[1, 1]
        rf_paired = rf_annual / ppy_paired
        expected_alpha = (
            np.mean(rs) - rf_paired - beta * (np.mean(bs) - rf_paired)
        ) * ppy_paired

        # Sanity check the two ppy tiers actually diverge in this scenario,
        # otherwise the test would pass regardless of which rf is used.
        _, ppy_outer = aggregate_to_reporting_frequency(strategy, orig_ppy)
        assert ppy_outer != ppy_paired

        assert report["alpha"] == pytest.approx(expected_alpha, rel=1e-9)


def test_hourly_series_reports_cagr_and_calmar() -> None:
    # 1h bars aggregate to 273 bars/year (6.5 steps per day rounded to 6); a
    # strict ppy <= 252 gate made CAGR and Calmar NaN for every hourly series.
    from trading_rl.evaluation.metrics import build_metric_report

    rng = np.random.default_rng(0)
    r = rng.normal(2e-4, 2e-3, 3276)
    report = build_metric_report(r, None, None, periods_per_year=1638)
    assert report.periods_per_year_used == 273
    assert np.isfinite(report.annualized_return_cagr)
    assert np.isfinite(report.calmar_ratio)


def test_sharpe_meta_does_not_claim_window_length_comparability():
    """Per-bar Sharpe depends on the window-derived bar size (#1207)."""
    from trading_rl.evaluation.metric_meta import METRIC_META

    metas = METRIC_META.values() if isinstance(METRIC_META, dict) else METRIC_META
    desc = next(m.description for m in metas if m.key == "sharpe_ratio")
    assert "comparable across evaluation windows" not in desc
    assert "same bar size" in desc


def test_strided_index_keeps_terminal_step():
    """#1363: a thinned series must end at the terminal observation."""
    from trading_rl.evaluation.plots import _strided_index

    idx = _strided_index(969_218, 19)
    assert idx[-1] == 969_217 and idx[0] == 0
    assert np.array_equal(_strided_index(10, 1), np.arange(10))
    assert len(_strided_index(0, 3)) == 0


def test_info_ratio_nan_when_tracking_error_is_roundoff():
    # Benchmark replica up to float noise: IR must not be noise/noise (#1455).
    rng = np.random.default_rng(2)
    b = rng.normal(0, 0.01, 600)
    s = b + rng.normal(0, 1e-15, 600)
    assert np.isnan(_report(s, benchmark=b)["information_ratio"])


def test_omega_ignores_roundoff_losses():
    # Real gains plus +-1e-16 noise and no real loss: omega is undefined,
    # matching profit_factor, not ~1e12 (#1456).
    r = np.zeros(300)
    r[::10] = 0.01
    r[5::10] = 1e-16
    r[7::10] = -1e-16
    report = _report(r)
    assert np.isnan(report["profit_factor"])
    assert np.isnan(report["omega_ratio"])


def test_shape_metrics_nan_on_flat_noise_series():
    # Round-off-only returns: Sharpe is NaN, so skew/kurtosis/tail ratio must be too (#1457).
    rng = np.random.default_rng(3)
    report = _report(rng.normal(0, 1e-16, 400))
    assert np.isnan(report["sharpe_ratio"])
    for key in ("return_skewness", "return_kurtosis", "tail_ratio"):
        assert np.isnan(report[key])


def test_cagr_matches_between_report_and_comparison_summary():
    # Hourly steps with a partial final bar: both CAGRs must use step-level
    # growth over the step-level horizon (#1458).
    from trading_rl.evaluation.statistical_benchmarks import _performance_summary

    rng = np.random.default_rng(4)
    r = rng.normal(0.0002, 0.003, 1638 * 2 + 5)
    ppy = 1638
    report = _report(r, ppy=ppy)
    summary = _performance_summary(r, ppy)
    assert report["annualized_return_cagr"] == pytest.approx(
        summary["annualized_return_cagr"], rel=1e-9
    )
    expected = (1 + report["total_return"]) ** (ppy / r.size) - 1
    assert report["annualized_return_cagr"] == pytest.approx(expected, rel=1e-9)
