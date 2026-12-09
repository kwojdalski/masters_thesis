"""Short windows must not be annualised: CAGR and Calmar."""

from __future__ import annotations

import numpy as np

from trading_rl.evaluation.metrics import build_metric_report
from trading_rl.evaluation.statistical_benchmarks import _performance_summary


def test_cagr_and_calmar_nan_on_five_daily_bars() -> None:
    r = np.array([0.02, 0.01, 0.03, -0.01, 0.02])
    rep = build_metric_report(r, None, np.ones(5), periods_per_year=252)
    assert rep.sample_too_short_to_annualize == 1.0
    assert np.isnan(rep.annualized_return_cagr)
    assert np.isnan(rep.calmar_ratio)
    assert rep.total_return > 0.0


def test_cagr_kept_on_long_window() -> None:
    r = np.full(252, 0.0004)
    rep = build_metric_report(r, None, np.ones(252), periods_per_year=252)
    assert np.isfinite(rep.annualized_return_cagr)


def test_performance_summary_cagr_gated() -> None:
    r = np.array([0.02, 0.01, 0.03, -0.01, 0.02])
    assert np.isnan(_performance_summary(r, 252)["annualized_return_cagr"])
    long_cagr = _performance_summary(np.full(252, 0.0004), 252)[
        "annualized_return_cagr"
    ]
    assert np.isfinite(long_cagr)
