"""Short windows must not be annualised: alpha, IR, tracking error."""

from __future__ import annotations

import numpy as np

from trading_rl.evaluation.metrics import build_metric_report


def test_relative_metrics_nan_on_short_paired_sample() -> None:
    rng = np.random.default_rng(0)
    n = 247
    s = rng.normal(2e-4, 1e-3, n)
    b = rng.normal(0.0, 1e-3, n)
    rep = build_metric_report(s, b, np.ones(n), periods_per_year=98_280)
    assert rep.sample_too_short_to_annualize == 1.0
    assert np.isnan(rep.alpha)
    assert np.isnan(rep.information_ratio)
    assert np.isnan(rep.tracking_error)
    assert np.isfinite(rep.beta)


def test_relative_metrics_finite_on_long_paired_sample() -> None:
    rng = np.random.default_rng(0)
    n = 600
    s = rng.normal(2e-4, 1e-2, n)
    b = rng.normal(0.0, 1e-2, n)
    rep = build_metric_report(s, b, np.ones(n), periods_per_year=252)
    assert np.isfinite(rep.alpha)
    assert np.isfinite(rep.information_ratio)
    assert np.isfinite(rep.tracking_error)
