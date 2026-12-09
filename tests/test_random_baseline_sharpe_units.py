"""Random-baseline Sharpe figures are labelled with the scale they are on (#1078)."""

from __future__ import annotations

import numpy as np

from trading_rl.evaluation.statistical_benchmarks import (
    summarize_random_baseline_trials,
)
from trading_rl.evaluation.statistical_test_registry import get_test

_FIVE_SECOND_PPY = 1_179_360


def _trials() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.normal(1e-5, 1e-3, 5000) for _ in range(10)]


def test_summary_reports_both_scales_and_names_them() -> None:
    out = summarize_random_baseline_trials(_trials(), _FIVE_SECOND_PPY)
    assert out["random_trials_sharpe_unit"] == "per_reporting_bar"
    assert np.isfinite(out["random_trials_sharpe_per_step_mean"])
    # Compounding k steps per bar scales a Sharpe by about sqrt(k), so the
    # per-bar figure is the larger magnitude on iid steps with a positive drift.
    assert abs(out["random_trials_sharpe_mean"]) > abs(
        out["random_trials_sharpe_per_step_mean"]
    )


def test_summary_per_step_matches_plain_sharpe() -> None:
    trials = _trials()
    out = summarize_random_baseline_trials(trials, _FIVE_SECOND_PPY)
    expected = np.mean([np.mean(t) / np.std(t, ddof=1) for t in trials])
    np.testing.assert_allclose(out["random_trials_sharpe_per_step_mean"], expected)


def test_bootstrap_result_declares_per_step_unit() -> None:
    rng = np.random.default_rng(1)
    res = get_test("sharpe_bootstrap").run(
        rng.normal(1e-4, 1e-3, 300),
        rng.normal(0.0, 1e-3, 300),
        n_bootstrap=50,
    )
    assert res["sharpe_unit"] == "per_step"
