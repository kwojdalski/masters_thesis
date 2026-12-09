"""Broker round-off must not be counted as P&L (#855)."""

from __future__ import annotations

import numpy as np
import pytest

from trading_rl.evaluation.metrics import _drawdown_stats, build_metric_report

# One ulp of relative NLV error, the size seen in recorded rollouts.
_ULP = 2.2e-16


def _report(returns: np.ndarray):
    return build_metric_report(returns, None, None, periods_per_year=252)


def test_round_off_returns_are_neither_wins_nor_losses() -> None:
    returns = np.array([0.01, _ULP, -_ULP, 0.0, -0.005, _ULP, -_ULP, 0.0])

    report = _report(returns)

    assert report.win_rate == pytest.approx(1 / 8)
    assert report.lose_rate == pytest.approx(1 / 8)


def test_payoff_ratio_is_not_diluted_by_round_off() -> None:
    clean = np.array([0.01, 0.0, 0.0, 0.0, -0.005])
    noisy = np.array([0.01, _ULP, _ULP, _ULP, -0.005])

    assert _report(noisy).payoff_ratio == pytest.approx(_report(clean).payoff_ratio)


def test_nonzero_share_does_not_depend_on_how_often_the_policy_rebalances() -> None:
    """At zero fee every invested policy earns on exactly the steps that move."""
    rng = np.random.default_rng(0)
    price_returns = np.where(rng.random(5_000) < 0.12, 1e-5, 0.0)
    shares = []
    for noise_rate in (0.0, 0.1, 0.4):
        position = rng.choice([-1.0, 1.0], size=price_returns.size)
        noise = np.where(rng.random(price_returns.size) < noise_rate, _ULP, 0.0)
        report = _report(position * (price_returns + noise))
        shares.append(report.win_rate + report.lose_rate)

    assert shares == pytest.approx([np.mean(price_returns > 0)] * 3)


def test_small_real_returns_still_count() -> None:
    """A small position on a one-tick move is tiny but real."""
    report = _report(np.array([1e-10, -1e-10, 0.0, 0.0]))

    assert report.win_rate == pytest.approx(0.25)
    assert report.lose_rate == pytest.approx(0.25)


def test_drawdown_stats_ignore_round_off_below_the_peak() -> None:
    drawdowns = np.array([0.0, -_ULP, -_ULP, -0.02, -0.01, -_ULP, -_ULP])

    max_dd, avg_dd, duration, recovery = _drawdown_stats(drawdowns)

    assert max_dd == pytest.approx(-0.02)
    assert avg_dd == pytest.approx(-0.015)
    assert duration == 2
    assert recovery == 2
