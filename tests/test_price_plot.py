"""Regression tests for the per-split close-price plot."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_rl.evaluation.plots import create_price_plot


def _minute_closes(n: int) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="min")
    return pd.DataFrame({"close": np.linspace(100.0, 110.0, n)}, index=idx)


@pytest.mark.parametrize("n", [9_999, 10_000, 12_345])
def test_downsampling_respects_cap_and_keeps_last_close(n: int) -> None:
    """Floor striding overshot the cap and dropped the final close (#1620)."""
    df = _minute_closes(n)
    plot = create_price_plot(df, max_points=5_000)

    assert plot is not None
    assert len(plot.data) <= 5_000 + 1
    assert plot.data["x"].iloc[-1] == df.index[-1]


def _x_tick_labels(plot) -> list[str]:
    fig = plot.draw()
    return [t.get_text() for t in fig.axes[0].get_xticklabels() if t.get_text()]


def test_multi_day_split_ticks_carry_the_date() -> None:
    """Clock-time-only labels printed every tick as "00:00:00" (#1614)."""
    idx = pd.date_range("2024-01-01", periods=30 * 24, freq="h")
    df = pd.DataFrame({"close": np.linspace(100.0, 110.0, len(idx))}, index=idx)

    labels = _x_tick_labels(create_price_plot(df))

    assert len(labels) >= 2
    assert len(set(labels)) == len(labels)


def test_intraday_split_keeps_clock_time_labels() -> None:
    labels = _x_tick_labels(create_price_plot(_minute_closes(120)))

    assert labels
    assert all(len(label) == len("00:00:00") for label in labels)


def test_thinned_step_axis_keeps_original_step_numbers() -> None:
    """The step axis showed positions in the thinned series (#1925)."""
    n = 12_000
    df = pd.DataFrame({"close": np.arange(n, dtype=float)})
    plot = create_price_plot(df, max_points=5_000)

    assert plot is not None
    assert plot.data["x"].iloc[-1] == n - 1
    np.testing.assert_array_equal(plot.data["x"].to_numpy(), plot.data["price"])
