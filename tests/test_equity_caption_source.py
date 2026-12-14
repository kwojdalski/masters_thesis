"""The equity-curve caption names where the plotted values actually come from (#1077)."""

from __future__ import annotations

import numpy as np

from trading_rl.evaluation.plots import build_equity_plot_data, plot_equity_curve
from trading_rl.evaluation.returns import ReturnKind, ReturnSeries


def test_equity_caption_names_actual_source() -> None:
    rets = np.full(10, 0.001)

    series = ReturnSeries(rets, ReturnKind.SIMPLE)
    data = build_equity_plot_data(
        None,
        10,
        actual_returns_list=[series],
        value_source="the environment's own portfolio value",
    )
    plot = plot_equity_curve(
        data["returns"], value_source=data["value_source"], n_obs=10
    )
    caption = plot.labels.caption
    assert "environment's own portfolio value" in caption
    assert "broker NLV" not in caption
    default = build_equity_plot_data(None, 10, actual_returns_list=[series])
    assert default["value_source"] == "broker NLV"


def test_random_policy_is_not_captioned_as_deterministic() -> None:
    # A RANDOM baseline was labelled as a greedy, noise-free policy (#1522).
    import torch

    from trading_rl.evaluation.evaluator import policy_plot_identity
    from trading_rl.evaluation.plots import build_rollout_plot_data

    identity = policy_plot_identity("RANDOM")
    assert policy_plot_identity("TD3") == {}

    series = ReturnSeries(np.full(10, 0.001), ReturnKind.SIMPLE)
    data = build_equity_plot_data(
        None,
        10,
        actual_returns_list=[series],
        policy_mode=identity["policy_mode"],
        policy_name=identity["policy_label"],
    )
    assert list(data["returns"]["Run"].unique()) == ["Random"]
    caption = plot_equity_curve(
        data["returns"], policy_mode=data["policy_mode"], n_obs=10
    ).labels.caption
    assert "Policy: random" in caption
    assert "Deterministic" not in caption

    rollout = {
        "next": {"reward": torch.zeros(10, 1)},
        "action": torch.zeros(10, 1),
    }
    rollout_data = build_rollout_plot_data(
        [rollout], 10, policy_name=identity["policy_label"]
    )
    assert set(rollout_data["rewards"]["Run"].astype(str)) == {"Random"}


def test_empty_strategy_series_adds_no_rows() -> None:
    """An empty series is skipped, not plotted as zero points beside benchmarks (#1618)."""
    import pandas as pd

    idx = pd.date_range("2024-01-01", periods=11, freq="h")
    df = pd.DataFrame({"close": np.linspace(100, 110, 11)}, index=idx)
    data = build_equity_plot_data(
        None,
        10,
        df_prices=df,
        actual_returns_list=[ReturnSeries(np.array([]), ReturnKind.SIMPLE)],
        broker_returns=True,
    )
    assert "Deterministic" not in set(data["returns"]["Run"].astype(str))


def test_skipped_benchmarks_keep_symbol_and_date_metadata() -> None:
    """A non-finite benchmark return drops the lines, not the provenance (#1617)."""
    import pandas as pd

    idx = pd.date_range("2024-01-01", periods=11, freq="h")
    df = pd.DataFrame({"close": np.linspace(100, 110, 11), "symbol": "AAPL"}, index=idx)
    df.iloc[7, 0] = np.nan
    series = ReturnSeries(np.full(10, 0.001), ReturnKind.SIMPLE)
    data = build_equity_plot_data(None, 10, df_prices=df, actual_returns_list=[series])

    assert list(data["returns"]["Run"].unique()) == ["Deterministic"]
    assert data["symbols"] == ["AAPL"]
    assert data["date_str"] == "2024-01-01 00:00:00 – 2024-01-01 10:00:00"
