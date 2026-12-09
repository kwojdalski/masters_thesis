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
