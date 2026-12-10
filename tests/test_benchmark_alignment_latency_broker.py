"""Benchmark curves/series follow the agent's fill rows (#1206, #1211)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from trading_rl.envs.latency import latency_price_frame
from trading_rl.evaluation.plots import build_equity_plot_data
from trading_rl.evaluation.returns import ReturnKind, ReturnSeries


def _prices(n: int = 30) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="s")
    return pd.DataFrame(
        {"close": 100.0 * 1.01 ** np.arange(n) + np.arange(n) ** 2 * 0.01}, index=idx
    )


def test_latency_price_frame_shifts_rows_and_keeps_timestamps() -> None:
    df = _prices()
    cfg = SimpleNamespace(
        obs_latency_ticks=0,
        obs_latency_us=0.0,
        exec_latency_ticks=3,
        exec_latency_us=0.0,
    )
    out = latency_price_frame(df, cfg)
    assert len(out) == len(df) - 3
    assert out["close"].iloc[0] == df["close"].iloc[3]
    assert out.index.equals(df.index[:-3])


def test_latency_price_frame_is_identity_without_latency() -> None:
    df = _prices()
    assert latency_price_frame(df, SimpleNamespace()).equals(df)


def test_equity_benchmark_lags_one_step_for_broker_series() -> None:
    df = _prices()
    n = 10
    agent = ReturnSeries(np.zeros(n), ReturnKind.SIMPLE)

    def curve(broker: bool) -> np.ndarray:
        data = build_equity_plot_data(
            None, n, df_prices=df, actual_returns_list=[agent], broker_returns=broker
        )
        r = data["returns"]
        return r[r["Run"] == "Buy-and-Hold"]["Portfolio_Value"].to_numpy()

    plain, aligned = curve(False), curve(True)
    # The broker books the first price move one step later, so the aligned
    # curve starts flat and equals the plain curve shifted by one step.
    assert aligned[0] == pytest.approx(
        plain[0] / (1 + df["close"].pct_change().iloc[1])
    )
    np.testing.assert_allclose(aligned[1:], plain[:-1])


def test_create_equity_curve_plot_forwards_broker_returns(monkeypatch) -> None:
    """The plot wrapper must pass the broker lag flag through (#1245)."""
    import trading_rl.evaluation.plots as plots

    seen: dict[str, object] = {}
    real = plots.build_equity_plot_data

    def spy(*args, **kwargs):
        seen["broker_returns"] = kwargs.get("broker_returns")
        return real(*args, **kwargs)

    monkeypatch.setattr(plots, "build_equity_plot_data", spy)
    agent = ReturnSeries(np.zeros(10), ReturnKind.SIMPLE)
    plots.create_equity_curve_plot(
        None, 10, df_prices=_prices(), actual_returns_list=[agent], broker_returns=True
    )
    assert seen["broker_returns"] is True


def test_run_evaluation_equity_plot_uses_fill_rows_and_broker_lag(monkeypatch) -> None:
    """Training-time equity plots shift benchmarks like the metrics (#1245)."""
    import trading_rl.evaluation.evaluator as evaluator_module
    import trading_rl.utils as utils_module
    from trading_rl.trainers.base import _run_evaluation

    seen: dict[str, object] = {}

    class FakeEvaluator:
        def __init__(self, env_factory, policy, config):
            pass

        def evaluate_split(self, split, df, env):
            return SimpleNamespace(
                plots={},
                final_reward=0.0,
                last_positions=[],
                simple_returns=np.zeros(5),
                return_series=ReturnSeries(np.zeros(5), ReturnKind.SIMPLE),
            )

    def fake_plot(*args, **kwargs):
        seen.update(kwargs)
        return "equity"

    monkeypatch.setattr(evaluator_module, "StrategyEvaluator", FakeEvaluator)
    monkeypatch.setattr(utils_module, "create_equity_curve_plot", fake_plot)
    config = SimpleNamespace(
        env=SimpleNamespace(
            reward_type="log_return",
            backend="tradingenv",
            price_column="close",
            name="e",
            positions=[-1, 0, 1],
            mode="mft",
            trading_fees=0.0,
            borrow_interest_rate=0.0,
            initial_portfolio_value=1000.0,
            exec_latency_ticks=3,
        ),
        training=SimpleNamespace(
            max_plot_points=None, show_allocation_ma=False, allocation_ma_window=4
        ),
        evaluation=SimpleNamespace(eval_plots=("portfolio_value",)),
        benchmarks=None,
        data=SimpleNamespace(data_paths=None),
    )
    df = _prices()
    trainer = SimpleNamespace(actor="a", env="env", total_count=1, total_episodes=1)

    _run_evaluation(trainer, df, max_steps=5, config=config, eval_env="env")

    assert seen["broker_returns"] is True
    assert seen["df_prices"]["close"].iloc[0] == df["close"].iloc[3]
