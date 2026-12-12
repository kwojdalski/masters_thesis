"""feature_position is valued at the observed row, not the fill row (#1406)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from tradingenv.contracts import Cash

from trading_rl.envs.tradingenvxy_wrapper import TradingEnvXYFactory


def _frame(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-02 14:30", periods=n, freq="1s")
    close = 100.0 * np.cumprod(1 + rng.normal(0, 0.01, n))
    return pd.DataFrame({"close": close, "feature_a": np.zeros(n)}, index=idx)


def test_position_feature_uses_observed_price_under_latency():
    k = 3
    df = _frame()
    env = TradingEnvXYFactory().make(
        df,
        feature_columns=["feature_a"],
        price_column="close",
        include_position_feature=True,
        latency_ticks=k,
        obs_clip=None,
    )
    gym = env.base_env._env
    inner = gym._env
    gym.reset()
    obs = None
    for _ in range(5):
        obs, *_ = gym.step(np.array([0.5], dtype=np.float32))
    feature = inner.state.features[0]
    now = feature._now()
    holdings = inner.broker.holdings_quantity
    qty = next(q for c, q in holdings.items() if not isinstance(c, Cash))
    cash = next(q for c, q in holdings.items() if isinstance(c, Cash))
    p_obs = float(df["close"].loc[now])
    expected = qty * p_obs / (cash + qty * p_obs)
    vec = obs["CustomFeature"] if isinstance(obs, dict) else obs
    assert float(np.ravel(vec)[-1]) == pytest.approx(expected, rel=1e-4)
    # The leaked quantity would instead be the weight at the fill-row price.
    p_fill = float(df["close"].iloc[df.index.get_loc(now) + k])
    leaked = qty * p_fill / (cash + qty * p_fill)
    assert abs(expected - leaked) > 1e-4


def test_trade_log_reports_fill_time_under_latency_1410():
    from trading_rl.evaluation.returns import extract_trade_log

    k = 3
    df = _frame()
    env = TradingEnvXYFactory().make(
        df,
        feature_columns=["feature_a"],
        price_column="close",
        latency_ticks=k,
        obs_clip=None,
    )
    gym = env.base_env._env
    gym.reset()
    for w in (0.5, -0.5, 0.5, -0.5):
        gym.step(np.array([w], dtype=np.float32))
    log = extract_trade_log(env)
    assert log is not None and len(log) > 0
    assert (log["fill_time"] - log["time"] == pd.Timedelta(seconds=k)).all()
