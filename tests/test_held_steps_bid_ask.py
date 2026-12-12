"""Held (throttled) steps make no trade under bid/ask execution (#1246)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from tradingenv.contracts import Cash

from trading_rl.envs.tradingenvxy_wrapper import TradingEnvXYFactory


def _flat_frame(n: int = 40) -> pd.DataFrame:
    idx = pd.date_range("2024-01-02 14:30", periods=n, freq="1s")
    mid = np.full(n, 100.0)
    return pd.DataFrame(
        {
            "close": mid,
            "bid_px_00": mid - 0.05,
            "ask_px_00": mid + 0.05,
            "feature_a": np.zeros(n),
        },
        index=idx,
    )


@pytest.mark.parametrize("execution_price", ["mid", "bid_ask"])
@pytest.mark.parametrize("weight", [1.0, -1.0])
def test_held_steps_keep_position_and_value(execution_price: str, weight: float):
    env = TradingEnvXYFactory().make(
        _flat_frame(),
        feature_columns=["feature_a"],
        price_column="close",
        fee=0.0005,
        execution_price=execution_price,
        action_every_n_steps=10,
        obs_clip=None,
    )
    gym = env.base_env._env
    inner = gym._env
    gym.reset()
    gym.step(np.array([weight], dtype=np.float32))
    qty0 = dict(inner.broker.holdings_quantity)
    nlv0 = inner.broker.net_liquidation_value()
    for _ in range(9):
        gym.step(np.array([weight], dtype=np.float32))
    for contract, q in inner.broker.holdings_quantity.items():
        if isinstance(contract, Cash):
            continue
        assert q == pytest.approx(qty0[contract], rel=1e-6)
    assert inner.broker.net_liquidation_value() == pytest.approx(nlv0, rel=1e-8)


@pytest.mark.parametrize("execution_price", ["mid", "bid_ask"])
def test_held_steps_book_no_float32_dust_trades_1384(execution_price: str):
    n = 60
    rng = np.random.default_rng(1)
    frame = _flat_frame(n)
    mid = 100.0 * np.cumprod(1 + rng.normal(0, 0.003, n))
    frame["close"] = mid
    frame["bid_px_00"] = mid - 0.05
    frame["ask_px_00"] = mid + 0.05
    env = TradingEnvXYFactory().make(
        frame,
        feature_columns=["feature_a"],
        price_column="close",
        fee=0.0005,
        execution_price=execution_price,
        action_every_n_steps=10,
        obs_clip=None,
    )
    gym = env.base_env._env
    inner = gym._env
    gym.reset()
    for step in range(30):
        gym.step(np.array([0.7], dtype=np.float32))
        if step % 10 != 0 and step > 0:
            assert inner.broker.track_record[-1].trades == []


def test_tiny_short_position_is_not_zeroed_at_huge_prices_1376():
    n = 12
    idx = pd.date_range("2024-01-02 14:30", periods=n, freq="1s")
    close = 1e21 * np.cumprod(np.full(n, 1.0015))
    frame = pd.DataFrame({"close": close, "feature_a": np.zeros(n)}, index=idx)
    env = TradingEnvXYFactory().make(
        frame, feature_columns=["feature_a"], price_column="close", obs_clip=None
    )
    gym = env.base_env._env
    inner = gym._env
    gym.reset()
    for _ in range(6):
        gym.step(np.array([-0.008], dtype=np.float32))
    qty = next(
        q for c, q in inner.broker.holdings_quantity.items() if not isinstance(c, Cash)
    )
    assert qty < 0.0
    # Short an asset that rose every bar: NLV must not have grown.
    assert inner.broker.net_liquidation_value() <= 10_000.0 * (1 + 1e-9)
