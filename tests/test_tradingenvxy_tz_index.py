"""TradingEnvXYFactory must accept a tz-aware price index (#1622)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from trading_rl.envs.tradingenvxy_wrapper import TradingEnvXYFactory


def _frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    price = 100.0 + np.cumsum(rng.normal(0.0, 0.1, len(index)))
    return pd.DataFrame(
        {
            "close": price,
            "bid_px_00": price - 0.01,
            "ask_px_00": price + 0.01,
            "feature_a": rng.normal(size=len(index)),
        },
        index=index,
    )


@pytest.mark.parametrize("execution_price", ["mid", "bid_ask"])
def test_tz_aware_index_builds_like_naive_utc(execution_price: str) -> None:
    aware = pd.date_range("2024-01-02 14:30", periods=30, freq="1h", tz="UTC")
    df = _frame(aware)

    def rewards(frame: pd.DataFrame) -> np.ndarray:
        env = TradingEnvXYFactory().make(
            frame,
            feature_columns=["feature_a"],
            price_column="close",
            execution_price=execution_price,
        )
        env.set_seed(0)
        # The random rollout policy samples from the global torch RNG.
        torch.manual_seed(0)
        return env.rollout(3, break_when_any_done=False)["next", "reward"].numpy()

    np.testing.assert_allclose(rewards(df), rewards(df.tz_localize(None)))
