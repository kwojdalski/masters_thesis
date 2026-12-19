from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._io import log_dataset_summary, require_positive_prices
from ._types import DEFAULT_SYNTHETIC_START_DATE


def generate_mean_reversion_pattern(
    output_dir: Path,
    output_file: str,
    logger: Any,
    *,
    n_samples: int = 500,
    mean_price: float = 50000.0,
    reversion_strength: float = 0.1,
    volatility: float = 0.05,
    shock_probability: float = 0.02,
    shock_magnitude: float = 0.15,
    start_date: str = DEFAULT_SYNTHETIC_START_DATE,
    freq: str = "h",
    seed: int | None = None,
    legacy_ohlc: bool = False,
) -> pd.DataFrame:
    """Generate synthetic OHLCV data with mean-reverting price dynamics.

    ``legacy_ohlc`` restores bars built around the close only, where the open
    (previous close) is clipped into the bar (#1309).
    """
    logger.info(
        "Generating mean reversion pattern -> samples={}, mean_price={}, reversion_strength={}",
        n_samples,
        mean_price,
        reversion_strength,
    )

    rng = np.random.default_rng(seed)
    dates = pd.date_range(
        start=pd.to_datetime(start_date), periods=n_samples, freq=freq
    )
    prices = np.zeros(n_samples)
    prices[0] = mean_price * (1 + rng.normal(0, 0.1))

    for i in range(1, n_samples):
        reversion = -reversion_strength * (prices[i - 1] - mean_price)
        shock = (
            rng.choice([-1, 1]) * shock_magnitude * mean_price
            if rng.random() < shock_probability
            else 0.0
        )
        noise = rng.normal(0, volatility * mean_price)
        prices[i] = max(prices[i - 1] + reversion + shock + noise, mean_price * 0.1)

    high_var = np.abs(rng.normal(0, volatility * mean_price * 0.3, n_samples))
    low_var = np.abs(rng.normal(0, volatility * mean_price * 0.3, n_samples))
    opens = np.roll(prices, 1)
    opens[0] = prices[0]
    opens = opens + rng.normal(0, 0.5 * volatility * mean_price, n_samples)
    if legacy_ohlc:
        highs = prices + high_var
        lows = prices - low_var
        opens = np.clip(opens, lows, highs)
        prices = np.clip(prices, lows, highs)
    else:
        # Wrap the range around both open and close so neither is clipped.
        highs = np.maximum(opens, prices) + high_var
        lows = np.minimum(opens, prices) - low_var

    base_volume = 1_000_000
    price_deviation = np.abs(prices - mean_price) / mean_price
    volumes = base_volume * (1 + 2 * price_deviation) + rng.normal(
        0, base_volume * 0.1, n_samples
    )
    volumes = np.maximum(volumes, base_volume * 0.1)

    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": prices, "volume": volumes},
        index=dates,
    )
    df = require_positive_prices(df, context="Mean reversion pattern")

    output_path = output_dir / output_file
    df.to_parquet(output_path)
    log_dataset_summary(
        df, output_path, context="Mean reversion pattern", logger=logger
    )
    mean_deviation = np.mean(np.abs(prices - mean_price))
    max_deviation = np.max(np.abs(prices - mean_price))
    logger.info(
        "Mean price target {}, actual {} (mean deviation {}, max deviation {})",
        mean_price,
        df["close"].mean(),
        mean_deviation,
        max_deviation,
    )
    logger.info(
        "Strategy hint -> accumulate below {}, distribute above {}",
        mean_price * 0.98,
        mean_price * 1.02,
    )
    return df
