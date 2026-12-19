from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._io import log_dataset_summary, require_positive_prices
from ._types import DEFAULT_SYNTHETIC_START_DATE


def generate_upward_drift_pattern(
    output_dir: Path,
    output_file: str,
    logger: Any,
    *,
    n_samples: int = 1000,
    base_price: float = 50000.0,
    drift_rate: float = 0.015,
    volatility: float = 0.0005,
    pullback_floor: float = 0.995,
    start_date: str = DEFAULT_SYNTHETIC_START_DATE,
    freq: str = "h",
    seed: int | None = None,
    legacy_ohlc: bool = False,
    legacy_smoothing: bool = False,
) -> pd.DataFrame:
    """Generate synthetic OHLCV data with strong upward drift and minimal volatility.

    ``legacy_ohlc`` restores bars built around the close only, where the open
    (previous close) is clipped to the low whenever drift exceeds the spread.
    ``legacy_smoothing`` restores the 5-bar moving average over the noisy
    close, which shrinks the realized noise and autocorrelates the returns
    (#1377).
    """
    logger.info(
        "Generating upward drift pattern -> samples={}, base_price={}, "
        "drift_rate={}, volatility={}",
        n_samples,
        base_price,
        drift_rate,
        volatility,
    )

    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    # The floor is a fraction of the running peak: above 1 every close is
    # lifted over the peak and the series turns into a monotone ramp (#1934).
    if not 0 < pullback_floor <= 1:
        raise ValueError(f"pullback_floor must be in (0, 1], got {pullback_floor}")

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=pd.Timestamp(start_date), periods=n_samples, freq=freq)
    steps = np.arange(n_samples)
    drift_curve = base_price * np.exp(drift_rate * steps)

    noise = rng.normal(0, volatility, n_samples)
    close_prices = drift_curve * (1 + noise)
    if legacy_smoothing:
        close_prices = (
            pd.Series(close_prices).rolling(window=5, min_periods=1).mean().to_numpy()
        )

    # Enforce shallow pullbacks relative to the close series' own running
    # peak. Comparing against the un-lagged drift_curve instead would clamp
    # away the rolling-mean's smoothing lag on every step regardless of
    # noise, deleting all volatility (see #483).
    floor = pullback_floor * np.maximum.accumulate(close_prices)
    close_prices = np.maximum(close_prices, floor)
    close_prices[0] = base_price

    spread_scale = max(volatility * 10, 0.001)
    if legacy_ohlc:
        highs = close_prices * (
            1 + spread_scale * (1 + 0.1 * rng.uniform(-1, 1, n_samples))
        )
        lows = close_prices * (
            1 - spread_scale * (1 + 0.1 * rng.uniform(-1, 1, n_samples))
        )

        opens = np.roll(close_prices, 1)
        opens[0] = close_prices[0]
        opens = opens + rng.normal(
            0, volatility * np.mean(close_prices) * 0.1, n_samples
        )
        opens = np.clip(opens, lows, highs)
        close_prices = np.clip(close_prices, lows, highs)
    else:
        # Open first, then wrap high/low around both open and close so the
        # open stays the previous close instead of being clipped to the low.
        opens = np.roll(close_prices, 1)
        opens[0] = close_prices[0]
        opens = opens + rng.normal(0, volatility * opens * 0.1)
        top = np.maximum(opens, close_prices)
        bottom = np.minimum(opens, close_prices)
        highs = top * (1 + spread_scale * (1 + 0.1 * rng.uniform(-1, 1, n_samples)))
        lows = bottom * (1 - spread_scale * (1 + 0.1 * rng.uniform(-1, 1, n_samples)))

    base_volume = 1_000_000
    volumes = (
        base_volume
        * (1 + 0.8 * (steps / max(steps[-1], 1)))
        * (1 + rng.normal(0, 0.05, n_samples))
    )
    volumes = np.maximum(volumes, base_volume * 0.5)

    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": close_prices,
            "volume": volumes,
        },
        index=dates,
    )
    df = require_positive_prices(df, context="Upward drift pattern")

    output_path = output_dir / output_file
    df.to_parquet(output_path)
    log_dataset_summary(df, output_path, context="Upward drift pattern", logger=logger)
    total_return = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
    logger.info(
        "Upward drift stats -> total return {}%, volatility {}",
        total_return,
        df["close"].pct_change().std(),
    )
    return df


def generate_random_walk_pattern(
    output_dir: Path,
    output_file: str,
    logger: Any,
    *,
    n_samples: int = 500,
    base_price: float = 50000.0,
    volatility: float = 0.001,
    start_date: str = DEFAULT_SYNTHETIC_START_DATE,
    freq: str = "h",
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate a genuine driftless random walk: cumulative i.i.d. log-returns.

    Unlike generate_upward_drift_pattern (a bounded trend with a pullback
    floor), this has no floor and no smoothing -- both would inject
    exploitable autocorrelation into what is meant to be a negative control
    with no predictable pattern (see #485).
    """
    logger.info(
        "Generating random walk pattern -> samples={}, base_price={}, volatility={}",
        n_samples,
        base_price,
        volatility,
    )

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=pd.Timestamp(start_date), periods=n_samples, freq=freq)
    log_returns = rng.normal(0, volatility, n_samples)
    log_returns[0] = 0.0
    close_prices = base_price * np.exp(np.cumsum(log_returns))

    spread_scale = max(volatility * 10, 0.001)
    highs = close_prices * (
        1 + spread_scale * (1 + 0.1 * rng.uniform(-1, 1, n_samples))
    )
    lows = close_prices * (1 - spread_scale * (1 + 0.1 * rng.uniform(-1, 1, n_samples)))

    opens = np.roll(close_prices, 1)
    opens[0] = close_prices[0]
    opens = np.clip(opens, lows, highs)
    close_prices = np.clip(close_prices, lows, highs)

    base_volume = 1_000_000
    volumes = base_volume * (1 + rng.normal(0, 0.05, n_samples))
    volumes = np.maximum(volumes, base_volume * 0.5)

    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": close_prices,
            "volume": volumes,
        },
        index=dates,
    )
    df = require_positive_prices(df, context="Random walk pattern")

    output_path = output_dir / output_file
    df.to_parquet(output_path)
    log_dataset_summary(df, output_path, context="Random walk pattern", logger=logger)
    logger.info(
        "Random walk stats -> total return {:.2f}%, return std {}",
        (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100,
        df["close"].pct_change().std(),
    )
    return df
