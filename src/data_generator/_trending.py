from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._io import log_dataset_summary, require_positive_prices
from ._types import DEFAULT_SYNTHETIC_START_DATE


def generate_trending_pattern(
    output_dir: Path,
    output_file: str,
    logger: Any,
    *,
    n_samples: int = 500,
    base_price: float = 50000.0,
    n_trends: int = 3,
    min_trend_length: int = 50,
    max_trend_length: int = 150,
    trend_strength_range: tuple[float, float] = (0.5, 2.0),
    volatility: float = 0.03,
    consolidation_prob: float = 0.2,
    start_date: str = DEFAULT_SYNTHETIC_START_DATE,
    freq: str = "h",
    seed: int | None = None,
    legacy_ohlc: bool = False,
) -> pd.DataFrame:
    """Generate synthetic OHLCV data with sustained trend and consolidation segments.

    ``legacy_ohlc`` restores bars built around the close only, where the open
    (previous close) is clipped into the bar (#1309).

    The last trend absorbs whatever remains of ``n_samples``, so it can exceed
    ``max_trend_length`` when ``n_trends * max_trend_length < n_samples - 1``
    (this includes the defaults). A warning is logged in that case; honouring
    the cap would need more than ``n_trends`` trends and change seeded data.
    Raises ``ValueError`` when ``n_trends * min_trend_length`` does not fit in
    ``n_samples - 1``.
    """
    if n_trends < 1 or min_trend_length < 1:
        raise ValueError("n_trends and min_trend_length must be >= 1")
    if min_trend_length > max_trend_length:
        raise ValueError(
            f"min_trend_length={min_trend_length} exceeds "
            f"max_trend_length={max_trend_length}"
        )
    if n_trends * min_trend_length > n_samples - 1:
        raise ValueError(
            f"n_trends={n_trends} x min_trend_length={min_trend_length} exceeds "
            f"n_samples - 1 = {n_samples - 1}; lower n_trends/min_trend_length "
            "or raise n_samples"
        )
    logger.info(
        "Generating trending pattern -> samples={}, base_price={}, n_trends={}",
        n_samples,
        base_price,
        n_trends,
    )

    if n_trends * max_trend_length < n_samples - 1:
        logger.warning(
            "n_trends={} x max_trend_length={} cannot cover n_samples={}: the last "
            "trend absorbs the remainder and exceeds max_trend_length",
            n_trends,
            max_trend_length,
            n_samples,
        )

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=pd.Timestamp(start_date), periods=n_samples, freq=freq)
    prices = np.zeros(n_samples)
    prices[0] = base_price

    remaining = n_samples - 1
    segments: list[dict] = []
    for i in range(n_trends):
        if i == n_trends - 1:
            length = remaining
        else:
            max_len = min(
                max_trend_length, remaining - (n_trends - i - 1) * min_trend_length
            )
            length = int(rng.integers(min_trend_length, max_len + 1))
        direction = rng.choice([-1, 1])
        strength = float(rng.uniform(*trend_strength_range)) * direction
        segments.append(
            {
                "length": length,
                "strength": strength,
                "is_consolidation": rng.random() < consolidation_prob and i > 0,
            }
        )
        remaining -= length
        if remaining <= 0:
            break

    current_idx = 1
    for seg in segments:
        end_idx = min(current_idx + seg["length"], n_samples)
        seg_len = end_idx - current_idx
        if seg["is_consolidation"]:
            # Multiplicative like the trend steps: an additive walk over a
            # few hundred steps can cross zero and crash the high/low scale
            # below with "scale < 0" (#1372).
            for j in range(seg_len):
                if current_idx + j >= n_samples:
                    break
                prices[current_idx + j] = prices[current_idx + j - 1] * np.exp(
                    rng.normal(0, volatility) + rng.normal(0, 0.1 * volatility)
                )
        else:
            # Geometric drift keeps the price positive and the trend
            # proportional to the level; the old absolute drift sent long
            # downtrends through zero into a flat floor.
            log_drift = seg["strength"] / 100
            for j in range(seg_len):
                if current_idx + j >= n_samples:
                    break
                prices[current_idx + j] = prices[current_idx + j - 1] * np.exp(
                    log_drift + rng.normal(0, volatility)
                )
        current_idx = end_idx
        if current_idx >= n_samples:
            break

    price_changes = np.abs(np.diff(prices, prepend=prices[0]))
    high_ext = 0.3 * price_changes + np.abs(
        rng.normal(0, volatility * prices * 0.2, n_samples)
    )
    low_ext = 0.3 * price_changes + np.abs(
        rng.normal(0, volatility * prices * 0.2, n_samples)
    )

    opens = np.roll(prices, 1)
    opens[0] = prices[0]
    opens = opens + rng.normal(0, 0.3 * volatility * prices, n_samples)
    if legacy_ohlc:
        highs = prices + high_ext
        lows = prices - low_ext
        opens = np.clip(opens, lows, highs)
        prices = np.clip(prices, lows, highs)
    else:
        highs = np.maximum(opens, prices) + high_ext
        lows = np.minimum(opens, prices) - low_ext

    base_volume = 1_000_000
    momentum = np.abs(np.diff(prices, prepend=prices[0]))
    volumes = base_volume * (
        1 + 3 * momentum / (np.mean(momentum) or 1.0)
    ) + rng.normal(0, base_volume * 0.15, n_samples)
    volumes = np.maximum(volumes, base_volume * 0.1)

    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": prices, "volume": volumes},
        index=dates,
    )
    df = require_positive_prices(df, context="Trending pattern")

    output_path = output_dir / output_file
    df.to_parquet(output_path)
    log_dataset_summary(df, output_path, context="Trending pattern", logger=logger)
    total_return = (prices[-1] / prices[0] - 1) * 100
    max_drawdown = np.min(prices / np.maximum.accumulate(prices) - 1) * 100
    logger.info(
        "Momentum stats -> total return {:.2f}%, max drawdown {:.2f}%",
        total_return,
        max_drawdown,
    )
    logger.info(
        "Trends identified: {} | Strategy hint -> ride momentum, manage reversals",
        len(segments),
    )
    return df
