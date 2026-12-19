from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._io import log_dataset_summary, require_positive_prices
from ._types import DEFAULT_SYNTHETIC_START_DATE


def generate_sine_wave_pattern(
    output_dir: Path,
    output_file: str,
    logger: Any,
    *,
    n_periods: int = 5,
    samples_per_period: int = 100,
    base_price: float = 50000.0,
    amplitude: float = 30.0,
    trend_slope: float = 0,
    volatility: float = 0.0,
    start_date: str = DEFAULT_SYNTHETIC_START_DATE,
    freq: str = "h",
    seed: int | None = None,
    legacy_ohlc: bool = False,
    legacy_smoothing: bool = False,
) -> pd.DataFrame:
    """Generate synthetic OHLCV data with sine wave pattern and optional upward trend.

    ``legacy_ohlc`` restores bars built around the close only, where the open
    (previous close) is clipped into the bar (#1309). ``legacy_smoothing`` restores
    the 5-bar moving average over close+noise, which shrinks the realized noise
    to ~1/sqrt(5) of ``volatility``, adds a lag-5 autocorrelation of -0.5 to the
    returns and delays the sine by two bars (#1377).
    """
    logger.info(
        "Generating sine wave pattern -> periods={}, samples_per_period={}, "
        "amplitude={}, trend_slope={}, freq={}",
        n_periods,
        samples_per_period,
        amplitude,
        trend_slope,
        freq,
    )

    if n_periods < 1 or samples_per_period < 1:
        raise ValueError(
            "n_periods and samples_per_period must be at least 1, got "
            f"{n_periods} and {samples_per_period}"
        )

    rng = np.random.default_rng(seed)
    total_samples = n_periods * samples_per_period
    # endpoint=False: otherwise the last sample lands on the end of the final
    # period and every period spans (N-1)/n_periods samples, not samples_per_period.
    t = np.linspace(0, 2 * np.pi * n_periods, total_samples, endpoint=False)
    dates = pd.date_range(start=start_date, periods=total_samples, freq=freq)

    trend = trend_slope * np.arange(total_samples)
    base_prices = base_price + trend + amplitude * np.sin(t)

    if volatility > 0:
        # Stochastic noise, not a deterministic harmonic: a fixed sin(2t) term
        # is perfectly correlated with the signal it's meant to perturb and
        # carries no actual randomness (see #484).
        noise = rng.normal(0.0, volatility * base_price, total_samples)
    else:
        noise = np.zeros_like(base_prices)
    close_prices = base_prices + noise

    if legacy_smoothing:
        close_prices = (
            pd.Series(close_prices)
            .rolling(window=5, min_periods=1, center=False)
            .mean()
            .to_numpy()
        )

    variation_scale = max(amplitude * 0.05, base_price * 0.002)
    high_ext = variation_scale * (0.5 + 0.3 * rng.uniform(-1, 1, total_samples))
    low_ext = variation_scale * (0.5 + 0.3 * rng.uniform(-1, 1, total_samples))

    opens = np.roll(close_prices, 1)
    opens[0] = close_prices[0]
    gap_amplitude = 0.1 * volatility * base_price
    if gap_amplitude > 0:
        opens = opens + rng.normal(0.0, gap_amplitude, total_samples)

    if legacy_ohlc:
        highs = close_prices + high_ext
        lows = close_prices - low_ext
        opens = np.clip(opens, lows, highs)
        close_prices = np.clip(close_prices, lows, highs)
    else:
        highs = np.maximum(opens, close_prices) + high_ext
        lows = np.minimum(opens, close_prices) - low_ext

    price_changes = np.abs(np.diff(close_prices, prepend=close_prices[0]))
    price_change_scale = np.max(price_changes) or 1.0
    base_volume = 1_000_000
    volumes = base_volume * (
        1.0
        + 0.5
        * (price_changes / price_change_scale)
        * (0.5 + 0.5 * np.sin(t + np.pi / 2))
    )
    volumes = np.maximum(volumes, base_volume * 0.1)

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
    df = require_positive_prices(df, context="Sine wave pattern")

    output_path = output_dir / output_file
    df.to_parquet(output_path)
    log_dataset_summary(df, output_path, context="Sine wave pattern", logger=logger)
    logger.info(
        "Sine wave trading cues -> buy ≈ {}, sell ≈ {}",
        base_price - amplitude,
        base_price + amplitude,
    )
    logger.trace("Close price std dev: {:.2f}", df["close"].std())
    return df


def generate_hft_sine_wave_lob(
    output_dir: Path,
    output_file: str,
    logger: Any,
    *,
    n_events: int = 20000,
    n_periods: int = 5,
    base_price: float = 270.0,
    amplitude: float = 5.0,
    spread: float = 0.12,
    level_spacing: float = 0.10,
    tick_size: float = 0.01,
    symbol: str = "AAPLUSD",
    start_datetime: str = "2026-02-25 14:30:00",
    session_duration_seconds: float = 23400.0,
    odd_lot_fraction: float = 0.08,
    seed: int = 42,
    price_noise_std: float = 0.01,
) -> pd.DataFrame:
    """Generate synthetic HFT LOB data matching the MBP-10 structure of real stock data."""
    logger.info(
        "Generating HFT sine wave LOB -> n_events={}, n_periods={}, "
        "base_price={}, amplitude={}, spread={}",
        n_events,
        n_periods,
        base_price,
        amplitude,
        spread,
    )

    if spread < tick_size:
        # A sub-tick spread cannot be quoted without locking the book.
        raise ValueError(
            f"HFT sine wave LOB: spread {spread} is below tick_size {tick_size}"
        )

    rng = np.random.default_rng(seed)
    lob_levels = 10
    half_spread = spread / 2.0

    t = np.linspace(0, 2 * np.pi * n_periods, n_events, endpoint=False)
    mid_prices = base_price + amplitude * np.sin(t)

    # Uniform spacing with small jitter keeps all time-of-day features non-constant
    # across splits — exponential gaps would cluster events inside a single hour.
    session_duration_ns = int(session_duration_seconds * 1e9)
    step_ns = session_duration_ns // n_events
    base_offsets = np.arange(n_events, dtype=np.int64) * step_ns
    max_jitter_ns = min(step_ns // 10, int(1e9))
    jitter = rng.integers(-max_jitter_ns, max_jitter_ns + 1, n_events, dtype=np.int64)
    offsets = np.clip(base_offsets + jitter, 0, session_duration_ns - 1)
    start_ns = pd.Timestamp(start_datetime, tz="UTC").value
    timestamps_ns = start_ns + offsets

    bid_px = np.empty((n_events, lob_levels))
    ask_px = np.empty((n_events, lob_levels))
    bid_sz = np.empty((n_events, lob_levels), dtype=np.uint32)
    ask_sz = np.empty((n_events, lob_levels), dtype=np.uint32)
    bid_ct = np.empty((n_events, lob_levels), dtype=np.uint32)
    ask_ct = np.empty((n_events, lob_levels), dtype=np.uint32)

    # Independent bid and ask noise crossed or locked the L0 book on a third
    # of events for a one-tick spread (#1914). One noise draw moves the whole
    # book; the per-level noise only widens it, and bids round down and asks
    # up, so bid_px_00 <= noisy mid - spread/2 and ask_px_00 >= noisy mid +
    # spread/2 are at least one tick apart.
    noisy_mid = mid_prices + rng.normal(0.0, price_noise_std, n_events)
    bid_ticks = np.empty((n_events, lob_levels), dtype=np.int64)
    ask_ticks = np.empty((n_events, lob_levels), dtype=np.int64)
    for lvl in range(lob_levels):
        offset = half_spread + lvl * level_spacing
        bid_widen = np.abs(rng.normal(0.0, price_noise_std, n_events))
        ask_widen = np.abs(rng.normal(0.0, price_noise_std, n_events))
        bid_ticks[:, lvl] = np.floor((noisy_mid - offset - bid_widen) / tick_size)
        ask_ticks[:, lvl] = np.ceil((noisy_mid + offset + ask_widen) / tick_size)
        if lvl:
            # Deeper levels must sit strictly outside the level above, even
            # when level_spacing is below a tick or the noise reorders them.
            bid_ticks[:, lvl] = np.minimum(bid_ticks[:, lvl], bid_ticks[:, lvl - 1] - 1)
            ask_ticks[:, lvl] = np.maximum(ask_ticks[:, lvl], ask_ticks[:, lvl - 1] + 1)
        bid_px[:, lvl] = bid_ticks[:, lvl] * tick_size
        ask_px[:, lvl] = ask_ticks[:, lvl] * tick_size

        base_sz = max(50, 300 - lvl * 25)
        bid_sz[:, lvl] = rng.integers(
            max(1, base_sz - 50), base_sz + 150, n_events, dtype=np.uint32
        )
        ask_sz[:, lvl] = rng.integers(
            max(1, base_sz - 50), base_sz + 150, n_events, dtype=np.uint32
        )
        bid_ct[:, lvl] = rng.integers(1, 5, n_events, dtype=np.uint32)
        ask_ct[:, lvl] = rng.integers(1, 5, n_events, dtype=np.uint32)

    # The OHLC generators reject impossible parameters via
    # require_positive_prices (#1700); the book needs the same guard, or a
    # negative bid reaches the log-return features as NaN (#1913). Every event
    # price is a book price, so checking the book covers them too.
    lowest_bid = float(bid_px.min())
    if not (np.isfinite(bid_px).all() and np.isfinite(ask_px).all()):
        raise ValueError("HFT sine wave LOB: parameters make the price inf/NaN")
    if lowest_bid <= 0:
        raise ValueError(
            "HFT sine wave LOB: parameters drive the price to or below zero"
            f" (min bid {lowest_bid:.6g}); lower the amplitude, spread,"
            " level_spacing or price_noise_std, or raise base_price"
        )

    # Action distribution matches real AAPL: A ~41%, C ~37%, T ~22%
    actions = rng.choice(
        np.array(["A", "C", "T"], dtype=object), size=n_events, p=[0.41, 0.37, 0.22]
    )
    is_trade = actions == "T"
    sides = rng.choice(np.array(["B", "A"], dtype=object), size=n_events)

    depths = (rng.geometric(p=0.6, size=n_events) - 1).astype(np.uint8)
    depths = np.clip(depths, 0, lob_levels - 1).astype(np.uint8)
    depths[is_trade] = 0

    is_bid_side = sides == "B"
    row_idx = np.arange(n_events)
    # A quote event sits on its own side of the book. For a trade, side is the
    # aggressor: a buyer pays the ask and a seller hits the bid.
    event_prices = np.where(
        is_bid_side ^ is_trade, bid_px[row_idx, depths], ask_px[row_idx, depths]
    )

    sizes = rng.integers(100, 1001, n_events, dtype=np.uint32)
    n_odd = int(is_trade.sum() * odd_lot_fraction)
    trade_indices = np.where(is_trade)[0]
    odd_indices = rng.choice(trade_indices, size=n_odd, replace=False)
    sizes[odd_indices] = rng.integers(1, 100, n_odd, dtype=np.uint32)
    volumes = np.where(is_trade, sizes.astype(np.float64), 0.0)

    sequences = (np.arange(1, n_events + 1) * 10).astype(np.uint32)
    ts_in_deltas = rng.integers(1_000, 500_001, n_events, dtype=np.int32)

    utc_index = pd.DatetimeIndex(timestamps_ns, tz="UTC")
    ts_event_naive = pd.DatetimeIndex(timestamps_ns)
    start_date_str = (
        pd.Timestamp(timestamps_ns[0], unit="ns", tz="UTC").date().isoformat()
    )

    data: dict[str, Any] = {
        "symbol": pd.array([symbol] * n_events, dtype="string"),
        "price": event_prices,
        "source": pd.array(["synthetic"] * n_events, dtype="string"),
        "venue": pd.array(["SYNTHETIC"] * n_events, dtype="string"),
        "volume": volumes,
        "ts_event": ts_event_naive,
        "rtype": np.full(n_events, 10, dtype=np.uint8),
        "publisher_id": np.full(n_events, 2, dtype=np.uint16),
        "instrument_id": np.zeros(n_events, dtype=np.uint32),
        "action": actions,
        "side": sides,
        "depth": depths,
        "size": sizes,
        "flags": np.full(n_events, 128, dtype=np.uint8),
        "ts_in_delta": ts_in_deltas,
        "sequence": sequences,
    }
    for lvl in range(lob_levels):
        tag = f"{lvl:02d}"
        data[f"bid_px_{tag}"] = bid_px[:, lvl]
        data[f"ask_px_{tag}"] = ask_px[:, lvl]
        data[f"bid_sz_{tag}"] = bid_sz[:, lvl]
        data[f"ask_sz_{tag}"] = ask_sz[:, lvl]
        data[f"bid_ct_{tag}"] = bid_ct[:, lvl]
        data[f"ask_ct_{tag}"] = ask_ct[:, lvl]
    data["_is_normalized"] = np.ones(n_events, dtype=bool)
    data["date"] = start_date_str

    df = pd.DataFrame(data, index=utc_index)
    output_path = output_dir / output_file
    df.to_parquet(output_path)
    log_dataset_summary(
        df, output_path, context="HFT sine wave LOB pattern", logger=logger
    )
    logger.info(
        "Mid-price range: {:.4f} - {:.4f} | action mix A/C/T: {}/{}/{}",
        mid_prices.min(),
        mid_prices.max(),
        (actions == "A").sum(),
        (actions == "C").sum(),
        is_trade.sum(),
    )
    return df
