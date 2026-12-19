"""Benchmark return construction for statistical testing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from trading_rl.constants import BenchmarkName, EnvBackend, RewardType
from trading_rl.evaluation.metrics import (
    _MIN_ANNUALIZATION_YEARS,
    _RETURN_EPS,
    _annualized_return_from_equity,
    _drawdown_series,
    _equity_curve,
    _should_compute_annualized_growth,
    aggregate_to_reporting_frequency,
    sharpe_raw,
    sortino_raw,
)
from trading_rl.evaluation.returns import (
    ReturnSeries,
    RewardSeries,
    _find_broker,
    extract_tradingenv_return_series,
)
from trading_rl.signals import sigint_as_keyboard_interrupt

# Exchange calendar used to find session breaks; the US equity datasets trade
# on Nasdaq, and 24/7 data has no break for the zone to move.
_EXCHANGE_TZ = "America/New_York"


def compute_buy_and_hold_returns(prices: pd.Series, max_steps: int) -> np.ndarray:
    """Compute buy-and-hold returns from price series."""
    if len(prices) < 2:
        raise ValueError("Price series must have at least 2 values")
    if max_steps <= 0:
        return np.array([], dtype=float)
    # Difference in float64: streaming train splits arrive as float32 memmap
    # frames, and a float32 pct_change carries ~1e-8 error that the paired
    # tests would read as systematic return differences (#1835).
    price_window = prices.iloc[: max_steps + 1].astype(np.float64)
    return price_window.pct_change().iloc[1:].to_numpy(dtype=float)


def compute_short_and_hold_returns(
    prices: pd.Series, max_steps: int, *, static_shares: bool = False
) -> np.ndarray:
    """Compute short-and-hold returns.

    Args:
        prices: Price series the agent trades.
        max_steps: Number of returns to produce.
        static_shares: If False, the short is a constant -1 exposure,
            rebalanced every step (tradingenv, gym_anytrading). If True, it is
            the share count opened at step 0 and never traded again, as
            gym_trading_env holds a position (#1850): the value is
            ``2 - p_t / p_0`` of the start and its exposure drifts with price.

    Returns:
        Per-step simple returns. With ``static_shares`` a ruinous move books
        -100% and every later step 0, as the backend ends the episode at ruin.
    """
    if not static_shares:
        return -compute_buy_and_hold_returns(prices, max_steps)
    if len(prices) < 2:
        raise ValueError("Price series must have at least 2 values")
    if max_steps <= 0:
        return np.array([], dtype=float)
    window = prices.iloc[: max_steps + 1].to_numpy(dtype=np.float64)
    value = np.maximum(2.0 - window / window[0], 0.0)
    previous = value[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.where(previous > 0.0, value[1:] / previous - 1.0, 0.0)
    return returns


def _normalize_execution_weights(weights: np.ndarray) -> np.ndarray:
    """Normalize execution weights to sum to 1 with robust fallbacks.

    The divisor is the total weight over the *whole* window.  For TWAP the
    weights are constant, so this is just the window length -- known in
    advance.  For VWAP they are realised traded volume, so the divisor is the
    window's total volume, which is not observable until the window ends.  See
    :func:`compute_vwap_returns` for why that is deliberate.
    """
    w = np.asarray(weights, dtype=float)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    w = np.clip(w, a_min=0.0, a_max=None)
    total = float(np.sum(w))
    if total <= 0.0:
        logger.warning(
            "VWAP execution weights sum to zero over the window; falling back "
            "to equal-weighted (TWAP-like) exposure."
        )
        return np.full_like(w, 1.0 / max(len(w), 1), dtype=float)
    return w / total


def _execution_schedule_exposure(weights: np.ndarray) -> np.ndarray:
    """Position held during each step while the schedule fills from 0 towards 1.

    Lagged by one step: a fill at step ``t`` earns from step ``t + 1``.
    """
    if len(weights) == 0:
        return np.array([], dtype=float)
    filled = np.clip(np.cumsum(_normalize_execution_weights(weights)), 0.0, 1.0)
    return np.concatenate(([0.0], filled[:-1]))


def _twap_time_weights(
    index: pd.Index | None, n_steps: int, exchange_tz: str = _EXCHANGE_TZ
) -> np.ndarray | None:
    """Elapsed-time TWAP weights for an irregular ``DatetimeIndex``, else ``None``.

    Weight ``k`` is the clock time between rows ``k`` and ``k + 1``, so the
    cumulative exposure at row ``t`` is ``(T_t - T_0) / (T_n - T_0)``: uniform
    in time rather than in rows. Event-time LOB data (one row per book event)
    clusters rows at the open and close, and equal row weights would turn TWAP
    into an activity-weighted schedule (#1675).

    Only open-market time counts: a gap that crosses a calendar day (overnight,
    weekend, holiday, or the boundary between pooled sessions) gets the median
    intra-day gap instead of its clock length. Otherwise session-hour and
    business-day bars, which are regular in trading time, would build about a
    fifth of the position in one closed-market row (#1761). The calendar day
    is taken in ``exchange_tz`` (a naive index is read as UTC, as the loaders
    store it): on the UTC date, US extended-hours bars in winter end at 00:00
    UTC, so the real overnight gap fell inside one UTC date and kept its full
    clock weight while a normal one-hour step was treated as the day break
    (#1824).

    ``None`` means "use equal row weights". That is returned for anything that
    is not a usable irregular time grid -- no ``DatetimeIndex``, NaT, too few
    rows, zero total span, or a grid that is regular in trading time (daily
    bars, regular session bars) -- so regular bar data keeps the exact
    equal-weight computation it always had.
    """
    if n_steps <= 0 or not isinstance(index, pd.DatetimeIndex):
        return None
    window = index[: n_steps + 1]
    if len(window) != n_steps + 1 or window.hasnans:
        return None
    # Out-of-order timestamps (e.g. pooled sessions) contribute no time
    # rather than negative exposure.
    gaps = np.clip(np.diff(window.asi8).astype(float), 0.0, None)
    local = window if window.tz is not None else window.tz_localize("UTC")
    day = local.tz_convert(exchange_tz).normalize().asi8
    crosses_day = day[1:] != day[:-1]
    if crosses_day.any():
        intra = gaps[~crosses_day]
        # Daily bars have no intra-day gap: every row is one trading period.
        if intra.size == 0:
            return None
        gaps = np.where(crosses_day, float(np.median(intra)), gaps)
    if float(gaps.sum()) <= 0.0 or np.all(gaps == gaps[0]):
        return None
    return gaps


def compute_twap_positions(max_steps: int, index: pd.Index | None = None) -> np.ndarray:
    """Per-step position behind :func:`compute_twap_returns`.

    Args:
        max_steps: Number of return steps.
        index: Index of the price series. An irregular ``DatetimeIndex``
            switches to elapsed-time weights; see :func:`_twap_time_weights`.
    """
    n = max(max_steps, 0)
    weights = _twap_time_weights(index, n)
    if weights is None:
        weights = np.ones(n, dtype=float)
    return _execution_schedule_exposure(weights)


def compute_vwap_positions(volumes: pd.Series, max_steps: int) -> np.ndarray:
    """Per-step position behind :func:`compute_vwap_returns`."""
    weights = pd.Series(volumes).fillna(0.0).to_numpy(dtype=float)
    return _execution_schedule_exposure(weights[: max(max_steps, 0)])


def _execution_schedule_returns(
    prices: pd.Series,
    max_steps: int,
    weights: np.ndarray,
    direction: float = 1.0,
) -> np.ndarray:
    """Compute execution benchmark returns from progressive position buildup."""
    if len(prices) < 2:
        raise ValueError("Price series must have at least 2 values")

    # float64 for the same reason as compute_buy_and_hold_returns (#1835).
    price_window = prices.iloc[: max_steps + 1].astype(np.float64)
    simple_asset_returns = price_window.pct_change().iloc[1:].to_numpy(dtype=float)
    n = len(simple_asset_returns)
    if n == 0:
        return np.array([], dtype=float)

    exposure = _execution_schedule_exposure(np.asarray(weights, dtype=float)[:n])
    return direction * exposure * simple_asset_returns


def compute_twap_returns(prices: pd.Series, max_steps: int) -> np.ndarray:
    """Compute TWAP benchmark returns via equal-time execution schedule.

    On a regular grid (or without a time index) each row adds the same
    exposure. On an irregular ``DatetimeIndex`` exposure grows with elapsed
    clock time instead; see :func:`_twap_time_weights`.
    """
    if max_steps <= 0:
        return np.array([], dtype=float)
    n_returns = min(max_steps, max(len(prices) - 1, 0))
    weights = _twap_time_weights(prices.index, n_returns)
    if weights is None:
        weights = np.ones(max_steps, dtype=float)
    return _execution_schedule_returns(prices, max_steps, weights)


def compute_vwap_returns(
    prices: pd.Series,
    volumes: pd.Series,
    max_steps: int,
) -> np.ndarray:
    """Compute VWAP benchmark returns via volume-weighted execution schedule.

    EX-POST REFERENCE, NOT AN IMPLEMENTABLE STRATEGY.  Exposure at step ``t``
    is ``cumsum(volume[:t]) / sum(volume[:n])``, and the divisor is the total
    volume realised over the whole window -- volume that has not traded yet at
    step ``t``.  The schedule therefore front- or back-loads according to how
    volume happens to fall later in the window, which no participant could
    reproduce in real time.

    This matches the transaction-cost-analysis convention, where VWAP is a
    retrospective reference price ("did the execution beat the day's VWAP?")
    rather than a tradable rule.  It is kept deliberately: a causal volume
    weighting is not constructible from the evaluation window alone, because
    any estimate of "fraction of window volume completed by ``t``" built from
    data up to ``t`` reduces to ``t/n`` -- i.e. to TWAP.  Weighting by volume
    requires a volume profile estimated ex ante from other data.

    Consequence for comparisons: rows computed here are not comparable to
    agent or buy-and-hold rows on an implementability basis.  Use
    :func:`compute_twap_returns` for the causal execution baseline.  Callers
    surface this via the ``schedule`` benchmark metadata; see #526.
    """
    if len(volumes) < 1:
        raise ValueError("Volume series must have at least 1 value")
    if max_steps <= 0:
        return np.array([], dtype=float)
    weights = pd.Series(volumes).fillna(0.0).to_numpy()[:max_steps]
    return _execution_schedule_returns(prices, max_steps, weights)


def resolve_vwap_volume_series(
    market_data: pd.DataFrame | None,
) -> tuple[pd.Series | None, str | None]:
    """Resolve volume input for VWAP with explicit provenance.

    Order: per-bar ``trade_volume`` → action+size T-events (true traded
    volume) → other volume columns → top-of-book size proxy. Raw MBP-10 rows
    without trade information skip the other volume columns, whose ``volume``
    is the size of every book event, not traded volume (#1375).
    """
    if market_data is None or market_data.empty:
        return None, None

    # Downsampled bars (scripts/downsample_to_1s.py) carry the summed traded
    # volume in ``trade_volume`` but copy action/size from the bar's last trade
    # only, so the action/size branch below would weight by one print (#1486).
    if "trade_volume" in market_data.columns:
        return market_data["trade_volume"], "trade_volume"

    # Preferred: filter to trade events only using the MBO action column.
    # 'volume' in the raw MBP-10 data equals 'size' for every event type, so
    # using it unfiltered would weight add/cancel events equally with trades.
    if "action" in market_data.columns and "size" in market_data.columns:
        trade_mask = market_data["action"].astype(str) == "T"
        trade_volume = market_data["size"].where(trade_mask, other=0.0).astype(float)
        return trade_volume, "size[action=='T'] (traded volume)"

    # Per-event MBP-10 rows (book levels plus a per-event 'size') without trade
    # information, e.g. a memmap built before trade_volume was stored (#1375).
    # Their 'volume' is the size of every add/cancel event, so it would pass for
    # traded volume while weighting quotes. The top-of-book proxy below is no
    # better a schedule, but it is labeled as a proxy and warned about.
    raw_event_rows = "size" in market_data.columns and any(
        str(col).startswith("bid_px_") for col in market_data.columns
    )
    if raw_event_rows:
        logger.warning(
            "VWAP volume: MBP-10 rows carry no trade information (no action or "
            "trade_volume column); not using per-event 'volume', which counts "
            "add/cancel events"
        )
    else:
        # 'volume' here means a pre-aggregated bar-level volume (e.g. OHLCV
        # data), not the raw per-event size field of MBP-10 LOB data.
        direct_candidates = ["volume", "last_size", "qty"]
        for col in direct_candidates:
            if col in market_data.columns:
                return market_data[col], col

    if {"bid_sz_00", "ask_sz_00"}.issubset(market_data.columns):
        proxy_volume = market_data["bid_sz_00"].fillna(0.0) + market_data[
            "ask_sz_00"
        ].fillna(0.0)
        return proxy_volume, "bid_sz_00+ask_sz_00 (top-of-book size proxy)"

    return None, None


def _max_drawdown(simple_returns: np.ndarray) -> float:
    """Compute max drawdown from simple returns."""
    if simple_returns.size == 0:
        return np.nan
    return float(np.min(_drawdown_series(_equity_curve(simple_returns))))


def _performance_summary(
    simple_returns: np.ndarray | ReturnSeries,
    periods_per_year: int,
    risk_free_rate_annual: float = 0.0,
) -> dict[str, float]:
    """Compute compact benchmark performance summary metrics."""
    if isinstance(simple_returns, ReturnSeries):
        simple_returns = simple_returns.to_simple().values
    r = np.asarray(simple_returns, dtype=float)
    r = r[np.isfinite(r)]
    # Drawdown is a path property: compounding into reporting bars hides every
    # intra-bar peak-to-trough excursion, so it is measured on the raw steps,
    # matching build_metric_report. Only the risk ratios below use the
    # aggregated bars. total_return is unaffected either way -- compounding is
    # associative -- which is what made the divergence easy to miss (#812).
    r_steps = r
    orig_ppy = periods_per_year
    r, periods_per_year = aggregate_to_reporting_frequency(r, periods_per_year)
    _can_annualize = periods_per_year > 0
    if r.size == 0:
        return {
            "total_return": np.nan,
            "annualized_return_cagr": np.nan,
            "annualized_volatility": np.nan,
            "sharpe_ratio": np.nan,
            "sortino_ratio": np.nan,
            "max_drawdown": np.nan,
        }

    rf_per_period = risk_free_rate_annual / max(periods_per_year, 1)
    excess_returns = r - rf_per_period
    mu_excess = float(np.mean(excess_returns))
    sigma = float(np.std(r, ddof=1)) if r.size > 1 else 0.0

    _MIN_ANNUAL_VOL = 1e-3
    if _can_annualize:
        annualized_vol = sigma * np.sqrt(periods_per_year)
        if annualized_vol >= _MIN_ANNUAL_VOL:
            downside = np.minimum(excess_returns, 0.0)
            # Broker round-off "losses" (~1e-16) are not downside (see metrics).
            downside[downside > -_RETURN_EPS] = 0.0
            downside_dev = float(np.sqrt(np.mean(np.square(downside))))
            sharpe = sharpe_raw(mu_excess, sigma)
            sortino = sortino_raw(mu_excess, downside_dev)
        else:
            sharpe = np.nan
            sortino = np.nan
    else:
        annualized_vol = np.nan
        sharpe = np.nan
        sortino = np.nan

    # Raw steps: the ratio bars drop the partial tail (#1318), total_return keeps it.
    total_return = float(np.prod(1.0 + r_steps) - 1.0)
    # Too-short windows are not annualised, as in build_metric_report (#1073).
    if (
        _should_compute_annualized_growth(periods_per_year)
        and r.size / periods_per_year >= _MIN_ANNUALIZATION_YEARS
    ):
        # Step-level growth over the step-level horizon, identical to
        # build_metric_report (#1458); the truncated bar equity disagreed.
        years = max(r_steps.size / max(orig_ppy, 1), 1e-12)
        cagr = _annualized_return_from_equity(total_return + 1.0, years)
    else:
        cagr = np.nan

    return {
        "total_return": total_return,
        "annualized_return_cagr": cagr,
        "annualized_volatility": float(annualized_vol),
        "sharpe_ratio": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "sortino_ratio": float(sortino) if np.isfinite(sortino) else np.nan,
        "max_drawdown": _max_drawdown(r_steps),
    }


def build_benchmark_comparison_table(
    strategy_returns: np.ndarray,
    benchmark_returns: dict[str, np.ndarray],
    periods_per_year: int = 252,
    risk_free_rate_annual: float = 0.0,
    random_trials: list[np.ndarray] | None = None,
) -> list[dict[str, float | str]]:
    """Build a cross-benchmark comparison table with core performance metrics.

    The random policy's row averages each metric over ``random_trials``. Every
    benchmark is cut to the agent's horizon: a rollout that ended early would
    otherwise be compared with benchmarks compounded over more steps.
    """
    n = len(strategy_returns)
    benchmark_returns = {
        name: np.asarray(returns)[:n] for name, returns in benchmark_returns.items()
    }
    if random_trials:
        random_trials = [np.asarray(trial)[:n] for trial in random_trials]
    rows: list[dict[str, float | str]] = []
    rows.append(
        {
            "strategy": "agent",
            **_performance_summary(
                strategy_returns, periods_per_year, risk_free_rate_annual
            ),
        }
    )
    for name, returns in benchmark_returns.items():
        rows.append(
            {
                "strategy": name,
                **_performance_summary(
                    returns, periods_per_year, risk_free_rate_annual
                ),
            }
        )
    if random_trials:
        summaries = pd.DataFrame(
            [
                _performance_summary(trial, periods_per_year, risk_free_rate_annual)
                for trial in random_trials
            ]
        )
        rows.append(
            {
                "strategy": str(BenchmarkName.RANDOM_ACTIONS),
                **summaries.mean().to_dict(),
            }
        )
    return rows


def resolve_random_benchmark_seed(config: Any) -> int:
    """Seed for the random-actions benchmark; never None.

    An unseeded generator makes the random_actions row change on every
    evaluate, so fall back to the experiment seed (then 42).
    """
    seed = getattr(getattr(config, "benchmarks", None), "random_seed", None)
    if seed is None:
        seed = getattr(config, "seed", None)
    return 42 if seed is None else int(seed)


def random_policy_positions(
    env_config: Any,
) -> tuple[Sequence[float] | None, Sequence[float] | None]:
    """Executable position set (and probabilities) of a random policy.

    Returns ``(positions, probs)``; ``(None, None)`` means continuous
    ``[-1, 1]`` weights (tradingenv). gym_anytrading can only be fully short or
    long. gym_trading_env.discrete draws uniformly over ``env.positions``.
    gym_trading_env.continuous buckets a uniform ``[-1, 1]`` action by the
    thresholds, so each position is drawn with its bucket's width share.
    """
    backend = str(getattr(env_config, "backend", "") or "")
    if backend.startswith("gym_anytrading"):
        return [-1.0, 1.0], None
    positions = list(getattr(env_config, "positions", None) or [])
    if backend == EnvBackend.GYM_TRADING_DISCRETE and positions:
        return positions, None
    if backend == EnvBackend.GYM_TRADING_CONTINUOUS and positions:
        thresholds = sorted(
            float(t) for t in getattr(env_config, "continuous_action_thresholds", [])
        )
        if len(thresholds) == len(positions) - 1:
            edges = np.clip([-1.0, *thresholds, 1.0], -1.0, 1.0)
            probs = np.diff(edges) / 2.0
            if probs.sum() > 0:
                return positions, list(probs / probs.sum())
        return positions, None
    return None, None


def compute_random_returns_from_prices(
    prices: pd.Series,
    max_steps: int,
    n_trials: int = 10,
    seed: int | None = None,
    trading_fees: float = 0.0,
    positions: Sequence[float] | None = None,
    position_probs: Sequence[float] | None = None,
    every_n: int = 1,
    broker_returns: bool = False,
    flat_start: bool = False,
) -> list[np.ndarray]:
    """Compute random-policy returns directly from a price series.

    Draws positions uniformly from [-1, 1] at each step and multiplies by
    the contemporaneous price return.  No environment rollout is needed so
    this runs in milliseconds rather than minutes.  Use this for the benchmark
    comparison table; use ``compute_random_baseline_returns`` only when you
    need the full DSR reward path for statistical tests.

    ``trading_fees`` is charged on ``|position change|`` each step (starting
    from a flat position), so the row pays what the agent pays; a uniform
    random policy turns over a large share of equity every step. Borrow
    interest and spread are not modelled.

    ``positions`` restricts the policy to the environment's executable position
    set (drawn with ``position_probs`` if given, else uniformly). Without it
    positions are continuous in [-1, 1], correct only for tradingenv; on the
    discrete backends that would understate volatility, drawdown and turnover
    (#1485). See ``random_policy_positions``.

    ``every_n`` is the env's ``action_every_n_steps``: a position is drawn on
    steps ``0, n, 2n, ...`` and held in between (no fee on held steps), as the
    agent's ``ActionThrottle`` does, so the row pays the agent's turnover rate.

    ``broker_returns`` gives the trials the timing of tradingenv broker returns:
    return 0 is only the entry fee and the position drawn at step ``t - 1``
    earns its price move in return ``t``, while each fee stays on the step of
    its rebalance. A rollout of ``n`` steps then holds the same ``n - 1`` price
    moves as the agent (see ``align_benchmark_to_broker_returns``).

    ``flat_start`` gives the trials the timing of a gym_anytrading rollout,
    which starts flat: return 0 earns no price move but still pays the entry
    fee (see ``align_benchmark_to_flat_start``).
    """
    rng = np.random.default_rng(seed)
    every_n = max(int(every_n or 1), 1)
    n = min(max_steps + 1, len(prices))
    price_arr = prices.values[:n].astype(float)
    denominators = np.where(np.abs(price_arr[:-1]) > 0, price_arr[:-1], 1.0)
    price_returns = (price_arr[1:] - price_arr[:-1]) / denominators

    trials: list[np.ndarray] = []
    for _ in range(n_trials):
        if positions is None:
            draws = rng.uniform(-1.0, 1.0, size=len(price_returns))
        else:
            draws = rng.choice(
                np.asarray(positions, dtype=float),
                size=len(price_returns),
                p=None if position_probs is None else np.asarray(position_probs),
            )
        if every_n > 1:
            # Same indexing as envs.latency.held_actions; inlined to keep this
            # module free of the env package imports.
            draws = draws[np.arange(len(draws)) // every_n * every_n]
        turnover = np.abs(np.diff(draws, prepend=0.0))
        gross = draws * price_returns
        if broker_returns:
            gross = np.r_[0.0, gross[:-1]] if gross.size else gross
        elif flat_start and gross.size:
            gross[0] = 0.0
        trials.append(_absorb_ruin(gross - trading_fees * turnover).astype(np.float32))
    return trials


def _absorb_ruin(step_returns: np.ndarray) -> np.ndarray:
    """Stop a trial at ruin: the step that wipes out equity loses -100%.

    Fees of 0.5 or more can push a step below -100%; compounding on the
    negative equity that follows gave drawdowns below -100% (#1856). The env
    ends the agent's episode at bankruptcy, so the rest of the trial is zero.

    Args:
        step_returns: Simple returns of one trial.

    Returns:
        A copy with the first return <= -1 set to -1 and the later ones to 0.
    """
    out = np.asarray(step_returns, dtype=float).copy()
    ruined = np.flatnonzero(out <= -1.0)
    if ruined.size:
        out[ruined[0]] = -1.0
        out[ruined[0] + 1 :] = 0.0
    return out


def compute_random_baseline_returns(
    env: Any,
    max_steps: int,
    n_trials: int = 100,
    seed: int | None = None,
    reward_type: str = RewardType.LOG_RETURN,
) -> list[np.ndarray]:
    """Generate random action baseline returns via Monte Carlo sampling."""
    import torch
    from tensordict.nn import InteractionType
    from torchrl.envs.utils import set_exploration_type

    if seed is not None:
        # torch seed for any torch ops inside rollout; each trial is independently
        # seeded via env.set_seed(seed + trial) so no global numpy seed is needed.
        torch.manual_seed(seed)

    with sigint_as_keyboard_interrupt():
        random_returns = []
        for trial in range(n_trials):
            env.set_seed(seed + trial if seed is not None else None)
            with torch.no_grad():
                with set_exploration_type(InteractionType.RANDOM):
                    rollout = env.rollout(max_steps=max_steps)

            # Prefer the broker's value path even for log_return: the reward is
            # multiplied by env.reward_scale and clipped, so it is not a return.
            series = extract_tradingenv_return_series(env, max_steps)
            if series is not None:
                random_returns.append(series.to_simple().values)
                continue
            if reward_type != RewardType.LOG_RETURN or _find_broker(env) is not None:
                logger.warning(
                    "random baseline trial {}: NLV extraction failed; trial skipped",
                    trial,
                )
                continue

            rewards = (
                rollout["next", "reward"].detach().cpu().reshape(-1).numpy()[:max_steps]
            )
            ruined = rollout["next", "terminated"].cpu().reshape(-1).numpy()[:max_steps]
            random_returns.append(
                RewardSeries(rewards, RewardType.LOG_RETURN, ruined=ruined)
                .to_return_series()
                .to_simple()
                .values
            )
        return random_returns


def summarize_random_baseline_trials(
    random_trials: list[np.ndarray],
    periods_per_year: int = 252,
) -> dict[str, float | str]:
    """Compute summary statistics across random baseline trials.

    ``random_trials_sharpe_*`` applies the same bar aggregation as
    build_metric_report, so it is on the scale of the strategy's per-bar
    ``sharpe_ratio``. The bootstrap Sharpe in the same result dict is computed
    on raw steps, roughly sqrt(steps_per_bar) smaller (#1078), so the per-step
    figures are reported too, and each scale is named in a ``*_unit`` key.
    """
    trial_sharpes: list[float] = []
    trial_step_sharpes: list[float] = []
    for trial in random_trials:
        trial = np.asarray(trial, dtype=float)
        finite = trial[np.isfinite(trial)]
        r, _ = aggregate_to_reporting_frequency(finite, periods_per_year)
        sigma = float(np.std(r, ddof=1)) if r.size > 1 else 0.0
        trial_sharpes.append(sharpe_raw(float(np.mean(r)), sigma))
        step_sigma = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
        trial_step_sharpes.append(
            sharpe_raw(float(np.mean(finite)) if finite.size else np.nan, step_sigma)
        )

    def _mean(values: list[float]) -> float:
        return float(np.nanmean(values)) if values else float("nan")

    def _std(values: list[float]) -> float:
        return float(np.nanstd(values)) if values else float("nan")

    return {
        "random_trials_sharpe_mean": _mean(trial_sharpes),
        "random_trials_sharpe_std": _std(trial_sharpes),
        "random_trials_sharpe_unit": "per_reporting_bar",
        "random_trials_sharpe_per_step_mean": _mean(trial_step_sharpes),
        "random_trials_sharpe_per_step_std": _std(trial_step_sharpes),
    }
