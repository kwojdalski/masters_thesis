"""Evaluation report generation from deterministic rollouts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from tensordict.nn import InteractionType
from torchrl.envs.utils import set_exploration_type

from logger import get_logger
from trading_rl.constants import (
    EnvBackend,
    ReportingFrequency,
    RewardType,
    TradePosition,
)
from trading_rl.continuous_action_wrapper import executed_positions
from trading_rl.envs.latency import held_actions, latency_price_frame
from trading_rl.evaluation.metrics import MetricReport, build_metric_report
from trading_rl.evaluation.returns import (
    RewardSeries,
    align_benchmark_to_broker_returns,
    align_benchmark_to_flat_start,
    cross_validate_nlv,
    discrete_indices_to_positions,
    extract_tradingenv_return_series,
    is_anytrading_backend,
    is_broker_backend,
)

logger = get_logger(__name__)


def periods_per_year_from_timeframe(timeframe: str | None) -> int:
    """Convert a timeframe label to its annualisation factor.

    Delegates to ReportingFrequency; falls back to 252 (daily) for
    unrecognised labels so existing callers remain safe.
    """
    # data.timeframe: null is a valid config; treat it like an unknown label
    # rather than crash the post-training report and `evaluate` (#1765).
    if not isinstance(timeframe, str) or not timeframe:
        return ReportingFrequency.DAILY.periods_per_year
    try:
        return ReportingFrequency.from_label(timeframe).periods_per_year
    except ValueError:
        return ReportingFrequency.DAILY.periods_per_year


def _median_session_seconds(
    index: pd.DatetimeIndex, session_break_seconds: float, bar_seconds: float
) -> float:
    """Median open time of the sessions in ``index``, in seconds.

    Sessions are split at gaps longer than ``session_break_seconds`` (or
    out-of-order timestamps, e.g. pooled sessions); each lasts from its first
    to its last row plus one bar, so ``n`` regular bars give ``n`` bars of time.
    """
    ns = index.as_unit("ns").asi8
    deltas = np.diff(ns) / 1e9
    breaks = np.flatnonzero((deltas > session_break_seconds) | (deltas < 0)) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(ns)])) - 1
    spans = (ns[ends] - ns[starts]) / 1e9
    return float(np.median(spans)) + bar_seconds


#: ``DataFrame.attrs`` key under which ``build_prepared_dataset`` stores the
#: annualization factor inferred from the whole dataset (#1861).
DATASET_PERIODS_PER_YEAR_ATTR = "dataset_periods_per_year"


def _periods_per_year_from_index(df: pd.DataFrame) -> int | None:
    """Annualization factor for an evaluation frame.

    Prefers the factor stored in ``df.attrs[DATASET_PERIODS_PER_YEAR_ATTR]``,
    which ``build_prepared_dataset`` infers once from all splits together. The
    session-length rule below reads a gapless window shorter than one day as a
    single short session, so inferring from a short split alone gave 24/7
    hourly data 1638-5040 instead of 8760 (#1861). Without the attribute the
    factor is inferred from ``df``'s own index.

    Args:
        df: Frame with a DatetimeIndex, typically one evaluation split.

    Returns:
        Periods per year, or None when it cannot be inferred.
    """
    stored = df.attrs.get(DATASET_PERIODS_PER_YEAR_ATTR)
    if isinstance(stored, (int, np.integer)) and stored > 0:
        return int(stored)
    return infer_periods_per_year_from_index(df.index)


def infer_periods_per_year_from_index(index: pd.Index) -> int | None:
    """Derive the annualization factor from a DatetimeIndex.

    For daily-or-lower frequency data we use the median positive delta (so
    overnight/weekend gaps do not dilute the inferred bar frequency). Daily
    bars count 252 trading days per year, or 365 when the index has bars on
    weekend dates (a 24/7 market, #1926).
    For sub-daily data we average positive in-session deltas instead of using
    the median, because LOB / tick data is bursty. Gaps longer than one hour
    (or 1.5 typical bars, for bars over 40 minutes) are treated as session
    breaks so overnight and weekend closures do not dilute the inferred
    observation rate.

    Sub-daily periods per year are ``trading days * open seconds per day /
    mean in-session delta``, where the open time per day follows the data
    (#1827):

    * Regular-hours data, whose median session spans at most the 6.5 h US
      equity session plus one bar, keeps the US regular-session convention
      ``252 * 6.5 h`` (1638 for hourly bars, 98,280 for minute bars), so
      results computed on regular-session data do not change.
    * Longer sessions (e.g. 04:00-20:00 ET extended-hours bars) use the
      observed session length, median first-to-last bar span plus one bar,
      on 252 trading days: 16 hourly bars a day give 4032.
    * Data without closures (24/7 crypto), where sessions run for a whole day
      or more, uses ``365 * 24 h``: 8760 for hourly bars.

    The session rule needs at least one whole session in ``index``: pass the
    full dataset's index rather than a short window of it (#1861).

    Returns None when the index is not a DatetimeIndex or contains fewer than
    two usable timestamps.

    Bump ``trading_rl.constants.PERIODS_PER_YEAR_RULE_VERSION`` with any change
    to the result, so prepared caches holding the old factor are rebuilt.
    """
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return None
    seconds_per_day = 24 * 3600
    regular_session_seconds = 6.5 * 3600
    trading_seconds_per_year = 252 * regular_session_seconds  # 5,896,800

    # Use median positive delta only to determine the coarse regime (daily-or-lower).
    deltas = index.to_series().diff().dropna().dt.total_seconds().to_numpy()
    positive_deltas = deltas[deltas > 0]
    if positive_deltas.size == 0:
        return None
    median_delta = float(np.median(positive_deltas))

    if median_delta >= seconds_per_day:
        # Scale with the actual spacing: fixed 52/252 gave monthly and quarterly
        # bars 2-4x too many periods per year (inflating annualized vol/Sharpe).
        calendar_days = median_delta / seconds_per_day
        if calendar_days < 5:
            # Business-day bars skip weekends, so count trading days. Bars on
            # weekend dates mean a market without closures (24/7 crypto), which
            # the sub-daily rule already annualizes on 365 days; 252 here
            # understated daily Sharpe by about 17 percent (#1926). A share
            # threshold rather than any() keeps a stray weekend row in equity
            # data from switching the calendar.
            weekend_share = float(np.mean(index.day_of_week >= 5))
            days_per_year = 365 if weekend_share > 0.1 else 252
            return max(1, round(days_per_year / calendar_days))
        return max(1, round(365.25 / calendar_days))

    # Sub-daily: preserve quiet periods within a session while excluding market
    # closures. If every gap is a session break, retain the previous span-based
    # fallback rather than inferring from no usable observations.
    # A fixed one-hour cutoff classed every gap of a 2h or 4h series as a
    # session break, so the fallback averaged in the overnight gaps. Scale the
    # cutoff with the typical (lower-quartile) bar.
    typical_delta = float(np.percentile(positive_deltas, 25))
    session_break_seconds = max(3600.0, 1.5 * typical_delta)
    in_session_deltas = positive_deltas[positive_deltas <= session_break_seconds]
    if in_session_deltas.size:
        effective_delta = float(np.mean(in_session_deltas))
        session_seconds = _median_session_seconds(
            index, session_break_seconds, effective_delta
        )
        if session_seconds >= seconds_per_day:
            return max(1, round(365 * seconds_per_day / effective_delta))
        # One bar of slack over 6.5 h: bars stamped at both 09:00 and 16:00
        # are still regular-session data.
        if session_seconds > regular_session_seconds + 2 * effective_delta:
            return max(1, round(252 * session_seconds / effective_delta))
    else:
        total_seconds = (index[-1] - index[0]).total_seconds()
        if total_seconds <= 0:
            effective_delta = median_delta
        else:
            effective_delta = total_seconds / (len(index) - 1)
    return max(1, round(trading_seconds_per_year / effective_delta))


def _extract_action_array(
    rollout,
    is_portfolio: bool,
    positions: list[int] | None = None,
    backend: Any = None,
) -> np.ndarray:
    action_tensor = rollout.get("action", None)
    if not isinstance(action_tensor, torch.Tensor):
        return np.array([])
    action_tensor = action_tensor.detach().cpu()
    if not is_portfolio and action_tensor.ndim > 1 and action_tensor.shape[-1] > 1:
        action_tensor = action_tensor.argmax(dim=-1)
        actions = action_tensor.numpy().reshape(-1)
        mapped = discrete_indices_to_positions(actions, positions, backend)
        return actions if mapped is None else mapped
    # atleast_1d: a one-step rollout squeezes to 0-d (#1459).
    squeezed = np.atleast_1d(action_tensor.squeeze().numpy())
    # A Categorical spec records one integer index per step, which also has to
    # become a position or pct_long/pct_short would count raw indices.
    if (
        not is_portfolio
        and not action_tensor.is_floating_point()
        and squeezed.ndim == 1
    ):
        mapped = discrete_indices_to_positions(squeezed, positions, backend)
        if mapped is not None:
            return mapped
    return squeezed


def build_evaluation_report_for_trainer(
    trainer: Any,
    df_prices: pd.DataFrame,
    max_steps: int,
    config: Any,
    eval_env: Any | None = None,
    cross_validate: bool = False,
    rollout: Any | None = None,
    strategy_simple_returns: np.ndarray | None = None,
) -> MetricReport:
    """Build the 25-metric evaluation report for deterministic policy rollout."""
    env_to_use = eval_env or trainer.env
    if rollout is None:
        with torch.no_grad():
            try:
                with set_exploration_type(InteractionType.MODE):
                    rollout = env_to_use.rollout(
                        max_steps=max_steps, policy=trainer.actor
                    )
            except (NotImplementedError, RuntimeError) as exc:
                if not (
                    isinstance(exc, NotImplementedError)
                    or "does not have a mode" in str(exc)
                    or "analytical mode" in str(exc).lower()
                ):
                    raise
                with set_exploration_type(InteractionType.DETERMINISTIC):
                    rollout = env_to_use.rollout(
                        max_steps=max_steps, policy=trainer.actor
                    )

    reward_type = getattr(
        getattr(config, "env", None), "reward_type", RewardType.LOG_RETURN
    )
    backend = getattr(getattr(config, "env", None), "backend", None)
    _configured_price_column = getattr(
        getattr(config, "env", None), "price_column", None
    )
    price_column_explicit = bool(_configured_price_column)
    benchmark_price_column = _configured_price_column or "close"

    # The agent is filled k rows after it observes, so the benchmark and the
    # NLV cross-check must use the same fill rows as the agent's returns.
    df_prices = latency_price_frame(df_prices, getattr(config, "env", None))

    # Resolve benchmark_series early so it is available inside the cross_validate
    # block below, which executes before this assignment would otherwise appear.
    if benchmark_price_column in df_prices.columns:
        benchmark_series = df_prices[benchmark_price_column]
    elif price_column_explicit:
        raise ValueError(
            f"env.price_column '{benchmark_price_column}' is explicitly configured "
            f"but not present in the evaluation dataframe. "
            f"Available columns: {list(df_prices.columns)}"
        )
    elif "close" in df_prices.columns:
        benchmark_series = df_prices["close"]
    else:
        raise ValueError(
            "Evaluation report: no price_column configured and 'close' not in dataframe."
        )

    # Reward can be a shaped signal (e.g., differential Sharpe), so only interpret
    # rollout reward as log-return when reward_type explicitly says so.
    # On tradingenv even that reward carries env.reward_scale and clipping, so the
    # broker's value path is preferred whenever it exists.
    if strategy_simple_returns is None and str(backend).lower() == (
        EnvBackend.TRADINGENV
    ):
        broker_series = extract_tradingenv_return_series(env_to_use, max_steps)
        if broker_series is not None and reward_type == RewardType.LOG_RETURN:
            strategy_simple_returns = broker_series.to_simple().values

    if strategy_simple_returns is not None:
        strategy_simple_returns = np.asarray(strategy_simple_returns, dtype=float)
    elif reward_type == RewardType.LOG_RETURN and not is_broker_backend(backend):
        # Broker rewards are scaled and clipped; see above.
        strategy_log_returns = (
            rollout["next", "reward"].detach().cpu().reshape(-1).numpy()[:max_steps]
        )
        strategy_simple_returns = (
            RewardSeries(
                strategy_log_returns,
                RewardType.LOG_RETURN,
                ruined=rollout["next", "terminated"]
                .cpu()
                .reshape(-1)
                .numpy()[:max_steps],
            )
            .to_return_series()
            .to_simple()
            .values
        )
    else:
        strategy_simple_returns = np.array([], dtype=float)

        # TradingEnv backend can expose true NLV path via broker.track_record.
        if str(backend).lower() == EnvBackend.TRADINGENV:
            return_series = extract_tradingenv_return_series(env_to_use, max_steps)
            if return_series is not None:
                strategy_simple_returns = return_series.to_simple().values
                logger.info(
                    "Evaluation metrics using actual TradingEnv broker returns "
                    "(reward_type={}, {} steps).",
                    reward_type,
                    len(strategy_simple_returns),
                )
                if cross_validate:
                    prices_for_xval = benchmark_series.iloc[: max_steps + 1].to_numpy(
                        dtype=float
                    )
                    xval_err, _ = cross_validate_nlv(
                        rollout, return_series.values, prices_for_xval
                    )
                    if np.isfinite(xval_err):
                        logger.info(
                            "NLV cross-validation: max |broker_nlv - recomputed_nlv| = {} "
                            "(tolerance ~0.01 for no-fee envs)",
                            xval_err,
                        )
                        if xval_err > 1.0:
                            logger.warning(
                                "NLV cross-validation FAILED: broker NLV diverges from "
                                "manually-recomputed NLV by {}. Check broker fees, "
                                "position sizing, or weight scaling.",
                                xval_err,
                            )
            else:
                logger.warning(
                    "Could not extract TradingEnv broker returns for evaluation "
                    "(reward_type={}); falling back to reward-as-log-return proxy.",
                    reward_type,
                )

        if strategy_simple_returns.size == 0:
            logger.warning(
                "Cannot compute return metrics for reward_type={}: broker return extraction "
                "unavailable or returned no data. All return/risk metrics will be NaN. "
                "Use the tradingenv backend to enable broker NLV tracking.",
                reward_type,
            )
            # strategy_simple_returns stays empty; build_metric_report returns all-NaN.

    benchmark_window = benchmark_series.iloc[: max_steps + 1]
    benchmark_simple_returns = (
        benchmark_window.pct_change().iloc[1:].to_numpy(dtype=float)
    )
    if is_broker_backend(backend):
        benchmark_simple_returns = align_benchmark_to_broker_returns(
            benchmark_simple_returns
        )
    elif is_anytrading_backend(backend):
        # gym_anytrading starts flat; pair it as the benchmark table does (#1762).
        benchmark_simple_returns = align_benchmark_to_flat_start(
            benchmark_simple_returns
        )

    is_portfolio = backend == EnvBackend.TRADINGENV
    positions = getattr(getattr(config, "env", None), "positions", None)
    actions = _extract_action_array(
        rollout,
        is_portfolio=is_portfolio,
        positions=positions,
        backend=backend,
    )
    if is_portfolio:
        actions = held_actions(
            actions, getattr(config.env, "action_every_n_steps", 1) or 1
        )
    if backend == EnvBackend.GYM_TRADING_CONTINUOUS:
        actions = executed_positions(
            actions,
            positions or list(TradePosition),
            getattr(config.env, "continuous_action_thresholds", [-0.33, 0.33]),
        )
    timeframe = getattr(getattr(config, "data", None), "timeframe", "1d")
    timeframe_periods_per_year = periods_per_year_from_timeframe(timeframe)
    index_periods_per_year = _periods_per_year_from_index(df_prices)
    periods_per_year = index_periods_per_year or timeframe_periods_per_year
    logger.debug(
        "periods_per_year={} (timeframe='{}', index-derived={})",
        periods_per_year,
        timeframe,
        index_periods_per_year,
    )

    return build_metric_report(
        strategy_simple_returns=strategy_simple_returns,
        benchmark_simple_returns=benchmark_simple_returns,
        actions=actions,
        periods_per_year=periods_per_year,
        risk_free_rate_annual=0.0,
    )
