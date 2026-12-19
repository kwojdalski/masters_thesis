"""Quantitative finance evaluation metrics."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from logger import get_logger
from trading_rl.constants import ReportingFrequency
from trading_rl.evaluation.returns import ReturnSeries

logger = get_logger(__name__)

# Ordered coarsest-first: pick the largest bar size still yielding ≥ _MIN_SR_OBSERVATIONS.
_REPORTING_LADDER: list[ReportingFrequency] = [
    ReportingFrequency.DAILY,
    ReportingFrequency.HOURLY,
    ReportingFrequency.MIN_15,
    ReportingFrequency.MIN_1,
    ReportingFrequency.SEC_5,
]
_MIN_SR_OBSERVATIONS = 50

# Shortest sample, in trading years, from which an annualised ratio is reported.
# 20 trading days (~1 month). Below this, scaling a per-bar ratio by √ppy is
# arithmetic without statistical content: the h1 test split is 247 one-minute
# bars (4.1 hours, 0.0025 y), and √98 280 turns a per-bar Sharpe of 7.3 into an
# "annualised" 2 297. Such figures are suppressed rather than published; the raw
# per-bar ratio and the window length are reported instead.
_MIN_ANNUALIZATION_YEARS = 20.0 / 252.0
_DAILY_PPY = ReportingFrequency.DAILY.periods_per_year
_GROWTH_PPY_TOLERANCE = 1.5


def _compound_return_chunks(
    simple_returns: np.ndarray,
    steps_per_bar: int,
) -> np.ndarray:
    """Compound returns into fixed-width chunks, dropping the final partial chunk.

    A short remainder bar has a different horizon from the others, so it would
    enter the Sharpe/vol/Sortino sample as a low-variance outlier (#1318).
    total_return and drawdown are computed from the raw steps and keep the tail.
    Input is cast to float64: float32 compounding of ~1e-5 steps loses ~75% of
    the per-bar Sharpe (#1313).
    """
    simple_returns = np.asarray(simple_returns, dtype=float)
    steps_per_bar = max(1, steps_per_bar)
    n_full = len(simple_returns) // steps_per_bar
    if n_full == 0:
        return np.array([], dtype=float)
    bars = (1.0 + simple_returns[: n_full * steps_per_bar]).reshape(
        n_full, steps_per_bar
    )
    return np.prod(bars, axis=1) - 1.0


def _bar_periods_per_year(periods_per_year: int, steps_per_bar: int) -> int:
    """Rate of the compounded bars actually returned.

    A ladder rung's own rate is wrong whenever ``steps_per_bar`` was rounded,
    or clamped to 1 because the input is already coarser than the rung.
    """
    return max(1, round(periods_per_year / steps_per_bar))


def aggregate_to_reporting_frequency(
    simple_returns: np.ndarray,
    periods_per_year: int,
) -> tuple[np.ndarray, int]:
    """Compound sub-daily returns to the coarsest bar size giving ≥ 50 observations.

    At tick/second frequency the return series is ~90% zeros (no mid-price move
    between consecutive LOB events). Zeros scale the per-tick mean by the
    non-zero share p and the standard deviation by about √p, so they deflate,
    not inflate, the per-tick μ/σ. Summing N ticks into a bar raises μ/σ by
    about √N, so the reported per-bar ratio depends on the bar size chosen
    here. Coarser bars are used so the ratio is computed on a less sparse,
    closer-to-Gaussian series, not to undo an inflation.

    The bars are fixed event-count chunks sized from the mean event rate, not
    clock-time bins: a "one-minute" bar holds the number of events that average
    one minute of activity, so its clock span varies (about 0.1 s to 160 s on the
    H1 test splits, median ~60 s). Statistics on them describe equal-activity
    bars.

    Returns the aggregated return array and the corresponding periods_per_year.
    If the raw series already has a daily-or-lower frequency, it is returned
    unchanged. If no bar size in the ladder yields ≥ 50 bars, the finest ladder
    entry (5-second) is used as a best-effort fallback.
    """
    if periods_per_year <= ReportingFrequency.DAILY.periods_per_year:
        return simple_returns, periods_per_year

    for freq in _REPORTING_LADDER:
        steps_per_bar = max(1, round(periods_per_year / freq.periods_per_year))
        n_bars = len(simple_returns) // steps_per_bar
        if n_bars >= _MIN_SR_OBSERVATIONS:
            return _compound_return_chunks(
                simple_returns, steps_per_bar
            ), _bar_periods_per_year(periods_per_year, steps_per_bar)

    # Fallback: finest ladder entry (5-second) even if < 50 bars.
    finest = _REPORTING_LADDER[-1]
    steps_per_bar = max(1, round(periods_per_year / finest.periods_per_year))
    n_bars = len(simple_returns) // steps_per_bar
    if n_bars < 2:
        # The eval window covers less than one bar at the finest supported
        # resolution (5-second). We cannot aggregate, so we keep the raw tick
        # series and cap ppy at finest.periods_per_year. This understates
        # annualised vol but avoids both the NaN problem and the astronomical
        # inflation from using the raw tick ppy.
        return simple_returns, min(periods_per_year, finest.periods_per_year)
    return _compound_return_chunks(
        simple_returns, steps_per_bar
    ), _bar_periods_per_year(periods_per_year, steps_per_bar)


_NAN = float("nan")

# Minimum position change, since the last counted trade, that counts as a trade;
# also the band around 0 that counts as flat exposure. Continuous-action
# policies (TD3/DDPG/PPO) emit a slightly different value every step, so an
# exact `diff != 0` test counts ~every step as a trade (897k "trades" in 969k
# steps). 1e-2 = 1% of the [-1, 1] action range.
_TRADE_EPS = 1e-2
# Slack on that cutoff, so a move of exactly 1% is never a trade whatever its
# rounding (0.30 -> 0.31 was one, 0.20 -> 0.21 was not). Covers float32 actions.
_TRADE_EPS_SLACK = 1e-7

# Returns and drawdowns no larger than this are float round-off, not P&L. The
# broker recomputes NLV at every rebalance, so rebalancing at an unchanged price
# still moves it by about one ulp (1e-16 relative). Testing against exactly zero
# counted those steps as wins and losses, at a rate set by how often the policy
# rebalances: on AAPL the non-zero share read 21% for TD3 and 45% for PPO when
# the price moved on 12.35% of steps for both (#855). Recorded rollouts have
# nothing between 1e-15 and 1e-11, so the cutoff separates the two cleanly.
_RETURN_EPS = 1e-12
# Annualised vol below this is a numerically flat curve; ratios from it are noise.
_MIN_ANNUAL_VOL = 1e-3


@dataclass
class MetricReport:
    """Typed container for the 43 standard quantitative finance metrics.

    All fields default to NaN so that callers can safely access any metric
    even when computation was skipped (e.g. empty returns).
    """

    # Metadata / scale
    n_periods: float = _NAN  # number of raw return observations
    n_bars: float = _NAN  # number of bars after frequency aggregation
    periods_per_year_used: float = _NAN  # effective ppy used for annualised ratios
    # Sample length in trading years (n_bars / periods_per_year_used). Annualised
    # ratios are only emitted when this clears _MIN_ANNUALIZATION_YEARS -- see
    # sample_too_short_to_annualize.
    sample_years: float = _NAN
    # 1.0 when the window is too short to annualise (annualised ratios suppressed),
    # 0.0 when it is long enough. Float rather than bool so it survives the
    # numeric-metric serialisation path unchanged.
    sample_too_short_to_annualize: float = _NAN
    # Count of bars with a return below the risk-free rate. 0.0 with n_bars > 0
    # means Sortino is undefined because the strategy had *no* downside at the
    # reporting frequency -- not because the metric failed to compute.
    downside_bars: float = _NAN

    # Return / growth
    total_return: float = _NAN
    annualized_return_cagr: float = _NAN
    annualized_volatility: float = _NAN
    mean_return: float = _NAN  # per-bar mean return (μ)
    std_return: float = _NAN  # per-bar standard deviation (σ)

    # Risk-adjusted ratios.
    # sharpe_ratio / sortino_ratio are PER BAR (μ/σ, no scaling) -- consistent
    # with mean_return / std_return. The *_annualized variants are × √ppy_used --
    # consistent with annualized_volatility. Pick one scale per table; don't mix.
    sharpe_ratio: float = _NAN
    sharpe_ratio_annualized: float = _NAN
    sharpe_expost: float = _NAN  # sharpe_raw × √n_bars; t-stat interpretation
    sortino_ratio: float = _NAN
    sortino_ratio_annualized: float = _NAN
    calmar_ratio: float = _NAN
    omega_ratio: float = _NAN

    # Drawdown
    max_drawdown: float = _NAN
    average_drawdown: float = _NAN
    max_drawdown_duration: float = _NAN
    recovery_time_from_max_drawdown: float = _NAN
    ulcer_index: float = _NAN  # sqrt(mean(drawdown²)); RMS drawdown pain

    # Tail risk
    var_95: float = _NAN
    cvar_95: float = _NAN
    var_99: float = _NAN
    cvar_99: float = _NAN
    downside_deviation: float = (
        _NAN  # per-bar (σ_downside); matches sortino_ratio's denominator
    )
    downside_deviation_annualized: float = (
        _NAN  # downside_deviation × √periods_per_year
    )
    tail_ratio: float = _NAN  # 95th-pctile return / |5th-pctile return|

    # Distribution shape
    return_skewness: float = _NAN
    return_kurtosis: float = _NAN

    # Trade statistics
    win_rate: float = _NAN
    lose_rate: float = _NAN
    profit_factor: float = _NAN
    payoff_ratio: float = _NAN
    expectancy_per_period: float = _NAN
    gross_profit: float = _NAN  # sum of all positive returns
    gross_loss: float = _NAN  # absolute sum of all negative returns

    # Execution / position
    turnover: float = _NAN
    average_holding_period: float = _NAN
    n_trades: float = _NAN  # number of position changes
    pct_long: float = _NAN
    pct_short: float = _NAN
    pct_neutral: float = _NAN  # fraction of periods with zero position

    # Benchmark-relative (NaN when no benchmark provided)
    beta: float = _NAN
    alpha: float = _NAN
    information_ratio: float = _NAN
    tracking_error: float = _NAN

    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, float]:
        """Return a plain dict representation (keys identical to field names)."""
        return dataclasses.asdict(self)

    def to_filtered_dict(self, enabled: frozenset[str] | None) -> dict[str, float]:
        """Return a dict containing only the specified metric names.

        Args:
            enabled: Set of field names to include.  None means return all fields.
        """
        full = dataclasses.asdict(self)
        if enabled is None:
            return full
        return {k: v for k, v in full.items() if k in enabled}

    @classmethod
    def all_nan(cls) -> MetricReport:
        """Return a MetricReport with every field set to NaN."""
        return cls()

    def __contains__(self, key: object) -> bool:
        """Support `key in report` — checks field names, mirrors dict behaviour."""
        return (
            isinstance(key, str)
            and hasattr(self, key)
            and key in {f.name for f in dataclasses.fields(self)}
        )

    def __getitem__(self, key: str) -> float:
        """Support `report[key]` — mirrors dict behaviour."""
        if key not in self:
            raise KeyError(key)
        return getattr(self, key)

    def __bool__(self) -> bool:
        """True when at least one field is finite (i.e. not all NaN)."""
        return any(math.isfinite(v) for v in dataclasses.asdict(self).values())


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0 or np.isnan(denominator):
        return np.nan
    return numerator / denominator


# ---------------------------------------------------------------------------
# Three Sharpe / Sortino variants
# ---------------------------------------------------------------------------


def sharpe_raw(mu_excess: float, sigma: float) -> float:
    """Raw per-period Sharpe: μ_excess / σ.  No frequency scaling."""
    return _safe_div(mu_excess, sigma)


def sharpe_expost(mu_excess: float, sigma: float, n_bars: int) -> float:
    """Ex-post Sharpe scaled by √n: (μ_excess / σ) × √n_bars.

    Equals the t-statistic for H0: μ = 0 (up to a constant).  Valid for any
    window length; coincides with the annualised Sharpe when n_bars = ppy.
    """
    return _safe_div(mu_excess * np.sqrt(n_bars), sigma)


def sharpe_annualized(mu_excess: float, sigma: float, periods_per_year: int) -> float:
    """Annualised Sharpe: (μ_excess / σ) × √periods_per_year.

    Standard industry formula.  Unreliable when the observation window is much
    shorter than one year (standard error ≈ √(ppy / n_bars)).
    """
    return _safe_div(mu_excess * np.sqrt(periods_per_year), sigma)


def sortino_raw(mu_excess: float, downside_dev_per_bar: float) -> float:
    """Raw per-period Sortino: μ_excess / downside_deviation.  No scaling."""
    return _safe_div(mu_excess, downside_dev_per_bar)


def sortino_expost(mu_excess: float, downside_dev_per_bar: float, n_bars: int) -> float:
    """Ex-post Sortino scaled by √n: (μ_excess / downside_dev) × √n_bars."""
    return _safe_div(mu_excess * np.sqrt(n_bars), downside_dev_per_bar)


def sortino_annualized(
    mu_excess: float, downside_dev_per_bar: float, periods_per_year: int
) -> float:
    """Annualised Sortino: (μ_excess / downside_dev) × √periods_per_year."""
    return _safe_div(mu_excess * np.sqrt(periods_per_year), downside_dev_per_bar)


def _equity_curve(simple_returns: np.ndarray) -> np.ndarray:
    # Prepend 1.0 so the running-max starts at the true initial value (1.0).
    # Without this, drawdown[0] is always 0 and any decline in the first period
    # is invisible to the drawdown series.
    return np.r_[1.0, np.cumprod(1.0 + simple_returns)]


def _annualized_return_from_equity(equity_final: float, years: float) -> float:
    """Compute CAGR without overflowing on short horizons or extreme returns."""
    if not np.isfinite(equity_final) or equity_final <= 0:
        return np.nan

    exponent = np.log(equity_final) / max(years, 1e-12)
    max_exponent = np.log(np.finfo(float).max)
    return float(np.expm1(np.clip(exponent, a_min=None, a_max=max_exponent)))


def _should_compute_annualized_growth(periods_per_year: int) -> bool:
    """CAGR/Calmar are meaningful for daily-or-lower frequencies, not HFT.

    Takes the rate of the bars after aggregation. That rate is a rounded
    multiple of the ladder rung (hourly data: 6.5 steps per day rounds to 6,
    giving 273 bars a year), so a strict ``<= 252`` rejected every hourly
    series however long (#1103). The 1.5 margin covers the worst rounding of
    the daily rung (x/round(x) < 1.5) without admitting the next rung (30m
    data lands on 252 itself).
    """
    return 0 < periods_per_year <= _DAILY_PPY * _GROWTH_PPY_TOLERANCE


def _drawdown_series(equity: np.ndarray) -> np.ndarray:
    running_max = np.maximum.accumulate(equity)
    return equity / running_max - 1.0


def _drawdown_stats(drawdowns: np.ndarray) -> tuple[float, float, int, int]:
    max_dd = float(np.min(drawdowns)) if drawdowns.size else np.nan
    if max_dd > -_RETURN_EPS:
        max_dd = 0.0
    # An equity curve back at its peak up to round-off is not under water.
    is_dd = drawdowns < -_RETURN_EPS
    avg_dd = float(np.mean(drawdowns[is_dd])) if np.any(is_dd) else 0.0
    trough_idx = int(np.argmin(drawdowns)) if drawdowns.size else -1

    if np.any(is_dd):
        # Assign a unique id to each contiguous run by counting the number of
        # times the series is *not* in drawdown up to each point.  Elements
        # within the same drawdown run share the same group_id.
        group_ids = np.cumsum(~is_dd)
        run_lengths = np.bincount(group_ids[is_dd])
        # Duration of the run containing the max-drawdown trough specifically
        # (not the longest run anywhere in the series -- a shallow, long dip
        # elsewhere must not be reported alongside a sharp, brief max_dd).
        max_duration = int(run_lengths[group_ids[trough_idx]])
    else:
        max_duration = 0

    recovery_time = np.nan
    if trough_idx >= 0:
        post = drawdowns[trough_idx:]
        recovered = np.where(post >= -_RETURN_EPS)[0]
        if recovered.size > 0:
            recovery_time = int(recovered[0])

    return max_dd, avg_dd, max_duration, recovery_time


def _tail_risk(simple_returns: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    if simple_returns.size == 0:
        return np.nan, np.nan
    var = float(np.quantile(simple_returns, alpha))
    tail = simple_returns[simple_returns <= var]
    cvar = float(np.mean(tail)) if tail.size > 0 else np.nan
    return var, cvar


def _step_position_delta(actions: np.ndarray) -> np.ndarray:
    """Absolute change in position between consecutive steps.

    1D: |diff|.  2D (one-hot / multi-asset weights): L1 change summed across
    columns, so a static weight vector reports zero rather than ~2 per step.
    """
    if actions.ndim > 1:
        return np.abs(np.diff(actions, axis=0)).sum(axis=1)
    return np.abs(np.diff(actions))


def _trade_mask(actions: np.ndarray) -> np.ndarray:
    """Step boundaries where the position moved by more than _TRADE_EPS.

    The move is measured from the position at the last counted trade, not from
    the previous step: a per-step test reported a ramp in steps below 1% (TWAP
    over more than 100 steps, a slowly scaling agent) as zero trades however far
    it moved (#1644), while jitter that stays within _TRADE_EPS still is no
    trade. 2-D positions use the L1 distance across columns.

    Returns:
        Boolean array of length ``len(actions) - 1``; entry ``i`` marks a trade
        on the move into step ``i + 1``.
    """
    if actions.size <= 1:
        return np.zeros(0, dtype=bool)
    # Inherently sequential (each trade resets the reference), so loop over
    # plain floats, which is far faster than per-element numpy indexing.
    path = np.asarray(actions, dtype=float).reshape(len(actions), -1)
    mask = np.zeros(len(path) - 1, dtype=bool)
    if path.shape[1] == 1:
        values = path[:, 0].tolist()
        anchor = values[0]
        for i, value in enumerate(values[1:]):
            if abs(value - anchor) > _TRADE_EPS + _TRADE_EPS_SLACK:
                mask[i] = True
                anchor = value
        return mask
    anchor_row = path[0]
    for i in range(1, len(path)):
        if float(np.abs(path[i] - anchor_row).sum()) > _TRADE_EPS + _TRADE_EPS_SLACK:
            mask[i - 1] = True
            anchor_row = path[i]
    return mask


def _turnover(actions: np.ndarray) -> float:
    if actions.size <= 1:
        return np.nan if actions.size == 0 else 0.0
    per_step = _step_position_delta(actions)
    return float(np.mean(per_step)) if per_step.size else 0.0


def _holding_period(actions: np.ndarray) -> float:
    if actions.size == 0:
        return np.nan
    if actions.size <= 1:
        return float(actions.size)
    # Segment on trades (|Δ| > _TRADE_EPS), not on any change: a continuous
    # policy nudging the position every step would otherwise report a holding
    # period of ~1.
    change_points = np.where(_trade_mask(actions))[0]
    boundaries = np.concatenate(([-1], change_points, [len(actions) - 1]))
    lengths = np.diff(boundaries)
    return float(np.mean(lengths)) if lengths.size else float(len(actions))


def build_metric_report(
    strategy_simple_returns: np.ndarray | ReturnSeries,
    benchmark_simple_returns: np.ndarray | ReturnSeries | None,
    actions: np.ndarray | None,
    periods_per_year: int,
    risk_free_rate_annual: float = 0.0,
) -> MetricReport:
    """Compute 43 standard quantitative finance metrics."""
    benchmark_position_side = (
        getattr(strategy_simple_returns, "benchmark_position_side", None)
        if actions is None
        else None
    )
    if isinstance(strategy_simple_returns, ReturnSeries):
        strategy_simple_returns = strategy_simple_returns.to_simple().values
    _r_orig = np.asarray(
        strategy_simple_returns, dtype=float
    )  # kept with NaNs for position-aligned benchmark pairing
    _orig_ppy = periods_per_year
    # Raw per-step return series (NaNs dropped). Path/frequency metrics -- hit
    # rate, drawdown, profit factor -- are computed on this; annualised ratios
    # (Sharpe, Sortino, vol) use the compounded reporting bars below.
    _r_finite = _r_orig[np.isfinite(_r_orig)]
    r_all, periods_per_year = aggregate_to_reporting_frequency(
        _r_finite, periods_per_year
    )
    r = r_all
    # ppy > 0 after aggregation; annualised metrics (vol, Sharpe, Sortino) use
    # the effective ppy returned by aggregate_to_reporting_frequency.  When the
    # window is sub-minute, aggregate_to_reporting_frequency caps ppy at
    # finest.periods_per_year (98 280) so the result is finite but understated.
    _can_annualize = periods_per_year > 0

    if r.size == 0:
        return MetricReport.all_nan()

    rf_per_period = risk_free_rate_annual / max(periods_per_year, 1)
    mu = float(np.mean(r))
    # One return has no sample std: 0.0 read as a riskless strategy (#1860).
    sigma = float(np.std(r, ddof=1)) if r.size > 1 else np.nan

    # Sample length in trading years, used to decide whether annualising is
    # defensible at all (see _MIN_ANNUALIZATION_YEARS).
    _sample_years = float(r.size) / periods_per_year if _can_annualize else np.nan
    _too_short = bool(_can_annualize and _sample_years < _MIN_ANNUALIZATION_YEARS)

    if _can_annualize:
        annual_vol = sigma * np.sqrt(periods_per_year)
        downside = np.minimum(r - rf_per_period, 0.0)
        downside[downside > -_RETURN_EPS] = 0.0
        _dd_raw = float(np.sqrt(np.mean(np.square(downside))))
        # A count, not a magnitude: _dd_raw == 0.0 with _downside_bars == 0 means
        # every bar cleared the risk-free rate, so Sortino is undefined because
        # there was no downside -- a finding about the strategy, not a failure of
        # the metric. Reported so consumers can say so instead of printing "--".
        _downside_bars = float(np.count_nonzero(downside < 0.0))
        downside_dev_annualized = _dd_raw * np.sqrt(periods_per_year)
        # When annualised vol is negligibly small the equity curve is essentially flat
        # (e.g. an untrained agent with near-constant actions). mu/sigma is then
        # dominated by numerical noise, not signal, producing absurd ratios like 4000+.
        if annual_vol >= _MIN_ANNUAL_VOL:
            # Per-bar ratios stay: they are honest descriptions of the sample at
            # its reporting frequency. Only the √ppy-scaled variants are gated.
            sharpe = sharpe_raw(mu - rf_per_period, sigma)
            sortino = sortino_raw(mu - rf_per_period, _dd_raw)
            if _too_short:
                sharpe_ann = np.nan
                sortino_ann = np.nan
            else:
                sharpe_ann = sharpe_annualized(
                    mu - rf_per_period, sigma, periods_per_year
                )
                sortino_ann = sortino_annualized(
                    mu - rf_per_period, _dd_raw, periods_per_year
                )
        else:
            sharpe = np.nan
            sortino = np.nan
            sharpe_ann = np.nan
            sortino_ann = np.nan
    else:
        annual_vol = np.nan
        _dd_raw = np.nan
        _downside_bars = np.nan
        downside_dev_annualized = np.nan
        sharpe = np.nan
        sortino = np.nan
        sharpe_ann = np.nan
        sortino_ann = np.nan

    # Equity / drawdown on the raw per-step series: on the compounded bars a
    # mildly-drifting session gives a monotone curve, so max_drawdown collapses
    # to 0. total_return is unchanged (compounding is associative).
    equity = _equity_curve(_r_finite)
    total_return = float(equity[-1] - 1.0)
    # Same gate as the annualised Sharpe/Sortino: compounding a few bars out to a
    # year gave 3000%+ CAGR and Calmar on a 5-day window (#1073).
    if _should_compute_annualized_growth(periods_per_year) and not _too_short:
        # Step-level equity needs the step-level horizon (#1458).
        years = max(_r_finite.size / max(_orig_ppy, 1), 1e-12)
        cagr = _annualized_return_from_equity(float(equity[-1]), years)
    else:
        cagr = np.nan
    drawdowns = _drawdown_series(equity)
    max_dd, avg_dd, max_dd_duration, recovery_time = _drawdown_stats(drawdowns)
    calmar = _safe_div(cagr, abs(max_dd))
    ulcer_idx = float(np.sqrt(np.mean(drawdowns**2))) if drawdowns.size else np.nan

    var_95, cvar_95 = _tail_risk(r, alpha=0.05)
    var_99, cvar_99 = _tail_risk(r, alpha=0.01)
    p95 = float(np.quantile(r, 0.95)) if r.size else np.nan
    p05 = float(np.quantile(r, 0.05)) if r.size else np.nan
    # A numerically flat series (round-off noise) has no meaningful shape, same
    # gate as Sharpe/Sortino (#1457).
    _flat = not (_can_annualize and annual_vol >= _MIN_ANNUAL_VOL)
    tail_ratio = np.nan if _flat else _safe_div(p95, abs(p05))
    # Moment estimators standardise by the population std (as scipy.stats does);
    # the ddof=1 sigma above shrank skew by ((n-1)/n)^1.5 and kurtosis by
    # ((n-1)/n)^2 before the -3.
    sigma_pop = float(np.std(r)) if r.size > 1 else 0.0
    skew = (
        float(np.mean(((r - mu) / sigma_pop) ** 3))
        if sigma_pop > 0 and not _flat
        else np.nan
    )
    kurt = (
        float(np.mean(((r - mu) / sigma_pop) ** 4) - 3)
        if sigma_pop > 0 and not _flat
        else np.nan
    )

    # Trade statistics on the raw per-step series (_r_finite), not the compounded
    # reporting bars: at bar resolution a mildly-drifting session makes every bar
    # the same sign, so hit_rate saturates at 0.0/1.0 and gross_loss / profit
    # factor degenerate (experiment-audit 2026-08-31 #1). "Win" = the position,
    # whatever its sign, made money that step -- the position side is already
    # baked into the strategy return series upstream.
    if _r_finite.size:
        is_win = _r_finite > _RETURN_EPS
        is_loss = _r_finite < -_RETURN_EPS
        wins = _r_finite[is_win]
        losses = _r_finite[is_loss]
        hit_rate = float(np.mean(is_win))
        lose_rate = float(np.mean(is_loss))
        expectancy = float(np.mean(_r_finite))
    else:
        wins = losses = np.array([])
        hit_rate = lose_rate = expectancy = np.nan
    gross_profit = float(np.sum(wins)) if wins.size else 0.0
    gross_loss = float(np.sum(np.abs(losses))) if losses.size else 0.0
    profit_factor = _safe_div(gross_profit, gross_loss)
    payoff_ratio = _safe_div(
        float(np.mean(wins)) if wins.size else 0.0,
        abs(float(np.mean(losses))) if losses.size else 0.0,
    )

    # Omega ratio at the risk-free threshold: E[max(r - rf, 0)] / E[max(rf - r, 0)]
    # On the raw per-step series, like the trade statistics above: at bar
    # resolution the denominator averages over a handful of losing bars
    # (downside_bars is ~2 of ~237 on the H1 policies) and the ratio degenerates,
    # the same failure the _r_finite switch was made to avoid. Generalises
    # profit_factor, and equals it when the risk-free rate is zero -- which only
    # holds if both are measured on the same series (#811). The threshold must be
    # per raw step too: rf_per_period is per reporting bar, thousands of steps
    # long on tick data (#895).
    if _r_finite.size:
        rf_per_step = risk_free_rate_annual / max(_orig_ppy, 1)
        # Drop round-off like profit_factor does, else flat steps count as
        # losses and the ratio explodes (#1456).
        _excess = _r_finite - rf_per_step
        _excess[np.abs(_excess) < _RETURN_EPS] = 0.0
        _gains = float(np.mean(np.maximum(_excess, 0.0)))
        _losses_omega = float(np.mean(np.maximum(-_excess, 0.0)))
        omega_ratio = _safe_div(_gains, _losses_omega)
    else:
        omega_ratio = np.nan

    if actions is not None and len(actions) > 0:
        actions_arr = np.asarray(actions, dtype=float)
        # The broker books the move after the last action one return later, so a
        # ruined tradingenv path ends in a -100% return without its own action.
        ruin_tail = len(actions_arr) == _r_orig.size - 1 and _r_orig[-1] == -1.0
        if len(actions_arr) != _r_orig.size and not ruin_tail:
            raise ValueError(
                f"{len(actions_arr)} actions for {_r_orig.size} returns; position "
                "and return metrics would cover different horizons"
            )
        known = np.isfinite(actions_arr.reshape(len(actions_arr), -1)).all(axis=1)
        if not known.all():
            logger.warning(
                "position metrics exclude {} of {} steps with a non-finite action",
                int((~known).sum()),
                known.size,
            )
        actions_arr = actions_arr[known & np.isfinite(_r_orig[: len(actions_arr)])]
    elif benchmark_position_side is not None and _r_finite.size > 0:
        # One entry per raw step, as for an agent. Sizing this by reporting bars
        # gave buy-and-hold a holding period in bars beside the agent's in steps.
        actions_arr = np.full(
            _r_finite.size, float(benchmark_position_side), dtype=float
        )
    else:
        actions_arr = np.array([])
    # The broker charges a fee for the opening trade from flat, so report-level
    # turnover and trade count measure the position path from a flat start (#1460).
    # The low-level helpers stay pure diffs of the sequence they are given, and
    # the holding period keeps segmenting the raw positions.
    entry_path = (
        np.concatenate([np.zeros_like(actions_arr[:1]), actions_arr], axis=0)
        if actions_arr.size > 0
        else actions_arr
    )
    turnover = _turnover(entry_path)
    avg_holding = _holding_period(actions_arr)
    # Exposure within _TRADE_EPS of flat is neutral: a continuous policy never
    # emits exactly 0, so a sign test called float noise long or short and made
    # pct_neutral structurally 0 (#1645). Discrete positions are 0 or |p| >= 0.5.
    # A one-hot or multi-asset row has no single direction: averaging its cells
    # reported an always-short one-hot vector as one-third long (#2044).
    if actions_arr.size > 0 and actions_arr.size == len(actions_arr):
        pct_long = float(np.mean(actions_arr > _TRADE_EPS))
        pct_short = float(np.mean(actions_arr < -_TRADE_EPS))
        pct_neutral = float(np.mean(np.abs(actions_arr) <= _TRADE_EPS))
    else:
        pct_long = pct_short = pct_neutral = np.nan
    # A trade is a step where the position moved by more than _TRADE_EPS, not any
    # nonzero change: a continuous policy nudges the position every step and would
    # otherwise report ~T trades (experiment-audit 2026-08-31 #14).
    # No known positions (e.g. random_actions benchmark) is unknown, not zero trades.
    if actions_arr.size > 0:
        n_trades = float(np.sum(_trade_mask(entry_path)))
    else:
        n_trades = _NAN

    # Ex-post Sharpe: sharpe_raw × √n_bars — has t-statistic interpretation for H0: μ=0
    # Use the same _MIN_ANNUAL_VOL guard as sharpe_ratio for consistency
    sharpe_expost_val = (
        sharpe_raw(mu - rf_per_period, sigma) * np.sqrt(r.size)
        if _can_annualize and annual_vol >= _MIN_ANNUAL_VOL and sigma > 0 and r.size > 1
        else np.nan
    )

    beta = np.nan
    alpha = np.nan
    info_ratio = np.nan
    tracking_error = np.nan
    if benchmark_simple_returns is not None:
        if isinstance(benchmark_simple_returns, ReturnSeries):
            benchmark_simple_returns = benchmark_simple_returns.to_simple().values
        b_raw = np.asarray(benchmark_simple_returns, dtype=float)
        if _orig_ppy > 252:
            # Align strategy and benchmark before aggregation. Dropping NaNs
            # independently shifts timestamps and fabricates relative metrics.
            n = min(_r_orig.size, b_raw.size)
            if n > 1:
                paired_mask = np.isfinite(_r_orig[:n]) & np.isfinite(b_raw[:n])
                # rs/bs come from the same paired_mask array length, so both
                # calls land on the same ladder tier. Their returned ppy can
                # differ from the outer `periods_per_year` (computed from the
                # strategy-only isfinite mask, usually a longer array) — use
                # the paired ppy for these metrics so annualisation matches
                # the actual bar spacing of rs/bs.
                rs, ppy_paired = aggregate_to_reporting_frequency(
                    _r_orig[:n][paired_mask], _orig_ppy
                )
                bs, _ = aggregate_to_reporting_frequency(
                    b_raw[:n][paired_mask], _orig_ppy
                )
                n = min(rs.size, bs.size)
                rs, bs = rs[:n], bs[:n]
            else:
                rs, bs = np.array([]), np.array([])
                ppy_paired = periods_per_year
        else:
            # Daily-or-lower: use original arrays so the paired NaN mask aligns
            # strategy and benchmark by position before dropping missing values.
            n = min(_r_orig.size, b_raw.size)
            if n > 1:
                paired_mask = np.isfinite(_r_orig[:n]) & np.isfinite(b_raw[:n])
                rs, bs = _r_orig[:n][paired_mask], b_raw[:n][paired_mask]
            else:
                rs, bs = np.array([]), np.array([])
            ppy_paired = periods_per_year
        if n > 1 and rs.size > 1:
            cov = np.cov(rs, bs, ddof=1)
            var_b = cov[1, 1]
            beta = _safe_div(cov[0, 1], var_b)
            # Annualised relative metrics need the same minimum window as the
            # annualised Sharpe; beta is scale-free so it stays (#1074).
            paired_too_short = (
                ppy_paired > 0 and rs.size / ppy_paired < _MIN_ANNUALIZATION_YEARS
            )
            if ppy_paired > 0 and not paired_too_short:
                rf_per_period_paired = risk_free_rate_annual / max(ppy_paired, 1)
                alpha = (
                    np.mean(rs)
                    - rf_per_period_paired
                    - beta * (np.mean(bs) - rf_per_period_paired)
                ) * ppy_paired
                active = rs - bs
                active_std = float(np.std(active, ddof=1))
                tracking_error = active_std * np.sqrt(ppy_paired)
                # Numerically zero tracking error (a benchmark replica) has no
                # active skill; the ratio would be round-off over round-off (#1455).
                if tracking_error < _MIN_ANNUAL_VOL:
                    info_ratio = np.nan
                else:
                    info_ratio = _safe_div(
                        float(np.mean(active)) * np.sqrt(ppy_paired), active_std
                    )

    return MetricReport(
        n_periods=float(_r_orig.size),
        n_bars=float(r.size),
        periods_per_year_used=float(periods_per_year),
        total_return=total_return,
        annualized_return_cagr=cagr,
        annualized_volatility=annual_vol,
        mean_return=mu,
        std_return=sigma,
        sharpe_ratio=sharpe,
        sharpe_ratio_annualized=sharpe_ann,
        sharpe_expost=sharpe_expost_val,
        sortino_ratio=sortino,
        sortino_ratio_annualized=sortino_ann,
        calmar_ratio=calmar,
        omega_ratio=omega_ratio,
        max_drawdown=max_dd,
        average_drawdown=avg_dd,
        max_drawdown_duration=float(max_dd_duration),
        recovery_time_from_max_drawdown=float(recovery_time)
        if np.isfinite(recovery_time)
        else np.nan,
        ulcer_index=ulcer_idx,
        var_95=var_95,
        cvar_95=cvar_95,
        var_99=var_99,
        cvar_99=cvar_99,
        downside_deviation=_dd_raw,
        downside_deviation_annualized=downside_dev_annualized,
        downside_bars=_downside_bars,
        sample_years=_sample_years,
        sample_too_short_to_annualize=float(_too_short),
        tail_ratio=tail_ratio,
        return_skewness=skew,
        return_kurtosis=kurt,
        win_rate=hit_rate,
        lose_rate=lose_rate,
        profit_factor=profit_factor,
        payoff_ratio=payoff_ratio,
        expectancy_per_period=expectancy,
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        turnover=turnover,
        average_holding_period=avg_holding,
        n_trades=n_trades,
        pct_long=pct_long,
        pct_short=pct_short,
        pct_neutral=pct_neutral,
        beta=beta,
        alpha=float(alpha) if np.isfinite(alpha) else np.nan,
        information_ratio=info_ratio,
        tracking_error=tracking_error,
    )
