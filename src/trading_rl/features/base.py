"""Base classes for feature engineering."""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from logger import get_logger
from trading_rl.constants import EnvMode

logger = get_logger(__name__)

# Set TRADING_RL_DEBUG_FEATURES=1 to enable out-of-range warnings on transform output.
_DEBUG_FEATURES = os.environ.get("TRADING_RL_DEBUG_FEATURES", "0") == "1"
_FEATURE_CLIP_WARN = 10.0


class NormalizationMethod(StrEnum):
    """Normalization method for features."""

    GLOBAL = "global"  # StandardScaler on full dataset (fast, potential lookahead bias)
    ROLLING = "rolling"  # Rolling window z-score (causal, slower)
    RUNNING = (
        "running"  # Welford mean/std; causal only with reset_on_session_break=True
    )
    NONE = "none"  # No normalization (let network handle it)


def _time_gap_weights(index: pd.DatetimeIndex) -> np.ndarray:
    """Seconds since the previous row, as time weights.

    The first row has no predecessor; a flat 1 s would outweigh ~1000 ticks
    of a millisecond-spaced LOB feed and pin the statistics to it, so it gets
    the median gap instead.
    """
    gaps = index.to_series().diff().dt.total_seconds().clip(lower=0.0)
    positive = gaps[gaps > 0]
    first = float(positive.median()) if len(positive) else 1.0
    return gaps.fillna(first).to_numpy(dtype=float)


def _forward_gap_weights(
    index: pd.DatetimeIndex, max_gap_seconds: float | None = None
) -> np.ndarray:
    """Seconds each value stays in force: the gap to the NEXT row.

    The last row has no successor and gets the median gap. A gap above
    ``max_gap_seconds`` (a session break) is replaced by the median gap, so an
    overnight gap is not credited to the single tick before it.
    """
    gaps = index.to_series().diff().dt.total_seconds().clip(lower=0.0).shift(-1)
    if max_gap_seconds is not None:
        gaps = gaps.where(gaps <= max_gap_seconds)
    positive = gaps[gaps > 0]
    median = float(positive.median()) if len(positive) else 1.0
    return gaps.fillna(median).to_numpy(dtype=float)


# Welford/parallel updates leave a constant series with variance of order
# (eps * mean)**2 ~ 5e-32 * mean**2 (the mean can be off by an ulp). The old
# 1e-12 * (1 + mean**2) bound was ~1e-6 * |mean| in std terms, which discarded
# real variance of high-priced levels (a 3-cent std on a 100,000 price, #1911).
_FLAT_VARIANCE_RTOL = 1e-20
# E[y^2] - E[y]^2 from cumulative sums cancels with relative error of order
# n * eps; y is shifted by the session's first value so the scale is the
# session's own displacement, not the price level.
_FLAT_CANCELLATION_RTOL = 1e-10
# A non-constant window of n values has variance >= range**2 / (2 * n), so a
# variance below 1e-12 * range**2 can only be round-off for any usable window.
_FLAT_RANGE_RTOL = 1e-12


def _is_flat(var, scale, rtol: float = _FLAT_VARIANCE_RTOL):
    """True where prior statistics carry no variance (history is constant).

    Args:
        var: Variance estimate(s).
        scale: Magnitude the round-off in ``var`` is proportional to (the mean
            for Welford statistics, the shifted mean for cumulative sums, the
            window range for rolling statistics).
        rtol: Tolerance relative to ``scale**2``.

    Returns:
        Boolean (array) that is True where ``var`` is indistinguishable from 0.
        The test is scale-free: the same relative moves read the same at a
        price of 100 and of 100,000.
    """
    return np.asarray(var) <= rtol * np.asarray(scale) ** 2


def _checked_epsilon(epsilon: float) -> float:
    """Return epsilon, or raise: a negative or NaN one turns z-scores into NaN -> 0."""
    if not (np.isfinite(epsilon) and epsilon >= 0):
        raise ValueError(f"epsilon must be finite and >= 0, got {epsilon}")
    return epsilon


class RollingWindowScaler:
    """Causal rolling window z-score normalization.

    Normalizes each value using mean/std from only the previous N values,
    preventing look-ahead bias for sequential data.
    """

    def __init__(self, window: int = 1000, min_periods: int = 1, epsilon: float = 1e-4):
        """Initialize rolling window scaler.

        Args:
            window: Size of the rolling window.
            min_periods: Minimum number of observations required to compute stats.
            epsilon: Small constant added to variance to prevent division by zero.
        """
        self.window = window
        self.min_periods = min_periods
        self.epsilon = _checked_epsilon(epsilon)
        self._fitted = False

    def fit(self, data: np.ndarray) -> "RollingWindowScaler":
        """Fit is a no-op for rolling window - stats are computed during transform."""
        self._fitted = True
        return self

    def reset(self) -> "RollingWindowScaler":
        """Reset scaler (no-op for rolling window, kept for API compatibility)."""
        return self

    def transform(self, data: np.ndarray | pd.Series) -> np.ndarray:
        """Transform using rolling window statistics.

        Args:
            data: Input data to normalize.

        Returns:
            Normalized data with same shape as input.
        """
        if not self._fitted:
            raise RuntimeError("RollingWindowScaler must be fitted before transform.")

        if isinstance(data, pd.Series):
            s = data
        else:
            s = pd.Series(data)

        # Compute rolling mean and std (causal - only looks at past)
        # Shift by 1 to ensure x_t is normalized using only previous values
        rolling_mean = (
            s.rolling(window=self.window, min_periods=self.min_periods).mean().shift(1)
        )
        rolling = s.rolling(window=self.window, min_periods=self.min_periods)
        rolling_std = rolling.std().shift(1)
        # pandas updates the rolling variance online (add/remove), so a window
        # that has become constant after large values left it reads ~1e-10
        # instead of 0, scaled by the departed values rather than the current
        # mean; _is_flat then misses it. max == min detects it exactly (#1833).
        constant_window = (rolling.max() == rolling.min()).shift(1, fill_value=False)

        # Normalize: (x - rolling_mean) / sqrt(rolling_std^2 + epsilon)
        # epsilon prevents inf/NaN on flat windows (rolling_std == 0), which
        # would otherwise be silently zeroed below and become indistinguishable
        # from a value exactly at its rolling mean.
        denom = np.sqrt(rolling_std**2 + self.epsilon)
        normalized = (s - rolling_mean) / denom
        # No prior variance (flat history): the first move would be scaled by
        # 1/sqrt(epsilon); treat it like the warm-up instead (#1394).
        # Tolerance relative to the window range, not the mean: a quiet window
        # of a 100,000 price still carries real variance (#1911).
        window_range = (rolling.max() - rolling.min()).shift(1)
        flat = (
            _is_flat(rolling_std**2, window_range, rtol=_FLAT_RANGE_RTOL)
            | constant_window.to_numpy()
        )
        normalized = normalized.where(~flat)

        n_zero_std = int((rolling_std == 0.0).sum())
        if n_zero_std:
            logger.debug(
                "rolling window scaler zero-std rows n_zero_std={} n_total={}",
                n_zero_std,
                len(s),
            )

        # Fill NaNs from insufficient window (fewer than min_periods observations)
        normalized = normalized.fillna(0.0)

        # Replace inf with 0 (e.g. a raw +-inf input value at row t: rolling_mean
        # and rolling_std are shift(1)'d so they don't yet contain it, leaving
        # denom finite and the division itself producing a literal inf that
        # fillna does not catch)
        normalized = normalized.replace([np.inf, -np.inf], 0.0)

        return normalized.values if not isinstance(data, pd.Series) else normalized

    def fit_transform(self, data: np.ndarray | pd.Series) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)


class RunningMeanStd:
    """Running mean and standard deviation using Welford's algorithm.

    This maintains cumulative statistics incrementally, using O(1) updates.
    All observations contribute equally to the final statistics — no forgetting
    of past data. This provides stable normalization with no look-ahead bias.

    This is the approach used in:
    - Stable Baselines3 (VecNormalize)
    - Ray RLLib (RunningMeanStd)
    - DeepMind's RL frameworks
    """

    def __init__(self, epsilon: float = 1e-4):
        """Initialize running statistics.

        Args:
            epsilon: Small constant to prevent division by zero.
        """
        self.mean = 0.0
        self.var = 1.0
        self.count = 0
        self.epsilon = _checked_epsilon(epsilon)
        self._fitted = False

    def reset(self) -> "RunningMeanStd":
        """Reset running statistics to initial state.

        Use this at session boundaries (e.g., market open after overnight gap)
        to prevent cross-session contamination of normalization stats.
        """
        self.mean = 0.0
        self.var = 1.0
        self.count = 0
        self._fitted = False
        return self

    def update(self, x: np.ndarray) -> "RunningMeanStd":
        """Update running statistics with new data batch.

        Uses Welford's online algorithm for numerically stable computation.

        Args:
            x: New data batch (1D array or scalar).

        Returns:
            self for chaining.
        """
        # Skip NaN/inf like the other scalers: one NaN made mean and var NaN for
        # the scaler's lifetime and transform() then mapped every row to 0.
        x = np.atleast_1d(np.asarray(x, dtype=float))
        x = x[np.isfinite(x)]
        batch_count = len(x)
        if batch_count == 0:
            return self
        batch_mean = np.mean(x)
        batch_var = np.var(x)

        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        # Update mean
        new_mean = self.mean + delta * batch_count / total_count

        # Update variance using parallel algorithm
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta**2 * self.count * batch_count / total_count

        new_var = M2 / total_count if total_count > 0 else self.var

        self.mean = float(new_mean)
        self.var = float(new_var)
        self.count = total_count
        self._fitted = True

        return self

    def fit(self, data: np.ndarray | pd.Series) -> "RunningMeanStd":
        """Fit on data by updating running statistics incrementally.

        Args:
            data: Input data to fit on.

        Returns:
            self for chaining.
        """
        if isinstance(data, pd.Series):
            data = data.values
        self.update(data)
        return self

    def transform(self, data: np.ndarray | pd.Series) -> np.ndarray:
        """Transform using current running statistics.

        Args:
            data: Input data to normalize.

        Returns:
            Normalized data with same shape as input.
        """
        if not self._fitted:
            raise RuntimeError(
                "RunningMeanStd.transform() called before fit(). Call fit() first."
            )

        if isinstance(data, pd.Series):
            s = data
        else:
            s = pd.Series(data)

        if _is_flat(self.var, self.mean):
            # Constant on the fit data: no scale to normalize by. Dividing by
            # sqrt(epsilon) would turn every later deviation into 100x its
            # raw size (#1590); map to 0 like the session-aware paths.
            zeros = pd.Series(0.0, index=s.index)
            return zeros.values if not isinstance(data, pd.Series) else zeros

        # Normalize: (x - running_mean) / sqrt(running_var + epsilon)
        normalized = (s - self.mean) / np.sqrt(self.var + self.epsilon)

        # Handle NaNs (shouldn't happen with proper data)
        normalized = normalized.fillna(0.0)

        # Replace inf with 0
        normalized = normalized.replace([np.inf, -np.inf], 0.0)

        return normalized.values if not isinstance(data, pd.Series) else normalized

    def fit_transform(self, data: np.ndarray | pd.Series) -> np.ndarray:
        """Fit and transform in one step.

        Args:
            data: Input data.

        Returns:
            Normalized data.
        """
        return self.fit(data).transform(data)

    def state_dict(self) -> dict:
        """Get current state (for checkpointing).

        Returns:
            Dictionary with mean, var, count.
        """
        return {
            "mean": self.mean,
            "var": self.var,
            "count": self.count,
        }

    def load_state_dict(self, state_dict: dict) -> "RunningMeanStd":
        """Load state from dictionary.

        Args:
            state_dict: Dictionary with mean, var, count.
        """
        self.mean = state_dict["mean"]
        self.var = state_dict["var"]
        self.count = state_dict["count"]
        self._fitted = self.count > 0
        return self


class TimeWeightedRunningMeanStd:
    """Time-weighted running mean and standard deviation.

    Statistics are weighted by time deltas between observations, not by event count.
    This is more appropriate for HFT where events cluster during high activity periods.

    For each observation x_i with time weight w_i (seconds since previous event):
        mean = sum(w_i * x_i) / sum(w_i)
        var  = sum(w_i * (x_i - mean)^2) / sum(w_i)

    This gives more importance to periods with longer duration, preventing
    clustered events from dominating the statistics.
    """

    # (timestamp, value, (mean, var, total_weight) before it) of the last fitted
    # row, whose duration is an estimate until the next fit() shows its successor.
    _tail: tuple | None = None

    def __init__(
        self,
        epsilon: float = 1e-4,
        legacy_weights: bool = False,
        max_gap_seconds: float | None = None,
    ):
        """Initialize time-weighted running statistics.

        Args:
            epsilon: Small constant to prevent division by zero.
            legacy_weights: Weight each value by the gap BEFORE it (the old
                behaviour that credits an overnight gap to the first tick after
                it) instead of the time it stayed in force.
            max_gap_seconds: In ``fit``, gaps above this are replaced by the
                median gap (session breaks).
        """
        self.legacy_weights = legacy_weights
        self.max_gap_seconds = max_gap_seconds
        self.mean = 0.0
        self.var = 1.0
        self.total_weight = 0.0  # Sum of all time weights (not event count)
        self.epsilon = _checked_epsilon(epsilon)
        self._fitted = False

    def reset(self) -> "TimeWeightedRunningMeanStd":
        """Reset running statistics to initial state."""
        self.mean = 0.0
        self.var = 1.0
        self.total_weight = 0.0
        self._fitted = False
        self._tail = None
        return self

    def update(
        self, x: np.ndarray, time_weights: np.ndarray | None = None
    ) -> "TimeWeightedRunningMeanStd":
        """Update running statistics with new data batch.

        Args:
            x: New data batch (1D array or scalar).
            time_weights: Time weights for each observation (in seconds). If None,
                uses unit weights (degrades to event-based).

        Returns:
            self for chaining.
        """
        if len(x) == 0:
            return self
        self._tail = None

        if time_weights is None:
            # Degrade to event-based if no weights provided
            time_weights = np.ones_like(x)

        # Ensure time_weights is same length as x
        if len(time_weights) != len(x):
            raise ValueError(
                f"Length mismatch: data ({len(x)}) and time_weights ({len(time_weights)})"
            )

        time_weights = np.asarray(time_weights, dtype=float)
        if not np.isfinite(time_weights).all() or (time_weights < 0).any():
            raise ValueError("Time weights must be finite and nonnegative.")

        finite = np.isfinite(np.asarray(x, dtype=float))
        if not finite.all():
            x = np.asarray(x, dtype=float)[finite]
            time_weights = np.asarray(time_weights)[finite]
            if len(x) == 0:
                return self

        batch_weight = np.sum(time_weights)
        if batch_weight == 0:
            return self

        batch_mean = np.average(x, weights=time_weights)
        batch_var = np.average((x - batch_mean) ** 2, weights=time_weights)

        delta = batch_mean - self.mean
        total_weight_new = self.total_weight + batch_weight

        # Update weighted mean
        new_mean = self.mean + delta * batch_weight / total_weight_new

        # Update weighted variance using weighted parallel algorithm
        m_a = self.var * self.total_weight
        m_b = batch_var * batch_weight
        M2 = m_a + m_b + delta**2 * self.total_weight * batch_weight / total_weight_new

        new_var = M2 / total_weight_new if total_weight_new > 0 else self.var

        self.mean = float(new_mean)
        self.var = float(new_var)
        # Plain float: numpy scalars make a checkpoint unreadable (weights_only).
        self.total_weight = float(total_weight_new)
        self._fitted = True

        return self

    def fit(
        self,
        data: np.ndarray | pd.Series,
        time_weights: np.ndarray | None = None,
    ) -> "TimeWeightedRunningMeanStd":
        """Fit on data by updating running statistics incrementally.

        A later call that continues the series replaces the estimated duration
        of the previous call's last row with the observed one (#2019).

        Args:
            data: Input data to fit on.
            time_weights: Time weights for each observation. If None, computes from
                DatetimeIndex if available, otherwise uses unit weights.

        Returns:
            self for chaining.
        """
        if isinstance(data, pd.Series):
            # Compute time weights from DatetimeIndex if not provided
            if time_weights is None and isinstance(data.index, pd.DatetimeIndex):
                if not self.legacy_weights:
                    return self._fit_forward_weighted(data)
                time_weights = _time_gap_weights(data.index)
            data = data.values

        self.update(data, time_weights)
        return self

    def _fit_forward_weighted(self, data: pd.Series) -> "TimeWeightedRunningMeanStd":
        """Fit values weighted by the time each stood, continuing the last fit."""
        if len(data) == 0:
            return self
        index, values = data.index, data.to_numpy(dtype=float)
        if self._tail is not None and index[0] >= self._tail[0]:
            last_time, last_value, stats = self._tail
            self.mean, self.var, self.total_weight = stats
            index = index.insert(0, last_time)
            values = np.insert(values, 0, last_value)
        weights = _forward_gap_weights(index, self.max_gap_seconds)
        self.update(values[:-1], weights[:-1])
        stats = (self.mean, self.var, self.total_weight)
        self.update(values[-1:], weights[-1:])
        self._tail = (index[-1], values[-1], stats)
        return self

    def transform(
        self,
        data: np.ndarray | pd.Series,
        time_weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Transform using current running statistics.

        Args:
            data: Input data to normalize.
            time_weights: Time weights for fitting if not yet fitted. Ignored during
                transform (uses fitted stats).

        Returns:
            Normalized data with same shape as input.
        """
        if not self._fitted:
            raise RuntimeError(
                "TimeWeightedRunningMeanStd.transform() called before fit(). "
                "Call fit() first."
            )

        if isinstance(data, pd.Series):
            s = data
        else:
            s = pd.Series(data)

        if _is_flat(self.var, self.mean):
            # Constant on the fit data: no scale to normalize by. Dividing by
            # sqrt(epsilon) would turn every later deviation into 100x its
            # raw size (#1590); map to 0 like the session-aware paths.
            zeros = pd.Series(0.0, index=s.index)
            return zeros.values if not isinstance(data, pd.Series) else zeros

        # Normalize: (x - running_mean) / sqrt(running_var + epsilon)
        normalized = (s - self.mean) / np.sqrt(self.var + self.epsilon)

        # Handle NaNs
        normalized = normalized.fillna(0.0)
        normalized = normalized.replace([np.inf, -np.inf], 0.0)

        return normalized.values if not isinstance(data, pd.Series) else normalized

    def fit_transform(
        self,
        data: np.ndarray | pd.Series,
        time_weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fit and transform in one step.

        Args:
            data: Input data.
            time_weights: Time weights for each observation.

        Returns:
            Normalized data.
        """
        return self.fit(data, time_weights).transform(data, time_weights)

    def state_dict(self) -> dict:
        """Get current state (for checkpointing).

        Returns:
            Dictionary with mean, var, total_weight.
        """
        return {
            "mean": self.mean,
            "var": self.var,
            "total_weight": self.total_weight,
        }

    def load_state_dict(self, state_dict: dict) -> "TimeWeightedRunningMeanStd":
        """Load state from dictionary.

        Args:
            state_dict: Dictionary with mean, var, total_weight.
        """
        self.mean = state_dict["mean"]
        self.var = state_dict["var"]
        self.total_weight = state_dict["total_weight"]
        self._fitted = self.total_weight > 0
        self._tail = None
        return self


# Normalisation settings a feature-set YAML may pin once at the top level as the
# default for every feature entry (an entry's own value wins). Both loaders use
# this tuple so a key accepted by one is not silently ignored by the other.
NORMALIZATION_DEFAULT_KEYS: tuple[str, ...] = (
    "normalization_method",
    "rolling_window",
    "reset_on_session_break",
    "session_break_threshold_hours",
    "use_time_weights",
    "normalization_epsilon",
    "normalization_min_periods",
    "legacy_time_weights",
)


@dataclass
class FeatureConfig:
    """Configuration for a single feature.

    Attributes:
        name: Name of the feature (e.g., "log_return")
        feature_type: Type identifier for the feature class (e.g., "log_return")
        params: Additional parameters for feature creation
        normalize: Whether to apply z-score normalization
        normalization_method: How to normalize:
            - "global": StandardScaler on full dataset (fast, potential lookahead bias)
            - "rolling": Rolling window z-score (causal, slower, adapts to regimes)
            - "running": Running mean/std (Welford's algorithm, stable, used in Stable Baselines/RLLib).
              Causal only with reset_on_session_break=True (per-session online stats);
              with reset_on_session_break=False it is a train-fit mode: the stats
              are frozen on the whole training frame, like "global"
            - "none": No normalization (let network handle it)
        rolling_window: Window size for rolling normalization (only used when method="rolling")
        reset_on_session_break: For running/rolling normalization, reset stats at session boundaries
            (e.g., overnight/weekend gaps) to prevent cross-session contamination.
        session_break_threshold_hours: Minimum time gap (in hours) to consider a session break.
            Default: 1.0 hour (accounts for lunch gaps vs overnight gaps).
        use_time_weights: If True, weight observations by time delta between events
            (continuous-time normalization). If False, weight by event count (event-time).
            Only applies to "running" normalization. Default: False.
        normalization_epsilon: Added to the variance before dividing (rolling and
            running methods). The default floors the standard deviation at 0.01,
            which flattens features whose own deviation is smaller: book slopes
            (about 1e-4) come out near zero instead of with unit scale. Use a value
            well below the feature's variance, e.g. 1e-12, for those. Changing it
            changes the observations, so existing checkpoints need retraining.
        normalization_min_periods: Session-aware running and rolling normalisation
            output 0 until this many prior observations exist in the session (1 =
            old behaviour, where tick two or three is scaled by 1/sqrt(epsilon)).
        legacy_time_weights: Use the old time weights (gap before each value).
        output_name: Optional custom output column name
        domain: Feature domain tag used for experiment-mode validation.
            Supported values: "shared", "mft", "hft".
    """

    name: str
    feature_type: str
    params: dict[str, Any] | None = None
    normalize: bool = True
    normalization_method: str = (
        NormalizationMethod.RUNNING
    )  # Default to running (causal with the default session reset)
    rolling_window: int = 1000
    reset_on_session_break: bool = True  # Reset stats at overnight/weekend gaps
    session_break_threshold_hours: float = 1.0  # 1 hour gap = session break
    use_time_weights: bool = False  # Default: event-based
    normalization_epsilon: float = 1e-4
    output_name: str | None = None
    domain: str = EnvMode.SHARED
    # Session-aware running stats are undefined after one observation: the
    # variance is 0, so the second tick would be scaled by 1/sqrt(epsilon).
    # Rows with fewer prior observations read 0. 1 reproduces the old output.
    normalization_min_periods: int = 10
    # Time-weighted running stats: True weights each value by the gap before it
    # (old behaviour) instead of the time it stayed in force.
    legacy_time_weights: bool = False

    def get_output_name(self) -> str:
        """Return the output column name, applying the default prefix when not set."""
        return self.output_name or f"feature_{self.name}"

    def __post_init__(self):
        if self.params is None:
            self.params = {}
        if self.output_name is None:
            self.output_name = f"feature_{self.name}"
        # PyYAML reads "1e-12" (no decimal point) as a string.
        self.normalization_epsilon = float(self.normalization_epsilon)
        self.normalization_min_periods = int(self.normalization_min_periods)
        if self.normalization_min_periods < 1:
            raise ValueError("normalization_min_periods must be >= 1")
        # A threshold <= 0 makes every distinct timestamp a session (0) or
        # switches session resets off entirely (negative), silently (#1783).
        self.session_break_threshold_hours = float(self.session_break_threshold_hours)
        if not self.session_break_threshold_hours > 0:
            raise ValueError(
                "session_break_threshold_hours must be > 0, "
                f"got {self.session_break_threshold_hours}"
            )
        self.domain = str(self.domain).lower().strip()
        self.normalization_method = str(self.normalization_method).lower().strip()
        if self.domain not in set(EnvMode):
            raise ValueError(
                f"Invalid feature domain '{self.domain}'. "
                f"Supported values: {sorted(EnvMode)}"
            )
        if self.normalization_method not in set(NormalizationMethod):
            raise ValueError(
                f"Invalid normalization_method '{self.normalization_method}'. "
                f"Supported values: {sorted(NormalizationMethod)}"
            )
        self.rolling_window = int(self.rolling_window)
        # A rolling z-score needs two prior rows for a sample std; a smaller
        # window gives NaN on every row, which is filled to a dead 0 column
        # (#1766). Other methods ignore the field.
        if (
            self.normalize
            and self.normalization_method == NormalizationMethod.ROLLING
            and self.rolling_window < 2
        ):
            raise ValueError(
                f"rolling_window must be >= 2 for rolling normalization, "
                f"got {self.rolling_window}"
            )


class Feature(ABC):
    """Base class for all feature implementations.

    Features should:
    - Implement compute() to calculate raw feature values
    - Support fit/transform pattern for normalization
    - Handle missing values appropriately
    - Document what columns they require
    """

    def __init__(self, config: FeatureConfig):
        self.config = config
        self.scaler: (
            StandardScaler
            | RollingWindowScaler
            | RunningMeanStd
            | TimeWeightedRunningMeanStd
            | None
        ) = None
        if (
            config.normalize
            and config.normalization_method == NormalizationMethod.GLOBAL
        ):
            self.scaler = StandardScaler()
        elif (
            config.normalize
            and config.normalization_method == NormalizationMethod.ROLLING
        ):
            self.scaler = RollingWindowScaler(
                window=config.rolling_window,
                # pandas rejects min_periods > window (#1393)
                min_periods=min(
                    config.normalization_min_periods, config.rolling_window
                ),
                epsilon=config.normalization_epsilon,
            )
        elif (
            config.normalize
            and config.normalization_method == NormalizationMethod.RUNNING
        ):
            if config.use_time_weights:
                self.scaler = TimeWeightedRunningMeanStd(
                    epsilon=config.normalization_epsilon,
                    legacy_weights=config.legacy_time_weights,
                    max_gap_seconds=config.session_break_threshold_hours * 3600.0,
                )
            else:
                self.scaler = RunningMeanStd(epsilon=config.normalization_epsilon)

    @abstractmethod
    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute the raw feature values.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            Series with raw feature values (not normalized)
        """
        pass

    @abstractmethod
    def required_columns(self) -> list[str]:
        """Return list of required columns from input DataFrame.

        Returns:
            List of column names required for this feature
        """
        pass

    def fit(self, df: pd.DataFrame) -> "Feature":
        """Fit normalization parameters on training data.

        Args:
            df: Training DataFrame

        Returns:
            self for chaining
        """
        if self.scaler is not None:
            raw_values = self.compute(df)
            if isinstance(self.scaler, StandardScaler):
                # StandardScaler: fit on all training data
                valid_values = raw_values.dropna().values.reshape(-1, 1)
                if len(valid_values) > 0:
                    self.scaler.fit(valid_values)
            elif isinstance(
                self.scaler,
                RollingWindowScaler | RunningMeanStd | TimeWeightedRunningMeanStd,
            ):
                # RollingWindowScaler, RunningMeanStd, TimeWeightedRunningMeanStd: fit updates stats
                self.scaler.fit(raw_values)
        return self

    def transform(self, df: pd.DataFrame) -> pd.Series:
        """Transform data using fitted normalization parameters.

        Args:
            df: DataFrame to transform

        Returns:
            Series with transformed (normalized) feature values
        """
        raw_values = self.compute(df)

        if self.scaler is not None:
            if isinstance(self.scaler, TimeWeightedRunningMeanStd):
                # Time-weighted: transform with time-aware handling
                if self.config.reset_on_session_break:
                    result = self._transform_session_aware_time_weighted(raw_values)
                else:
                    normalized = self.scaler.transform(raw_values)
                    result = pd.Series(normalized, index=raw_values.index, dtype=float)
            elif (
                isinstance(self.scaler, RunningMeanStd)
                and self.config.reset_on_session_break
            ):
                # Session-aware running normalization: reset at overnight/weekend gaps
                result = self._transform_session_aware(raw_values)
            elif (
                isinstance(self.scaler, RollingWindowScaler)
                and self.config.reset_on_session_break
            ):
                result = self._transform_session_aware_rolling(raw_values)
            elif isinstance(self.scaler, RollingWindowScaler | RunningMeanStd):
                # RollingWindowScaler and non-session-aware RunningMeanStd handle NaNs internally
                normalized = self.scaler.transform(raw_values)
                result = pd.Series(normalized, index=raw_values.index, dtype=float)
            else:
                # StandardScaler: normalize non-null values
                result = pd.Series(index=raw_values.index, dtype=float)
                valid_mask = ~raw_values.isna()

                if valid_mask.any():
                    valid_values = raw_values[valid_mask].values.reshape(-1, 1)
                    normalized = self.scaler.transform(valid_values).flatten()
                    result[valid_mask] = normalized
        else:
            result = raw_values

        if _DEBUG_FEATURES:
            finite = result.dropna()
            if len(finite) > 0:
                abs_max = finite.abs().max()
                if abs_max > _FEATURE_CLIP_WARN:
                    logger.warning(
                        "feature {} transform output abs_max={} exceeds {} "
                        "— possible gradient explosion risk",
                        self.config.name,
                        abs_max,
                        _FEATURE_CLIP_WARN,
                    )
        return result

    def _transform_session_aware(self, raw_values: pd.Series) -> pd.Series:
        """Transform with session resets for running normalization.

        Detects session breaks (overnight/weekend gaps) and resets running stats
        at each boundary. This prevents overnight gap prices from distorting
        morning normalization statistics.

        Args:
            raw_values: Raw feature values. A non-datetime index is treated
                as a single session.

        Returns:
            Normalized series with same index as input
        """
        # A non-datetime index has no session gaps to detect, so
        # detect_session_breaks returns [0] and the whole frame is normalized
        # online as one session. Falling back to the frozen scaler instead
        # would z-score every row with statistics of later training rows.
        from trading_rl.features.utils import detect_session_breaks

        # Detect session breaks
        session_starts = detect_session_breaks(
            raw_values.index,
            threshold_hours=self.config.session_break_threshold_hours,
        )

        # Normalize each session independently
        all_normalized = []

        for i in range(len(session_starts)):
            start_idx = session_starts[i]
            end_idx = (
                session_starts[i + 1]
                if i + 1 < len(session_starts)
                else len(raw_values)
            )

            if start_idx >= len(raw_values):
                break

            session_data = raw_values.iloc[start_idx:end_idx]

            # Swap in a throwaway scaler for this session so self.scaler is never
            # mutated as a side effect of transform().
            saved_scaler = self.scaler
            self.scaler = RunningMeanStd(epsilon=saved_scaler.epsilon)
            try:
                normalized_session = self._transform_running_session_online(
                    session_data
                )
            finally:
                self.scaler = saved_scaler
            all_normalized.append(normalized_session)

        # Concatenate all sessions
        if all_normalized:
            result = pd.concat(all_normalized)
            return result
        else:
            # Fallback: no sessions detected
            normalized = self.scaler.transform(raw_values)
            return pd.Series(normalized, index=raw_values.index, dtype=float)

    def _transform_session_aware_rolling(self, raw_values: pd.Series) -> pd.Series:
        """Apply rolling normalization independently within each session."""
        if not isinstance(raw_values.index, pd.DatetimeIndex):
            normalized = self.scaler.transform(raw_values)
            return pd.Series(normalized, index=raw_values.index, dtype=float)

        from trading_rl.features.utils import detect_session_breaks

        session_starts = detect_session_breaks(
            raw_values.index,
            threshold_hours=self.config.session_break_threshold_hours,
        )
        sessions = []
        for i, start_idx in enumerate(session_starts):
            end_idx = (
                session_starts[i + 1]
                if i + 1 < len(session_starts)
                else len(raw_values)
            )
            if start_idx >= len(raw_values):
                break
            session = raw_values.iloc[start_idx:end_idx]
            normalized = self.scaler.transform(session)
            sessions.append(pd.Series(normalized, index=session.index, dtype=float))

        return pd.concat(sessions) if sessions else raw_values.astype(float)

    def _transform_session_aware_time_weighted(
        self, raw_values: pd.Series
    ) -> pd.Series:
        """Transform with session resets for time-weighted running normalization.

        Similar to _transform_session_aware but uses time-weighted statistics.

        Args:
            raw_values: Raw feature values. A non-datetime index is treated
                as a single session.

        Returns:
            Normalized series with same index as input
        """
        # A non-datetime index has no session gaps to detect, so
        # detect_session_breaks returns [0] and the whole frame is normalized
        # online as one session. Falling back to the frozen scaler instead
        # would z-score every row with statistics of later training rows.
        from trading_rl.features.utils import detect_session_breaks

        # Detect session breaks
        session_starts = detect_session_breaks(
            raw_values.index,
            threshold_hours=self.config.session_break_threshold_hours,
        )

        # Normalize each session independently
        all_normalized = []

        for i in range(len(session_starts)):
            start_idx = session_starts[i]
            end_idx = (
                session_starts[i + 1]
                if i + 1 < len(session_starts)
                else len(raw_values)
            )

            if start_idx >= len(raw_values):
                break

            session_data = raw_values.iloc[start_idx:end_idx]

            # Swap in a throwaway scaler for this session so self.scaler is never
            # mutated as a side effect of transform().
            saved_scaler = self.scaler
            self.scaler = TimeWeightedRunningMeanStd(
                epsilon=saved_scaler.epsilon, legacy_weights=saved_scaler.legacy_weights
            )
            try:
                normalized_session = self._transform_time_weighted_session_online(
                    session_data
                )
            finally:
                self.scaler = saved_scaler
            all_normalized.append(normalized_session)

        # Concatenate all sessions
        if all_normalized:
            result = pd.concat(all_normalized)
            return result
        else:
            # Fallback: no sessions detected
            normalized = self.scaler.transform(raw_values)
            return pd.Series(normalized, index=raw_values.index, dtype=float)

    def _transform_running_session_online(self, session_data: pd.Series) -> pd.Series:
        """Normalize one session using cumulative stats within that session."""
        vals = session_data.to_numpy(dtype=float)
        n = len(vals)
        if n == 0:
            return pd.Series([], index=session_data.index, dtype=float)

        nan_mask = ~np.isfinite(vals)
        valid = ~nan_mask
        # The z-score is shift-invariant; shifting by the first finite value
        # removes the price level from E[x^2] - E[x]^2, whose cancellation
        # error otherwise scales with mean**2 and swamps the variance of a
        # quiet high-priced series (#1911).
        if valid.any():
            vals = vals - vals[np.argmax(valid)]
        clean = np.where(valid, vals, 0.0)

        # Causal cumulative sums: stats at index t use only vals[0..t-1].
        running_sum = np.zeros(n)
        running_sum_sq = np.zeros(n)
        counts = np.zeros(n)
        running_sum[1:] = np.cumsum(clean[:-1])
        running_sum_sq[1:] = np.cumsum(clean[:-1] ** 2)
        counts[1:] = np.cumsum(valid[:-1])

        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(counts > 0, running_sum / counts, 0.0)
            var = np.where(counts > 0, running_sum_sq / counts - mean**2, 0.0)
            var = np.maximum(var, 0.0)
            epsilon = self.scaler.epsilon
            min_periods = max(self.config.normalization_min_periods, 1)
            normalized = np.where(
                (counts >= min_periods)
                & ~nan_mask
                & ~_is_flat(var, mean, rtol=_FLAT_CANCELLATION_RTOL),
                (vals - mean) / np.sqrt(var + epsilon),
                0.0,
            )

        normalized = np.where(np.isfinite(normalized), normalized, 0.0)
        return pd.Series(normalized, index=session_data.index, dtype=float)

    def _transform_time_weighted_session_online(
        self, session_data: pd.Series
    ) -> pd.Series:
        """Normalize one session using cumulative time-weighted stats."""
        normalized_values: list[float] = []
        values = session_data.astype(float)
        legacy = getattr(self.scaler, "legacy_weights", False)
        min_periods = max(self.config.normalization_min_periods, 1)

        if isinstance(values.index, pd.DatetimeIndex):
            weights = _time_gap_weights(values.index)
        else:
            weights = np.ones(len(values), dtype=float)

        n_updates = 0
        prev_value = None
        for value, weight in zip(values, weights, strict=False):
            if not legacy and prev_value is not None:
                # x_{i-1} stood for t_i - t_{i-1}; that gap is only known now.
                self.scaler.update(
                    np.asarray([prev_value], dtype=float),
                    np.asarray([weight], dtype=float),
                )
                n_updates += 1
            prev_value = value if np.isfinite(value) else None

            if not np.isfinite(value):
                normalized_values.append(0.0)
                continue

            # Normalize using pre-update stats so x_t is not included in its own
            # weighted mean/std estimate. Update after to keep the estimator causal.
            total_weight = getattr(self.scaler, "total_weight", 0.0)
            if (
                total_weight <= 0.0
                or n_updates < min_periods
                or _is_flat(self.scaler.var, self.scaler.mean)
            ):
                normalized = 0.0
            else:
                normalized = (value - self.scaler.mean) / np.sqrt(
                    self.scaler.var + self.scaler.epsilon
                )
                if not np.isfinite(normalized):
                    normalized = 0.0

            if legacy:
                self.scaler.update(
                    np.asarray([value], dtype=float),
                    np.asarray([weight], dtype=float),
                )
                n_updates += 1
            normalized_values.append(float(normalized))

        return pd.Series(normalized_values, index=session_data.index, dtype=float)

    def fit_transform(self, df: pd.DataFrame) -> pd.Series:
        """Fit and transform in one step.

        Args:
            df: Training DataFrame

        Returns:
            Series with transformed feature values
        """
        return self.fit(df).transform(df)

    def get_output_name(self) -> str:
        """Get the output column name for this feature.

        Returns:
            Output column name
        """
        return self.config.output_name or f"feature_{self.config.name}"
