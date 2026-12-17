"""Feature selector using IC/ICIR framework for offline pre-selection.

Implements an Information Coefficient (IC) based feature scoring pipeline
that aligns with standard factor research practice in quantitative finance:

- IC: rank correlation between each feature and forward returns, computed
  rolling over time windows.
- ICIR (Information Coefficient Information Ratio): mean IC divided by IC
  standard deviation — a single principled score that captures both signal
  strength and consistency.
- Conditional IC: after selecting a feature, regress its signal out of
  remaining candidates and score the residuals. This replaces pairwise
  correlation as the redundancy criterion.

The selection procedure is offline: it runs once, produces a reduced feature
YAML, and the training pipeline loads that file directly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from logger import get_logger
from trading_rl.constants import EnsembleMethod
from trading_rl.evaluation.asset_meta import write_asset_meta
from trading_rl.features.base import FeatureConfig
from trading_rl.features.pipeline import FeaturePipeline

logger = get_logger(__name__)


@dataclass(frozen=True)
class FeatureSelectionResult:
    """Result of a feature selection run."""

    selected_configs: list[FeatureConfig]
    scores: pd.DataFrame
    ic_series: dict[str, pd.Series]
    correlation_matrix: pd.DataFrame
    selected_names: list[str]
    top_k: int
    icir_threshold: float


@dataclass
class FeatureSelectorConfig:
    """Configuration for IC/ICIR-based feature selection.

    Attributes:
        top_k: Maximum number of features to select.
        horizon: Forward return horizon for the proxy target.
        icir_threshold: Minimum absolute ICIR for a feature to be considered.
            Features below this threshold are excluded before redundancy
            filtering. Default 0.02 aligns with common factor research
            practice.
        corr_threshold: Maximum absolute correlation threshold for the
            conditional IC redundancy filter. Not used in the new IC-based
            pipeline; retained for backward compatibility.
        window_size: Rolling window size for IC computation. If None, IC
            is computed on the full validation split (no rolling).
        ic_decay_horizons: List of horizons at which to compute IC decay.
            If non-empty, IC is computed at each horizon and the decay
            curve is reported in the scores table.
        train_size: Number of rows for the training split.
        validation_size: Number of rows for the validation split.
        use_multi_horizon: If True, use composite multi-horizon scoring.
            Features are scored across all ic_decay_horizons and combined
            using horizon_weights.
        horizon_weights: Weights for each horizon in multi-horizon scoring.
            Must match length of ic_decay_horizons. If None, uses equal weights.
        use_cross_validation: If True, use time-series cross-validation
            for robust feature ranking instead of single train/val split.
        n_cv_splits: Number of CV splits for time-series cross-validation.
        cv_test_size: Size of each validation fold in CV.
        cv_gap: Gap between training and validation periods in CV.
        ensemble_method: Method for ensemble selection across CV splits:
            "majority": Features selected by majority of splits
            "rank_average": Average rankings across splits
            "weighted": Weighted by ICIR scores
        enable_hyperparameter_search: If True, perform grid search for
            optimal hyperparameters (icir_threshold, top_k, horizon). Each
            candidate is scored by the out-of-fold IC of an equal-weight,
            sign-aligned composite of its selected features. The selection is
            re-run on each time-ordered fold's training rows and scored on the
            fold's held-out block, all inside the training data (#1498).
        hyperparameter_grid: Dictionary of hyperparameters to search.
            Keys: "icir_threshold", "top_k", "horizon"
            Values: List of values to try.
    """

    top_k: int = 12
    horizon: int = 1
    icir_threshold: float = 0.02
    corr_threshold: float = 0.85
    window_size: int | None = None
    ic_decay_horizons: list[int] = field(default_factory=lambda: [1, 5, 10, 20])
    train_size: int = 15000
    validation_size: int | None = None
    use_multi_horizon: bool = False
    horizon_weights: list[float] | None = None
    use_cross_validation: bool = False
    n_cv_splits: int = 5
    cv_test_size: int = 1000
    cv_gap: int = 100
    ensemble_method: EnsembleMethod = EnsembleMethod.RANK_AVERAGE
    enable_hyperparameter_search: bool = False
    hyperparameter_grid: dict[str, list[Any]] = field(default_factory=dict)

    def __post_init__(self):
        """Validate configuration."""
        # A forward horizon of 0 makes the target identically zero and a
        # negative one turns it into a past return, so both silently produce
        # a wrong selection rather than an error (#1591).
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if any(h < 1 for h in self.ic_decay_horizons):
            raise ValueError(
                f"ic_decay_horizons must all be >= 1, got {self.ic_decay_horizons}"
            )
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")

        if self.use_multi_horizon:
            if not self.ic_decay_horizons:
                raise ValueError(
                    "ic_decay_horizons must be non-empty when use_multi_horizon=True"
                )
            if self.horizon_weights is not None:
                if len(self.horizon_weights) != len(self.ic_decay_horizons):
                    raise ValueError(
                        f"horizon_weights length ({len(self.horizon_weights)}) "
                        f"must match ic_decay_horizons length ({len(self.ic_decay_horizons)})"
                    )
            if self.horizon_weights is None:
                # Equal weights by default
                self.horizon_weights = [1.0 / len(self.ic_decay_horizons)] * len(
                    self.ic_decay_horizons
                )

        if self.use_cross_validation:
            if self.n_cv_splits < 2:
                raise ValueError("n_cv_splits must be >= 2 for cross-validation")
            if self.cv_test_size <= 0:
                raise ValueError("cv_test_size must be > 0")
            if self.cv_gap < 0:
                raise ValueError("cv_gap must be >= 0")

        try:
            self.ensemble_method = EnsembleMethod(self.ensemble_method)
        except ValueError as err:
            raise ValueError(
                f"ensemble_method must be one of {[e.value for e in EnsembleMethod]}, "
                f"got '{self.ensemble_method}'"
            ) from err

        if self.enable_hyperparameter_search:
            valid_keys = {"icir_threshold", "top_k", "horizon"}
            for key in self.hyperparameter_grid:
                if key not in valid_keys:
                    raise ValueError(
                        f"Invalid hyperparameter key '{key}'. Valid keys: {valid_keys}"
                    )
            # Multi-horizon selection reads ic_decay_horizons, never horizon, so
            # a horizon grid would leave the selection unchanged and only move
            # the scoring target (#1771).
            if self.use_multi_horizon and "horizon" in self.hyperparameter_grid:
                raise ValueError(
                    "hyperparameter_grid['horizon'] has no effect when "
                    "use_multi_horizon=True; tune ic_decay_horizons instead"
                )
            for key in ("horizon", "top_k"):
                bad = [v for v in self.hyperparameter_grid.get(key, []) if v < 1]
                if bad:
                    raise ValueError(
                        f"hyperparameter_grid['{key}'] values must be >= 1, got {bad}"
                    )


def _resolve_price_series(df: pd.DataFrame) -> pd.Series:
    """Resolve a price series for proxy target computation."""
    if "close" in df.columns:
        return df["close"].astype(float)
    if {"bid_px_00", "ask_px_00"}.issubset(df.columns):
        return ((df["bid_px_00"] + df["ask_px_00"]) / 2.0).astype(float)
    raise ValueError(
        "Feature selection requires either 'close' or "
        "'bid_px_00'/'ask_px_00' columns to define proxy targets."
    )


def _build_proxy_target(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Build a forward log-return proxy target."""
    price = _resolve_price_series(df)
    target = np.log(price.shift(-horizon) / price)
    return target.rename(f"target_log_return_h{horizon}")


def _attach_target(
    features: pd.DataFrame,
    positions: np.ndarray,
    frame: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Append the proxy target to features, paired by row position.

    ``features`` holds the rows of ``frame`` at ``positions`` (as returned by
    ``FeaturePipeline.transform_split``). A label join (``pd.concat(axis=1)``)
    raises or mis-pairs when timestamps repeat, as they do in order-book data
    (#1773). NaN rows are kept; callers drop them.

    Args:
        features: Feature rows taken from ``frame``.
        positions: Position in ``frame`` of each row of ``features``.
        frame: Raw rows the target is built on.
        horizon: Forward-return horizon of the proxy target.

    Returns:
        ``features`` with the target as its last column.
    """
    target = _build_proxy_target(frame, horizon)
    return features.assign(**{str(target.name): target.to_numpy()[positions]})


def _ic_tstat(ic_series: pd.Series, window_size: int | None) -> float:
    """t-statistic of the mean IC from non-overlapping windows.

    The rolling IC advances one row at a time, so consecutive values share
    window_size - 1 rows; dividing by sqrt(len(ic_series)) overstated the
    evidence by roughly sqrt(window_size) (#1412). Subsampling every
    window_size-th value gives approximately independent observations.
    """
    step = int(window_size) if window_size and window_size > 1 else 1
    sub = ic_series.iloc[::step]
    n = len(sub)
    sd = sub.std()
    if n <= 1 or not (sd > 1e-10):
        return 0.0
    return float(sub.mean() / (sd / np.sqrt(n)))


def _compute_ic_series(
    feature: pd.Series,
    target: pd.Series,
    window_size: int | None = None,
) -> pd.Series:
    """Compute rolling IC (Spearman rank correlation) between feature and target.

    Args:
        feature: Feature values, indexed by time.
        target: Forward return values, aligned with feature index.
        window_size: Rolling window size. If None, compute a single IC
            value over the full series.

    Returns:
        Series of IC values. If window_size is None, returns a single-element
        series. If window_size is set, returns a rolling series. Fewer than 10
        aligned rows give an empty series: there is no IC to report, and a
        made-up 0.0 would read as a measurement (#1595). Windows where the
        feature is constant count as IC 0.0 (#1778).
    """
    aligned = pd.concat([feature, target], axis=1).dropna()
    if len(aligned) < 10:
        return pd.Series(dtype=float)

    if window_size is not None and window_size > len(aligned):
        # No full rolling window fits: every IC would be NaN and the feature
        # would silently score 0 (#1454). Use a single full-sample IC instead.
        logger.warning(
            "window_size={} exceeds {} usable rows; falling back to full-sample IC",
            window_size,
            len(aligned),
        )
        window_size = None

    if window_size is None or window_size <= 1:
        ic = aligned.iloc[:, 0].corr(aligned.iloc[:, 1], method="spearman")
        return pd.Series([float(ic) if pd.notna(ic) else 0.0], index=[aligned.index[0]])

    # Look the target up by position. Order-book timestamps repeat, and a label
    # lookup returns every row sharing one, which pairs features with other rows.
    positional = aligned.reset_index(drop=True)
    feat, tgt = positional.iloc[:, 0], positional.iloc[:, 1]
    rolling_ic = feat.rolling(window_size).apply(
        lambda w: w.rank().corr(tgt.loc[w.index].rank()), raw=False
    )
    # A window where the feature is constant has no rank information: score it
    # as IC 0 rather than dropping it. Dropping kept only the few overlapping
    # windows that straddle a value change, so a piecewise-constant feature
    # (hour_sin on event-level data) got an ICIR from a tiny, autocorrelated
    # subsample, about 3x that of pure noise (#1778). max == min is exact,
    # where a rolling std can leave round-off on a constant window.
    constant = feat.rolling(window_size).max() == feat.rolling(window_size).min()
    rolling_ic = rolling_ic.mask(constant.to_numpy(), 0.0)
    rolling_ic.index = aligned.index
    return rolling_ic.dropna()


def _nan_mean(values: list[float]) -> float:
    """Mean ignoring NaN; NaN (without a warning) when every value is NaN."""
    arr = np.asarray(values, dtype=float)
    finite = arr[~np.isnan(arr)]
    return float(finite.mean()) if finite.size else float("nan")


def _warn_if_val_ic_missing(val_mean_ics: list[float], label: str) -> None:
    """Warn once per score table when validation ICs could not be computed."""
    n_missing = int(np.isnan(np.asarray(val_mean_ics, dtype=float)).sum())
    if n_missing:
        logger.warning(
            "Validation split too short to compute an IC for {} of {} features "
            "({}); val_mean_ic and ic_stability set to NaN",
            n_missing,
            len(val_mean_ics),
            label,
        )


def _build_icir_score_table(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    window_size: int | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Build per-feature IC/ICIR scoring table.

    For each feature, computes:
    - mean_ic: mean of rolling IC values on the training split
    - ic_std: standard deviation of rolling IC values
    - icir: mean_ic / ic_std (Information Coefficient Information Ratio)
    - ic_tstat: approximate t-statistic from non-overlapping windows (#1412)
    - ic_positive_ratio: fraction of rolling windows with IC > 0
    - val_mean_ic: mean IC on the validation split (out-of-sample stability check)
    - ic_stability: abs difference between train and val mean IC

    Primary scoring uses the training split so that the validation split
    remains clean for model comparison and is not contaminated by feature
    selection.

    Args:
        train_frame: Training DataFrame with feature and target columns.
        val_frame: Validation DataFrame with feature and target columns.
        window_size: Rolling window size for IC computation.

    Returns:
        Tuple of (scores DataFrame sorted by ICIR descending, IC series dict).
    """
    target_col = next(col for col in train_frame.columns if col.startswith("target_"))
    feature_cols = [col for col in train_frame.columns if col != target_col]
    train_target = train_frame[target_col]

    ic_series_dict: dict[str, pd.Series] = {}
    rows: list[dict[str, float | str]] = []

    for feat in feature_cols:
        # Compute IC series on training split (primary scoring)
        ic_series = _compute_ic_series(train_frame[feat], train_target, window_size)
        ic_series_dict[feat] = ic_series

        ic_std_raw = ic_series.std()  # NaN when n=1 (window_size=None)
        if len(ic_series) == 0:
            mean_ic = 0.0
            ic_std = 1e-10
            icir = 0.0
            ic_tstat = 0.0
            ic_positive_ratio = 0.0
        elif not (ic_std_raw > 1e-10):
            # Single observation (window_size=None) or zero variance: ICIR is
            # undefined; use mean_ic directly so the feature is not silently zeroed.
            mean_ic = float(ic_series.mean())
            ic_std = 1e-10
            icir = mean_ic
            ic_tstat = 0.0
            ic_positive_ratio = float(ic_series.gt(0).mean())
        else:
            mean_ic = float(ic_series.mean())
            ic_std = float(ic_std_raw)
            icir = mean_ic / ic_std
            ic_tstat = _ic_tstat(ic_series, window_size)
            ic_positive_ratio = float((ic_series > 0).mean())

        # Compute validation IC for out-of-sample stability reporting only
        val_target = val_frame[target_col]
        val_ic = _compute_ic_series(val_frame[feat], val_target, window_size)
        val_mean_ic = float(val_ic.mean()) if len(val_ic) > 0 else float("nan")

        rows.append(
            {
                "feature": feat,
                "mean_ic": mean_ic,
                "ic_std": float(ic_std),
                "icir": float(icir),
                "ic_tstat": float(ic_tstat),
                "ic_positive_ratio": ic_positive_ratio,
                "val_mean_ic": val_mean_ic,
                "ic_stability": abs(mean_ic - val_mean_ic),
            }
        )

    _warn_if_val_ic_missing([row["val_mean_ic"] for row in rows], "single horizon")
    scores = (
        pd.DataFrame(rows)
        .sort_values("icir", ascending=False, key=abs)
        .reset_index(drop=True)
    )

    return scores, ic_series_dict


def _residual_icir(
    residual: pd.Series, target: pd.Series, window_size: int | None
) -> float:
    """ICIR of one residualized candidate against one target."""
    ic_series = _compute_ic_series(residual, target, window_size=window_size)
    if len(ic_series) == 0:
        return 0.0
    mean_ic = float(ic_series.mean())
    ic_std = float(ic_series.std())
    # With window_size=None there is only one IC observation so std is NaN;
    # fall back to |mean_ic| as the criterion to stay consistent with icir_threshold.
    score = mean_ic / ic_std if (ic_std > 1e-10 and len(ic_series) > 1) else mean_ic
    return score if np.isfinite(score) else 0.0


def _select_features_conditional_ic(
    scores: pd.DataFrame,
    feature_data: pd.DataFrame,
    target: pd.Series | dict[int, pd.Series],
    top_k: int,
    icir_threshold: float = 0.02,
    window_size: int | None = None,
    horizon_weights: list[float] | None = None,
) -> list[str]:
    """Greedy selection using conditional IC for redundancy filtering.

    After selecting a feature, its linear signal is regressed out of all
    remaining candidates, and IC/ICIR is recomputed on the residuals. This
    ensures that features are selected for their incremental alpha contribution,
    not just their pairwise correlation with already-selected features.

    Args:
        scores: DataFrame sorted by ICIR descending.
        feature_data: Validation feature DataFrame (aligned with target).
        target: Forward return target series, or a mapping of horizon to
            target (each indexed like ``feature_data``) when ``scores`` holds
            multi-horizon composite ICIRs. The residual ICIR is then the same
            weighted composite over those horizons (#1588).
        top_k: Maximum number of features to select.
        icir_threshold: Minimum absolute ICIR to be considered.
        window_size: Rolling window for the residual ICIR, the same one that
            produced ``scores`` so both sides of the threshold share a scale
            (#1342). None keeps the single full-sample IC.
        horizon_weights: Weights of the horizons in ``target`` when it is a
            mapping, in its iteration order. None means equal weights.

    Returns:
        List of selected feature names, in selection order.
    """
    from sklearn.linear_model import LinearRegression

    selected: list[str] = []
    remaining_features = list(scores["feature"])
    residual_data = feature_data.copy()
    original_scores = scores.set_index("feature")["icir"].to_dict()
    targets = target if isinstance(target, dict) else None
    weights = (
        list(horizon_weights)
        if targets is not None and horizon_weights is not None
        else [1.0] * len(targets or ())
    )

    def _candidate_score(candidate: str) -> float:
        if not selected:
            return float(original_scores.get(candidate, 0.0))
        # Nothing but round-off left once the selected features are removed.
        if residual_data[candidate].std() <= 1e-8 * feature_data[candidate].std():
            return 0.0
        residual = residual_data[candidate]
        if targets is None:
            return _residual_icir(residual, target, window_size)
        # Same weighted composite as _build_multi_horizon_score_table, which
        # also leaves out a horizon with no usable target rows.
        total = weighted = 0.0
        for h_target, weight in zip(targets.values(), weights, strict=False):
            if h_target.notna().sum() == 0:
                continue
            weighted += _residual_icir(residual, h_target, window_size) * weight
            total += weight
        return weighted / total if total > 0 else 0.0

    while len(selected) < top_k and remaining_features:
        scored_candidates: list[tuple[str, float]] = []
        for candidate in remaining_features:
            # Stage-2 screen applies to every candidate, not only the first (#1340).
            if abs(original_scores.get(candidate, 0.0)) < icir_threshold:
                continue
            score = _candidate_score(candidate)
            if abs(score) >= icir_threshold:
                scored_candidates.append((candidate, abs(score)))

        if not scored_candidates:
            break

        candidate = max(scored_candidates, key=lambda item: item[1])[0]
        selected.append(candidate)
        remaining_features.remove(candidate)

        if len(selected) >= top_k:
            break

        if remaining_features:
            selected_matrix = feature_data[selected].values
            # With an intercept: features that differ by a constant are redundant.
            regressor = LinearRegression()
            regressor.fit(selected_matrix, residual_data[remaining_features].values)
            predicted = regressor.predict(selected_matrix)
            residual_data[remaining_features] = (
                residual_data[remaining_features].values - predicted
            )

    return selected


_OOF_FOLDS = 4
# Minimum training rows of the first expanding-window CV split.
_CV_MIN_TRAIN_SIZE = 2000
_OOF_MIN_FOLD_ROWS = 30
# Share of a fold's training part held back as the inner validation split in
# train/val mode. Selection itself only reads the inner train rows; the inner
# val rows feed the reporting columns that ``_single_split_select`` requires.
_OOF_INNER_VAL_FRACTION = 0.2


@dataclass
class _OofFold:
    """One time-ordered fold: its training rows and its held-out test block."""

    fit_raw: pd.DataFrame
    raw: pd.DataFrame
    features: pd.DataFrame


def _build_oof_folds(
    feature_configs: list[FeatureConfig],
    train_frame: pd.DataFrame,
    purge: int,
    n_folds: int = _OOF_FOLDS,
) -> list[_OofFold]:
    """Expanding-window folds over the TRAIN data only.

    The frame is cut into ``n_folds + 1`` contiguous blocks. Fold ``i`` trains on
    blocks ``0..i`` and keeps block ``i + 1`` (minus its first ``purge`` rows,
    whose targets overlap the training block) as the test block, so nothing in a
    test block informs its own features or the selection scored on it.

    Args:
        feature_configs: Candidate features to compute.
        train_frame: Raw training rows; validation data must not be passed.
        purge: Rows dropped at the start of each test block (the label horizon).
        n_folds: Number of test blocks.

    Returns:
        One ``_OofFold`` per usable test block (possibly empty).
    """
    n = len(train_frame)
    n_folds = max(1, min(n_folds, n // _OOF_MIN_FOLD_ROWS - 1))
    edges = np.linspace(0, n, n_folds + 2).astype(int)
    folds: list[_OofFold] = []
    for i in range(n_folds):
        fit_raw = train_frame.iloc[: edges[i + 1]]
        test_raw = train_frame.iloc[edges[i + 1] + purge : edges[i + 2]]
        if len(fit_raw) < _OOF_MIN_FOLD_ROWS or len(test_raw) < _OOF_MIN_FOLD_ROWS:
            continue
        block_start = int(edges[i + 1]) + purge
        try:
            pipeline = FeaturePipeline(feature_configs).fit(fit_raw)
            # Transform every row up to the block end in one causal pass, as
            # training does, then keep the block by position. Transforming the
            # block alone cold-started the session-aware normalizers mid-session
            # (#1592). The fit uses fit_raw only and no row after the block is
            # read, so nothing of a later fold reaches the block.
            upto = train_frame.iloc[: edges[i + 2]]
            features = pipeline.transform(upto, keep_nan=True).iloc[block_start:]
        except Exception as exc:  # a fold too short for a feature's warm-up
            logger.warning("OOF fold {} skipped: {}", i, exc)
            continue
        folds.append(_OofFold(fit_raw=fit_raw, raw=test_raw, features=features))
    return folds


def _fold_composite_ic(
    fold: _OofFold,
    selected_names: list[str],
    signs: dict[str, float],
    horizon: int,
) -> float | None:
    """Test-block IC of an equal-weight, sign-aligned composite.

    Each selected feature is rank-transformed within the block, multiplied by
    the sign of its training mean IC and averaged. Unlike the mean |ICIR| of
    the selected features (which can only rise as weaker features are dropped),
    the composite gains from diversification when extra features carry
    independent signal and loses when they add noise, so neither the smallest
    nor the largest set wins by construction.

    Args:
        fold: Fold whose test block is scored.
        selected_names: Output names of the features selected on the fold's
            training rows.
        signs: Per-feature sign (+1/-1) taken from the fold's training IC.
        horizon: Forward-return horizon of the proxy target.

    Returns:
        Spearman IC on the test block, or None when it cannot be computed.
    """
    cols = [c for c in selected_names if c in fold.features.columns]
    if not cols:
        return None
    ranked = fold.features[cols].rank(pct=True) - 0.5
    composite = sum(ranked[c] * signs.get(c, 1.0) for c in cols) / len(cols)
    target = _build_proxy_target(fold.raw, horizon)
    frame = pd.DataFrame({"x": composite.to_numpy(), "y": target.to_numpy()}).dropna()
    if len(frame) < 10:
        return None
    ic = frame["x"].corr(frame["y"], method="spearman")
    return float(ic) if pd.notna(ic) else None


def _nested_composite_ic(
    selector: FeatureSelector,
    feature_configs: list[FeatureConfig],
    folds: list[_OofFold],
) -> float:
    """Mean test-block composite IC with selection nested inside each fold.

    The candidate's selection (single-split or cross-validated, as configured)
    runs on each fold's training rows only and is scored on that fold's held-out
    block. Selecting once on all rows and scoring on folds of those same rows
    credits features for signal they show only in the held-out blocks (#1498).

    Args:
        selector: Selector configured with the candidate hyperparameters.
        feature_configs: Candidate features.
        folds: Output of ``_build_oof_folds``.

    Returns:
        Mean IC over the folds that could be scored, or -inf when none could.
    """
    cfg = selector.config
    fold_ics: list[float] = []
    cv_span = cfg.cv_gap + cfg.cv_test_size
    for i, fold in enumerate(folds):
        n_fit = len(fold.fit_raw)
        # Fold training parts hold n/5..4n/5 rows, so the fixed 2000-row CV
        # floor would silently drop the short folds (#1586). Shrink the first
        # inner train split to fit the fold (but keep at least half the fold,
        # so no inner split ranks features on a handful of rows), and when even
        # that leaves no room for a CV split, use the single-split inner
        # selection instead. Both depend only on the fold, so every grid point
        # sees the same folds.
        min_train = min(
            _CV_MIN_TRAIN_SIZE,
            max(n_fit // 2, n_fit - cfg.n_cv_splits * cv_span, _OOF_MIN_FOLD_ROWS),
        )
        use_cv = cfg.use_cross_validation and min_train + cv_span <= n_fit
        try:
            if use_cv:
                fold_result = selector._cross_validate_select(
                    feature_configs, fold.fit_raw, min_train_size=min_train
                )
            else:
                n_val = max(
                    _OOF_MIN_FOLD_ROWS,
                    int(len(fold.fit_raw) * _OOF_INNER_VAL_FRACTION),
                )
                cut = len(fold.fit_raw) - n_val
                fold_result = selector._single_split_select(
                    feature_configs,
                    fold.fit_raw.iloc[:cut],
                    fold.fit_raw.iloc[cut:],
                )
        except Exception as exc:  # too few rows for an inner split or CV
            logger.debug("Nested selection skipped fold {}: {}", i, exc)
            continue
        if not fold_result.selected_names:
            # An empty composite predicts nothing: zero IC, not a skipped fold,
            # so a strict threshold cannot be scored on its few lucky folds.
            fold_ics.append(0.0)
            continue
        scores = fold_result.scores
        signs = (
            {
                row["feature"]: -1.0 if row["mean_ic"] < 0 else 1.0
                for _, row in scores.iterrows()
            }
            if "mean_ic" in scores.columns
            else {}
        )
        # Score on the target the selection optimized: in multi-horizon mode
        # the weighted composite over ic_decay_horizons, not horizon (#1771).
        if cfg.use_multi_horizon:
            horizons = list(cfg.ic_decay_horizons)
            weights = list(cfg.horizon_weights or [1.0] * len(horizons))
        else:
            horizons, weights = [cfg.horizon], [1.0]
        weighted_ic = total_weight = 0.0
        for h, weight in zip(horizons, weights, strict=True):
            ic = _fold_composite_ic(fold, list(fold_result.selected_names), signs, h)
            if ic is not None:
                weighted_ic += weight * ic
                total_weight += weight
        if total_weight > 0:
            fold_ics.append(weighted_ic / total_weight)
    return float(np.mean(fold_ics)) if fold_ics else float("-inf")


def _build_time_series_cv_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    test_size: int = 1000,
    gap: int = 100,
    min_train_size: int = _CV_MIN_TRAIN_SIZE,
) -> list[tuple[int, int, int, int]]:
    """Generate train/validation split indices for time-series cross-validation.

    Uses expanding window CV with a gap between training and validation periods
    to prevent leakage. Each split uses all data up to a certain point,
    then validates on the next test_size samples.

    Args:
        df: DataFrame to generate splits for (used to determine max index).
        n_splits: Number of CV splits to generate.
        test_size: Size of each validation fold.
        gap: Gap between training and validation periods.
        min_train_size: Minimum size of training set for first split.

    Returns:
        List of tuples: (train_start, train_end, val_start, val_end)
    """
    n_samples = len(df)
    splits = []

    if min_train_size + gap + test_size > n_samples:
        raise ValueError(
            f"Insufficient data for CV: need at least {min_train_size + gap + test_size} "
            f"samples, got {n_samples}"
        )

    # Calculate total samples needed for all splits
    total_cv_samples = min_train_size + (n_splits - 1) * (gap + test_size) + test_size

    if total_cv_samples > n_samples:
        original_n_splits = n_splits
        n_splits = (n_samples - min_train_size - test_size) // (gap + test_size) + 1
        logger.warning(
            "Reducing n_splits to {} due to insufficient data for {} splits",
            n_splits,
            original_n_splits,
        )

    # Generate splits using expanding window
    for i in range(n_splits):
        train_start = 0
        train_end = min_train_size + i * (gap + test_size)
        val_start = train_end + gap
        val_end = val_start + test_size

        if val_end > n_samples:
            logger.warning("Split {} exceeds data bounds, stopping early", i)
            break

        splits.append((train_start, train_end, val_start, val_end))

    logger.info(
        "Generated {} time-series CV splits with min_train_size={}, test_size={}, gap={}",
        len(splits),
        min_train_size,
        test_size,
        gap,
    )

    return splits


def _build_multi_horizon_score_table(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    feature_pipeline: FeaturePipeline | None = None,
    feature_configs: list[FeatureConfig] | None = None,
    window_size: int | None = None,
    horizons: list[int] | None = None,
    horizon_weights: list[float] | None = None,
    gap_frame: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Build per-feature IC/ICIR scoring table with multi-horizon composite scores.

    For each feature, computes IC/ICIR at each horizon and combines them
    using weighted averaging. Features are scored by their composite ICIR.

    Args:
        train_frame: Training DataFrame with raw feature columns and price data.
        val_frame: Validation DataFrame with raw feature columns and price data.
        feature_pipeline: Optional pre-built feature pipeline.
        feature_configs: Optional feature configurations to build pipeline.
        window_size: Rolling window size for IC computation.
        horizons: List of forward return horizons to evaluate.
        horizon_weights: Weights for each horizon in composite score.
        gap_frame: Rows between train and val (a CV gap), transformed with
            them but not scored; see ``FeaturePipeline.transform_split``.

    Returns:
        Tuple of (scores DataFrame sorted by composite ICIR descending,
                 IC series dict for primary horizon).
    """
    if horizons is None or len(horizons) == 0:
        # Fallback to single horizon - use standard function
        if feature_pipeline is None and feature_configs is not None:
            feature_pipeline = FeaturePipeline(feature_configs)
            feature_pipeline.fit(train_frame)
            train_features, val_features, train_pos, val_pos = (
                feature_pipeline.transform_split(
                    train_frame, val_frame, gap_frame, return_positions=True
                )
            )
            primary_horizon = 1
            train_aligned = _attach_target(
                train_features, train_pos, train_frame, primary_horizon
            ).dropna()
            val_aligned = _attach_target(
                val_features, val_pos, val_frame, primary_horizon
            ).dropna()
            return _build_icir_score_table(train_aligned, val_aligned, window_size)
        else:
            # If pipeline is provided, use it to transform
            if feature_pipeline is not None:
                train_features, val_features, train_pos, val_pos = (
                    feature_pipeline.transform_split(
                        train_frame, val_frame, gap_frame, return_positions=True
                    )
                )
                primary_horizon = 1
                train_aligned = _attach_target(
                    train_features, train_pos, train_frame, primary_horizon
                ).dropna()
                val_aligned = _attach_target(
                    val_features, val_pos, val_frame, primary_horizon
                ).dropna()
                return _build_icir_score_table(train_aligned, val_aligned, window_size)
            else:
                # Assume already transformed data (with targets)
                return _build_icir_score_table(train_frame, val_frame, window_size)

    if horizon_weights is None:
        horizon_weights = [1.0 / len(horizons)] * len(horizons)

    logger.info(
        "Building multi-horizon scores with horizons={}, weights={}",
        horizons,
        horizon_weights,
    )

    # Build feature pipeline if not provided
    if feature_pipeline is None:
        if feature_configs is None:
            raise ValueError(
                "Either feature_pipeline or feature_configs must be provided"
            )
        feature_pipeline = FeaturePipeline(feature_configs)
        feature_pipeline.fit(train_frame)
    train_features, val_features, train_pos, val_pos = feature_pipeline.transform_split(
        train_frame, val_frame, gap_frame, return_positions=True
    )

    # Get feature columns
    feature_cols = val_features.columns.tolist()

    # Store IC results for each horizon
    horizon_results: dict[int, dict[str, dict]] = {}

    for h, _weight in zip(horizons, horizon_weights, strict=False):
        # Build target for this horizon
        # Align features and target by position (timestamps may repeat)
        train_aligned = _attach_target(train_features, train_pos, train_frame, h)
        train_aligned = train_aligned.dropna()
        val_aligned = _attach_target(val_features, val_pos, val_frame, h).dropna()

        # Selection reads train only; val is for reporting. An empty val frame
        # leaves this horizon's val columns NaN instead of dropping the horizon
        # from the train composite, which made the train ICIR depend on the
        # val length (#1594).
        if train_aligned.empty:
            logger.warning(
                "Horizon {} produced an empty train frame after alignment, skipping",
                h,
            )
            continue

        target_col = train_aligned.columns[-1]
        train_target_series = train_aligned[target_col]
        val_target_series = val_aligned[target_col]

        horizon_results[h] = {}

        for feat in feature_cols:
            # Compute IC series on training split (primary scoring)
            ic_series = _compute_ic_series(
                train_aligned[feat], train_target_series, window_size
            )

            ic_std_raw = ic_series.std()  # NaN when n=1 (window_size=None)
            if len(ic_series) == 0:
                mean_ic = 0.0
                ic_std = 1e-10
                icir = 0.0
                ic_tstat = 0.0
                ic_positive_ratio = 0.0
            elif not (ic_std_raw > 1e-10):  # catches NaN (single obs) and zero
                mean_ic = float(ic_series.mean())
                ic_std = 1e-10
                icir = mean_ic  # mean IC as proxy when std is degenerate
                ic_tstat = 0.0
                ic_positive_ratio = float((ic_series > 0).mean())
            else:
                mean_ic = float(ic_series.mean())
                ic_std = float(ic_std_raw)
                icir = mean_ic / ic_std
                ic_tstat = _ic_tstat(ic_series, window_size)
                ic_positive_ratio = float((ic_series > 0).mean())

            # Compute validation IC for out-of-sample stability reporting only
            val_ic = _compute_ic_series(
                val_aligned[feat], val_target_series, window_size
            )
            val_mean_ic = float(val_ic.mean()) if len(val_ic) > 0 else float("nan")

            horizon_results[h][feat] = {
                "mean_ic": mean_ic,
                "ic_std": ic_std,
                "icir": icir,
                "ic_tstat": ic_tstat,
                "ic_positive_ratio": ic_positive_ratio,
                "val_mean_ic": val_mean_ic,
                "ic_stability": abs(mean_ic - val_mean_ic),
            }

    for h, results in horizon_results.items():
        _warn_if_val_ic_missing(
            [r["val_mean_ic"] for r in results.values()], f"horizon {h}"
        )

    # Build composite scores using weighted averaging
    rows: list[dict] = []

    for feat in feature_cols:
        # Get results for this feature across all horizons
        feature_horizon_scores = {
            h: results.get(feat)
            for h, results in horizon_results.items()
            if feat in results
        }

        if not feature_horizon_scores:
            continue

        # Compute weighted averages
        composite_mean_ic = 0.0
        composite_ic_std = 0.0
        composite_icir = 0.0
        composite_ic_tstat = 0.0
        composite_ic_positive_ratio = 0.0
        composite_val_mean_ic = 0.0
        composite_ic_stability = 0.0
        total_weight = 0.0
        # Val IC can be NaN at a horizon the val split is too short for; weight
        # the val columns over the horizons that have one.
        val_weight = 0.0

        for h, weight in zip(horizons, horizon_weights, strict=False):
            if h not in feature_horizon_scores:
                continue

            scores = feature_horizon_scores[h]
            composite_mean_ic += scores["mean_ic"] * weight
            composite_ic_std += scores["ic_std"] * weight
            composite_icir += scores["icir"] * weight
            composite_ic_tstat += scores["ic_tstat"] * weight
            composite_ic_positive_ratio += scores["ic_positive_ratio"] * weight
            if not np.isnan(scores["val_mean_ic"]):
                composite_val_mean_ic += scores["val_mean_ic"] * weight
                composite_ic_stability += scores["ic_stability"] * weight
                val_weight += weight
            total_weight += weight

        if total_weight > 0:
            composite_mean_ic /= total_weight
            composite_ic_std /= total_weight
            composite_icir /= total_weight
            composite_ic_tstat /= total_weight
            composite_ic_positive_ratio /= total_weight
        if val_weight > 0:
            composite_val_mean_ic /= val_weight
            composite_ic_stability /= val_weight
        else:
            composite_val_mean_ic = composite_ic_stability = float("nan")

        # Compute horizon-specific IC for reporting
        horizon_ic_dict = {
            h: horizon_results[h][feat]["mean_ic"] for h in feature_horizon_scores
        }
        horizon_ic_str = ",".join(
            f"{h}:{ic:.4f}" for h, ic in sorted(horizon_ic_dict.items())
        )

        rows.append(
            {
                "feature": feat,
                "mean_ic": composite_mean_ic,
                "ic_std": composite_ic_std,
                "icir": composite_icir,
                "ic_tstat": composite_ic_tstat,
                "ic_positive_ratio": composite_ic_positive_ratio,
                "val_mean_ic": composite_val_mean_ic,
                "ic_stability": composite_ic_stability,
                "horizon_ic_scores": horizon_ic_str,
            }
        )

    scores = (
        pd.DataFrame(rows)
        .sort_values("icir", ascending=False, key=abs)
        .reset_index(drop=True)
    )

    # Get IC series for primary horizon (first in list)
    primary_horizon = horizons[0]
    ic_series_dict = {}
    train_aligned = _attach_target(
        train_features, train_pos, train_frame, primary_horizon
    ).dropna()

    target_col = train_aligned.columns[-1]
    for feat in feature_cols:
        ic_series_dict[feat] = _compute_ic_series(
            train_aligned[feat], train_aligned[target_col], window_size
        )

    return scores, ic_series_dict


def _ensemble_select_features(
    split_selections: list[list[str]],
    ensemble_method: EnsembleMethod = EnsembleMethod.RANK_AVERAGE,
    scores_per_split: list[pd.DataFrame] | None = None,
) -> list[str]:
    """Ensemble feature selections across CV splits.

    Args:
        split_selections: List of selected feature names for each CV split.
        ensemble_method: Method for ensemble selection:
            - "majority": Features selected by majority of splits
            - "rank_average": Average rankings across splits
            - "weighted": Weighted by ICIR scores
        scores_per_split: List of scores DataFrames for each split (required for "weighted").

    Returns:
        List of ensemble-selected feature names.
    """
    if not split_selections:
        return []

    n_splits = len(split_selections)

    if ensemble_method == EnsembleMethod.MAJORITY:
        # Vote by majority
        feature_votes: dict[str, int] = {}
        for split_selected in split_selections:
            for feat in split_selected:
                feature_votes[feat] = feature_votes.get(feat, 0) + 1

        # Select features that appear in majority of splits
        threshold = n_splits // 2 + 1
        ensemble_selected = [
            feat
            for feat, votes in sorted(
                feature_votes.items(), key=lambda x: x[1], reverse=True
            )
            if votes >= threshold
        ]

        logger.info(
            "Majority voting: {} features selected (threshold={}/{} splits)",
            len(ensemble_selected),
            threshold,
            n_splits,
        )
        return ensemble_selected

    elif ensemble_method == EnsembleMethod.RANK_AVERAGE:
        # Average rankings across splits
        feature_ranks: dict[str, list[int]] = {}
        for split_selected in split_selections:
            for rank, feat in enumerate(split_selected):
                if feat not in feature_ranks:
                    feature_ranks[feat] = []
                feature_ranks[feat].append(rank)

        # Compute average rank across all splits. Missing features receive a
        # last-rank penalty so one lucky top rank does not beat consistent picks.
        missing_rank_penalty = max(
            (len(split_selected) for split_selected in split_selections),
            default=1,
        )
        feature_avg_ranks = {}
        for feat, ranks in feature_ranks.items():
            n_missing = n_splits - len(ranks)
            total_rank = sum(ranks) + missing_rank_penalty * n_missing
            feature_avg_ranks[feat] = total_rank / n_splits

        ensemble_selected = sorted(
            feature_avg_ranks.keys(), key=lambda f: feature_avg_ranks[f]
        )

        logger.info(
            "Rank averaging: {} features selected across {} splits",
            len(ensemble_selected),
            n_splits,
        )
        return ensemble_selected

    elif ensemble_method == EnsembleMethod.WEIGHTED:
        if scores_per_split is None or len(scores_per_split) != n_splits:
            raise ValueError(
                "scores_per_split must be provided for weighted ensemble method"
            )

        # Only features a split actually selected may enter the ensemble; scoring
        # every candidate would return features rejected by the ICIR threshold or
        # the redundancy filter in every split. Splits that did not select a
        # feature contribute zero, so inconsistent picks rank lower.
        feature_weights: dict[str, float] = {}
        for selected, split_scores in zip(
            split_selections, scores_per_split, strict=True
        ):
            icir = dict(
                zip(split_scores["feature"], split_scores["icir"].abs(), strict=True)
            )
            for feat in selected:
                feature_weights[feat] = feature_weights.get(feat, 0.0) + float(
                    icir.get(feat, 0.0)
                )

        feature_avg_weights = {
            feat: weight / n_splits for feat, weight in feature_weights.items()
        }

        ensemble_selected = sorted(
            feature_avg_weights.keys(),
            key=lambda f: feature_avg_weights[f],
            reverse=True,
        )

        logger.info(
            "Weighted ensemble: {} features selected across {} splits",
            len(ensemble_selected),
            n_splits,
        )
        return ensemble_selected

    else:
        raise ValueError(f"Unknown ensemble method: {ensemble_method}")


class FeatureSelector:
    """Select features using IC/ICIR scoring and conditional IC redundancy filtering.

    Implements the Information Coefficient framework standard in quantitative
    factor research. Each feature is scored by its ICIR (mean IC / IC std) against
    forward returns, and redundancy is handled via conditional IC rather than
    pairwise correlation.

    Enhanced with:
    - Time-series cross-validation for robust ranking
    - Multi-horizon composite scoring
    - Automated hyperparameter search
    - Ensemble selection across CV splits

    Usage::

        from trading_rl.features.groups import FeatureGroupResolver
        from trading_rl.features.selector import FeatureSelector, FeatureSelectorConfig

        resolver = FeatureGroupResolver.from_yaml(
            "src/configs/feature_sets/feature_groups.yaml"
        )
        candidates = resolver.resolve(resolver.list_groups())

        # Standard single-split selection
        selector = FeatureSelector(FeatureSelectorConfig(top_k=12))
        result = selector.select(candidates, train_df, val_df)

        # Cross-validated selection
        config = FeatureSelectorConfig(
            top_k=12,
            use_cross_validation=True,
            n_cv_splits=5,
            cv_test_size=1000,
            ensemble_method=EnsembleMethod.RANK_AVERAGE,
        )
        result = selector.select(candidates, df)

        # Multi-horizon selection
        config = FeatureSelectorConfig(
            top_k=12,
            use_multi_horizon=True,
            ic_decay_horizons=[1, 5, 10, 20],
            horizon_weights=[0.4, 0.3, 0.2, 0.1],  # Weight short-term more
        )
        result = selector.select(candidates, train_df, val_df)

        # Hyperparameter search
        config = FeatureSelectorConfig(
            enable_hyperparameter_search=True,
            hyperparameter_grid={
                "icir_threshold": [0.01, 0.02, 0.03],
                "top_k": [8, 12, 16],
            },
        )
        result = selector.select(candidates, df)

        # Write to YAML for training
        FeatureSelector.write_selected_yaml(
            result, "src/configs/feature_sets/selected.yaml"
        )
    """

    def __init__(self, config: FeatureSelectorConfig | None = None) -> None:
        self.config = config or FeatureSelectorConfig()

    def select(
        self,
        feature_configs: list[FeatureConfig],
        train_df: pd.DataFrame | None = None,
        val_df: pd.DataFrame | None = None,
        df: pd.DataFrame | None = None,
    ) -> FeatureSelectionResult:
        """Run IC/ICIR feature selection on candidate features.

        Args:
            feature_configs: Candidate feature configurations.
            train_df: Training DataFrame with raw columns (required if not using CV).
            val_df: Validation DataFrame with raw columns (required if not using CV).
            df: Full dataset for cross-validated selection (required if use_cross_validation=True).

        Returns:
            FeatureSelectionResult with selected configs, IC scores, and IC series.

        Note:
            - For standard selection: provide train_df and val_df
            - For cross-validated selection: provide df only
            - Cross-validation and hyperparameter search can be combined
        """
        cfg = self.config

        # Hyperparameter search
        if cfg.enable_hyperparameter_search:
            return self._hyperparameter_search(
                feature_configs,
                train_df=train_df,
                val_df=val_df,
                df=df,
            )

        # Cross-validation
        if cfg.use_cross_validation:
            if df is None:
                raise ValueError("df must be provided when use_cross_validation=True")
            return self._cross_validate_select(feature_configs, df)

        # Standard single-split selection
        if train_df is None or val_df is None:
            raise ValueError(
                "train_df and val_df must be provided for standard selection"
            )

        return self._single_split_select(feature_configs, train_df, val_df)

    def _single_split_select(
        self,
        feature_configs: list[FeatureConfig],
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        gap_df: pd.DataFrame | None = None,
    ) -> FeatureSelectionResult:
        """Run single-split IC/ICIR feature selection.

        Args:
            feature_configs: Candidate features.
            train_df: Rows that selection is computed on.
            val_df: Rows for out-of-sample reporting.
            gap_df: Rows between ``train_df`` and ``val_df`` that belong to
                neither (a CV gap). They are transformed so the first val
                features read their true predecessors, then discarded.

        Returns:
            Selection result.
        """
        cfg = self.config
        logger.info(
            "Starting IC/ICIR feature selection: {} candidates, top_k={}, "
            "icir_threshold={:.3f}, horizon={}, multi_horizon={}",
            len(feature_configs),
            cfg.top_k,
            cfg.icir_threshold,
            cfg.horizon,
            cfg.use_multi_horizon,
        )

        # Build and fit the feature pipeline on training data
        pipeline = FeaturePipeline(feature_configs)
        pipeline.fit(train_df)

        train_features, val_features, train_pos, val_pos = pipeline.transform_split(
            train_df, val_df, gap_df, return_positions=True
        )

        # Score features using appropriate method
        if cfg.use_multi_horizon:
            scores, ic_series = _build_multi_horizon_score_table(
                train_df,  # Pass raw DF for multi-horizon target building
                val_df,
                feature_pipeline=pipeline,
                feature_configs=None,  # Not needed since we pass pipeline
                window_size=cfg.window_size,
                horizons=cfg.ic_decay_horizons,
                horizon_weights=cfg.horizon_weights,
                gap_frame=gap_df,
            )
        else:
            # Build proxy target for single horizon
            # Align features and target by position, dropping NaN rows
            train_aligned = _attach_target(
                train_features, train_pos, train_df, cfg.horizon
            ).dropna()
            val_aligned = _attach_target(
                val_features, val_pos, val_df, cfg.horizon
            ).dropna()

            if train_aligned.empty or val_aligned.empty:
                raise ValueError(
                    "Feature selection produced empty train/validation frames after "
                    "target alignment. Reduce the horizon or provide more data."
                )

            scores, ic_series = _build_icir_score_table(
                train_aligned,
                val_aligned,
                window_size=cfg.window_size,
            )

        logger.info("ic/icir scoring complete, top 5 features")
        for _, row in scores.head(5).iterrows():
            logger.info(
                "  {}: ICIR={}, mean_IC={}, t={}",
                row["feature"],
                row["icir"],
                row["mean_ic"],
                row.get("ic_tstat", 0),
            )

        # Compute inter-feature correlation on validation data for reporting only
        if cfg.use_multi_horizon:
            primary_horizon = cfg.ic_decay_horizons[0]
            train_with_target = _attach_target(
                train_features, train_pos, train_df, primary_horizon
            )
            train_keep = train_with_target.notna().all(axis=1).to_numpy()
            train_aligned = train_with_target[train_keep]
            val_aligned = _attach_target(
                val_features, val_pos, val_df, primary_horizon
            ).dropna()
        else:
            val_aligned = _attach_target(
                val_features, val_pos, val_df, cfg.horizon
            ).dropna()

        feature_cols_from_val = [
            col for col in val_aligned.columns if not col.startswith("target_")
        ]
        correlation_matrix = val_aligned[feature_cols_from_val].corr().fillna(0.0)

        # Conditional IC redundancy filter runs on training data so that the
        # validation split is not used for any part of feature selection.
        feature_cols_from_train = [
            col for col in train_aligned.columns if not col.startswith("target_")
        ]
        train_target_col = next(
            col for col in train_aligned.columns if col.startswith("target_")
        )
        selection_target: pd.Series | dict[int, pd.Series]
        if cfg.use_multi_horizon:
            # Score later picks on the same composite as the first (#1588).
            # Pair each horizon's target with train_aligned by position, as
            # timestamps may repeat (#1773).
            selection_target = {}
            for h in cfg.ic_decay_horizons:
                h_target = _build_proxy_target(train_df, h).to_numpy()
                h_target = h_target[train_pos][train_keep]
                selection_target[h] = pd.Series(h_target, index=train_aligned.index)
        else:
            selection_target = train_aligned[train_target_col]
        selected_names = _select_features_conditional_ic(
            scores,
            train_aligned[feature_cols_from_train],
            selection_target,
            top_k=cfg.top_k,
            icir_threshold=cfg.icir_threshold,
            window_size=cfg.window_size,
            horizon_weights=cfg.horizon_weights if cfg.use_multi_horizon else None,
        )

        # Map selected names back to FeatureConfig instances
        output_name_map = {fc.get_output_name(): fc for fc in feature_configs}
        selected_configs = [
            output_name_map[name] for name in selected_names if name in output_name_map
        ]

        logger.info(
            "Feature selection complete: {} of {} candidates selected",
            len(selected_configs),
            len(feature_configs),
        )

        return FeatureSelectionResult(
            selected_configs=selected_configs,
            scores=scores,
            ic_series=ic_series,
            correlation_matrix=correlation_matrix,
            selected_names=selected_names,
            top_k=cfg.top_k,
            icir_threshold=cfg.icir_threshold,
        )

    def _cross_validate_select(
        self,
        feature_configs: list[FeatureConfig],
        df: pd.DataFrame,
        min_train_size: int = _CV_MIN_TRAIN_SIZE,
    ) -> FeatureSelectionResult:
        """Run cross-validated feature selection using ensemble of CV splits.

        Args:
            feature_configs: Candidate features.
            df: Rows to split into expanding-window train/validation splits.
            min_train_size: Training rows of the first split.

        Returns:
            Ensemble selection over the CV splits.
        """
        cfg = self.config

        logger.info(
            "Starting cross-validated feature selection: {} candidates, n_splits={}, "
            "ensemble_method={}, multi_horizon={}",
            len(feature_configs),
            cfg.n_cv_splits,
            cfg.ensemble_method,
            cfg.use_multi_horizon,
        )

        # Generate CV splits
        splits = _build_time_series_cv_splits(
            df=df,
            n_splits=cfg.n_cv_splits,
            test_size=cfg.cv_test_size,
            gap=cfg.cv_gap,
            min_train_size=min_train_size,
        )

        if not splits:
            raise ValueError("No valid CV splits generated")

        # Track selections and scores across splits
        split_selections: list[list[str]] = []
        split_scores: list[pd.DataFrame] = []

        for split_idx, (train_start, train_end, val_start, val_end) in enumerate(
            splits
        ):
            logger.info(
                "Processing CV split {}: train={}:{}, val={}:{}",
                split_idx + 1,
                train_start,
                train_end,
                val_start,
                val_end,
            )

            train_df = df.iloc[train_start:train_end].copy()
            val_df = df.iloc[val_start:val_end].copy()
            # The cv_gap rows are passed along so val features are not computed
            # as if val followed train directly (#1589).
            gap_df = df.iloc[train_end:val_start].copy()

            try:
                result = self._single_split_select(
                    feature_configs, train_df, val_df, gap_df
                )
                split_selections.append(result.selected_names)
                split_scores.append(result.scores)

                logger.info(
                    "Split {}: Selected {} features",
                    split_idx + 1,
                    len(result.selected_names),
                )
            except Exception as e:
                logger.warning(
                    "Split {} failed: {}. Skipping this split.", split_idx + 1, str(e)
                )
                continue

        if not split_selections:
            raise RuntimeError("All CV splits failed")

        # Ensemble selections across splits
        ensemble_selected = _ensemble_select_features(
            split_selections=split_selections,
            ensemble_method=cfg.ensemble_method,
            scores_per_split=split_scores
            if cfg.ensemble_method == EnsembleMethod.WEIGHTED
            else None,
        )

        # Trim to top_k if ensemble returned more
        ensemble_selected = ensemble_selected[: cfg.top_k]

        # Create composite scores by averaging across splits
        feature_scores: dict[str, dict] = {}
        for scores_df in split_scores:
            if scores_df.empty:
                continue
            for _, row in scores_df.iterrows():
                feat = row["feature"]
                if feat not in feature_scores:
                    feature_scores[feat] = {
                        "icir_values": [],
                        "mean_ic_values": [],
                        "ic_tstat_values": [],
                        "val_mean_ic_values": [],
                    }
                feature_scores[feat]["icir_values"].append(row["icir"])
                feature_scores[feat]["mean_ic_values"].append(row["mean_ic"])
                feature_scores[feat]["ic_tstat_values"].append(row.get("ic_tstat", 0))
                feature_scores[feat]["val_mean_ic_values"].append(
                    row.get("val_mean_ic", float("nan"))
                )

        # Build composite score DataFrame
        rows: list[dict] = []
        for feat in ensemble_selected:
            if feat in feature_scores and feature_scores[feat]["icir_values"]:
                scores = feature_scores[feat]
                # Average ic_positive_ratio from each split's scores_df
                ic_pos_ratios = []
                for scores_df in split_scores:
                    if not scores_df.empty:
                        match = scores_df.loc[
                            scores_df["feature"] == feat, "ic_positive_ratio"
                        ]
                        if not match.empty:
                            ic_pos_ratios.append(float(match.iloc[0]))
                rows.append(
                    {
                        "feature": feat,
                        "mean_ic": np.mean(scores["mean_ic_values"]),
                        "ic_std": np.std(scores["mean_ic_values"])
                        if len(scores["mean_ic_values"]) > 1
                        else 0.0,
                        "icir": np.mean(scores["icir_values"]),
                        "ic_tstat": np.mean(scores["ic_tstat_values"])
                        if scores["ic_tstat_values"]
                        else 0.0,
                        "ic_positive_ratio": np.mean(ic_pos_ratios)
                        if ic_pos_ratios
                        else 0.0,
                        "val_mean_ic": _nan_mean(scores["val_mean_ic_values"]),
                        "ic_stability": abs(
                            np.mean(scores["mean_ic_values"])
                            - _nan_mean(scores["val_mean_ic_values"])
                        ),
                    }
                )

        # If no features with valid scores, use all features that appear in any split scores
        if not rows:
            logger.warning(
                "No ensemble features have valid scores. Using features from split scores directly."
            )
            # Get all features from any split scores
            all_scored_features = set()
            for scores_df in split_scores:
                if not scores_df.empty:
                    all_scored_features.update(scores_df["feature"].tolist())

            # Build scores for all features with data
            for feat in all_scored_features:
                if feat in feature_scores and feature_scores[feat]["icir_values"]:
                    scores = feature_scores[feat]
                    # Average ic_positive_ratio from each split's scores_df
                    ic_pos_ratios = []
                    for scores_df in split_scores:
                        if not scores_df.empty:
                            match = scores_df.loc[
                                scores_df["feature"] == feat, "ic_positive_ratio"
                            ]
                            if not match.empty:
                                ic_pos_ratios.append(float(match.iloc[0]))
                    rows.append(
                        {
                            "feature": feat,
                            "mean_ic": np.mean(scores["mean_ic_values"]),
                            "ic_std": np.std(scores["mean_ic_values"])
                            if len(scores["mean_ic_values"]) > 1
                            else 0.0,
                            "icir": np.mean(scores["icir_values"]),
                            "ic_tstat": np.mean(scores["ic_tstat_values"])
                            if scores["ic_tstat_values"]
                            else 0.0,
                            "ic_positive_ratio": np.mean(ic_pos_ratios)
                            if ic_pos_ratios
                            else 0.0,
                            "val_mean_ic": _nan_mean(scores["val_mean_ic_values"]),
                            "ic_stability": abs(
                                np.mean(scores["mean_ic_values"])
                                - _nan_mean(scores["val_mean_ic_values"])
                            ),
                        }
                    )

        if not rows:
            logger.warning("no features with valid scores found in ensemble selection")
            composite_scores = pd.DataFrame(
                columns=[
                    "feature",
                    "mean_ic",
                    "ic_std",
                    "icir",
                    "ic_tstat",
                    "ic_positive_ratio",
                    "val_mean_ic",
                    "ic_stability",
                ]
            )
        else:
            composite_scores = pd.DataFrame(rows).sort_values(
                "icir", ascending=False, key=abs
            )

        # Map selected names back to FeatureConfig instances
        output_name_map = {fc.get_output_name(): fc for fc in feature_configs}
        selected_configs = [
            output_name_map[name]
            for name in ensemble_selected
            if name in output_name_map
        ]

        logger.info(
            "Cross-validated selection complete: {} of {} candidates selected "
            "(across {} CV splits)",
            len(selected_configs),
            len(feature_configs),
            len(split_selections),
        )

        return FeatureSelectionResult(
            selected_configs=selected_configs,
            scores=composite_scores,
            ic_series={},  # Not applicable for ensemble
            correlation_matrix=pd.DataFrame(),  # Not applicable for ensemble
            selected_names=ensemble_selected,
            top_k=cfg.top_k,
            icir_threshold=cfg.icir_threshold,
        )

    def _hyperparameter_search(
        self,
        feature_configs: list[FeatureConfig],
        train_df: pd.DataFrame | None = None,
        val_df: pd.DataFrame | None = None,
        df: pd.DataFrame | None = None,
    ) -> FeatureSelectionResult:
        """Perform grid search for optimal hyperparameters."""
        cfg = self.config

        if not cfg.hyperparameter_grid:
            logger.warning(
                "enable_hyperparameter_search=True but grid is empty, using default config"
            )
            fallback_cfg = FeatureSelectorConfig(
                **{
                    k: v
                    for k, v in asdict(cfg).items()
                    if k != "enable_hyperparameter_search"
                },
                enable_hyperparameter_search=False,
            )
            return FeatureSelector(fallback_cfg).select(
                feature_configs, train_df, val_df, df
            )

        logger.info(
            "Starting hyperparameter search with grid: {}", cfg.hyperparameter_grid
        )

        # Build parameter grid
        param_names = list(cfg.hyperparameter_grid.keys())
        param_values = list(cfg.hyperparameter_grid.values())

        # Generate all combinations
        import itertools

        all_combinations = list(itertools.product(*param_values))

        # Score candidates on out-of-fold data inside the selection rows only
        # (never val_df): ``train_df`` in train/val mode, ``df`` in
        # cross-validated mode, matching what ``select`` reads.
        oof_source = df if cfg.use_cross_validation else train_df
        # Purge past the longest horizon any candidate is scored on.
        max_horizon = max(
            [
                cfg.horizon,
                *[int(h) for h in cfg.hyperparameter_grid.get("horizon", [])],
                *(cfg.ic_decay_horizons if cfg.use_multi_horizon else []),
            ]
        )
        oof_folds = (
            _build_oof_folds(feature_configs, oof_source, purge=max_horizon)
            if oof_source is not None
            else []
        )

        best_result = None
        best_score = float("-inf")
        fallback_result = None  # best result when all selected-feature scores are -inf
        n_unscored = 0  # configs that selected features but no fold could score

        for combination in all_combinations:
            param_dict = dict(zip(param_names, combination, strict=False))

            # Create config for this combination
            search_config = FeatureSelectorConfig(
                top_k=param_dict.get("top_k", cfg.top_k),
                horizon=param_dict.get("horizon", cfg.horizon),
                icir_threshold=param_dict.get("icir_threshold", cfg.icir_threshold),
                use_multi_horizon=cfg.use_multi_horizon,
                ic_decay_horizons=cfg.ic_decay_horizons,
                horizon_weights=cfg.horizon_weights,
                use_cross_validation=cfg.use_cross_validation,
                n_cv_splits=cfg.n_cv_splits,
                cv_test_size=cfg.cv_test_size,
                cv_gap=cfg.cv_gap,
                ensemble_method=cfg.ensemble_method,
                window_size=cfg.window_size,
            )

            # Create selector with this config
            search_selector = FeatureSelector(search_config)

            try:
                # Run selection with this config
                result = search_selector.select(feature_configs, train_df, val_df, df)

                # Score this configuration by the out-of-fold IC of an
                # equal-weight, sign-aligned composite, re-running its
                # selection inside each fold (#1498). Mean |ICIR| of the
                # selected set always favored the smallest top_k / highest
                # threshold.
                if len(result.scores) > 0 and "icir" in result.scores.columns:
                    fallback_result = fallback_result or result
                    config_score = (
                        _nested_composite_ic(
                            search_selector, feature_configs, oof_folds
                        )
                        if result.selected_names
                        else float("-inf")
                    )
                    if result.selected_names and config_score == float("-inf"):
                        n_unscored += 1

                    logger.info(
                        "Config {}: score={:.4f}, n_selected={}",
                        param_dict,
                        config_score,
                        len(result.selected_configs),
                    )

                    if config_score > best_score:
                        best_score = config_score
                        best_result = result
                        logger.info(
                            "New best config: {} (score={})", param_dict, best_score
                        )
                else:
                    logger.warning(
                        "Config {} produced empty or invalid scores, skipping",
                        param_dict,
                    )

            except Exception as e:
                logger.warning("Config {} failed: {}. Skipping.", param_dict, str(e))
                continue

        # Returning grid point 0 here would pass off an uncompared config as
        # the search winner (#1586): the folds are too short to score anything.
        if best_result is None and n_unscored > 0:
            raise RuntimeError(
                f"Hyperparameter search could not score any of the {n_unscored} "
                "configuration(s) that selected features: no out-of-fold block "
                "was long enough for the nested selection. Provide more training "
                "rows or disable enable_hyperparameter_search."
            )

        # Fall back to the first valid result when no config selected any features
        # (e.g., all ICs near zero on low-signal data).
        if best_result is None and fallback_result is not None:
            logger.warning(
                "No configuration selected features above the IC threshold; "
                "returning first valid result as fallback."
            )
            best_result = fallback_result

        if best_result is None:
            raise RuntimeError("Hyperparameter search failed for all configurations")

        logger.info("Hyperparameter search complete. Best config: score={}", best_score)

        return best_result

    @staticmethod
    def write_selected_yaml(
        result: FeatureSelectionResult,
        output_path: str | Path,
    ) -> Path:
        """Write selected feature configs to a YAML file suitable for training.

        This is the offline step: run feature selection once, write the result
        to a YAML file, then point the training config at that file via
        ``data.feature_config``.

        Args:
            result: FeatureSelectionResult from a select() call.
            output_path: Path for the output YAML file.

        Returns:
            Path to the written file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        features = []
        for cfg in result.selected_configs:
            entry: dict[str, Any] = {
                "name": cfg.name,
                "feature_type": cfg.feature_type,
                "normalize": cfg.normalize,
                "normalization_method": cfg.normalization_method,
                "rolling_window": cfg.rolling_window,
                "reset_on_session_break": cfg.reset_on_session_break,
                "session_break_threshold_hours": cfg.session_break_threshold_hours,
                "use_time_weights": cfg.use_time_weights,
                "domain": cfg.domain,
            }
            if cfg.params:
                entry["params"] = cfg.params
            if cfg.normalization_epsilon != 1e-4:
                entry["normalization_epsilon"] = cfg.normalization_epsilon
            if cfg.normalization_min_periods != 10:
                entry["normalization_min_periods"] = cfg.normalization_min_periods
            if cfg.legacy_time_weights:
                entry["legacy_time_weights"] = True
            if cfg.output_name and cfg.output_name != f"feature_{cfg.name}":
                entry["output_name"] = cfg.output_name
            features.append(entry)

        payload = {"features": features}
        output_path.write_text(
            yaml.dump(payload, default_flow_style=False, sort_keys=False),
            encoding="utf-8",
        )
        write_asset_meta(output_path, generator="features/selector.py")
        logger.info(
            "write selected features count={} path={}", len(features), output_path
        )
        return output_path
