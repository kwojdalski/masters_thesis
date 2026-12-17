"""Offline feature research workflow.

This module is intentionally separate from the main RL training pipeline.
It scores engineered features against cheap proxy targets using the IC/ICIR
framework and emits a reduced feature configuration for later RL experiments.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LinearRegression

from logger import get_logger
from trading_rl.config import EXPERIMENT_OUTPUT_DIR
from trading_rl.data.cache import (
    _epsilon_signature,
    _formula_signature,
    _normalization_signature,
    lob_filter_signature,
)
from trading_rl.data.lob_filters import filter_unchanged_lob
from trading_rl.data_utils import load_trading_data
from trading_rl.evaluation.asset_meta import write_asset_meta
from trading_rl.feature_research.config import FeatureResearchConfig, TargetType
from trading_rl.features import FeaturePipeline
from trading_rl.features.selector import _compute_ic_series, _ic_tstat

logger = get_logger(__name__)


@dataclass(frozen=True)
class FeatureResearchArtifacts:
    """Paths to generated offline feature research outputs."""

    output_dir: Path
    scores_csv: Path
    correlation_csv: Path
    selected_yaml: Path
    summary_md: Path
    scores: pd.DataFrame
    selected_names: list[str]


def _resolve_price_series(df: pd.DataFrame) -> pd.Series:
    """Resolve a price series for offline proxy targets."""
    if "close" in df.columns:
        return df["close"].astype(float)
    if {"bid_px_00", "ask_px_00"}.issubset(df.columns):
        return ((df["bid_px_00"] + df["ask_px_00"]) / 2.0).astype(float)
    raise ValueError(
        "Offline feature research requires either 'close' or "
        "'bid_px_00'/'ask_px_00' columns to define proxy targets."
    )


def _build_return_target(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Raw forward log-return proxy target."""
    price = _resolve_price_series(df)
    return np.log(price.shift(-horizon) / price).rename(f"target_return_h{horizon}")


def _build_target(
    df: pd.DataFrame, horizon: int, target_type: TargetType, vol_window: int
) -> pd.Series:
    """Dispatch to the right target builder based on target_type."""
    if target_type == TargetType.RETURN:
        return _build_return_target(df, horizon)
    if target_type == TargetType.SHARPE:
        return _build_sharpe_proxy_target(df, horizon, vol_window)
    raise ValueError(f"Unknown target_type '{target_type}'.")


def _build_sharpe_proxy_target(
    df: pd.DataFrame, horizon: int, vol_window: int
) -> pd.Series:
    """Build a Sharpe-proxy target: forward return scaled by recent realised vol.

    Dividing by rolling vol rewards features that predict good risk-adjusted
    returns rather than raw price movement, which is closer to what DSR
    optimises over an episode.
    """
    price = _resolve_price_series(df)
    tick_log_ret = np.log(price / price.shift(1))
    rolling_vol = tick_log_ret.rolling(vol_window).std()
    forward_ret = np.log(price.shift(-horizon) / price)
    # A flat book has zero realised vol, and +1e-10 turned a one-tick move into
    # a ~1e6 target that takes the extreme rank. Leave those rows undefined.
    sharpe_proxy = forward_ret / rolling_vol.where(rolling_vol > 1e-12)
    return sharpe_proxy.rename(f"target_sharpe_h{horizon}_v{vol_window}")


def _research_pipeline(data_config) -> FeaturePipeline:
    """The pipeline training builds: feature_groups wins over feature_config."""
    from trading_rl.data.preparation import resolve_feature_pipeline

    pipeline = resolve_feature_pipeline(SimpleNamespace(data=data_config), logger)
    if pipeline is None:
        raise ValueError("data.feature_config or data.feature_groups must be set")
    return pipeline


def _align_feature_frames(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    data_config,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Fit feature pipeline on train, transform both splits; return feature-only frames."""
    pipeline = _research_pipeline(data_config)
    pipeline.fit(train_df)

    # One pass over train+val, as prepare_data does: transforming val on its own
    # restarts the session-aware normalisers mid-session and yields cold-start
    # z-scores up to thousands (#1269).
    # Split by row provenance: timestamps repeat in LOB data (#1452).
    train_features, val_features = pipeline.transform_split(train_df, val_df)

    if train_features.empty or val_features.empty:
        raise ValueError(
            "Feature pipeline produced empty frames. Check the feature config and data."
        )

    return (
        train_features,
        val_features,
        [cfg.__dict__.copy() for cfg in pipeline.feature_configs],
    )


# Fewest non-overlapping IC windows a file needs before its rolling IC series
# is trusted. With fewer, the series is a handful of near-identical windows:
# its std is close to zero and mean/std explodes (#1774). Shorter samples are
# scored by one full-sample IC instead.
_MIN_IC_BLOCKS = 5


def _trusted_ic_window(n_rows: int, window_size: int | None) -> int | None:
    """Rolling IC window to use on ``n_rows`` rows, or None for full-sample IC.

    Args:
        n_rows: Usable (aligned, non-NaN) rows.
        window_size: Configured rolling IC window; None or <= 1 means
            full-sample IC.

    Returns:
        ``window_size`` when at least ``_MIN_IC_BLOCKS`` non-overlapping
        windows fit in ``n_rows``, otherwise None.
    """
    if window_size is None or window_size <= 1:
        return None
    if n_rows < _MIN_IC_BLOCKS * window_size:
        return None
    return int(window_size)


def _full_sample_ic_tstat(ic: float, n_rows: int) -> float:
    """t-statistic of one full-sample rank correlation ``ic`` on ``n_rows`` rows.

    Uses the usual ``r * sqrt((n - 2) / (1 - r^2))``. NaN when undefined.
    """
    if not np.isfinite(ic) or n_rows <= 2:
        return float("nan")
    denom = 1.0 - ic * ic
    if denom <= 0.0:
        return float("nan")
    return float(ic * np.sqrt((n_rows - 2) / denom))


def _score_feature_at_horizon(
    feat_train: pd.Series,
    feat_val: pd.Series,
    train_target: pd.Series,
    val_target: pd.Series,
    window_size: int,
) -> dict[str, float]:
    """Return IC/ICIR stats for one feature against one horizon target."""
    ic_series = _compute_ic_series(feat_train, train_target, window_size)
    ic_std_raw = ic_series.std()
    if len(ic_series) == 0:
        mean_ic = ic_std = icir = ic_tstat = ic_positive_ratio = 0.0
    elif len(ic_series) == 1:
        # One full-sample IC (window_size None, or the short-sample fallback):
        # ICIR is undefined, so use mean_ic directly rather than zeroing the
        # feature. Its std is undefined too, and the t-stat comes from the
        # rank correlation on the aligned rows; a 1e-10 std and a 0.0 t-stat
        # read as measurements and dragged down cross-file means (#1779).
        mean_ic = float(ic_series.iloc[0])
        ic_std = float("nan")
        icir = mean_ic
        n_rows = len(pd.concat([feat_train, train_target], axis=1).dropna())
        ic_tstat = _full_sample_ic_tstat(mean_ic, n_rows)
        ic_positive_ratio = float(mean_ic > 0)
    elif not (ic_std_raw > 1e-10):
        # Rolling IC with zero variance: ICIR is undefined; use mean_ic so the
        # feature is not silently zeroed (mirrors _build_icir_score_table).
        mean_ic = float(ic_series.mean())
        ic_std = float(ic_std_raw)
        icir = mean_ic
        ic_tstat = _ic_tstat(ic_series, window_size)
        ic_positive_ratio = float((ic_series > 0).mean())
    else:
        mean_ic = float(ic_series.mean())
        ic_std = float(ic_std_raw)
        icir = mean_ic / ic_std
        ic_tstat = _ic_tstat(ic_series, window_size)
        ic_positive_ratio = float((ic_series > 0).mean())

    val_ic = _compute_ic_series(feat_val, val_target, window_size)
    val_mean_ic = float(val_ic.mean()) if len(val_ic) > 0 else float("nan")

    return {
        "mean_ic": mean_ic,
        "ic_std": ic_std,
        "icir": icir,
        "ic_tstat": ic_tstat,
        "ic_positive_ratio": ic_positive_ratio,
        "val_mean_ic": val_mean_ic,
    }


_SCORE_STAT_COLUMNS = (
    "mean_ic",
    "ic_std",
    "icir",
    "ic_tstat",
    "ic_positive_ratio",
    "val_mean_ic",
    "ic_stability",
)


def _build_horizon_table(
    train_features: pd.DataFrame,
    val_features: pd.DataFrame,
    train_raw: pd.DataFrame,
    val_raw: pd.DataFrame,
    horizons: list[int],
    vol_window: int,
    window_size: int,
    target_type: TargetType = TargetType.SHARPE,
) -> pd.DataFrame:
    """Score every feature against every horizon target.

    Returns one row per scored (feature, horizon) pair, with the horizon in
    ``horizon``. A feature that could not be scored at any horizon gets one
    row with ``horizon`` missing and NaN stats, so it is still reported. All
    horizons of one feature are scored with the same IC window, so their
    ICIRs are comparable.
    """
    feature_cols = list(train_features.columns)
    rows: list[dict] = []

    for feat in feature_cols:
        aligned: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
        for h in horizons:
            train_target = _build_target(train_raw, h, target_type, vol_window)
            val_target = _build_target(val_raw, h, target_type, vol_window)

            # Align feature with target (drop NaNs from vol warm-up + forward shift)
            train_aligned = pd.concat(
                [train_features[feat], train_target], axis=1
            ).dropna()
            val_aligned = pd.concat([val_features[feat], val_target], axis=1).dropna()

            if len(train_aligned) < 10:
                logger.warning(
                    "Skipping feature={} horizon={}: {} usable train rows after "
                    "the vol_window={} warm-up and forward shift (need 10)",
                    feat,
                    h,
                    len(train_aligned),
                    vol_window,
                )
                continue
            aligned[h] = (train_aligned, val_aligned)

        if not aligned:
            # No horizon could be scored: report NaN rather than a fabricated
            # zero score at a horizon that was never evaluated (#1608).
            rows.append(
                {
                    "feature": feat,
                    "horizon": None,
                    **{col: float("nan") for col in _SCORE_STAT_COLUMNS},
                }
            )
            continue

        # Decide the IC window once per feature: the forward shift leaves the
        # long horizons fewer rows, and scoring them by full-sample IC while the
        # short ones get a rolling ICIR would compare a bounded IC with an
        # unbounded ICIR when picking the best horizon (#1606).
        min_rows = min(len(tr) for tr, _ in aligned.values())
        effective_window = _trusted_ic_window(min_rows, window_size)
        if window_size and window_size > 1 and effective_window is None:
            # Below window_size rows every ICIR would be 0 and the selection
            # silently empty (#1289). Just above it, the rolling IC is a few
            # near-identical windows whose tiny std made ICIR explode and
            # picked the horizon with the fewest rows (#1774). Score on the
            # full sample until _MIN_IC_BLOCKS non-overlapping windows fit.
            logger.warning(
                "{} usable train rows hold fewer than {} windows of {} "
                "(feature={} horizons={}); falling back to full-sample IC at "
                "every horizon",
                min_rows,
                _MIN_IC_BLOCKS,
                window_size,
                feat,
                list(aligned),
            )

        for h, (train_aligned, val_aligned) in aligned.items():
            if len(val_aligned) < 10:
                logger.warning(
                    "Insufficient val data for feature={} horizon={} ({} rows); "
                    "val_mean_ic set to NaN",
                    feat,
                    h,
                    len(val_aligned),
                )
                stats = _score_feature_at_horizon(
                    train_aligned.iloc[:, 0],
                    pd.Series([], dtype=float),
                    train_aligned.iloc[:, 1],
                    pd.Series([], dtype=float),
                    effective_window,
                )
                stats["val_mean_ic"] = float("nan")
            else:
                stats = _score_feature_at_horizon(
                    train_aligned.iloc[:, 0],
                    val_aligned.iloc[:, 0],
                    train_aligned.iloc[:, 1],
                    val_aligned.iloc[:, 1],
                    effective_window,
                )
            stats["ic_stability"] = abs(stats["mean_ic"] - stats["val_mean_ic"])
            rows.append({"feature": feat, "horizon": h, **stats})

    table = pd.DataFrame(rows, columns=["feature", "horizon", *_SCORE_STAT_COLUMNS])
    table["horizon"] = table["horizon"].astype("Int64")
    return table


def _pick_best_horizon(horizon_table: pd.DataFrame) -> pd.DataFrame:
    """Keep each feature's row at the horizon with the largest |ICIR|.

    ``horizon_table`` holds one row per (feature, horizon), as returned by
    :func:`_build_horizon_table` or averaged across files. Every reported stat
    then belongs to the one horizon named in ``best_horizon``. A feature with
    no finite ICIR at any horizon keeps a NaN row (#1608).
    """
    table = horizon_table.reset_index(drop=True)
    abs_icir = table["icir"].abs()
    scored = abs_icir.notna()
    # Ties keep the first (shortest listed) horizon, as the old strict ">" did.
    best_idx = abs_icir[scored].groupby(table.loc[scored, "feature"]).idxmax()
    best = table.loc[best_idx.to_numpy()]

    unscored = [f for f in table["feature"].unique() if f not in best_idx.index]
    if unscored:
        filler = pd.DataFrame(
            {
                "feature": unscored,
                "horizon": pd.array([pd.NA] * len(unscored), dtype="Int64"),
                **{col: float("nan") for col in _SCORE_STAT_COLUMNS},
            }
        )
        best = pd.concat([best, filler], ignore_index=True)

    best = best.rename(columns={"horizon": "best_horizon"})
    best["best_horizon"] = best["best_horizon"].astype("Int64")
    best = best[["feature", "best_horizon", *_SCORE_STAT_COLUMNS]]
    return best.sort_values("icir", ascending=False, key=abs).reset_index(drop=True)


def _build_score_table(
    train_features: pd.DataFrame,
    val_features: pd.DataFrame,
    train_raw: pd.DataFrame,
    val_raw: pd.DataFrame,
    horizons: list[int],
    vol_window: int,
    window_size: int,
    target_type: TargetType = TargetType.SHARPE,
) -> pd.DataFrame:
    """Build per-feature IC/ICIR scoring table across multiple Sharpe-proxy horizons.

    For each feature, scores are computed against every horizon target. The row
    with the highest |ICIR| is kept as the representative score, and
    ``best_horizon`` records which horizon produced it.
    """
    return _pick_best_horizon(
        _build_horizon_table(
            train_features,
            val_features,
            train_raw,
            val_raw,
            horizons,
            vol_window,
            window_size,
            target_type,
        )
    )


@dataclass(frozen=True)
class _SelectionRows:
    """One file's training rows for the conditional IC redundancy filter.

    ``features`` keeps the training rows in time order, so a rolling IC window
    never spans two files. ``targets`` maps each horizon to its proxy target,
    aligned with ``features`` by position.
    """

    features: pd.DataFrame
    targets: dict[int, pd.Series]


# Max training rows per file kept for the redundancy filter. Every file's rows
# stay in memory until selection ends, so the filter works on a subsample of
# each training split rather than all of it.
_SELECTION_ROW_CAP = 50_000
# Block length for the subsample when no rolling IC window is configured.
_SELECTION_BLOCK_ROWS = 1_000


def _selection_positions(
    n_rows: int, window_size: int | None, cap: int = _SELECTION_ROW_CAP
) -> np.ndarray:
    """Row positions of a time-spread subsample of at most ``cap`` rows.

    Order-book events cluster at the open, so the leading ``cap`` rows of a
    day covered only its first minutes and the residual gate judged every
    pick on opening microstructure (#1829). The kept rows are instead
    contiguous blocks at evenly spaced offsets across the whole split, in
    time order. A block is one rolling IC window long, so the non-overlapping
    windows that :func:`_residual_tstat` samples each fall inside one block
    and never span the gap between two.

    Args:
        n_rows: Rows in the training split.
        window_size: Rolling IC window; None or <= 1 means full-sample IC.
        cap: Maximum number of positions to return.

    Returns:
        Sorted, unique integer positions into the training split.
    """
    if n_rows <= cap:
        return np.arange(n_rows)
    block = (
        int(window_size)
        if window_size is not None and window_size > 1
        else _SELECTION_BLOCK_ROWS
    )
    block = min(block, cap)
    n_blocks = cap // block
    starts = np.linspace(0, n_rows - block, n_blocks).astype(np.int64)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()


def _selection_rows(
    train_features: pd.DataFrame,
    train_price_df: pd.DataFrame,
    config: FeatureResearchConfig,
) -> _SelectionRows:
    """Keep the training rows the redundancy filter residualizes, in time order.

    At most ``_SELECTION_ROW_CAP`` rows are kept, spread across the whole
    split by :func:`_selection_positions`. Targets are built on the full
    training split before subsampling, so each kept row's forward return
    uses the true later training prices.
    """
    positions = _selection_positions(len(train_features), config.research.window_size)
    features = train_features.iloc[positions].reset_index(drop=True)
    targets = {
        h: _build_target(
            train_price_df,
            h,
            config.research.target_type,
            config.research.vol_window,
        )
        .iloc[positions]
        .reset_index(drop=True)
        for h in config.research.horizons
    }
    # The residualizing regression needs every feature present on a row.
    complete = features.notna().all(axis=1).to_numpy()
    # float32 halves the memory held across files; ranks and OLS residuals
    # of z-scored features do not need double precision.
    return _SelectionRows(
        features=features[complete].reset_index(drop=True).astype(np.float32),
        targets={
            h: t[complete].reset_index(drop=True).astype(np.float32)
            for h, t in targets.items()
        },
    )


def _residual_tstat(
    residual: pd.Series, target: pd.Series, window_size: int | None
) -> float:
    """IC t-statistic of one residualized candidate in one file; NaN if undefined.

    The redundancy gate needs a statistic whose null distribution does not
    depend on the sample length. A residual ICIR does: for pure noise its
    spread is about sqrt(window_size / n_rows), roughly 0.2 at the default
    settings, so it cleared the 0.02 ICIR threshold most of the time and a
    near-copy of a selected feature was kept (#1776). The t-statistic is
    approximately N(0, 1) for noise at any sample length: it comes from
    non-overlapping rolling windows when at least ``_MIN_IC_BLOCKS`` fit, and
    from the full-sample IC otherwise.
    """
    aligned = pd.concat([residual, target], axis=1).dropna()
    window = _trusted_ic_window(len(aligned), window_size)
    ic_series = _compute_ic_series(
        aligned.iloc[:, 0], aligned.iloc[:, 1], window_size=window
    )
    if len(ic_series) == 0:
        return float("nan")
    if window is None:
        return _full_sample_ic_tstat(float(ic_series.iloc[0]), len(aligned))
    tstat = _ic_tstat(ic_series, window)
    return tstat if np.isfinite(tstat) else float("nan")


def _select_features(
    scores: pd.DataFrame,
    per_file_rows: list[_SelectionRows],
    top_k: int,
    icir_threshold: float = 0.02,
    window_size: int | None = None,
    residual_tstat_threshold: float = 2.0,
) -> list[str]:
    """Greedy selection using conditional IC for redundancy filtering.

    Candidates are visited in ``scores`` order, and every candidate must have
    a precomputed cross-file ``|icir| >= icir_threshold``. Once a feature has
    been selected, its linear signal is regressed out of all remaining
    candidates within each file, and each later candidate must also show
    significant incremental IC: the IC t-statistic of its residual against the
    target at the candidate's ``best_horizon`` is computed on each file's
    training rows (see :func:`_residual_tstat`), the per-file values are
    pooled as ``sum(t) / sqrt(n_files)``, and the candidate is kept only when
    that pooled value reaches ``residual_tstat_threshold`` in absolute value.
    The validation rows play no role in selection (#1316). The residual gate
    used to compare a residual ICIR with ``icir_threshold``, which pure noise
    cleared at the default settings (#1776).

    Args:
        scores: Ranked table with ``feature``, ``icir`` and ``best_horizon``.
        per_file_rows: Each file's training rows and horizon targets.
        top_k: Maximum number of features to select.
        icir_threshold: Minimum absolute ICIR to be selected.
        window_size: Rolling IC window, the one that produced ``scores``.
        residual_tstat_threshold: Minimum absolute pooled residual IC
            t-statistic for every candidate after the first.

    Returns:
        Selected feature names, in selection order.
    """
    files = [rows for rows in per_file_rows if len(rows.features) > 0]
    if not files:
        # No file kept a complete training row, so there is nothing to
        # residualize. The train ICIR ranking still holds; selecting nothing
        # would let row availability alone decide the outcome (#1613).
        logger.warning(
            "No usable training rows for the redundancy filter; selecting the "
            "top {} features by train ICIR without residualization",
            top_k,
        )
        icir = scores.set_index("feature")["icir"].astype(float)
        eligible = icir[np.isfinite(icir) & (icir.abs() >= icir_threshold)]
        return list(eligible.sort_values(key=abs, ascending=False).index[:top_k])

    indexed = scores.set_index("feature")
    original_icir = indexed["icir"].to_dict()
    best_horizon = indexed["best_horizon"].to_dict()
    remaining_features = [f for f in scores["feature"] if f in files[0].features]
    residuals = [rows.features[remaining_features].copy() for rows in files]
    original_std = [rows.features[remaining_features].std() for rows in files]
    selected: list[str] = []
    min_residual_std = 1e-10

    for candidate in list(remaining_features):
        if len(selected) >= top_k:
            break

        # Stage-2 screen applies to every candidate, not only the first (#1340).
        # NaN marks a feature that could not be scored (#1608); abs(nan) < x is
        # False, so it must be rejected explicitly.
        candidate_score = float(original_icir.get(candidate, 0.0))
        if not np.isfinite(candidate_score) or abs(candidate_score) < icir_threshold:
            continue

        if not selected:
            if not any(r[candidate].std() > min_residual_std for r in residuals):
                continue
        else:
            target_h = int(best_horizon[candidate])
            per_file_tstat = []
            for rows, residual, std in zip(files, residuals, original_std, strict=True):
                res = residual[candidate]
                # Nothing but float32 round-off left once the selected features
                # are regressed out: its "IC" would rank noise.
                res_std = res.std()
                if not (res_std > min_residual_std and res_std > 1e-6 * std[candidate]):
                    per_file_tstat.append(float("nan"))
                    continue
                per_file_tstat.append(
                    _residual_tstat(res, rows.targets[target_h], window_size)
                )
            finite = [v for v in per_file_tstat if np.isfinite(v)]
            # Files with no defined residual t-statistic are left out, as
            # unscored files are left out of the cross-file score average.
            # Stouffer pooling keeps the noise null at N(0, 1) for any number
            # of files, so the threshold means the same for 1 or 18 files.
            pooled_tstat = (
                float(np.sum(finite) / np.sqrt(len(finite))) if finite else 0.0
            )
            if abs(pooled_tstat) < residual_tstat_threshold:
                continue

        selected.append(candidate)
        remaining_features.remove(candidate)

        if len(selected) < top_k and remaining_features:
            for residual in residuals:
                selected_matrix = residual[selected].to_numpy()
                # With an intercept: features that differ by a constant are
                # redundant.
                regressor = LinearRegression()
                regressor.fit(selected_matrix, residual[remaining_features].to_numpy())
                predicted = regressor.predict(selected_matrix)
                residual[remaining_features] = (
                    residual[remaining_features].to_numpy() - predicted
                )

    return selected


def _write_selected_feature_config(
    feature_configs: list[dict],
    selected_features: list[str],
    output_path: Path,
) -> None:
    """Write a reduced feature YAML preserving original config blocks."""
    selected_set = set(selected_features)
    reduced = [
        cfg
        for cfg in feature_configs
        if f"feature_{cfg.get('name')}" in selected_set
        or cfg.get("output_name") in selected_set
    ]
    payload = {"features": reduced}
    output_path.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )


def _target_description(config: FeatureResearchConfig) -> str:
    target_type = TargetType(config.research.target_type)
    if target_type == TargetType.SHARPE:
        return f"{target_type.value} proxy, vol window={config.research.vol_window}"
    return f"{target_type.value} target"


def _write_summary(
    summary_path: Path,
    *,
    config: FeatureResearchConfig,
    selected_features: list[str],
    scores: pd.DataFrame,
) -> None:
    """Write a compact Markdown summary."""
    top_preview = scores.head(min(10, len(scores)))
    lines = [
        "# Offline Feature Research Summary",
        "",
        f"- Experiment: `{config.experiment_name}`",
        f"- Feature config: `{config.data.feature_groups or config.data.feature_config}`",
        f"- Proxy target horizons: `{config.research.horizons}` ({_target_description(config)})",
        f"- Requested top_k: `{config.research.top_k}`",
        f"- ICIR threshold: `{config.research.icir_threshold}`",
        f"- Residual IC t-stat threshold: `{config.research.residual_tstat_threshold}`",
        "",
        "## Selected Features",
        "",
    ]
    lines.extend(f"- `{name}`" for name in selected_features)
    lines.extend(
        [
            "",
            "## Top Ranked Features (by ICIR)",
            "",
            "| feature | icir | mean_ic | ic_tstat | ic_positive_ratio |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in top_preview.itertuples(index=False):
        lines.append(
            f"| `{row.feature}` | {row.icir:.4f} | {row.mean_ic:.6f} | "
            f"{row.ic_tstat:.2f} | {row.ic_positive_ratio:.3f} |"
        )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_asset_meta(summary_path, generator="feature_research/service.py")


# Max val rows per symbol kept for the pooled correlation / redundancy-pruning
# step. IC scoring uses the full train split; only this downstream pool is capped.
_VAL_POOL_CAP = 20_000


def _load_rows(data_path: str, config: FeatureResearchConfig) -> pd.DataFrame:
    """Load one file with the row filter the experiment will train with."""
    df = load_trading_data(data_path)
    if config.data.max_rows_per_file is not None:
        df = df.iloc[: config.data.max_rows_per_file]
    df = df.dropna()
    if config.data.filter_lob_levels is not None:
        df = filter_unchanged_lob(
            df,
            levels=config.data.filter_lob_levels,
            keep_trades=config.data.filter_lob_keep_trades,
        )
    return df


def _sample_rows(
    features: pd.DataFrame, target: pd.Series | None = None
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Draw the same _VAL_POOL_CAP rows from both, by position.

    Order-book timestamps repeat, and selecting by label returns every row that
    shares one: 20,000 sampled rows became 30,534.
    """
    rows = np.random.default_rng(0).choice(len(features), _VAL_POOL_CAP, replace=False)
    return (
        features.iloc[rows].reset_index(drop=True),
        None if target is None else target.iloc[rows].reset_index(drop=True),
    )


def _drop_warmup(
    train_features: pd.DataFrame,
    train_price_df: pd.DataFrame,
    warmup_rows: int,
    symbol: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop the cold-start rows that training discards, after the cache.

    Training computes features over the whole train split and then skips the
    first rows, where the running normaliser has not converged. Scoring them
    would rank features on rows the agent never sees.
    """
    if warmup_rows <= 0:
        return train_features, train_price_df
    if warmup_rows >= len(train_features):
        logger.warning(
            "warmup_rows={} >= train rows={} for '{}'; scoring them unskipped",
            warmup_rows,
            len(train_features),
            symbol,
        )
        return train_features, train_price_df
    return train_features.iloc[warmup_rows:], train_price_df.iloc[warmup_rows:]


def _resolve_split(n_rows: int, config: FeatureResearchConfig) -> tuple[int, int]:
    """Train and validation row counts for one file of ``n_rows`` rows.

    Feature research has no test split, so rows after the validation slice
    are never scored. A ``train_size`` at least as large as the file (the
    pooled per-day configs set it so) means "score this whole file": the
    first 80% becomes the scoring split and all remaining rows the
    validation split. Halving the remainder, as the training data split
    does to leave a test slice, silently dropped the last 10% of every
    file, the end of the session (#1828).

    Args:
        n_rows: Rows in the loaded file.
        config: Research config; ``data.train_size`` and
            ``data.validation_size`` are read.

    Returns:
        ``(train_size, validation_size)``.

    Raises:
        ValueError: If the validation slice is empty or runs past the file.
    """
    train_size = config.data.train_size
    proportional = train_size >= n_rows
    if proportional:
        train_size = max(10, int(n_rows * 0.8))
    remaining = n_rows - train_size
    if config.data.validation_size is not None:
        validation_size = config.data.validation_size
    elif proportional:
        validation_size = remaining
    else:
        validation_size = remaining // 2
    if validation_size <= 0 or validation_size > remaining:
        raise ValueError(
            f"validation_size={validation_size} invalid for a {n_rows}-row file "
            f"(post-train remainder is {remaining})."
        )
    return train_size, validation_size


def _score_single_symbol(
    data_path: str,
    config: FeatureResearchConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, _SelectionRows, list[dict]]:
    """Load one symbol, split, compute features, score IC/ICIR.

    Returns (scores, val_features_sample, selection_rows, feature_configs).
    ``scores`` holds one row per (feature, horizon), so the caller can average
    files at each horizon before picking the best one (#1408).

    selection_rows holds a time-spread subsample of this file's training rows
    and horizon targets, at most _SELECTION_ROW_CAP, for the residual IC gate in _select_features (#1316).
    val_features_sample only feeds the reported correlation matrix.

    All large intermediate frames (raw data, train split, train features) are
    explicitly deleted before returning so peak RSS stays proportional to one
    symbol at a time. val_features_sample is capped at _VAL_POOL_CAP rows —
    sufficient for the pooled correlation matrix.
    """
    symbol = Path(data_path).stem

    # --- feature cache lookup -------------------------------------------
    # Reuses the same cache directory as the training pipeline so a symbol
    # that was already prepared for training gets a free hit here.
    # Cache stores: train_features, val_features, train_price, val_price.
    cache_entry: Path | None = None

    if config.data.feature_cache_dir and Path(data_path).exists():
        # Resolve the split now so the cache key matches the split used below.
        train_size_cfg, validation_size_resolved = _resolve_split(
            len(_load_rows(data_path, config)), config
        )
        _feat_cfg_path = config.data.feature_groups or config.data.feature_config
        _cfg_sig = (
            hashlib.md5(
                Path(_feat_cfg_path).read_bytes(), usedforsecurity=False
            ).hexdigest()[:12]
            if _feat_cfg_path and Path(_feat_cfg_path).exists()
            else "default"
        )
        # A corrected feature formula changes the values behind an unchanged
        # YAML, so its version must be part of the key (as in data/cache.py).
        # Empty when every feature is on its original formula, so old keys hold.
        _formula_sig = ""
        if _feat_cfg_path and Path(_feat_cfg_path).exists():
            _marks = {
                fc.name: {
                    **_formula_signature(fc),
                    **_epsilon_signature(fc),
                    **_normalization_signature(fc),
                }
                for fc in _research_pipeline(config.data).feature_configs
            }
            _marks = {name: mark for name, mark in _marks.items() if mark}
            if _marks:
                _formula_sig = "|" + json.dumps(_marks, sort_keys=True)
        _file_mtime = Path(data_path).stat().st_mtime_ns
        _filter_sig = lob_filter_signature(
            config.data.filter_lob_levels, config.data.filter_lob_keep_trades
        )
        cache_key = hashlib.md5(
            f"{Path(data_path).name}|{_file_mtime}|{train_size_cfg}|{validation_size_resolved}|{_cfg_sig}|{_filter_sig}|onepass{_formula_sig}".encode(),
            usedforsecurity=False,
        ).hexdigest()
        cache_entry = Path(config.data.feature_cache_dir) / f"fr_{cache_key}"
        _fr_files = ("train_features", "val_features", "train_price", "val_price")
        if all((cache_entry / f"{f}.parquet").exists() for f in _fr_files):
            logger.info(
                "feature research cache hit symbol={} key={}", symbol, cache_key[:8]
            )
            train_features = pd.read_parquet(cache_entry / "train_features.parquet")
            val_features = pd.read_parquet(cache_entry / "val_features.parquet")
            train_price_df = pd.read_parquet(cache_entry / "train_price.parquet")
            val_price_df = pd.read_parquet(cache_entry / "val_price.parquet")
            feature_configs = [
                cfg.__dict__.copy()
                for cfg in _research_pipeline(config.data).feature_configs
            ]
            train_features, train_price_df = _drop_warmup(
                train_features, train_price_df, config.data.warmup_rows, symbol
            )
            scores = _build_horizon_table(
                train_features,
                val_features,
                train_price_df,
                val_price_df,
                horizons=config.research.horizons,
                vol_window=config.research.vol_window,
                window_size=config.research.window_size,
                target_type=config.research.target_type,
            )
            selection_rows = _selection_rows(train_features, train_price_df, config)
            del train_features, train_price_df, val_price_df
            if len(val_features) > _VAL_POOL_CAP:
                val_features, _ = _sample_rows(val_features)
            return scores, val_features, selection_rows, feature_configs
        logger.info(
            "feature research cache miss symbol={} key={}", symbol, cache_key[:8]
        )
    # --- end cache lookup ------------------------------------------------

    raw_df = _load_rows(data_path, config)

    train_size, validation_size = _resolve_split(len(raw_df), config)
    if config.data.train_size >= len(raw_df):
        logger.info(
            "train_size exceeds file length for '{}' - using proportional split "
            "train={} val={} of {} rows",
            symbol,
            train_size,
            validation_size,
            len(raw_df),
        )

    train_df = raw_df.iloc[:train_size].copy()
    val_df = raw_df.iloc[train_size : train_size + validation_size].copy()
    del raw_df

    train_price_df = pd.DataFrame(
        {"close": _resolve_price_series(train_df).values}, index=train_df.index
    )
    val_price_df = pd.DataFrame(
        {"close": _resolve_price_series(val_df).values}, index=val_df.index
    )

    train_features, val_features, feature_configs = _align_feature_frames(
        train_df, val_df, config.data
    )
    del train_df, val_df

    # Persist to cache before scoring so repeated runs with different research
    # settings (horizons, target_type) reuse the expensive feature computation.
    if cache_entry is not None:
        cache_entry.mkdir(parents=True, exist_ok=True)
        train_features.to_parquet(cache_entry / "train_features.parquet")
        val_features.to_parquet(cache_entry / "val_features.parquet")
        train_price_df.to_parquet(cache_entry / "train_price.parquet")
        val_price_df.to_parquet(cache_entry / "val_price.parquet")
        logger.info(
            "feature research cache write symbol={} key={}", symbol, cache_key[:8]
        )

    train_features, train_price_df = _drop_warmup(
        train_features, train_price_df, config.data.warmup_rows, symbol
    )
    scores = _build_horizon_table(
        train_features,
        val_features,
        train_price_df,
        val_price_df,
        horizons=config.research.horizons,
        vol_window=config.research.vol_window,
        window_size=config.research.window_size,
        target_type=config.research.target_type,
    )
    selection_rows = _selection_rows(train_features, train_price_df, config)
    del train_features, train_price_df, val_price_df

    if len(val_features) > _VAL_POOL_CAP:
        val_features, _ = _sample_rows(val_features)

    return scores, val_features, selection_rows, feature_configs


def _average_horizon_tables(per_symbol_tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Average per-file stats separately at every (feature, horizon).

    Means skip NaN, so a file where a feature could not be scored at a horizon
    is left out of that average instead of counting as zero (#1608).
    """
    combined = pd.concat(per_symbol_tables, ignore_index=True)
    scored = combined[combined["horizon"].notna()]
    averaged = (
        scored.groupby(["feature", "horizon"], sort=False)[list(_SCORE_STAT_COLUMNS)]
        .mean()
        .reset_index()
    )
    # Keep features no file could score, so they are reported with NaN stats.
    missing = sorted(set(combined["feature"]) - set(averaged["feature"]))
    if missing:
        unscored = pd.DataFrame(
            {
                "feature": missing,
                "horizon": pd.array([pd.NA] * len(missing), dtype="Int64"),
                **{col: float("nan") for col in _SCORE_STAT_COLUMNS},
            }
        )
        averaged = pd.concat([averaged, unscored], ignore_index=True)
    averaged["horizon"] = averaged["horizon"].astype("Int64")
    return averaged


def _aggregate_symbol_scores(per_symbol_tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Average per-feature IC statistics across files, then pick the horizon.

    Each table holds one row per (feature, horizon). Stats are averaged across
    files at every horizon first, and only then is the horizon with the
    largest |mean ICIR| kept. Taking each file's own best horizon before
    averaging mixed ICIRs from different horizons under one label and biased
    the pooled |ICIR| upward (#1408).
    """
    return _pick_best_horizon(_average_horizon_tables(per_symbol_tables))


def run_feature_research(
    *,
    config: FeatureResearchConfig,
) -> FeatureResearchArtifacts:
    """Run offline IC/ICIR feature scoring and conditional IC selection.

    When ``config.data.data_paths`` contains more than one path, IC statistics
    are computed independently per symbol and then averaged.  Features that
    score consistently across all symbols are ranked highest, giving a more
    generalizable shortlist than single-symbol scoring.
    """
    output_dir = config.research.output_dir or (
        EXPERIMENT_OUTPUT_DIR / config.experiment_name / "feature_research"
    )
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    data_paths = config.data.resolve_paths()
    multi_symbol = len(data_paths) > 1

    logger.info(
        "feature scoring target_type={} horizons={} vol_window={} n_symbols={}",
        config.research.target_type,
        config.research.horizons,
        config.research.vol_window,
        len(data_paths),
    )

    per_symbol_scores: list[pd.DataFrame] = []
    all_val_features: list[pd.DataFrame] = []
    all_selection_rows: list[_SelectionRows] = []
    feature_configs: list[dict] = []

    for idx, data_path in enumerate(data_paths):
        symbol = Path(data_path).stem
        logger.info("scoring symbol {}/{}: {}", idx + 1, len(data_paths), symbol)
        sym_scores, sym_val_features, sym_selection_rows, sym_feature_configs = (
            _score_single_symbol(data_path, config)
        )
        per_symbol_scores.append(sym_scores)
        all_val_features.append(sym_val_features)
        all_selection_rows.append(sym_selection_rows)
        if not feature_configs:
            feature_configs = sym_feature_configs

        if multi_symbol:
            _sym_csv = output_path / f"feature_scores_{symbol}.csv"
            _pick_best_horizon(sym_scores).to_csv(_sym_csv, index=False)

            write_asset_meta(_sym_csv, generator="feature_research/service.py")

    scores = _aggregate_symbol_scores(per_symbol_scores)
    if scores["icir"].isna().all():
        raise ValueError(
            "No feature could be scored at any horizon: every horizon left fewer "
            "than 10 usable train rows. Increase data.train_size or lower "
            "data.warmup_rows, research.vol_window or research.horizons "
            f"(vol_window={config.research.vol_window}, "
            f"horizons={config.research.horizons}, "
            f"warmup_rows={config.data.warmup_rows})."
        )

    # Attach per-file significance counts: how many files had |ICIR| >= threshold
    # at the horizon chosen after averaging, so the count describes the same
    # horizon as the reported ICIR (#1408). A file counts only when its ICIR has
    # the sign of the pooled ICIR: opposite-sign files do not agree (#1777).
    if multi_symbol and per_symbol_scores:
        n_total = len(per_symbol_scores)
        all_sym = pd.concat(per_symbol_scores, ignore_index=True)
        chosen = scores[["feature", "best_horizon", "icir"]].rename(
            columns={"best_horizon": "horizon", "icir": "pooled_icir"}
        )
        at_chosen = all_sym.merge(chosen, on=["feature", "horizon"], how="inner")
        at_chosen["significant"] = (
            at_chosen["icir"].abs() >= config.research.icir_threshold
        ) & (np.sign(at_chosen["icir"]) == np.sign(at_chosen["pooled_icir"]))
        sig_counts = (
            at_chosen.groupby("feature")["significant"]
            .sum()
            .astype(int)
            .reset_index()
            .rename(columns={"significant": "n_files_significant"})
        )
        sig_counts["pct_files_significant"] = (
            sig_counts["n_files_significant"] / n_total * 100
        ).round(1)
        scores = scores.merge(sig_counts, on="feature", how="left")
        # A feature no file could score at any horizon has no row to count.
        scores["n_files_significant"] = (
            scores["n_files_significant"].fillna(0).astype(int)
        )
        scores["pct_files_significant"] = scores["pct_files_significant"].fillna(0.0)
    else:
        # The one file counts only for features that clear the threshold.
        scores["n_files_significant"] = (
            scores["icir"].abs() >= config.research.icir_threshold
        ).astype(int)
        scores["pct_files_significant"] = scores["n_files_significant"] * 100.0

    feature_cols = scores["feature"].tolist()
    pooled_val_features = pd.concat(all_val_features, ignore_index=True)
    del all_val_features
    selected_features = _select_features(
        scores,
        all_selection_rows,
        top_k=config.research.top_k,
        icir_threshold=config.research.icir_threshold,
        window_size=config.research.window_size,
        residual_tstat_threshold=config.research.residual_tstat_threshold,
    )
    del all_selection_rows

    correlation_matrix = pooled_val_features[feature_cols].corr().fillna(0.0)
    del pooled_val_features

    scores_csv = output_path / "feature_scores.csv"
    correlation_csv = output_path / "feature_correlations.csv"
    selected_yaml = output_path / "selected_features.yaml"
    summary_md = output_path / "summary.md"

    scores.to_csv(scores_csv, index=False)
    write_asset_meta(scores_csv, generator="feature_research/service.py")
    correlation_matrix.to_csv(correlation_csv, index=True)
    write_asset_meta(correlation_csv, generator="feature_research/service.py")
    _write_selected_feature_config(feature_configs, selected_features, selected_yaml)
    write_asset_meta(selected_yaml, generator="feature_research/service.py")
    _write_summary(
        summary_md,
        config=config,
        selected_features=selected_features,
        scores=scores,
    )

    logger.info(
        "Offline feature research complete: {} features ranked, {} selected",
        len(scores),
        len(selected_features),
    )

    return FeatureResearchArtifacts(
        output_dir=output_path,
        scores_csv=scores_csv,
        correlation_csv=correlation_csv,
        selected_yaml=selected_yaml,
        summary_md=summary_md,
        scores=scores,
        selected_names=list(selected_features),
    )
