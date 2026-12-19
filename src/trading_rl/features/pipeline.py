"""Feature pipeline for orchestrating feature creation and normalization."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from logger import get_logger
from trading_rl.features.base import (
    NORMALIZATION_DEFAULT_KEYS,
    Feature,
    FeatureConfig,
    RollingWindowScaler,
)
from trading_rl.features.registry import FeatureRegistry

logger = get_logger(__name__)


class FeaturePipeline:
    """Orchestrates feature creation and normalization.

    Key features:
    - Proper train/test split handling (fit on train, transform on both)
    - No data leakage from test set
    - Configuration-based feature selection
    - Extensible through feature registry

    Usage:
        # Create pipeline from config
        configs = [
            FeatureConfig(name="log_return", feature_type="log_return"),
            FeatureConfig(name="high", feature_type="high"),
        ]
        pipeline = FeaturePipeline(configs)

        # Fit on training data
        pipeline.fit(train_df)

        # Transform both train and test
        train_features = pipeline.transform(train_df)
        test_features = pipeline.transform(test_df)
    """

    def __init__(self, feature_configs: list[FeatureConfig]):
        """Initialize pipeline with feature configurations.

        Args:
            feature_configs: List of feature configurations

        Raises:
            ValueError: If two features share an output column name.
        """
        self.feature_configs = feature_configs
        self.features: list[Feature] = []
        self._is_fitted = False
        self._current_symbol_id: str | None = None

        # Create feature instances
        for config in feature_configs:
            feature = FeatureRegistry.create(config)
            self.features.append(feature)

        # transform() writes one column per output name, so a repeated name
        # would silently overwrite the earlier feature (#1593).
        names = [feature.get_output_name() for feature in self.features]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(
                f"Duplicate feature output names {duplicates}: each feature needs "
                "a unique name; set output_name to tell them apart."
            )

        logger.info("build feature pipeline n_features={}", len(self.features))

    @classmethod
    def from_config_dict(cls, config_dict: list[dict]) -> "FeaturePipeline":
        """Create pipeline from list of config dictionaries.

        Args:
            config_dict: List of feature config dictionaries

        Returns:
            FeaturePipeline instance

        Example:
            configs = [
                {"name": "log_return", "feature_type": "log_return"},
                {"name": "rsi", "feature_type": "rsi", "params": {"period": 14}},
            ]
            pipeline = FeaturePipeline.from_config_dict(configs)
        """
        feature_configs = [FeatureConfig(**cfg) for cfg in config_dict]
        return cls(feature_configs)

    @classmethod
    def from_yaml(cls, config_path: str) -> "FeaturePipeline":
        """Create pipeline from YAML configuration file.

        Args:
            config_path: Path to YAML file with 'features' key containing list of feature configs

        Returns:
            FeaturePipeline instance

        Example:
            pipeline = FeaturePipeline.from_yaml("configs/feature_sets/sine_wave_price_action.yaml")

        YAML format:
            features:
              - name: "log_return"
                feature_type: "log_return"
                normalize: true
              - name: "rsi"
                feature_type: "rsi"
                params:
                  period: 14
                normalize: true
        """
        from pathlib import Path

        import yaml

        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Feature config file not found: {config_path}")

        logger.info("load feature pipeline path={}", config_path)

        with config_file.open("r") as f:
            config_data = yaml.safe_load(f)

        if not config_data or "features" not in config_data:
            raise ValueError(
                f"Invalid feature config: missing 'features' key in {config_path}"
            )

        feature_list = config_data["features"]
        logger.info(
            "load feature pipeline n_features={} path={}",
            len(feature_list),
            config_path,
        )

        # A top-level key is the default for entries that do not set it; this is
        # how a feature set pins a normalisation setting for all its features.
        defaults = {
            key: config_data[key]
            for key in NORMALIZATION_DEFAULT_KEYS
            if key in config_data
        }
        feature_list = [{**defaults, **entry} for entry in feature_list]

        return cls.from_config_dict(feature_list)

    def fit(self, df: pd.DataFrame, symbol_id: str | None = None) -> "FeaturePipeline":
        """Fit normalization parameters on training data.

        CRITICAL: This should ONLY be called on training data to prevent data leakage.

        Args:
            df: Training DataFrame with OHLCV columns
            symbol_id: Optional symbol identifier.  If provided and differs from
                the symbol_id given to the last ``reset()`` call, a warning is
                emitted to catch missing resets in pooled multi-symbol training.

        Returns:
            self for chaining
        """
        if (
            symbol_id is not None
            and self._current_symbol_id is not None
            and symbol_id != self._current_symbol_id
            and self._is_fitted
        ):
            logger.warning(
                "feature pipeline fitting symbol_id={} but last reset was for symbol_id={} "
                "— possible missing pipeline.reset() between symbols",
                symbol_id,
                self._current_symbol_id,
            )
        if symbol_id is not None:
            self._current_symbol_id = symbol_id
        logger.info("fit feature pipeline")
        logger.trace("fit feature pipeline n_rows={} n_cols={}", *df.shape)

        # Validate required columns
        self._validate_columns(df)

        # Fit each feature
        for feature in self.features:
            feature.fit(df)
            logger.trace("fit feature name={}", feature.get_output_name())

        self._is_fitted = True
        logger.info("fit feature pipeline complete")
        return self

    def transform(self, df: pd.DataFrame, keep_nan: bool = False) -> pd.DataFrame:
        """Transform data using fitted parameters.

        Can be called on both training and test data after fit().

        Args:
            df: DataFrame to transform
            keep_nan: If True, skip the final NaN-row drop so the output stays
                row-aligned with ``df`` (used to split by position).

        Returns:
            DataFrame with only feature columns

        Raises:
            RuntimeError: If pipeline not fitted
        """
        if not self._is_fitted:
            raise RuntimeError(
                "Pipeline must be fitted before transform. Call fit() first."
            )

        logger.trace("transform data n_rows={} n_cols={}", *df.shape)

        # Validate required columns
        self._validate_columns(df)

        # Create output DataFrame
        result = pd.DataFrame(index=df.index)

        # Transform each feature
        for feature in self.features:
            output_name = feature.get_output_name()
            result[output_name] = feature.transform(df)
            logger.trace("transform feature name={}", output_name)

        if keep_nan:
            return result

        # Drop any remaining NaN rows
        rows_before = len(result)
        result = result.dropna()
        rows_after = len(result)

        if rows_before != rows_after:
            logger.trace(
                "transform drop nan n_dropped={} n_rows_before={} n_rows_after={}",
                rows_before - rows_after,
                rows_before,
                rows_after,
            )

        logger.trace("transform output n_rows={} n_cols={}", *result.shape)
        return result

    def transform_split(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        gap_df: pd.DataFrame | None = None,
        return_positions: bool = False,
    ) -> (
        tuple[pd.DataFrame, pd.DataFrame]
        | tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """Transform train and val in one pass and split by row provenance.

        A single pass keeps session-aware running normalisers continuous across
        the boundary (val is not cold-started). Rows are assigned to a split by
        position, not timestamp, because order-book timestamps repeat and a
        timestamp search misassigns rows at the boundary.

        Args:
            train_df: Training rows (pipeline must already be fitted).
            val_df: Validation rows, following ``train_df`` (or ``gap_df``)
                in time.
            gap_df: Rows between train and val that belong to neither split,
                such as a CV purge gap. They are transformed, so lagged and
                windowed val features read the rows that really precede them,
                and then dropped.

            return_positions: Also return the positions, within ``train_df``
                and ``val_df``, of the rows kept. Callers pair other per-row
                data (a target) with the features by these positions, since
                label alignment fails when timestamps repeat (#1773).

        Returns:
            ``(train_features, val_features)`` with NaN rows dropped, followed
            by ``(train_positions, val_positions)`` when ``return_positions``.
        """
        n_gap = 0 if gap_df is None else len(gap_df)
        frames = [train_df, val_df] if n_gap == 0 else [train_df, gap_df, val_df]
        combined = pd.concat(frames)
        val_offset = len(train_df) + n_gap
        # Val is its own episode (as in prepare_data, #1107): episode-anchored
        # features such as trend must restart at the val start, not continue
        # from train. Offsets are relative to each frame's own start.
        starts = {0}
        for frame, offset in ((train_df, 0), (val_df, val_offset)):
            starts.update(
                offset + int(i) for i in (frame.attrs.get("episode_starts") or [])
            )
        starts.add(val_offset)
        combined.attrs["episode_starts"] = sorted(s for s in starts if s > 0)
        raw = self.transform(combined, keep_nan=True)
        keep = raw.notna().all(axis=1).to_numpy()
        position = np.arange(len(raw))
        is_train = position < len(train_df)
        is_val = position >= val_offset
        train_mask, val_mask = keep & is_train, keep & is_val
        if return_positions:
            return (
                raw[train_mask],
                raw[val_mask],
                np.flatnonzero(train_mask),
                np.flatnonzero(val_mask) - val_offset,
            )
        return raw[train_mask], raw[val_mask]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step.

        WARNING: Should only be used on training data. For test data, call
        transform() separately to avoid data leakage.

        Args:
            df: Training DataFrame

        Returns:
            DataFrame with transformed features
        """
        return self.fit(df).transform(df)

    def reset(self, symbol_id: str | None = None) -> "FeaturePipeline":
        """Reset all feature scaler states so the pipeline can be re-fitted from scratch.

        Call this between symbols in pooled multi-symbol training to prevent
        RunningMeanStd from accumulating statistics across symbols, which would
        make each symbol's normalization order-dependent.

        Args:
            symbol_id: Optional identifier for the incoming symbol.  When
                provided, it is stored and compared on the next ``fit()`` call
                so that a missing reset between two different symbols is caught.
        """
        for feature in self.features:
            if feature.scaler is not None and hasattr(feature.scaler, "reset"):
                feature.scaler.reset()
        self._is_fitted = False
        self._current_symbol_id = symbol_id
        logger.trace(
            "feature pipeline reset n_features={} symbol_id={}",
            len(self.features),
            symbol_id,
        )
        return self

    @property
    def is_fitted(self) -> bool:
        """True if ``fit()`` or ``load_state()`` has been called."""
        return self._is_fitted

    def load_state(self, state: dict[str, dict]) -> int:
        """Restore serialized scaler statistics without requiring training data.

        Equivalent to ``fit()`` when restoring from a checkpoint — the scaler
        parameters come from disk rather than from a data pass.  Sets
        ``_is_fitted`` so ``transform()`` can proceed.

        Args:
            state: Mapping from feature output names to scaler state dicts,
                as produced by ``dump_pipeline_state()``.

        Returns:
            Number of features whose scaler state was successfully restored.
        """
        restored = 0
        for feature in self.features:
            name = feature.get_output_name()
            scaler = getattr(feature, "scaler", None)
            if isinstance(scaler, RollingWindowScaler):
                scaler.fit(np.array([]))  # has no statistics to restore
                continue
            feature_state = state.get(name)
            if not feature_state:
                continue
            if isinstance(scaler, StandardScaler):
                scaler.mean_ = np.array([feature_state["mean"]])
                scaler.scale_ = np.array([feature_state["scale"]])
                # States saved before #2064 hold no variance.
                scaler.var_ = np.array(
                    [feature_state.get("var", feature_state["scale"] ** 2)]
                )
                scaler.n_features_in_ = 1
                restored += 1
                continue
            if scaler is not None and hasattr(scaler, "load_state_dict"):
                scaler.load_state_dict(feature_state)
                # A state with no observations leaves the scaler unfitted.
                restored += int(scaler._fitted)
        self._is_fitted = True
        return restored

    def get_feature_names(self) -> list[str]:
        """Get list of output feature column names.

        Returns:
            List of feature names
        """
        return [feature.get_output_name() for feature in self.features]

    def _validate_columns(self, df: pd.DataFrame) -> None:
        """Validate that DataFrame has required columns.

        Args:
            df: DataFrame to validate

        Raises:
            ValueError: If required columns are missing
        """
        required_cols = set()
        for feature in self.features:
            required_cols.update(feature.required_columns())

        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"DataFrame missing required columns: {sorted(missing_cols)}\n"
                f"Available columns: {sorted(df.columns)}"
            )

    @classmethod
    def from_groups(
        cls,
        groups_yaml_path: str,
        group_names: list[str],
        exclude: list[str] | None = None,
    ) -> "FeaturePipeline":
        """Create a pipeline from feature group definitions.

        Loads named feature groups from a YAML file and resolves them
        into a flat list of FeatureConfig instances, then constructs
        a FeaturePipeline.

        Args:
            groups_yaml_path: Path to the feature groups YAML file.
            group_names: List of group names to include.
            exclude: Optional list of feature output names to exclude.

        Returns:
            FeaturePipeline with features from the resolved groups.

        Example:
            pipeline = FeaturePipeline.from_groups(
                "src/configs/feature_sets/feature_groups.yaml",
                group_names=["imbalance", "fair_value", "flow"],
            )
        """
        from trading_rl.features.groups import FeatureGroupResolver

        resolver = FeatureGroupResolver.from_yaml(groups_yaml_path)
        configs = resolver.resolve(group_names, exclude=exclude)
        logger.info(
            "Built pipeline from groups {}: {} features",
            group_names,
            len(configs),
        )
        return cls(configs)

    def __repr__(self) -> str:
        """String representation of pipeline."""
        feature_names = self.get_feature_names()
        return (
            f"FeaturePipeline(features={len(self.features)}, "
            f"fitted={self._is_fitted}, "
            f"outputs={feature_names})"
        )


def create_default_pipeline() -> FeaturePipeline:
    """Create a feature pipeline with the standard default features.

    Returns:
        FeaturePipeline with default features:
        - feature_log_return: Log returns (normalized)
        - feature_high: High relative to close (normalized)
        - feature_low: Low relative to close (normalized)
        - feature_log_volume: Log volume (normalized)
        - feature_trend: Price trend from start (normalized)

    Example:
        pipeline = create_default_pipeline()
        pipeline.fit(train_df)
        train_features = pipeline.transform(train_df)
        test_features = pipeline.transform(test_df)
    """
    logger.info("build default feature pipeline")

    configs = [
        FeatureConfig(
            name="log_return",
            feature_type="log_return",
            normalize=True,
            # Keep the default pipeline's values (computed across session
            # breaks) so existing runs and caches are unchanged (#1493).
            params={"legacy_session_formula": True},
        ),
        FeatureConfig(
            name="high",
            feature_type="high",
            normalize=True,
            params={},
        ),
        FeatureConfig(
            name="low",
            feature_type="low",
            normalize=True,
            params={},
        ),
        FeatureConfig(
            name="log_volume",
            feature_type="log_volume",
            normalize=True,
            params={},
        ),
        FeatureConfig(
            name="trend",
            feature_type="trend",
            normalize=True,
            params={},
        ),
    ]

    pipeline = FeaturePipeline(configs)
    logger.info("build default feature pipeline complete n_features={}", len(configs))
    return pipeline
