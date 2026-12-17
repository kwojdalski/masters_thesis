"""Tests for enhanced feature selector capabilities."""

import numpy as np
import pandas as pd
import pytest
import yaml

from trading_rl.features.base import FeatureConfig
from trading_rl.features.selector import (
    FeatureSelectionResult,
    FeatureSelector,
    FeatureSelectorConfig,
    _build_multi_horizon_score_table,
    _build_oof_folds,
    _build_proxy_target,
    _build_time_series_cv_splits,
    _compute_ic_series,
    _ensemble_select_features,
    _fold_composite_ic,
    _nested_composite_ic,
    _resolve_price_series,
    _select_features_conditional_ic,
)


@pytest.fixture
def sample_ohlcv_data():
    """Create sample OHLCV data for testing."""
    np.random.seed(42)
    n = 5000

    dates = pd.date_range("2020-01-01", periods=n, freq="1min")
    price = 100 + np.cumsum(np.random.randn(n) * 0.1)
    volume = 1000 + np.random.randint(-100, 100, n)

    df = pd.DataFrame(
        {
            "close": price,
            "volume": volume,
            "high": price * 1.01,
            "low": price * 0.99,
            "open": price * 0.995,
        },
        index=dates,
    )
    return df


@pytest.fixture
def sample_features():
    """Create sample feature configurations."""
    return [
        FeatureConfig(
            name="log_return",
            feature_type="log_return",
            normalize=True,
        ),
        FeatureConfig(
            name="log_volume",
            feature_type="log_volume",
            normalize=True,
        ),
        FeatureConfig(
            name="high",
            feature_type="high",
            normalize=True,
        ),
        FeatureConfig(
            name="low",
            feature_type="low",
            normalize=True,
        ),
    ]


class TestTimeSeriesCV:
    """Tests for time-series cross-validation."""

    def test_cv_split_generation(self, sample_ohlcv_data):
        """Test that CV splits are generated correctly."""
        splits = _build_time_series_cv_splits(
            df=sample_ohlcv_data,
            n_splits=3,
            test_size=500,
            gap=50,
            min_train_size=1000,
        )

        assert len(splits) == 3

        # Check that splits don't overlap
        for i in range(len(splits) - 1):
            current_val_end = splits[i][3]
            next_train_end = splits[i + 1][1]
            assert current_val_end <= next_train_end, "Splits should not overlap"

        # Check that all indices are within bounds
        n_samples = len(sample_ohlcv_data)
        for train_start, train_end, val_start, val_end in splits:
            assert 0 <= train_start < train_end < n_samples
            assert 0 <= val_start < val_end < n_samples
            assert train_end + 50 == val_start, (
                f"Gap of 50 expected: {train_end} -> {val_start}"
            )

    def test_cv_split_with_insufficient_data(self, sample_ohlcv_data):
        """Test that CV splits handle insufficient data gracefully."""
        splits = _build_time_series_cv_splits(
            df=sample_ohlcv_data,
            n_splits=10,  # Too many for this dataset
            test_size=500,
            gap=50,
            min_train_size=1000,
        )

        # Should generate fewer splits than requested
        assert len(splits) < 10
        assert len(splits) > 0


class TestProxyTargetPriceResolution:
    def test_bid_ask_midpoint_is_used_when_close_is_absent(self):
        df = pd.DataFrame(
            {
                "bid_px_00": [99.0, 100.0, 102.0],
                "ask_px_00": [101.0, 102.0, 104.0],
            }
        )

        price = _resolve_price_series(df)
        target = _build_proxy_target(df, horizon=1)

        np.testing.assert_allclose(price.to_numpy(), [100.0, 101.0, 103.0])
        assert target.iloc[0] == pytest.approx(np.log(101.0 / 100.0))
        assert target.iloc[1] == pytest.approx(np.log(103.0 / 101.0))
        assert np.isnan(target.iloc[2])

    def test_missing_price_columns_raise_clear_error(self):
        with pytest.raises(ValueError, match="close"):
            _resolve_price_series(pd.DataFrame({"feature_x": [1.0, 2.0]}))


class TestMultiHorizonScoring:
    """Tests for multi-horizon composite scoring."""

    def test_multi_horizon_score_table(self, sample_ohlcv_data, sample_features):
        """Test that multi-horizon scoring produces composite scores."""
        train_size = 2000
        val_size = 1000

        train_df = sample_ohlcv_data.iloc[:train_size].copy()
        val_df = sample_ohlcv_data.iloc[train_size : train_size + val_size].copy()

        scores, _ic_series = _build_multi_horizon_score_table(
            train_frame=train_df,
            val_frame=val_df,
            feature_configs=sample_features,
            window_size=None,
            horizons=[1, 5, 10],
            horizon_weights=[0.5, 0.3, 0.2],
        )

        # Check that we have scores for each feature
        assert len(scores) > 0
        assert "feature" in scores.columns
        assert "icir" in scores.columns
        assert "horizon_ic_scores" in scores.columns

        # Check that horizon_ic_scores contains multiple horizons
        for _, row in scores.iterrows():
            horizon_scores = row["horizon_ic_scores"]
            assert isinstance(horizon_scores, str)
            assert "," in horizon_scores  # Multiple horizons

    def test_single_horizon_fallback(self, sample_ohlcv_data, sample_features):
        """Test that single horizon works as fallback."""
        train_size = 2000
        val_size = 1000

        train_df = sample_ohlcv_data.iloc[:train_size].copy()
        val_df = sample_ohlcv_data.iloc[train_size : train_size + val_size].copy()

        scores, _ic_series = _build_multi_horizon_score_table(
            train_frame=train_df,
            val_frame=val_df,
            feature_configs=sample_features,
            window_size=None,
            horizons=None,  # Should fallback to single horizon
            horizon_weights=None,
        )

        assert len(scores) > 0
        assert "icir" in scores.columns

    def test_multi_horizon_ic_series_uses_training_split(self):
        """Returned IC series should use train data, matching single-horizon mode."""

        class SignalPipeline:
            def transform_split(self, train, val, gap=None, return_positions=False):
                out = (train[["feature_signal"]], val[["feature_signal"]])
                if return_positions:
                    out += (np.arange(len(train)), np.arange(len(val)))
                return out

        train_df = pd.DataFrame(
            {
                "close": np.linspace(100.0, 130.0, 30),
                "feature_signal": np.arange(30, dtype=float),
            },
            index=pd.date_range("2024-01-01", periods=30, freq="min"),
        )
        val_df = pd.DataFrame(
            {
                "close": np.linspace(200.0, 230.0, 30),
                "feature_signal": np.arange(30, dtype=float)[::-1],
            },
            index=pd.date_range("2024-02-01", periods=30, freq="min"),
        )

        _scores, ic_series = _build_multi_horizon_score_table(
            train_frame=train_df,
            val_frame=val_df,
            feature_pipeline=SignalPipeline(),
            window_size=None,
            horizons=[1],
            horizon_weights=[1.0],
        )

        first_ic_index = ic_series["feature_signal"].index[0]
        assert first_ic_index == train_df.index[0]
        assert first_ic_index != val_df.index[0]


class TestEnsembleSelection:
    """Tests for ensemble selection across CV splits."""

    def test_majority_voting(self):
        """Test majority voting ensemble."""
        split_selections = [
            ["feat_a", "feat_b", "feat_c"],
            ["feat_a", "feat_b", "feat_d"],
            ["feat_a", "feat_c", "feat_e"],
        ]

        ensemble = _ensemble_select_features(
            split_selections=split_selections,
            ensemble_method="majority",
        )

        # feat_a appears in all 3 splits, should be selected
        assert "feat_a" in ensemble

    def test_rank_averaging(self):
        """Test rank averaging ensemble."""
        split_selections = [
            ["feat_a", "feat_b", "feat_c"],
            ["feat_b", "feat_a", "feat_c"],  # feat_a and feat_b swapped
            ["feat_a", "feat_c", "feat_b"],  # feat_a first, others swapped
        ]

        ensemble = _ensemble_select_features(
            split_selections=split_selections,
            ensemble_method="rank_average",
        )

        # feat_a should have best average rank (always first)
        assert ensemble[0] == "feat_a"

    def test_rank_averaging_penalizes_missing_splits(self):
        """A one-fold top rank should not beat a consistently selected feature."""
        split_selections = [
            ["rare_spike", "stable"],
            ["stable", "other_a"],
            ["stable", "other_b"],
        ]

        ensemble = _ensemble_select_features(
            split_selections=split_selections,
            ensemble_method="rank_average",
        )

        assert ensemble[0] == "stable"
        assert ensemble.index("stable") < ensemble.index("rare_spike")

    def test_weighted_ensemble(self):
        """Test weighted ensemble using ICIR scores."""
        split_selections = [
            ["feat_a", "feat_b"],
            ["feat_a", "feat_b"],
        ]

        # Create fake scores with feat_a having higher ICIR
        scores_per_split = [
            pd.DataFrame(
                {
                    "feature": ["feat_a", "feat_b"],
                    "icir": [0.5, 0.1],
                }
            ),
            pd.DataFrame(
                {
                    "feature": ["feat_a", "feat_b"],
                    "icir": [0.4, 0.2],
                }
            ),
        ]

        ensemble = _ensemble_select_features(
            split_selections=split_selections,
            ensemble_method="weighted",
            scores_per_split=scores_per_split,
        )

        # feat_a should be first due to higher ICIR
        assert ensemble[0] == "feat_a"


class TestConditionalICSelection:
    def test_linear_duplicate_is_skipped_after_residualization(self):
        rng = np.random.default_rng(123)
        n = 200
        primary = rng.standard_normal(n)
        incremental = rng.standard_normal(n)
        target = pd.Series(primary + incremental, name="target")
        feature_data = pd.DataFrame(
            {
                "feature_primary": primary,
                "feature_duplicate": primary * 3.0,
                "feature_incremental": incremental,
            }
        )
        scores = pd.DataFrame(
            {
                "feature": [
                    "feature_primary",
                    "feature_duplicate",
                    "feature_incremental",
                ],
                "icir": [3.0, 2.9, 2.0],
            }
        )

        selected = _select_features_conditional_ic(
            scores=scores,
            feature_data=feature_data,
            target=target,
            top_k=2,
            icir_threshold=0.05,
        )

        assert selected == ["feature_primary", "feature_incremental"]


class TestFeatureSelector:
    """Tests for FeatureSelector with new capabilities."""

    def test_single_split_selection(self, sample_ohlcv_data, sample_features):
        """Test standard single-split selection."""
        train_size = 3000
        val_size = 1000

        train_df = sample_ohlcv_data.iloc[:train_size].copy()
        val_df = sample_ohlcv_data.iloc[train_size : train_size + val_size].copy()

        config = FeatureSelectorConfig(top_k=3, horizon=1)
        selector = FeatureSelector(config)

        result = selector.select(sample_features, train_df, val_df)

        assert len(result.selected_configs) <= 3
        assert len(result.selected_names) <= 3
        assert len(result.scores) > 0

    def test_multi_horizon_selection(self, sample_ohlcv_data, sample_features):
        """Test selection with multi-horizon scoring."""
        train_size = 3000
        val_size = 1000

        train_df = sample_ohlcv_data.iloc[:train_size].copy()
        val_df = sample_ohlcv_data.iloc[train_size : train_size + val_size].copy()

        config = FeatureSelectorConfig(
            top_k=3,
            use_multi_horizon=True,
            ic_decay_horizons=[1, 5, 10],
            horizon_weights=[0.5, 0.3, 0.2],
        )
        selector = FeatureSelector(config)

        result = selector.select(sample_features, train_df, val_df)

        assert len(result.selected_configs) <= 3
        # Check that scores include horizon information
        assert "horizon_ic_scores" in result.scores.columns

    def test_cross_validated_selection(self, sample_ohlcv_data, sample_features):
        """Test cross-validated selection."""
        config = FeatureSelectorConfig(
            top_k=3,
            use_cross_validation=True,
            n_cv_splits=3,
            cv_test_size=500,
            cv_gap=50,
            ensemble_method="rank_average",
        )
        selector = FeatureSelector(config)

        result = selector.select(sample_features, df=sample_ohlcv_data)

        assert len(result.selected_configs) <= 3
        assert len(result.scores) > 0

    def test_hyperparameter_search(self, sample_ohlcv_data, sample_features):
        """Test hyperparameter search."""
        config = FeatureSelectorConfig(
            enable_hyperparameter_search=True,
            hyperparameter_grid={
                "top_k": [2, 3],
                "icir_threshold": [0.01, 0.02],
            },
            n_cv_splits=2,
            cv_test_size=500,
            use_cross_validation=True,
        )
        selector = FeatureSelector(config)

        result = selector.select(sample_features, df=sample_ohlcv_data)

        assert len(result.selected_configs) <= 3
        assert len(result.selected_configs) >= 0

    def test_hyperparameter_search_does_not_always_pick_the_smallest_set(self):
        """#1498: eight independent noisy views of the target beat any one view."""
        rng = np.random.default_rng(7)
        n_train, n_val = 4000, 1000
        n = n_train + n_val
        ret = rng.normal(0, 0.001, n)
        close = 100.0 * np.exp(np.cumsum(ret))
        future = np.roll(ret, -1)  # h=1 forward log return
        cols = {f"x{i}": 0.3 * future + rng.normal(0, 1.0, n) for i in range(8)}
        df = pd.DataFrame(
            {"close": close, **cols},
            index=pd.date_range("2024-01-02 09:30", periods=n, freq="1min"),
        )
        feature_configs = [
            FeatureConfig(
                name=f"x{i}",
                feature_type="column_value",
                normalize=False,
                params={"column": f"x{i}"},
            )
            for i in range(8)
        ]
        selector = FeatureSelector(
            FeatureSelectorConfig(
                enable_hyperparameter_search=True,
                hyperparameter_grid={"top_k": [1, 2, 4, 8], "icir_threshold": [0.0]},
            )
        )

        result = selector.select(
            feature_configs, train_df=df.iloc[:n_train], val_df=df.iloc[n_train:]
        )

        assert len(result.selected_names) > 2

    def test_hyperparameter_search_six_predictive_features_not_smallest_top_k(self):
        """#1341: six truly predictive, independently noised features.

        The old objective (mean |ICIR| of the selected set) fell as top_k grew
        and always picked top_k=2 here.
        """
        rng = np.random.default_rng(11)
        n_train, n_val = 4000, 1000
        n = n_train + n_val
        ret = rng.normal(0, 0.001, n)
        future = np.roll(ret, -1)  # h=1 forward log return
        cols = {f"s{i}": future + rng.normal(0, 0.001, n) for i in range(6)}
        df = pd.DataFrame(
            {"close": 100.0 * np.exp(np.cumsum(ret)), **cols},
            index=pd.date_range("2024-01-02 09:30", periods=n, freq="1min"),
        )
        feature_configs = [
            FeatureConfig(
                name=c,
                feature_type="column_value",
                normalize=False,
                params={"column": c},
            )
            for c in cols
        ]
        selector = FeatureSelector(
            FeatureSelectorConfig(
                enable_hyperparameter_search=True,
                hyperparameter_grid={"top_k": [2, 4, 6]},
            )
        )

        result = selector.select(
            feature_configs, train_df=df.iloc[:n_train], val_df=df.iloc[n_train:]
        )

        assert result.top_k != 2
        assert len(result.selected_names) > 2

    def test_hyperparameter_search_never_reads_validation_data(self):
        """#1498: the objective is computed from the training rows only."""
        rng = np.random.default_rng(3)
        n = 3000
        ret = rng.normal(0, 0.001, n)
        df = pd.DataFrame(
            {
                "close": 100.0 * np.exp(np.cumsum(ret)),
                "x0": 0.3 * np.roll(ret, -1) + rng.normal(0, 1.0, n),
                "x1": 0.3 * np.roll(ret, -1) + rng.normal(0, 1.0, n),
            },
            index=pd.date_range("2024-01-02 09:30", periods=n, freq="1min"),
        )
        configs = [
            FeatureConfig(
                name=c,
                feature_type="column_value",
                normalize=False,
                params={"column": c},
            )
            for c in ("x0", "x1")
        ]
        selector = FeatureSelector(
            FeatureSelectorConfig(
                enable_hyperparameter_search=True,
                hyperparameter_grid={"top_k": [1, 2], "icir_threshold": [0.0]},
            )
        )
        train, val = df.iloc[:2000], df.iloc[2000:]
        garbage_val = val.copy()
        garbage_val[["x0", "x1"]] = -garbage_val[["x0", "x1"]]

        a = selector.select(configs, train_df=train, val_df=val)
        b = selector.select(configs, train_df=train, val_df=garbage_val)

        assert a.selected_names == b.selected_names

    @staticmethod
    def _planted_signal_frame(n: int) -> tuple[pd.DataFrame, list[FeatureConfig]]:
        rng = np.random.default_rng(0)
        ret = rng.normal(0, 0.001, n)
        cols = {"sig": 0.3 * np.roll(ret, -1) / 0.001 + rng.normal(0, 1.0, n)}
        cols.update({f"n{i}": rng.normal(0, 1.0, n) for i in range(3)})
        df = pd.DataFrame(
            {"close": 100.0 * np.exp(np.cumsum(ret)), **cols},
            index=pd.date_range("2024-01-02 09:30", periods=n, freq="1min"),
        )
        configs = [
            FeatureConfig(
                name=c,
                feature_type="column_value",
                normalize=False,
                params={"column": c},
            )
            for c in cols
        ]
        return df, configs

    def test_cv_mode_search_scores_folds_shorter_than_the_cv_floor(self):
        """#1586: folds below the 2000-row CV floor were all skipped, so every
        grid point scored -inf and grid point 0 (an empty set) was returned."""
        df, configs = self._planted_signal_frame(3600)
        selector = FeatureSelector(
            FeatureSelectorConfig(
                use_cross_validation=True,
                enable_hyperparameter_search=True,
                hyperparameter_grid={"icir_threshold": [0.9, 0.02]},
            )
        )

        result = selector.select(configs, df=df)

        assert result.selected_names == ["feature_sig"]

    def test_search_raises_when_no_config_can_be_scored(self, monkeypatch):
        """#1586: an unscored grid must not return grid point 0 as the winner."""
        import trading_rl.features.selector as selector_module

        df, configs = self._planted_signal_frame(3000)
        monkeypatch.setattr(selector_module, "_build_oof_folds", lambda *a, **k: [])
        selector = FeatureSelector(
            FeatureSelectorConfig(
                enable_hyperparameter_search=True,
                hyperparameter_grid={"icir_threshold": [0.9, 0.02]},
            )
        )

        with pytest.raises(RuntimeError, match="could not score"):
            selector.select(configs, train_df=df.iloc[:2000], val_df=df.iloc[2000:])

    def test_cv_mode_objective_selects_inside_each_fold(self):
        """#1498: CV-mode scoring must not select on the held-out rows.

        ``late`` predicts the target only in the last block, which is a held-out
        block and never part of any fold's training rows. Selecting once on all
        rows picks it (its full-sample IC clears the threshold) and the fold
        that holds the last block then credits it. Nested selection never sees
        that signal in training, so the feature earns nothing.
        """
        rng = np.random.default_rng(11)
        n = 10_000
        ret = rng.normal(0, 0.001, n)
        future = np.roll(ret, -1)
        late = rng.normal(0, 1.0, n)
        last_block = slice(8000, n)
        late[last_block] = future[last_block] / 0.001 + rng.normal(0, 0.3, 2000)
        df = pd.DataFrame(
            {"close": 100.0 * np.exp(np.cumsum(ret)), "late": late},
            index=pd.date_range("2024-01-02 09:30", periods=n, freq="1min"),
        )
        configs = [
            FeatureConfig(
                name="late",
                feature_type="column_value",
                normalize=False,
                params={"column": "late"},
            )
        ]
        selector = FeatureSelector(
            FeatureSelectorConfig(
                use_cross_validation=True,
                # Enough splits that the last inner split reaches the final
                # block when selecting on all rows.
                n_cv_splits=20,
                cv_test_size=500,
                cv_gap=10,
                top_k=1,
                icir_threshold=0.05,
            )
        )
        folds = _build_oof_folds(configs, df, purge=1)

        # The leak this guards against: selection on all rows credits ``late``.
        name = configs[0].get_output_name()
        full = selector.select(configs, df=df)
        assert full.selected_names == [name]
        leaky = np.mean(
            [
                ic
                for fold in folds
                if (ic := _fold_composite_ic(fold, [name], {name: 1.0}, 1)) is not None
            ]
        )
        assert leaky > 0.1

        assert abs(_nested_composite_ic(selector, configs, folds)) < 0.05

    def test_combined_cv_and_multi_horizon(self, sample_ohlcv_data, sample_features):
        """Test combining CV and multi-horizon."""
        config = FeatureSelectorConfig(
            top_k=3,
            use_cross_validation=True,
            use_multi_horizon=True,
            n_cv_splits=3,
            cv_test_size=500,
            ic_decay_horizons=[1, 5],
            horizon_weights=[0.6, 0.4],
            ensemble_method="majority",
        )
        selector = FeatureSelector(config)

        result = selector.select(sample_features, df=sample_ohlcv_data)

        assert len(result.selected_configs) <= 3


class TestConfigurationValidation:
    """Tests for configuration validation."""

    def test_invalid_ensemble_method(self):
        """Test that invalid ensemble method raises error."""
        with pytest.raises(ValueError, match="ensemble_method"):
            FeatureSelectorConfig(ensemble_method="invalid")

    def test_invalid_multi_horizon_config(self):
        """Test that invalid multi-horizon config raises error."""
        # use_multi_horizon but no horizons
        with pytest.raises(ValueError, match="ic_decay_horizons"):
            FeatureSelectorConfig(
                use_multi_horizon=True,
                ic_decay_horizons=[],
            )

        # Mismatched weights length
        with pytest.raises(ValueError, match="horizon_weights"):
            FeatureSelectorConfig(
                use_multi_horizon=True,
                ic_decay_horizons=[1, 5, 10],
                horizon_weights=[0.5, 0.5],  # Only 2 weights for 3 horizons
            )

    def test_invalid_cv_config(self):
        """Test that invalid CV config raises error."""
        with pytest.raises(ValueError, match="n_cv_splits"):
            FeatureSelectorConfig(
                use_cross_validation=True,
                n_cv_splits=1,  # Must be >= 2
            )

        with pytest.raises(ValueError, match="cv_test_size"):
            FeatureSelectorConfig(
                use_cross_validation=True,
                cv_test_size=0,  # Must be > 0
            )

    def test_invalid_hyperparameter_grid(self):
        """Test that invalid hyperparameter grid raises error."""
        with pytest.raises(ValueError, match="Invalid hyperparameter"):
            FeatureSelectorConfig(
                enable_hyperparameter_search=True,
                hyperparameter_grid={
                    "invalid_param": [1, 2, 3],  # Invalid parameter name
                },
            )

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"horizon": 0}, "horizon must be"),
            ({"horizon": -1}, "horizon must be"),
            ({"ic_decay_horizons": [1, 0, 5]}, "ic_decay_horizons"),
            ({"top_k": 0}, "top_k must be"),
            (
                {
                    "enable_hyperparameter_search": True,
                    "hyperparameter_grid": {"horizon": [1, -1]},
                },
                "hyperparameter_grid",
            ),
        ],
    )
    def test_non_positive_horizon_or_top_k_is_rejected(self, kwargs, match):
        """Issue #1591: horizon 0 emptied the selection, -1 used a past return."""
        with pytest.raises(ValueError, match=match):
            FeatureSelectorConfig(**kwargs)


class TestWriteSelectedYaml:
    def test_write_selected_yaml_preserves_selected_config_fields(self, tmp_path):
        selected = [
            FeatureConfig(
                name="log_return",
                feature_type="log_return",
                normalize=False,
                normalization_method="none",
                params={"column": "close"},
                output_name="feature_lr_custom",
                domain="mft",
            ),
            FeatureConfig(
                name="rsi",
                feature_type="rsi",
                normalize=True,
                params={"period": 3},
            ),
        ]
        result = FeatureSelectionResult(
            selected_configs=selected,
            scores=pd.DataFrame(),
            ic_series={},
            correlation_matrix=pd.DataFrame(),
            selected_names=["feature_lr_custom", "feature_rsi"],
            top_k=2,
            icir_threshold=0.02,
        )
        output_path = tmp_path / "selected_features.yaml"

        written = FeatureSelector.write_selected_yaml(result, output_path)

        assert written == output_path
        payload = yaml.safe_load(output_path.read_text(encoding="utf-8"))
        assert payload == {
            "features": [
                {
                    "name": "log_return",
                    "feature_type": "log_return",
                    "normalize": False,
                    "normalization_method": "none",
                    "rolling_window": 1000,
                    "reset_on_session_break": True,
                    "session_break_threshold_hours": 1.0,
                    "use_time_weights": False,
                    "domain": "mft",
                    "params": {"column": "close"},
                    "output_name": "feature_lr_custom",
                },
                {
                    "name": "rsi",
                    "feature_type": "rsi",
                    "normalize": True,
                    "normalization_method": "running",
                    "rolling_window": 1000,
                    "reset_on_session_break": True,
                    "session_break_threshold_hours": 1.0,
                    "use_time_weights": False,
                    "domain": "shared",
                    "params": {"period": 3},
                },
            ]
        }

    def test_write_selected_yaml_omits_empty_params_and_default_output_name(
        self, tmp_path
    ):
        result = FeatureSelectionResult(
            selected_configs=[
                FeatureConfig(name="high", feature_type="high", params={})
            ],
            scores=pd.DataFrame(),
            ic_series={},
            correlation_matrix=pd.DataFrame(),
            selected_names=["feature_high"],
            top_k=1,
            icir_threshold=0.02,
        )

        FeatureSelector.write_selected_yaml(result, tmp_path / "selected.yaml")

        payload = yaml.safe_load(
            (tmp_path / "selected.yaml").read_text(encoding="utf-8")
        )
        assert payload == {
            "features": [
                {
                    "name": "high",
                    "feature_type": "high",
                    "normalize": True,
                    "normalization_method": "running",
                    "rolling_window": 1000,
                    "reset_on_session_break": True,
                    "session_break_threshold_hours": 1.0,
                    "use_time_weights": False,
                    "domain": "shared",
                }
            ]
        }

    def test_write_selected_yaml_preserves_non_default_normalization_settings(
        self, tmp_path
    ):
        """Regression test: rolling-window normalization overrides must round-trip.

        Selecting from a config with normalization_method="rolling" and a custom
        rolling_window must not silently revert to the running-normalization
        defaults when the selected features are written back out to YAML.
        """
        result = FeatureSelectionResult(
            selected_configs=[
                FeatureConfig(
                    name="mid_price",
                    feature_type="mid_price",
                    normalize=True,
                    normalization_method="rolling",
                    rolling_window=500,
                    reset_on_session_break=False,
                    session_break_threshold_hours=2.0,
                    use_time_weights=True,
                )
            ],
            scores=pd.DataFrame(),
            ic_series={},
            correlation_matrix=pd.DataFrame(),
            selected_names=["feature_mid_price"],
            top_k=1,
            icir_threshold=0.02,
        )

        FeatureSelector.write_selected_yaml(result, tmp_path / "selected.yaml")

        payload = yaml.safe_load(
            (tmp_path / "selected.yaml").read_text(encoding="utf-8")
        )
        entry = payload["features"][0]
        assert entry["normalization_method"] == "rolling"
        assert entry["rolling_window"] == 500
        assert entry["reset_on_session_break"] is False
        assert entry["session_break_threshold_hours"] == 2.0
        assert entry["use_time_weights"] is True


class TestRollingICFormula:
    """_compute_ic_series must compute a true rolling Spearman correlation,
    not a rolling Pearson correlation of globally-assigned ranks."""

    def test_windowed_ic_matches_local_spearman_under_global_drift(self):
        n = 400
        window = 20
        base = np.linspace(0, 50, n)
        feature = base.copy()
        target = base.copy() * 0.5

        # Embed a window with perfect local rank anti-correlation inside an
        # overall upward-drifting series. A global-rank-then-Pearson
        # computation diverges from the true local Spearman here because the
        # window's globally-assigned ranks are not evenly spaced.
        w_start = 200
        idx = np.arange(w_start, w_start + window)
        feature[idx] = base[w_start] + np.arange(window)
        target[idx] = base[w_start] * 0.5 - np.arange(window)

        rolling_ic = _compute_ic_series(
            pd.Series(feature), pd.Series(target), window_size=window
        )

        assert rolling_ic.loc[idx[-1]] == pytest.approx(-1.0, abs=1e-9)


def test_weighted_ensemble_only_returns_features_a_split_selected():
    """Issue #1161: unselected features were ranked by mean |ICIR| and returned."""
    from trading_rl.features.selector import EnsembleMethod, _ensemble_select_features

    scores = pd.DataFrame({"feature": ["a", "b", "c"], "icir": [0.5, 0.001, 0.0005]})
    result = _ensemble_select_features(
        [["a"], ["a"], ["a"]], EnsembleMethod.WEIGHTED, [scores] * 3
    )
    assert result == ["a"]


def test_conditional_ic_screens_every_candidate_on_its_own_icir():
    """Issue #1340: a feature failing the |ICIR| screen is never selected."""
    rng = np.random.default_rng(0)
    target = pd.Series(rng.normal(size=2_000))
    features = pd.DataFrame(
        {
            "feature_a": target + rng.normal(size=2_000),
            "feature_b": target + rng.normal(size=2_000),
        }
    )
    scores = pd.DataFrame({"feature": ["feature_a", "feature_b"], "icir": [0.5, 0.001]})
    assert _select_features_conditional_ic(scores, features, target, 2, 0.02) == [
        "feature_a"
    ]


def test_conditional_ic_residual_score_uses_rolling_icir_with_window():
    """Issue #1342: residual gate is on the same ICIR scale as the first pick."""
    rng = np.random.default_rng(1)
    target = pd.Series(rng.normal(size=3_000))
    features = pd.DataFrame(
        {
            "feature_a": target + rng.normal(size=3_000),
            "feature_b": 0.3 * target + rng.normal(size=3_000),
        }
    )
    scores = pd.DataFrame({"feature": ["feature_a", "feature_b"], "icir": [3.0, 2.0]})
    # Full-sample IC of b is ~0.1 (< 0.5) but its rolling ICIR is well above it.
    assert _select_features_conditional_ic(scores, features, target, 2, 0.5) == [
        "feature_a"
    ]
    assert _select_features_conditional_ic(
        scores, features, target, 2, 0.5, window_size=200
    ) == ["feature_a", "feature_b"]


def test_conditional_ic_residual_score_uses_multi_horizon_composite():
    """Issue #1588: later picks were screened on the first horizon alone."""
    rng = np.random.default_rng(2)
    n = 2_000
    fast, slow = rng.normal(size=n), rng.normal(size=n)
    features = pd.DataFrame({"feature_fast": fast, "feature_slow": slow})
    targets = {
        1: pd.Series(fast + rng.normal(size=n)),
        20: pd.Series(slow + rng.normal(size=n)),
    }
    # Composite ICs: each feature is ~0.7 at one horizon and ~0 at the other.
    scores = pd.DataFrame(
        {"feature": ["feature_fast", "feature_slow"], "icir": [0.36, 0.34]}
    )

    assert _select_features_conditional_ic(scores, features, targets[1], 2, 0.2) == [
        "feature_fast"
    ]
    assert _select_features_conditional_ic(
        scores, features, targets, 2, 0.2, horizon_weights=[0.5, 0.5]
    ) == ["feature_fast", "feature_slow"]


def _short_val_frame(n_train: int, n_val: int) -> tuple[pd.DataFrame, list]:
    rng = np.random.default_rng(4)
    n = n_train + n_val
    ret = rng.normal(0, 0.001, n)
    df = pd.DataFrame(
        {
            "close": 100.0 * np.exp(np.cumsum(ret)),
            "sig": 0.3 * np.roll(ret, -1) / 0.001 + rng.normal(0, 1.0, n),
            "noise": rng.normal(0, 1.0, n),
        },
        index=pd.date_range("2024-01-02 09:30", periods=n, freq="1min"),
    )
    configs = [
        FeatureConfig(
            name=c, feature_type="column_value", normalize=False, params={"column": c}
        )
        for c in ("sig", "noise")
    ]
    return df, configs


@pytest.mark.parametrize("use_multi_horizon", [False, True])
def test_short_validation_reports_nan_val_ic(use_multi_horizon):
    """Issue #1595: a val split with < 10 aligned rows reported val_mean_ic 0.0."""
    df, configs = _short_val_frame(3000, 10)
    result = FeatureSelector(
        FeatureSelectorConfig(top_k=2, use_multi_horizon=use_multi_horizon)
    ).select(configs, train_df=df.iloc[:3000], val_df=df.iloc[3000:])

    assert result.scores["val_mean_ic"].isna().all()
    assert result.scores["ic_stability"].isna().all()
    assert result.scores["mean_ic"].notna().all()


def test_multi_horizon_train_composite_does_not_depend_on_val_length():
    """Issue #1594: a val split shorter than a horizon dropped it from train."""
    df, configs = _short_val_frame(3000, 200)
    selector = FeatureSelector(FeatureSelectorConfig(top_k=2, use_multi_horizon=True))
    cols = ["feature", "mean_ic", "icir"]

    long_val = selector.select(configs, train_df=df.iloc[:3000], val_df=df.iloc[3000:])
    short_val = selector.select(
        configs, train_df=df.iloc[:3000], val_df=df.iloc[3000:3012]
    )

    pd.testing.assert_frame_equal(
        long_val.scores[cols].sort_values("feature").reset_index(drop=True),
        short_val.scores[cols].sort_values("feature").reset_index(drop=True),
    )
    assert "20:" in short_val.scores["horizon_ic_scores"].iloc[0]


def test_oof_test_blocks_are_not_cold_started():
    """Issue #1592: OOF test blocks were transformed alone, restarting the
    session-aware running normalizers mid-session."""
    from trading_rl.features.pipeline import FeaturePipeline

    rng = np.random.default_rng(5)
    n = 2_000
    df = pd.DataFrame(
        {
            "close": 100.0 + np.cumsum(rng.normal(0, 0.1, n)),
            "x": rng.normal(0, 1.0, n),
        },
        index=pd.date_range("2024-01-02 09:30", periods=n, freq="1s"),
    )
    configs = [
        FeatureConfig(
            name="x",
            feature_type="column_value",
            params={"column": "x"},
            normalization_method="running",
            normalization_min_periods=1,
        )
    ]

    folds = _build_oof_folds(configs, df, purge=1)

    assert folds
    edges = np.linspace(0, n, len(folds) + 2).astype(int)
    for i, fold in enumerate(folds):
        pipeline = FeaturePipeline(configs).fit(fold.fit_raw)
        one_pass = pipeline.transform(df.iloc[: edges[i + 2]], keep_nan=True)
        expected = one_pass.iloc[edges[i + 1] + 1 :]
        pd.testing.assert_frame_equal(fold.features, expected)
        # A cold start reads 0 on the first rows of the block.
        assert fold.features.iloc[:2].abs().to_numpy().sum() > 0


def test_selector_val_features_are_not_cold_started():
    """Issue #1453: val is transformed in one pass with train, not restarted."""
    from trading_rl.features.pipeline import FeaturePipeline

    cfg = FeatureConfig(
        name="x",
        feature_type="column_value",
        params={"column": "x"},
        normalization_method="running",
        normalization_min_periods=3,
    )
    pipeline = FeaturePipeline([cfg])
    index = pd.date_range("2024-01-02 09:30", periods=400, freq="1s")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"x": np.r_[np.zeros(200), rng.normal(size=200)] + 100.0}, index=index
    )
    pipeline.fit(df.iloc[:200])
    seen = []
    orig = pipeline.transform

    def spy(frame, *args, **kwargs):
        seen.append(len(frame))
        return orig(frame, *args, **kwargs)

    pipeline.transform = spy
    train_f, val_f = pipeline.transform_split(df.iloc[:200], df.iloc[200:])
    assert seen == [400]
    # A cold start would give val[0:3] == 0 followed by a huge z-score.
    assert val_f.iloc[:3].abs().to_numpy().max() > 0
    assert val_f.abs().to_numpy().max() < 50
    assert len(train_f) == 200 and len(val_f) == 200


def test_compute_ic_series_window_larger_than_data_falls_back():
    """Issue #1454: an oversized window must not yield an empty IC series."""
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=100))
    y = x + rng.normal(scale=0.1, size=100)
    ic = _compute_ic_series(x, y, window_size=500)
    assert len(ic) == 1
    assert ic.iloc[0] > 0.5


@pytest.mark.parametrize("multi_horizon", [False, True])
def test_select_pairs_target_by_position_with_repeated_timestamps(multi_horizon):
    """Issue #1773: repeated timestamps plus a NaN feature row must not crash."""
    from trading_rl.features.selector import FeatureSelector, FeatureSelectorConfig

    rng = np.random.default_rng(0)
    n = 600
    index = pd.date_range("2024-01-01 09:00", periods=n // 2, freq="1s")
    index = index[np.repeat(np.arange(n // 2), 2)]
    close = 100 + np.cumsum(rng.normal(size=n)) * 0.1
    df = pd.DataFrame(
        {
            "close": close,
            "high": close + 0.1,
            "low": close - 0.1,
            "volume": rng.integers(1, 100, n).astype(float),
        },
        index=index,
    )
    df.loc[df.index[5], "volume"] = np.nan
    configs = [
        FeatureConfig(name="lr", feature_type="log_return"),
        FeatureConfig(name="hi", feature_type="high"),
        FeatureConfig(name="lv", feature_type="log_volume", normalize=False),
    ]
    selector = FeatureSelector(
        FeatureSelectorConfig(
            top_k=3,
            icir_threshold=0.0,
            use_multi_horizon=multi_horizon,
            ic_decay_horizons=[1, 5],
        )
    )
    result = selector.select(configs, df.iloc[:400], df.iloc[400:])
    assert len(result.selected_names) == 3


def test_transform_split_returns_kept_positions():
    """Issue #1773: positions index the kept rows within each split."""
    from trading_rl.features.pipeline import FeaturePipeline

    pipeline = FeaturePipeline(
        [FeatureConfig(name="v", feature_type="log_volume", normalize=False)]
    )
    index = pd.DatetimeIndex(["2024-01-01"] * 6)
    df = pd.DataFrame({"volume": [1.0, np.nan, 3.0, 4.0, np.nan, 6.0]}, index=index)
    pipeline.fit(df.iloc[:3])
    train, val, train_pos, val_pos = pipeline.transform_split(
        df.iloc[:3], df.iloc[3:], return_positions=True
    )
    np.testing.assert_array_equal(train_pos, [0, 2])
    np.testing.assert_array_equal(val_pos, [0, 2])
    assert len(train) == 2 and len(val) == 2


def test_multi_horizon_oof_objective_ignores_horizon():
    """Issue #1771: multi-horizon candidates are scored on ic_decay_horizons."""
    rng = np.random.default_rng(3)
    n = 6000
    index = pd.date_range("2024-01-01 09:00", periods=n, freq="1s")
    slow = pd.Series(rng.normal(size=n)).rolling(20, min_periods=1).mean().to_numpy()
    fast = rng.normal(size=n)
    ret = 0.15 * fast + 0.05 * slow + rng.normal(size=n)
    close = 100 * np.exp(np.cumsum(np.r_[0, ret[:-1]] * 1e-3))
    df = pd.DataFrame({"close": close, "slow": slow, "fast": fast}, index=index)
    configs = [
        FeatureConfig(
            name=k, feature_type="column_value", params={"column": k}, normalize=False
        )
        for k in ["slow", "fast"]
    ]
    folds = _build_oof_folds(configs, df, purge=20)
    scores = [
        _nested_composite_ic(
            FeatureSelector(
                FeatureSelectorConfig(
                    top_k=2,
                    horizon=h,
                    use_multi_horizon=True,
                    ic_decay_horizons=[5, 10, 20],
                )
            ),
            configs,
            folds,
        )
        for h in (1, 20)
    ]
    assert np.isfinite(scores[0])
    assert scores[0] == pytest.approx(scores[1])


def test_horizon_grid_is_rejected_in_multi_horizon_mode():
    """Issue #1771: a horizon grid key would only change the scoring target."""
    with pytest.raises(ValueError, match="use_multi_horizon"):
        FeatureSelectorConfig(
            use_multi_horizon=True,
            enable_hyperparameter_search=True,
            hyperparameter_grid={"horizon": [1, 5]},
        )
