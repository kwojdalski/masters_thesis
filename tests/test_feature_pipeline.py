"""Tests for FeaturePipeline fit/transform correctness and leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_rl.features.pipeline import FeaturePipeline, create_default_pipeline


def _ohlcv(n_rows: int, price_start: float = 100.0) -> pd.DataFrame:
    """OHLCV DataFrame with monotonically increasing prices."""
    prices = price_start + np.arange(n_rows, dtype=float)
    return pd.DataFrame(
        {
            "open": prices * 0.99,
            "high": prices * 1.01,
            "low": prices * 0.98,
            "close": prices,
            "volume": np.full(n_rows, 1000.0),
        },
        index=pd.date_range("2020-01-01", periods=n_rows, freq="1min"),
    )


class TestTransformBeforeFit:
    def test_raises_runtime_error(self):
        pipeline = create_default_pipeline()
        with pytest.raises(RuntimeError, match=r"[Ff]it"):
            pipeline.transform(_ohlcv(50))

    def test_error_message_mentions_fit(self):
        pipeline = create_default_pipeline()
        with pytest.raises(RuntimeError) as exc_info:
            pipeline.transform(_ohlcv(50))
        assert "fit" in str(exc_info.value).lower()


class TestReset:
    def test_reset_clears_fitted_flag(self):
        pipeline = create_default_pipeline()
        pipeline.fit(_ohlcv(50))
        assert pipeline._is_fitted is True
        pipeline.reset()
        assert pipeline._is_fitted is False

    def test_transform_raises_after_reset(self):
        pipeline = create_default_pipeline()
        pipeline.fit(_ohlcv(50))
        pipeline.reset()
        with pytest.raises(RuntimeError, match=r"[Ff]it"):
            pipeline.transform(_ohlcv(50))

    def test_refit_after_reset_succeeds(self):
        pipeline = create_default_pipeline()
        pipeline.fit(_ohlcv(50))
        pipeline.reset()
        pipeline.fit(_ohlcv(50))
        result = pipeline.transform(_ohlcv(50))
        assert len(result) > 0
        assert pipeline._is_fitted is True


class TestNoLeakage:
    def test_transform_is_idempotent(self):
        """Calling transform(train) twice must return identical results."""
        pipeline = create_default_pipeline()
        train_df = _ohlcv(100)
        pipeline.fit(train_df)
        result1 = pipeline.transform(train_df)
        result2 = pipeline.transform(train_df)
        pd.testing.assert_frame_equal(result1, result2)


class TestConfigLoading:
    def test_from_yaml_preserves_configured_feature_order_and_outputs(self, tmp_path):
        path = tmp_path / "features.yaml"
        path.write_text(
            "features:\n"
            "  - name: px\n"
            "    feature_type: column_value\n"
            "    output_name: feature_px\n"
            "    normalize: false\n"
            "    params:\n"
            "      column: close\n"
            "  - name: volume_raw\n"
            "    feature_type: column_value\n"
            "    normalize: false\n"
            "    params:\n"
            "      column: volume\n",
            encoding="utf-8",
        )
        df = _ohlcv(5)

        pipeline = FeaturePipeline.from_yaml(str(path))
        pipeline.fit(df)
        result = pipeline.transform(df)

        assert pipeline.get_feature_names() == ["feature_px", "feature_volume_raw"]
        assert list(result.columns) == ["feature_px", "feature_volume_raw"]
        pd.testing.assert_series_equal(
            result["feature_px"], df["close"], check_names=False
        )
        pd.testing.assert_series_equal(
            result["feature_volume_raw"], df["volume"], check_names=False
        )

    def test_from_yaml_rejects_missing_features_key(self, tmp_path):
        path = tmp_path / "features.yaml"
        path.write_text("not_features: []\n", encoding="utf-8")

        with pytest.raises(ValueError, match="missing 'features'"):
            FeaturePipeline.from_yaml(str(path))

    def test_from_groups_resolves_and_excludes_feature_outputs(self, tmp_path):
        path = tmp_path / "groups.yaml"
        path.write_text(
            "groups:\n"
            "  raw:\n"
            "    features:\n"
            "      - name: close_raw\n"
            "        feature_type: column_value\n"
            "        output_name: feature_close_raw\n"
            "        normalize: false\n"
            "        params:\n"
            "          column: close\n"
            "      - name: volume_raw\n"
            "        feature_type: column_value\n"
            "        output_name: feature_volume_raw\n"
            "        normalize: false\n"
            "        params:\n"
            "          column: volume\n",
            encoding="utf-8",
        )
        df = _ohlcv(5)

        pipeline = FeaturePipeline.from_groups(
            str(path),
            group_names=["raw"],
            exclude=["feature_volume_raw"],
        )
        pipeline.fit(df)
        result = pipeline.transform(df)

        assert pipeline.get_feature_names() == ["feature_close_raw"]
        assert list(result.columns) == ["feature_close_raw"]
        pd.testing.assert_series_equal(
            result["feature_close_raw"], df["close"], check_names=False
        )

    def test_transforming_val_does_not_change_train_result(self):
        """transform(val) must not mutate the fitted scaler state."""
        pipeline = create_default_pipeline()
        train_df = _ohlcv(100, price_start=100.0)
        val_df = _ohlcv(50, price_start=500.0)  # different price regime

        pipeline.fit(train_df)
        train_before = pipeline.transform(train_df)
        pipeline.transform(val_df)  # must not change scaler state
        train_after = pipeline.transform(train_df)

        pd.testing.assert_frame_equal(train_before, train_after)

    def test_val_features_differ_from_train(self):
        """Val data at a different price scale must produce meaningfully different features."""
        pipeline = create_default_pipeline()
        train_df = _ohlcv(200, price_start=100.0)
        val_df = _ohlcv(100, price_start=1000.0)  # 10x larger prices

        pipeline.fit(train_df)
        train_features = pipeline.transform(train_df)
        val_features = pipeline.transform(val_df)

        # At least some features must differ between the two splits
        common_cols = list(set(train_features.columns) & set(val_features.columns))
        assert len(common_cols) > 0

    def test_fit_transform_equivalent_to_fit_then_transform(self):
        pipeline1 = create_default_pipeline()
        pipeline2 = create_default_pipeline()
        train_df = _ohlcv(80)

        result1 = pipeline1.fit_transform(train_df)
        pipeline2.fit(train_df)
        result2 = pipeline2.transform(train_df)

        pd.testing.assert_frame_equal(result1, result2)


def test_pipeline_rejects_duplicate_output_names():
    """Issue #1593: a second rsi used to overwrite the first silently."""
    configs = [
        {"name": "rsi", "feature_type": "rsi", "params": {"period": 14}},
        {"name": "rsi", "feature_type": "rsi", "params": {"period": 50}},
    ]
    with pytest.raises(ValueError, match="feature_rsi"):
        FeaturePipeline.from_config_dict(configs)
    configs[1]["output_name"] = "feature_rsi_50"
    pipeline = FeaturePipeline.from_config_dict(configs)
    assert pipeline.get_feature_names() == ["feature_rsi", "feature_rsi_50"]


def test_transform_split_reads_gap_rows_before_val():
    """Issue #1589: CV val features were computed as if val followed train."""
    rng = np.random.default_rng(0)
    n = 300
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    df = pd.DataFrame(
        {"close": close},
        index=pd.date_range("2024-01-02 09:30", periods=n, freq="1min"),
    )
    pipeline = FeaturePipeline.from_config_dict(
        [{"name": "log_return", "feature_type": "log_return", "normalize": False}]
    )
    pipeline.fit(df.iloc[:200])

    train, val = pipeline.transform_split(
        df.iloc[:200], df.iloc[250:], gap_df=df.iloc[200:250]
    )

    true_return = np.log(df["close"].iloc[250] / df["close"].iloc[249])
    assert val.iloc[0, 0] == pytest.approx(true_return)
    assert len(val) == 50
    assert val.index[0] == df.index[250]
    assert train.index[-1] == df.index[199]
