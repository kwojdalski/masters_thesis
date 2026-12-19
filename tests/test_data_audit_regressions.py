"""Regressions found by the December 2026 audit of the data and feature code."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from data_generator import PriceDataGenerator
from logger import get_logger
from trading_rl.config import ExperimentConfig
from trading_rl.data.preparation import PrepareDataConfig, prepare_data
from trading_rl.data_fetchers.download_tracker import DownloadTracker
from trading_rl.data_fetchers.stock_fetcher import StockDataFetcher
from trading_rl.data_loading import load_memmap_paths, save_symbol_memmap
from trading_rl.data_utils import build_prepared_dataset
from trading_rl.feature_research.config import FeatureResearchConfig
from trading_rl.feature_research.service import _VAL_POOL_CAP, _sample_rows
from trading_rl.features.base import FeatureConfig
from trading_rl.features.pipeline import FeaturePipeline
from trading_rl.features.selector import _compute_ic_series

_ROOT = Path(__file__).resolve().parents[1]


def _bars(n: int = 600, seed: int = 0, day: str = "2026-02-25") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + rng.normal(0, 0.1, n).cumsum()
    columns = dict.fromkeys(("open", "high", "low", "close"), close)
    index = pd.date_range(f"{day} 14:30", periods=n, freq="s")
    return pd.DataFrame(columns | {"volume": 1.0}, index=index)


def _write_features(path: Path, lag: int) -> None:
    path.write_text(
        "features:\n"
        "  - name: lagged\n"
        "    feature_type: return_lag\n"
        "    normalize: false\n"
        f"    params: {{column: close, lag: {lag}}}\n"
    )


def test_training_memmaps_follow_a_feature_parameter_change(tmp_path: Path) -> None:
    _bars(seed=0).to_parquet(tmp_path / "AAPL_2026-02-25.parquet")
    _bars(seed=1, day="2026-03-02").to_parquet(tmp_path / "AAPL_2026-03-02.parquet")
    features = tmp_path / "features.yaml"
    config = ExperimentConfig.from_dict(
        {
            "data": {
                "data_paths": [str(tmp_path / "AAPL_2026-02-25.parquet")],
                "val_data_paths": [str(tmp_path / "AAPL_2026-03-02.parquet")],
                "train_size": None,
                "feature_config": str(features),
                "feature_cache_dir": None,
                "prepared_data_dir": str(tmp_path / "prepared"),
                "memmap_dir": str(tmp_path / "memmap"),
                "warmup_rows": 0,
            },
            "env": {"backend": "tradingenv", "price_column": "close"},
        }
    )

    def _train_feature(lag: int) -> np.ndarray:
        _write_features(features, lag)
        build_prepared_dataset(config, get_logger(__name__))
        (paths,) = load_memmap_paths(tmp_path / "memmap")
        column = paths.columns.index("feature_lagged")
        return np.array(np.load(paths.data_path)[:, column])

    assert not np.allclose(_train_feature(1), _train_feature(5), equal_nan=True)


def test_memmaps_are_listed_in_build_order(tmp_path: Path) -> None:
    for i in range(12):
        save_symbol_memmap(_bars(5), tmp_path, str(i), symbol=f"S{i}")

    assert [p.symbol for p in load_memmap_paths(tmp_path)] == [
        f"S{i}" for i in range(12)
    ]


def test_feature_cache_serves_rows_beyond_an_earlier_test_end(tmp_path: Path) -> None:
    _bars(1_000).to_parquet(tmp_path / "bars.parquet")
    _write_features(tmp_path / "f.yaml", 1)

    def _sizes(
        train: int, val: int | None = None, test: int | None = None
    ) -> list[int]:
        config = PrepareDataConfig(
            train_size=train,
            validation_size=val,
            test_size=test,
            feature_config_path=str(tmp_path / "f.yaml"),
            feature_cache_dir=str(tmp_path / "cache"),
        )
        return [len(s) for s in prepare_data(str(tmp_path / "bars.parquet"), config)]

    assert _sizes(100, 50, 50) == [100, 50, 50]
    assert _sizes(400) == [400, 300, 300]
    with pytest.raises(ValueError, match="exceeds"):
        _sizes(400, 300, 900)


def test_rolling_ic_pairs_rows_when_timestamps_repeat() -> None:
    rng = np.random.default_rng(0)
    n, window = 400, 100
    index = pd.DatetimeIndex(pd.date_range("2026-03-02", periods=n // 2).repeat(2))
    target = pd.Series(rng.normal(size=n), index=index, name="t")
    feature = pd.Series(target.to_numpy() + rng.normal(size=n), index=index, name="f")

    ic = _compute_ic_series(feature, target, window)

    expected = [
        spearmanr(feature[i : i + window], target[i : i + window]).statistic
        for i in range(n - window + 1)
    ]
    np.testing.assert_allclose(ic, expected)


def test_research_sample_has_the_requested_size() -> None:
    n = 2 * _VAL_POOL_CAP
    index = pd.DatetimeIndex(
        pd.date_range("2026-03-02", periods=n // 2, freq="s").repeat(2)
    )
    features = pd.DataFrame({"x": np.arange(n, dtype=float)}, index=index)

    sampled, target = _sample_rows(features, features["x"])

    assert len(sampled) == _VAL_POOL_CAP
    assert (sampled["x"] == target).all()


def test_research_uses_the_training_row_filter_and_rejects_unknown_keys() -> None:
    for path in (_ROOT / "src" / "configs" / "feature_research").glob("*.yaml"):
        FeatureResearchConfig.from_yaml(path)
    pooled = FeatureResearchConfig.from_yaml(
        _ROOT / "src/configs/feature_research/pooled_daily_hft_lob.yaml"
    )
    assert pooled.data.filter_lob_levels == 5

    scenario = ExperimentConfig()
    scenario.data.feature_config = "f.yaml"
    scenario.data.filter_lob_levels = 5
    scenario.data.filter_lob_keep_trades = True
    scenario.data.max_rows_per_file = 20_000
    derived = FeatureResearchConfig.from_experiment_config(scenario)
    assert derived.data.filter_lob_levels == 5
    assert derived.data.filter_lob_keep_trades
    assert derived.data.max_rows_per_file == 20_000  # issue #916

    with pytest.raises(ValueError, match=r"research\.horizon"):
        FeatureResearchConfig.from_dict(
            {"data": {"feature_config": "f"}, "research": {"horizon": 1}}
        )


def _fetcher(tmp_path: Path) -> StockDataFetcher:
    return StockDataFetcher(output_dir=str(tmp_path))


def test_minute_bars_from_book_events_use_trades_only(tmp_path: Path) -> None:
    index = pd.DatetimeIndex(
        ["2026-03-02 14:30:01", "2026-03-02 14:30:02", "2026-03-02 14:41:00"], tz="UTC"
    )
    events = pd.DataFrame(
        {
            "action": ["T", "A", "T"],
            "price": [100.0, 250.0, 102.0],
            "size": [10, 999, 20],
            "volume": [10, 999, 20],
        },
        index=index,
    )

    bars = _fetcher(tmp_path)._convert_to_ohlcv(events, "mbp-10", "5m")

    assert list(bars["high"]) == [100.0, 100.0, 102.0]
    assert list(bars["volume"]) == [10, 0, 20]
    assert bars.index[1] - bars.index[0] == pd.Timedelta("5min")


def test_empty_bars_stay_at_the_previous_close(tmp_path: Path) -> None:
    index = pd.to_datetime(
        ["2026-03-02 14:00", "2026-03-02 14:30", "2026-03-02 14:59", "2026-03-02 16:10"]
    )
    trades = pd.DataFrame({"price": [10.0, 15.0, 12.0, 13.0], "volume": 1}, index=index)

    bars = _fetcher(tmp_path)._convert_to_ohlcv(trades, "trades", "1h")

    assert bars.iloc[1][["open", "high", "low", "close"]].tolist() == [12.0] * 4


def test_a_deleted_download_is_fetched_again(tmp_path: Path) -> None:
    tracker = DownloadTracker(cache_dir=str(tmp_path / "cache"))
    output = tmp_path / "x.parquet"
    output.write_bytes(b"data")
    request = {
        "symbols": ["AAPL"],
        "start_date": "2026-03-02",
        "end_date": "2026-03-03",
        "source": "databento",
    }
    tracker.record_download(**request, output_files=[str(output)], rows_downloaded=1)
    assert not tracker.should_download(**request)[0]

    output.unlink()

    assert tracker.should_download(**request)[0]


def test_generator_accepts_a_log_level(tmp_path: Path, monkeypatch) -> None:
    levels: list[str] = []
    monkeypatch.setattr(
        "data_generator._generator.setup_logging", lambda *, level: levels.append(level)
    )

    PriceDataGenerator(output_dir=str(tmp_path), log_level="WARNING")

    assert levels == ["WARNING"]


def test_synthetic_buyers_pay_the_ask(tmp_path: Path) -> None:
    PriceDataGenerator(output_dir=str(tmp_path)).generate_hft_sine_wave_lob(
        output_file="lob.parquet", n_events=2_000
    )
    events = pd.read_parquet(tmp_path / "lob.parquet")
    trades = events[events["action"] == "T"]
    buys, sells = trades[trades["side"] == "B"], trades[trades["side"] == "A"]

    assert (buys["price"] == buys["ask_px_00"]).all()
    assert (sells["price"] == sells["bid_px_00"]).all()


def test_epsilon_option_restores_the_scale_of_small_features() -> None:
    df = _bars(5_000)
    df["close"] = 100 * np.exp(
        np.cumsum(np.random.default_rng(0).normal(0, 1e-4, 5_000))
    )

    def _std(**options) -> float:
        feature = FeatureConfig(
            name="r",
            feature_type="return_lag",
            params={"column": "close", "lag": 1},
            **options,
        )
        pipeline = FeaturePipeline([feature])
        pipeline.fit(df)
        return float(pipeline.transform(df)["feature_r"].iloc[100:].std())

    assert _std() < 0.05  # the default is unchanged
    assert _std(normalization_epsilon=1e-14) == pytest.approx(1.0, abs=0.1)


def test_sine_period_spans_samples_per_period(tmp_path: Path) -> None:
    PriceDataGenerator(output_dir=str(tmp_path)).generate_sine_wave_pattern(
        output_file="sine.parquet", n_periods=5, samples_per_period=100
    )
    close = pd.read_parquet(tmp_path / "sine.parquet")["close"].to_numpy()

    # One full period later the wave is back at the same phase (past the 5-bar
    # smoothing warmup).
    assert close[110:200] == pytest.approx(close[10:100], abs=1e-6)


def test_bars_are_not_fabricated_across_a_closed_market(tmp_path: Path) -> None:
    """Issue #1057: the night between two sessions has no bars."""
    index = pd.to_datetime(
        [
            "2024-03-04 15:00",
            "2024-03-04 16:10",
            "2024-03-04 20:30",
            "2024-03-05 15:05",
        ]
    )
    trades = pd.DataFrame({"price": [1.0, 2.0, 3.0, 4.0], "volume": 1}, index=index)

    bars = _fetcher(tmp_path)._convert_to_ohlcv(trades, "trades", "1h")

    assert (bars["volume"] > 0).sum() == 4
    # 16:00 -> 20:00 is a 4 h gap: still flat-filled; the night is not.
    assert bars.index.max() == pd.Timestamp("2024-03-05 15:00")
    assert pd.Timestamp("2024-03-05 03:00") not in bars.index
    assert pd.Timestamp("2024-03-04 22:00") not in bars.index


def test_research_selects_inside_the_rl_training_rows() -> None:
    """Issue #1058: research val rows must precede the RL validation split."""
    scenario = ExperimentConfig()
    scenario.data.feature_config = "f.yaml"
    scenario.data.train_size = 1000
    scenario.data.validation_size = 300
    scenario.data.val_data_paths = None
    derived = FeatureResearchConfig.from_experiment_config(scenario)
    assert derived.data.train_size == 800
    assert derived.data.validation_size == 200
    assert derived.data.train_size + derived.data.validation_size == 1000


def test_research_scores_the_feature_groups_training_builds(tmp_path: Path) -> None:
    """Issue #1062: data.feature_groups wins over data.feature_config."""
    from trading_rl.feature_research.service import _research_pipeline

    groups = tmp_path / "groups.yaml"
    groups.write_text(
        "groups:\n  g:\n    features:\n"
        "      - {name: lr, feature_type: log_return, normalize: false}\n"
    )
    flat = tmp_path / "flat.yaml"
    flat.write_text("features:\n  - {name: hi, feature_type: high, normalize: false}\n")
    scenario = ExperimentConfig()
    scenario.data.feature_config = str(flat)
    scenario.data.feature_groups = str(groups)

    derived = FeatureResearchConfig.from_experiment_config(scenario)

    assert derived.data.feature_groups == str(groups)
    names = [fc.name for fc in _research_pipeline(derived.data).feature_configs]
    assert names == ["lr"]

    assert FeatureResearchConfig.from_dict({"data": {"feature_groups": str(groups)}})
