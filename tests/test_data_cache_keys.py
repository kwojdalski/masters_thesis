"""Regression tests for the prepared-splits and feature cache keys and hits."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from logger import get_logger
from trading_rl.constants import EnvMode
from trading_rl.data.loading import PreparedDataset
from trading_rl.data.preparation import build_prepared_dataset
from trading_rl.data_loading import LazyDataFrame

_LOG = get_logger(__name__)


def _write_ohlcv(
    folder: Path, name: str, n: int, *, offset: float = 100.0, seed: int = 0
) -> str:
    rng = np.random.default_rng(seed)
    price = offset * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df = pd.DataFrame(
        {
            "open": price * 0.999,
            "high": price * (1 + rng.uniform(0.001, 0.02, n)),
            "low": price * (1 - rng.uniform(0.001, 0.02, n)),
            "close": price,
            "volume": rng.uniform(100, 1000, n),
        },
        index=pd.date_range("2024-01-01", periods=n, freq="1h"),
    )
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.parquet"
    df.to_parquet(path)
    return str(path)


def _config(tmp_path: Path, **overrides: object) -> SimpleNamespace:
    data = {
        "train_size": 200,
        "validation_size": 50,
        "test_size": 50,
        "feature_groups": None,
        "feature_config": None,
        "feature_cache_dir": None,
        "warmup_rows": 0,
        "filter_lob_levels": None,
        "filter_lob_keep_trades": False,
        "max_rows_per_file": None,
        "n_workers": 1,
        "timeframe": "1h",
        "data_dir": "data",
        "download_data": False,
        "exchange_names": None,
        "symbols": None,
        "download_since": None,
        "val_data_paths": None,
        "data_paths": None,
        "data_path": None,
        "lazy_load": False,
        "prepared_data_dir": None,
        "memmap_dir": None,
        "eval_symbol_selection": "first",
    }
    env = {"mode": EnvMode.MFT, "backend": "gym_trading_env", "price_column": "close"}
    for key, value in overrides.items():
        if key.startswith("env_"):
            env[key[4:]] = value
        else:
            data[key] = value
    return SimpleNamespace(
        data=SimpleNamespace(**data),
        env=SimpleNamespace(**env),
        logging=SimpleNamespace(log_dir=str(tmp_path / "logs")),
        seed=0,
    )


def test_feature_cache_tells_same_named_files_apart(tmp_path: Path) -> None:
    """Two symbols' files with one base name and mtime get their own entries (#1965)."""
    aapl = _write_ohlcv(tmp_path / "AAPL", "bars_1h", 400, offset=180.0, seed=1)
    msft = _write_ohlcv(tmp_path / "MSFT", "bars_1h", 400, offset=420.0, seed=2)
    stamp = 1_700_000_000_000_000_000
    os.utime(aapl, ns=(stamp, stamp))
    os.utime(msft, ns=(stamp, stamp))
    cache = str(tmp_path / "fc")

    build_prepared_dataset(
        _config(tmp_path, data_path=aapl, feature_cache_dir=cache), _LOG
    )
    msft_run = build_prepared_dataset(
        _config(tmp_path, data_path=msft, feature_cache_dir=cache), _LOG
    )

    raw_close = pd.read_parquet(msft)["close"].to_numpy()[:200]
    np.testing.assert_allclose(msft_run.train_df["close"].to_numpy(), raw_close)


def test_prepared_cache_is_not_served_to_a_bid_ask_run(tmp_path: Path) -> None:
    """A mid-built cache must not skip the bid/ask positivity check (#1956)."""
    path = _write_ohlcv(tmp_path, "BTC", 400)
    df = pd.read_parquet(path)
    df["bid_px_00"] = df["close"] - 0.05
    df["ask_px_00"] = df["close"] + 0.05
    df.iloc[250, df.columns.get_loc("bid_px_00")] = 0.0
    df.to_parquet(path)

    def run(execution_price: str) -> None:
        build_prepared_dataset(
            _config(
                tmp_path,
                data_path=path,
                lazy_load=True,
                prepared_data_dir=str(tmp_path / "prep"),
                env_execution_price=execution_price,
            ),
            _LOG,
        )

    run("mid")
    with pytest.raises(ValueError, match="bid_px_00"):
        run("bid_ask")


def test_prepared_cache_hit_rejects_memmaps_it_was_not_built_with(
    tmp_path: Path,
) -> None:
    """A cache built without memmaps must not adopt stale ones (#1962)."""
    path = str(tmp_path / "BTC.parquet")
    memmaps = str(tmp_path / "mm")

    def run(memmap_dir: str | None) -> PreparedDataset:
        return build_prepared_dataset(
            _config(
                tmp_path,
                data_path=path,
                lazy_load=True,
                prepared_data_dir=str(tmp_path / "prep"),
                memmap_dir=memmap_dir,
            ),
            _LOG,
        )

    _write_ohlcv(tmp_path, "BTC", 400, seed=1)
    run(memmap_dir=memmaps)
    # New data, so the signature changes and the cache is rebuilt without
    # touching the memmaps of the first build.
    _write_ohlcv(tmp_path, "BTC", 400, seed=2)
    run(memmap_dir=None)
    dataset = run(memmap_dir=memmaps)

    (memmap,) = dataset.memmap_train_paths
    streamed = np.load(memmap.data_path)[:, memmap.columns.index("close")]
    expected = pd.read_parquet(path)["close"].to_numpy()[: len(streamed)]
    np.testing.assert_allclose(streamed, expected, rtol=1e-5)


def test_feature_cache_hit_returns_state_fitted_on_this_train_size(
    tmp_path: Path,
) -> None:
    """A shared feature-cache entry must not serve another train size's scaler (#1958)."""
    path = _write_ohlcv(tmp_path, "BTC", 600)
    features = tmp_path / "features.yaml"
    features.write_text(
        "features:\n"
        "  - {name: log_return, feature_type: log_return, normalize: true}\n"
        "  - {name: high, feature_type: high, normalize: true}\n"
    )

    def state(train_size: int, cache: str | None) -> dict:
        dataset = build_prepared_dataset(
            _config(
                tmp_path,
                data_path=path,
                feature_config=str(features),
                feature_cache_dir=cache,
                train_size=train_size,
            ),
            _LOG,
        )
        return dataset.feature_pipeline_state

    cache = str(tmp_path / "fc")
    state(200, cache)
    hit = state(400, cache)
    fresh = state(400, None)

    assert hit == fresh
    # The 400-row state is now stored as well, and the 200-row one is kept.
    assert state(200, cache) == state(200, None)
    assert state(400, cache) == fresh


def test_prepared_cache_from_an_older_annualization_rule_is_rebuilt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached factor of an older inference rule is not served again (#1963)."""
    import trading_rl.data.cache as cache_module
    import trading_rl.evaluation.report as report

    path = _write_ohlcv(tmp_path, "BTC", 400)
    df = pd.read_parquet(path)
    df.index = pd.date_range("2024-01-01", periods=len(df), freq="1D")
    df.to_parquet(path)
    config = _config(
        tmp_path,
        data_path=path,
        lazy_load=True,
        prepared_data_dir=str(tmp_path / "prep"),
    )

    def factor() -> int:
        test_df = build_prepared_dataset(config, _LOG).test_df
        attrs = (
            test_df.stored_attrs()
            if isinstance(test_df, LazyDataFrame)
            else test_df.attrs
        )
        return attrs[report.DATASET_PERIODS_PER_YEAR_ATTR]

    current = factor()
    assert current == 365  # daily bars on every calendar day (#1926)
    # A cache written by code with another rule and an older rule version.
    with monkeypatch.context() as patch:
        patch.setattr(
            cache_module,
            "PERIODS_PER_YEAR_RULE_VERSION",
            cache_module.PERIODS_PER_YEAR_RULE_VERSION - 1,
        )
        patch.setattr(report, "infer_periods_per_year_from_index", lambda _: 1)
        stale = factor()

    assert stale == 1
    assert factor() == current
