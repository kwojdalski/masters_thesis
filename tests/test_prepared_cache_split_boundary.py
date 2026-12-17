"""Prepared-cache reuse when validation_size is unset (#970)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from trading_rl.config import ExperimentConfig
from trading_rl.data.cache import (
    _config_cache_signature,
    _prepared_cache_compatible,
    _prepared_cache_metadata_path,
)


def _single_series_config(path: Path, test_size: int) -> ExperimentConfig:
    config = ExperimentConfig()
    config.data.data_path = str(path)
    config.data.data_paths = None
    config.data.val_data_paths = None
    config.data.train_size = 10
    config.data.validation_size = None
    config.data.test_size = test_size
    config.data.warmup_rows = 0
    return config


def test_unset_validation_size_does_not_reuse_a_cache_with_another_test_size(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw.parquet"
    raw.write_bytes(b"x")
    for split in ("train", "val", "test"):
        pd.DataFrame({"a": [1.0]}).to_parquet(tmp_path / f"{split}_prepared.parquet")
    built = _single_series_config(raw, test_size=4)
    _prepared_cache_metadata_path(tmp_path).write_text(
        json.dumps(
            {
                "config_signature": json.loads(
                    json.dumps(_config_cache_signature(built))
                ),
                "split_rows": {"train": 10, "val": 4, "test": 4},
                "split_sizes": {
                    "train_size": 10,
                    "validation_size": None,
                    "test_size": 4,
                },
            }
        )
    )
    log = SimpleNamespace(info=lambda *a, **k: None)

    assert _prepared_cache_compatible(built, tmp_path, None, log)
    # A smaller test tail would make val larger and start the test later.
    assert not _prepared_cache_compatible(
        _single_series_config(raw, test_size=2), tmp_path, None, log
    )


def test_pooled_cache_with_a_larger_train_size_is_rejected(tmp_path: Path) -> None:
    """Issue #1059: pooled symbols cut val/test after their own train rows."""
    raw = tmp_path / "raw.parquet"
    raw.write_bytes(b"x")
    for split in ("train", "val", "test"):
        pd.DataFrame({"a": [1.0]}).to_parquet(tmp_path / f"{split}_prepared.parquet")

    def pooled(train_size: int) -> ExperimentConfig:
        config = _single_series_config(raw, test_size=4)
        config.data.data_paths = [str(raw), str(raw)]
        config.data.validation_size = 4
        config.data.train_size = train_size
        return config

    built = pooled(20)
    _prepared_cache_metadata_path(tmp_path).write_text(
        json.dumps(
            {
                "config_signature": json.loads(
                    json.dumps(_config_cache_signature(built))
                ),
                "split_rows": {"train": 20, "val": 8, "test": 8},
                "split_sizes": {
                    "train_size": 20,
                    "validation_size": 4,
                    "test_size": 4,
                },
            }
        )
    )
    log = SimpleNamespace(info=lambda *a, **k: None)

    assert _prepared_cache_compatible(built, tmp_path, None, log)
    assert not _prepared_cache_compatible(pooled(10), tmp_path, None, log)


def test_per_day_cache_without_memmap_rejects_larger_sizes(tmp_path: Path) -> None:
    """Issue #1507: per-day splits are saved truncated when no memmap exists."""
    from trading_rl.data.cache import _write_prepared_cache_metadata

    raw = tmp_path / "raw.parquet"
    raw.write_bytes(b"x")
    frames = {s: pd.DataFrame({"a": [1.0]}) for s in ("train", "val", "test")}
    for split, frame in frames.items():
        frame.to_parquet(tmp_path / f"{split}_prepared.parquet")

    def per_day(train_size, validation_size) -> ExperimentConfig:
        config = _single_series_config(raw, test_size=4)
        config.data.data_paths = [str(raw)]
        config.data.val_data_paths = [str(raw)]
        config.data.train_size = train_size
        config.data.validation_size = validation_size
        config.data.test_size = None
        return config

    built = per_day(100, 50)
    _write_prepared_cache_metadata(
        built, tmp_path, frames["train"], frames["val"], frames["test"], None
    )
    log = SimpleNamespace(info=lambda *a, **k: None)

    assert _prepared_cache_compatible(built, tmp_path, None, log)
    assert _prepared_cache_compatible(per_day(80, 40), tmp_path, None, log)
    assert not _prepared_cache_compatible(per_day(200, 50), tmp_path, None, log)
    assert not _prepared_cache_compatible(per_day(None, None), tmp_path, None, log)


def test_failed_build_leaves_no_acceptable_cache(tmp_path: Path, monkeypatch) -> None:
    """Issue #1600: a build that fails after dropping the metadata must not leave
    a directory that reads as a legacy cache for evaluate/data check."""
    import pytest

    from trading_rl.data import preparation as prep
    from trading_rl.data.cache import (
        _write_prepared_cache_metadata,
        prepared_splits_match_config,
    )

    raw = tmp_path / "raw.parquet"
    raw.write_bytes(b"x")
    prepared = tmp_path / "prepared"
    config = _single_series_config(raw, test_size=4)
    config.data.prepared_data_dir = str(prepared)
    config.data.lazy_load = True

    def failing_build(cfg, logger, **_kwargs):
        # Per-symbol files are written before validation fails.
        pd.DataFrame({"a": [1.0]}).to_parquet(prepared / "val_AAPL_prepared.parquet")
        raise ValueError("validation failed")

    monkeypatch.setattr(prep, "_build_single_symbol_splits", failing_build)
    log = SimpleNamespace(info=lambda *a, **k: None)
    with pytest.raises(ValueError, match="validation failed"):
        prep.build_prepared_dataset(config, log)
    assert not prepared_splits_match_config(config, prepared)

    # A finished build (metadata written) is trusted again.
    frame = pd.DataFrame({"a": [1.0]})
    _write_prepared_cache_metadata(config, prepared, frame, frame, frame, None)
    assert prepared_splits_match_config(config, prepared)


def test_cache_with_a_test_size_is_not_reused_for_an_unset_test_size(
    tmp_path: Path,
) -> None:
    """Issue #1605: test_size null means the rest of the series, so a cache cut
    at an earlier test_size must not be served for it."""
    from trading_rl.data.cache import _write_prepared_cache_metadata

    raw = tmp_path / "raw.parquet"
    raw.write_bytes(b"x")
    frames = {
        "train": pd.DataFrame({"a": [1.0] * 10}),
        "val": pd.DataFrame({"a": [1.0] * 4}),
        "test": pd.DataFrame({"a": [1.0] * 4}),
    }
    for split, frame in frames.items():
        frame.to_parquet(tmp_path / f"{split}_prepared.parquet")

    def single(test_size: int | None) -> ExperimentConfig:
        config = _single_series_config(raw, test_size=test_size)
        config.data.validation_size = 4
        return config

    _write_prepared_cache_metadata(
        single(4), tmp_path, frames["train"], frames["val"], frames["test"], None
    )
    log = SimpleNamespace(info=lambda *a, **k: None)

    assert _prepared_cache_compatible(single(4), tmp_path, None, log)
    assert _prepared_cache_compatible(single(2), tmp_path, None, log)
    assert not _prepared_cache_compatible(single(None), tmp_path, None, log)
    assert not _prepared_cache_compatible(single(6), tmp_path, None, log)


def test_metadata_lists_memmap_files_as_absolute_paths(
    tmp_path: Path, monkeypatch
) -> None:
    """Issue #1948: a cwd-relative memmap_dir must not leak into the metadata."""
    from trading_rl.data.cache import _write_prepared_cache_metadata
    from trading_rl.data_loading import MemmapPaths

    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "raw.parquet"
    raw.write_bytes(b"x")
    frame = pd.DataFrame({"a": [1.0]})
    # The metadata stamps each memmap's size and mtime (#1962), so it must exist.
    (tmp_path / "data/memmap/x").mkdir(parents=True)
    (tmp_path / "data/memmap/x/0_train_data.npy").write_bytes(b"x")
    memmap = MemmapPaths(
        data_path=Path("data/memmap/x/0_train_data.npy"),
        index_path=Path("data/memmap/x/0_train_index.npy"),
        n_rows=3,
        columns=["a"],
    )

    _write_prepared_cache_metadata(
        _single_series_config(raw, test_size=4),
        tmp_path,
        frame,
        frame,
        frame,
        [memmap],
    )

    listed = json.loads(_prepared_cache_metadata_path(tmp_path).read_text())
    assert listed["memmap_files"] == [
        str(tmp_path.resolve() / "data/memmap/x/0_train_data.npy")
    ]
