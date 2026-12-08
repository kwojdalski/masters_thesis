"""Trade prints must survive the LOB change filter when asked to (#850)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from trading_rl.data.cache import _config_cache_signature, _feature_cache_key
from trading_rl.data.lob_filters import filter_unchanged_lob
from trading_rl.data.preparation import PrepareDataConfig, prepare_data
from trading_rl.data.validation import DataValidator
from trading_rl.features.base import FeatureConfig
from trading_rl.features.pipeline import FeaturePipeline


def _tape() -> pd.DataFrame:
    """Row 1 is a trade whose size reduction is only booked on row 2."""
    return pd.DataFrame(
        {
            "action": ["A", "T", "C", "A", "A"],
            "bid_px_00": [99.0] * 5,
            "ask_px_00": [101.0] * 5,
            "bid_sz_00": [10.0, 10.0, 7.0, 7.0, 8.0],
            "ask_sz_00": [5.0] * 5,
        },
        index=pd.date_range("2026-03-02 14:30", periods=5, freq="ms"),
    )


def test_trade_prints_are_kept_only_when_requested() -> None:
    default = filter_unchanged_lob(_tape(), levels=1)
    kept = filter_unchanged_lob(_tape(), levels=1, keep_trades=True)

    assert default["action"].tolist() == ["A", "C", "A"]
    assert kept["action"].tolist() == ["A", "T", "C", "A"]


def test_keep_trades_requires_the_action_column() -> None:
    with pytest.raises(ValueError, match="action"):
        filter_unchanged_lob(_tape().drop(columns="action"), levels=1, keep_trades=True)


def test_validator_accepts_kept_trades_but_not_stale_rows() -> None:
    validator = DataValidator()
    kept = filter_unchanged_lob(_tape(), levels=1, keep_trades=True)

    validator.check_lob_delta(kept, kept, kept, levels=1)
    with pytest.raises(ValueError, match="unchanged"):
        validator.check_lob_delta(_tape(), kept, kept, levels=1)


def test_validator_skips_splits_that_cannot_tell_trades_from_stale_rows() -> None:
    """Memmap training splits drop the non-numeric action column."""
    validator = DataValidator()
    kept = filter_unchanged_lob(_tape(), levels=1, keep_trades=True)
    numeric = kept.drop(columns="action")

    validator.check_lob_delta(numeric, kept, kept, levels=1, trades_kept=True)
    with pytest.raises(ValueError, match="unchanged"):
        validator.check_lob_delta(numeric, kept, kept, levels=1)


def test_prepare_data_applies_the_option(tmp_path: Path) -> None:
    path = tmp_path / "raw.parquet"
    tape = pd.concat([_tape()] * 4)
    tape.index = pd.date_range("2026-03-02 14:30", periods=len(tape), freq="ms")
    tape["close"] = 100.0
    tape["side"], tape["size"] = "B", 3.0
    tape.to_parquet(path)

    def _trades(keep: bool) -> int:
        config = PrepareDataConfig(
            train_size=5,
            filter_lob_levels=1,
            filter_lob_keep_trades=keep,
            feature_cache_dir=None,
        )
        pipeline = FeaturePipeline(
            [
                FeatureConfig(
                    name="flow", feature_type="signed_trade_flow", normalize=False
                )
            ]
        )
        splits = prepare_data(str(path), config, feature_pipeline=pipeline)
        return sum(int((s["action"] == "T").sum()) for s in splits[:3])

    assert _trades(keep=False) == 0
    assert _trades(keep=True) == 4


def test_cache_identity_changes_only_when_the_option_is_on(tmp_path: Path) -> None:
    path = tmp_path / "raw.parquet"
    path.write_bytes(b"x")
    legacy = f"raw.parquet|{path.stat().st_mtime_ns}|lob5|maxrowsNone|default"
    legacy_key = hashlib.md5(legacy.encode(), usedforsecurity=False).hexdigest()

    off = _feature_cache_key(str(path), None, None, 5)
    on = _feature_cache_key(str(path), None, None, 5, filter_lob_keep_trades=True)

    assert off == legacy_key  # existing caches are still found
    assert on != off

    def _signature(**data) -> dict:
        data = {"data_paths": None, "data_path": str(path), **data}
        return _config_cache_signature(
            SimpleNamespace(data=SimpleNamespace(**data), env=SimpleNamespace())
        )

    assert _signature() == _signature(filter_lob_keep_trades=False)
    assert _signature() != _signature(filter_lob_keep_trades=True)
