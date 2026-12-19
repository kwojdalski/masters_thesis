"""Merging and timestamp handling of scripts/split_parquet_by_day.py."""

from pathlib import Path

import pandas as pd
import pytest

from scripts import split_parquet_by_day


def _source(tmp_path: Path, name: str) -> Path:
    return tmp_path / f"AAPL_{name}_raw_mbp-10_us_hours.parquet"


def _split(tmp_path: Path) -> list[Path]:
    return split_parquet_by_day.split_symbol(
        "AAPL", source_dir=tmp_path, out_dir=tmp_path / "daily"
    )


@pytest.mark.parametrize("column", ["timestamp", "ts_event"])
def test_split_promotes_a_timestamp_column(tmp_path: Path, column: str):
    """Issue #1995: row numbers were read as nanoseconds in 1970."""
    times = pd.to_datetime(["2026-03-02 15:00", "2026-03-03 15:00"], utc=True)
    pd.DataFrame({column: times, "x": [1, 2]}).to_parquet(_source(tmp_path, "a"))

    assert [p.name[5:15] for p in _split(tmp_path)] == ["2026-03-02", "2026-03-03"]


def test_split_rejects_a_file_without_timestamps(tmp_path: Path):
    pd.DataFrame({"x": [1, 2]}).to_parquet(_source(tmp_path, "a"))

    with pytest.raises(ValueError, match="no datetime index"):
        _split(tmp_path)
    assert not (tmp_path / "daily").exists()
