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


def _write(tmp_path: Path, name: str, rows: dict[str, list[int]]) -> Path:
    """Write a source of 2026-03-02 from ``{"HH:MM": [x, ...]}``."""
    pairs = [(f"2026-03-02 {t}", x) for t, xs in rows.items() for x in xs]
    index = pd.to_datetime([t for t, _ in pairs], utc=True)
    path = _source(tmp_path, name)
    pd.DataFrame({"x": [x for _, x in pairs]}, index=index).to_parquet(path)
    return path


def _day(tmp_path: Path) -> list[int]:
    (path,) = _split(tmp_path)
    frame = pd.read_parquet(path)
    assert frame.index.is_monotonic_increasing
    return frame["x"].tolist()


def test_split_merges_extracts_of_one_day(tmp_path: Path):
    """Issue #2025: only the longer of two half-day extracts was kept."""
    _write(tmp_path, "a", {"15:00": [1, 1], "15:30": [2]})
    _write(tmp_path, "b", {"19:00": [5]})
    _write(tmp_path, "c", {"15:30": [2], "17:00": [3]})

    # The repeated event at 15:00 is data, the repeated 15:30 is overlap.
    assert _day(tmp_path) == [1, 1, 2, 3, 5]
    assert _day(tmp_path) == [1, 1, 2, 3, 5]


def test_split_rerun_with_a_partial_source_keeps_the_day(tmp_path: Path):
    """Issue #2010: a partial source replaced a fuller existing day."""
    full = _write(tmp_path, "a", {"15:00": [1], "16:00": [2], "17:00": [3]})
    assert _day(tmp_path) == [1, 2, 3]
    full.unlink()

    _write(tmp_path, "b", {"16:00": [20]})

    assert _day(tmp_path) == [1, 20, 3]


def test_split_failed_write_keeps_the_day(tmp_path: Path, monkeypatch):
    _write(tmp_path, "a", {"15:00": [1]})
    assert _day(tmp_path) == [1]
    day = tmp_path / "daily/AAPL/AAPL_2026-03-02_raw_mbp-10_us_hours.parquet"
    before = day.read_bytes()

    def full_disk(_self, path, **_kw):
        Path(path).write_bytes(b"half")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_parquet", full_disk)
        with pytest.raises(OSError, match="disk full"):
            _split(tmp_path)

    assert day.read_bytes() == before


def test_split_replaces_an_unreadable_day(tmp_path: Path):
    _write(tmp_path, "a", {"15:00": [1]})
    day = tmp_path / "daily/AAPL/AAPL_2026-03-02_raw_mbp-10_us_hours.parquet"
    day.parent.mkdir(parents=True)
    day.write_bytes(b"truncated")

    assert _day(tmp_path) == [1]
