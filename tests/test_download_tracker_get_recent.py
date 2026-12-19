"""Regression test: get_recent_downloads must not mutate self.cache (issue #465)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone

from trading_rl.data_fetchers.download_tracker import DownloadTracker


class TestGetRecentDownloadsDoesNotMutateCache:
    def test_cache_entry_unchanged_after_query(self, tmp_path):
        tracker = DownloadTracker(cache_dir=str(tmp_path))
        tracker.cache["abc123"] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "symbols": ["AAPL"],
        }

        recent = tracker.get_recent_downloads(hours=24)

        assert len(recent) == 1
        assert "param_hash" in recent[0]
        assert "hours_ago" in recent[0]
        # the underlying cache record must remain exactly as stored -- no
        # param_hash/hours_ago leaking into the persisted structure
        assert tracker.cache["abc123"] == {
            "timestamp": recent[0]["timestamp"],
            "symbols": ["AAPL"],
        }

    def test_hours_ago_does_not_get_persisted_to_disk(self, tmp_path):
        tracker = DownloadTracker(cache_dir=str(tmp_path))
        tracker.cache["abc123"] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "symbols": ["AAPL"],
        }

        tracker.get_recent_downloads(hours=24)
        tracker._save_cache()

        reloaded = DownloadTracker(cache_dir=str(tmp_path))
        assert "hours_ago" not in reloaded.cache["abc123"]
        assert "param_hash" not in reloaded.cache["abc123"]


def test_other_output_directory_is_not_skipped(tmp_path):
    """#1275: the cache key has no output path; a missing target must download."""
    tracker = DownloadTracker(cache_dir=str(tmp_path / "cache"))
    first = tmp_path / "dirA" / "AAPL.parquet"
    first.parent.mkdir()
    first.write_bytes(b"x")
    request = {
        "symbols": ["AAPL"],
        "start_date": "2024-01-01",
        "end_date": "2024-01-02",
        "source": "s",
    }
    tracker.record_download(output_files=[str(first)], **request)

    assert (
        tracker.should_download(**request, expected_output_files=[str(first)])[0]
        is False
    )
    other = tmp_path / "dirB" / "AAPL.parquet"
    assert tracker.should_download(**request, expected_output_files=[str(other)])[0]


def test_get_stats_empty_cache_has_download_bounds(tmp_path) -> None:
    """An empty cache reports the same keys as a populated one (#1549)."""
    stats = DownloadTracker(cache_dir=str(tmp_path)).get_stats()

    assert stats["total_downloads"] == 0
    assert stats["oldest_download"] is None
    assert stats["newest_download"] is None


def test_overwritten_output_file_is_not_served_as_skipped(tmp_path) -> None:
    """A file rewritten by another request must trigger a re-download (#1550)."""
    out = tmp_path / "AAPL_2024-01-02_2024-01-02_1h.parquet"
    out.write_bytes(b"nasdaq")
    tracker = DownloadTracker(cache_dir=str(tmp_path / "cache"))
    kwargs = {
        "symbols": ["AAPL"],
        "start_date": "2024-01-02",
        "end_date": "2024-01-02",
        "source": "databento",
        "dataset": "XNAS.ITCH",
    }
    tracker.record_download(output_files=[str(out)], **kwargs)

    assert tracker.should_download(**kwargs)[0] is False

    out.write_bytes(b"nyse data, a different request")

    should, reason = tracker.should_download(**kwargs)
    assert should is True
    assert "changed" in reason


def _request(symbol: str) -> dict:
    return {
        "symbols": [symbol],
        "start_date": "2024-01-01",
        "end_date": "2024-01-02",
        "source": "s",
    }


def _cached_symbols(cache_dir) -> set[str]:
    cache = DownloadTracker(cache_dir=str(cache_dir)).cache
    return {info["symbols"][0] for info in cache.values()}


def test_trackers_opened_together_keep_each_others_downloads(tmp_path) -> None:
    """The second save erased the first tracker's record (#2011)."""
    first = DownloadTracker(cache_dir=str(tmp_path))
    second = DownloadTracker(cache_dir=str(tmp_path))
    first.record_download(output_files=[], **_request("AAPL"))
    second.record_download(output_files=[], **_request("MSFT"))
    first.cleanup_old_entries(days=30)

    assert _cached_symbols(tmp_path) == {"AAPL", "MSFT"}


def test_concurrent_trackers_lose_no_record(tmp_path) -> None:
    symbols = [f"S{i}" for i in range(40)]

    def record(symbol: str) -> None:
        DownloadTracker(cache_dir=str(tmp_path)).record_download(
            output_files=[], **_request(symbol)
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(record, symbols))

    assert _cached_symbols(tmp_path) == set(symbols)


def test_history_in_the_old_format_survives_a_new_record(tmp_path) -> None:
    """Old entries have naive timestamps, relative paths and no mtime (#2011)."""
    old = {
        "symbols": ["TSLA"],
        "timestamp": datetime.now(UTC).replace(tzinfo=None).isoformat(),
        "output_files": [{"path": "a.parquet", "size_bytes": 3, "exists": True}],
        "rows_downloaded": 1,
    }
    (tmp_path / "download_history.json").write_text(json.dumps({"old": old}))

    tracker = DownloadTracker(cache_dir=str(tmp_path))
    tracker.record_download(output_files=[], **_request("AAPL"))

    assert DownloadTracker(cache_dir=str(tmp_path)).cache["old"] == old
    assert len(tracker.get_recent_downloads()) == 2
    assert tracker.get_stats()["total_downloads"] == 2


def test_failed_save_keeps_the_history(tmp_path, monkeypatch) -> None:
    tracker = DownloadTracker(cache_dir=str(tmp_path))
    tracker.record_download(output_files=[], **_request("AAPL"))

    def full_disk(_obj, f, **_kw):
        f.write("{")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(json, "dump", full_disk)
        tracker.record_download(output_files=[], **_request("MSFT"))

    assert _cached_symbols(tmp_path) == {"AAPL"}


def test_damaged_history_is_kept_as_a_backup(tmp_path) -> None:
    (tmp_path / "download_history.json").write_text('{"old": ')

    DownloadTracker(cache_dir=str(tmp_path)).record_download(
        output_files=[], **_request("AAPL")
    )

    assert _cached_symbols(tmp_path) == {"AAPL"}
    assert (tmp_path / "download_history.corrupt").read_text() == '{"old": '


def test_empty_output_file_does_not_suppress_a_download(tmp_path) -> None:
    """A zero-byte file, recorded or in another output directory, is no data (#2026)."""
    tracker = DownloadTracker(cache_dir=str(tmp_path / "cache"))
    good, empty = tmp_path / "good.parquet", tmp_path / "empty.parquet"
    good.write_bytes(b"data")
    empty.touch()

    tracker.record_download(output_files=[str(good)], **_request("AAPL"))
    should = tracker.should_download(
        **_request("AAPL"), expected_output_files=[str(empty)]
    )
    assert should[0] is True

    tracker.record_download(output_files=[str(empty)], **_request("MSFT"))
    assert tracker.should_download(**_request("MSFT"))[0] is True


def test_relative_output_is_checked_after_a_chdir(tmp_path, monkeypatch) -> None:
    """The recorded path followed the working directory (#2095)."""
    tracker = DownloadTracker(cache_dir=str(tmp_path / "cache"))
    (tmp_path / "AAPL.parquet").write_bytes(b"data")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(tmp_path)
    tracker.record_download(output_files=["AAPL.parquet"], **_request("AAPL"))
    monkeypatch.chdir(elsewhere)

    assert tracker.should_download(**_request("AAPL"))[0] is False


def test_recent_downloads_sort_by_instant_not_text(tmp_path) -> None:
    """10:00+02:00 is earlier than 09:00 UTC (#2180)."""
    tracker = DownloadTracker(cache_dir=str(tmp_path))
    later = datetime.now(UTC)
    earlier = (later - timedelta(hours=1)).astimezone(timezone(timedelta(hours=2)))
    tracker.cache = {
        "earlier": {"timestamp": earlier.isoformat()},
        "later": {"timestamp": later.isoformat()},
    }

    recent = tracker.get_recent_downloads()

    assert [entry["param_hash"] for entry in recent] == ["later", "earlier"]
