"""Regression test: get_recent_downloads must not mutate self.cache (issue #465)."""

from __future__ import annotations

from datetime import UTC, datetime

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
