"""Download tracking and rate limiting for market data fetchers.

Prevents redundant downloads and implements daily rate limiting.
"""

import fcntl
import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from logger import get_logger

logger = get_logger(__name__)


class DownloadTracker:
    """Tracks downloaded files and enforces rate limits.

    Uses JSON-based cache to remember:
    - What was downloaded (hash of parameters)
    - When it was downloaded
    - Output file path
    - File size and status

    Features:
    - Skip files downloaded within rate limit window
    - Track download history
    - Automatic cache cleanup
    """

    def __init__(
        self,
        cache_dir: str = "data/.download_cache",
        rate_limit_hours: int = 24,
    ):
        """Initialize download tracker.

        Args:
            cache_dir: Directory to store download cache
            rate_limit_hours: Hours to wait before re-downloading (default: 24)
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "download_history.json"
        self.rate_limit_hours = rate_limit_hours
        try:
            self.cache = self._load_cache()
        except OSError as e:
            logger.warning("load cache failed starting fresh err={}", e)
            self.cache = {}

    def _load_cache(self) -> dict[str, Any]:
        """Load download cache from JSON file.

        Raises OSError if an existing file cannot be read: treating it as empty
        would let the next save erase the history.
        """
        try:
            with open(self.cache_file) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}
        except json.JSONDecodeError as e:
            # Keep the damaged file: the next save replaces it.
            backup = self.cache_file.with_suffix(".corrupt")
            shutil.copy2(self.cache_file, backup)
            logger.warning(
                "load cache failed starting fresh backup={} err={}", backup, e
            )
            return {}

    @contextmanager
    def _locked_cache(self) -> Iterator[None]:
        """Change ``self.cache`` on top of what other trackers have saved.

        Each entry opens the lock file anew, so the lock holds between threads
        and instances as well as processes.
        """
        with open(self.cache_file.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.cache = self._load_cache()
            yield
            self._save_cache()

    def _save_cache(self) -> None:
        """Save download cache to JSON file."""
        # Rename into place: a reader or a crash must never see half a file.
        tmp = self.cache_file.with_suffix(".tmp")
        try:
            with open(tmp, "w") as f:
                json.dump(self.cache, f, indent=2, default=str)
            os.replace(tmp, self.cache_file)
        except OSError as e:
            logger.error("save cache failed err={}", e)

    def _compute_hash(self, params: dict[str, Any]) -> str:
        """Compute hash of download parameters.

        Args:
            params: Download parameters (symbols, dates, source, etc.)

        Returns:
            SHA256 hash of sorted parameters
        """
        # Sort keys for consistent hashing
        sorted_params = json.dumps(params, sort_keys=True, default=str)
        return hashlib.sha256(sorted_params.encode()).hexdigest()

    @staticmethod
    def _parse_timestamp(timestamp: str) -> datetime:
        """Parse a cached ISO timestamp, treating naive entries (from older cache
        files written before this class stored UTC-aware timestamps) as UTC."""
        parsed = datetime.fromisoformat(timestamp)
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)

    @staticmethod
    def _has_data(path: str) -> bool:
        """Whether *path* is a regular file with content.

        An interrupted write leaves zero bytes, which must not count as output.
        """
        file = Path(path)
        return file.is_file() and file.stat().st_size > 0

    @staticmethod
    def _file_changed(entry: dict[str, Any]) -> bool:
        """Whether a recorded output file differs from what is on disk now."""
        if not entry.get("exists", True):
            return False
        stat = Path(entry["path"]).stat()
        if stat.st_size != entry.get("size_bytes", stat.st_size):
            return True
        return stat.st_mtime_ns != entry.get("mtime_ns", stat.st_mtime_ns)

    def should_download(
        self,
        symbols: list[str],
        start_date: str,
        end_date: str,
        source: str,
        dataset: str | None = None,
        schema: str = "trades",
        timeframe: str | None = None,
        aggregate: bool = True,
        expected_output_files: list[str] | None = None,
    ) -> tuple[bool, str | None]:
        """Check if data should be downloaded or can be skipped.

        Args:
            symbols: Stock symbols
            start_date: Start date
            end_date: End date
            source: Data source (databento, polygon)
            dataset: Dataset identifier
            schema: Data schema
            timeframe: Timeframe for aggregation
            aggregate: Whether to aggregate
            expected_output_files: Paths this request must produce. The cache
                key has no output directory, so a record from another
                ``--output`` would otherwise skip a download that left these
                files absent.

        Returns:
            Tuple of (should_download, reason)
            - should_download: True if download is needed
            - reason: Explanation string (why skip or why download)
        """
        # Create parameter hash
        params = {
            "symbols": sorted(symbols),  # Sort for consistent hashing
            "start_date": start_date,
            "end_date": end_date,
            "source": source,
            "dataset": dataset,
            "schema": schema,
            "timeframe": timeframe,
            "aggregate": aggregate,
        }
        param_hash = self._compute_hash(params)

        # Check if in cache
        if param_hash not in self.cache:
            return True, "No previous download found"

        download_info = self.cache[param_hash]
        missing = [
            entry["path"]
            for entry in download_info.get("output_files", [])
            if not self._has_data(entry["path"])
        ]
        missing += [
            str(path)
            for path in expected_output_files or []
            if not self._has_data(path)
        ]
        if missing:
            return True, f"Output file missing or empty: {', '.join(missing)}"

        # File names do not encode dataset/schema, so another request can have
        # overwritten the file this entry recorded; serving it as SKIPPED would
        # hand back the wrong data (#1550).
        changed = [
            entry["path"]
            for entry in download_info.get("output_files", [])
            if self._file_changed(entry)
        ]
        if changed:
            return True, f"Output file changed since download: {', '.join(changed)}"

        last_download = self._parse_timestamp(download_info["timestamp"])
        time_since_download = datetime.now(UTC) - last_download

        # Check rate limit
        if time_since_download < timedelta(hours=self.rate_limit_hours):
            hours_remaining = self.rate_limit_hours - (
                time_since_download.total_seconds() / 3600
            )
            reason = (
                f"Downloaded {time_since_download.total_seconds() / 3600:.1f}h ago "
                f"(rate limit: {self.rate_limit_hours}h, {hours_remaining:.1f}h remaining)"
            )
            return False, reason

        return (
            True,
            f"Last download was {time_since_download.total_seconds() / 3600:.1f}h ago (beyond rate limit)",
        )

    def record_download(
        self,
        symbols: list[str],
        start_date: str,
        end_date: str,
        source: str,
        output_files: list[str],
        dataset: str | None = None,
        schema: str = "trades",
        timeframe: str | None = None,
        aggregate: bool = True,
        rows_downloaded: int = 0,
    ) -> None:
        """Record a successful download in the cache.

        Args:
            symbols: Stock symbols
            start_date: Start date
            end_date: End date
            source: Data source
            output_files: List of output file paths
            dataset: Dataset identifier
            schema: Data schema
            timeframe: Timeframe for aggregation
            aggregate: Whether to aggregate
            rows_downloaded: Number of rows downloaded
        """
        params = {
            "symbols": sorted(symbols),
            "start_date": start_date,
            "end_date": end_date,
            "source": source,
            "dataset": dataset,
            "schema": schema,
            "timeframe": timeframe,
            "aggregate": aggregate,
        }
        param_hash = self._compute_hash(params)

        # Get file sizes
        file_info = []
        for filepath in output_files:
            # Resolved: a relative path names another file after a chdir.
            path = Path(filepath).resolve()
            if path.exists():
                stat = path.stat()
                file_info.append(
                    {
                        "path": str(path),
                        "size_bytes": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns,
                        "exists": True,
                    }
                )
            else:
                file_info.append(
                    {
                        "path": str(path),
                        "size_bytes": 0,
                        "exists": False,
                    }
                )

        entry = {
            "symbols": symbols,
            "start_date": start_date,
            "end_date": end_date,
            "source": source,
            "dataset": dataset,
            "schema": schema,
            "timeframe": timeframe,
            "aggregate": aggregate,
            "timestamp": datetime.now(UTC).isoformat(),
            "output_files": file_info,
            "rows_downloaded": rows_downloaded,
        }
        with self._locked_cache():
            self.cache[param_hash] = entry
        logger.info(
            "record download n_symbols={} n_rows={}", len(symbols), rows_downloaded
        )

    def get_recent_downloads(self, hours: int = 24) -> list[dict[str, Any]]:
        """Get downloads from the last N hours.

        Args:
            hours: Number of hours to look back

        Returns:
            List of download records
        """
        cutoff = datetime.now(UTC) - timedelta(hours=hours)
        recent = []

        for param_hash, info in self.cache.items():
            download_time = self._parse_timestamp(info["timestamp"])
            if download_time > cutoff:
                entry = dict(info)
                entry["param_hash"] = param_hash
                entry["hours_ago"] = (
                    datetime.now(UTC) - download_time
                ).total_seconds() / 3600
                recent.append(entry)

        # Sort by timestamp (newest first)
        recent.sort(key=lambda x: self._parse_timestamp(x["timestamp"]), reverse=True)
        return recent

    def cleanup_old_entries(self, days: int = 30) -> int:
        """Remove cache entries older than N days.

        Args:
            days: Number of days to keep

        Returns:
            Number of entries removed
        """
        cutoff = datetime.now(UTC) - timedelta(days=days)
        with self._locked_cache():
            to_remove = [
                param_hash
                for param_hash, info in self.cache.items()
                if self._parse_timestamp(info["timestamp"]) < cutoff
            ]
            for param_hash in to_remove:
                del self.cache[param_hash]

        if to_remove:
            logger.info("cleanup cache n_removed={}", len(to_remove))

        return len(to_remove)

    def clear_cache(self) -> None:
        """Clear all download cache."""
        with self._locked_cache():
            self.cache = {}
        logger.info("download cache cleared")

    def get_stats(self) -> dict[str, Any]:
        """Get statistics about cached downloads.

        Returns:
            Dictionary with cache statistics
        """
        if not self.cache:
            return {
                "total_downloads": 0,
                "total_symbols": 0,
                "total_files": 0,
                "total_size_mb": 0,
                # Callers (fetch_stocks download-history) read these keys
                # unconditionally, so an empty cache must still define them.
                "oldest_download": None,
                "newest_download": None,
            }

        total_symbols = sum(len(info["symbols"]) for info in self.cache.values())
        total_files = sum(len(info["output_files"]) for info in self.cache.values())
        total_size = sum(
            file["size_bytes"]
            for info in self.cache.values()
            for file in info["output_files"]
        )

        return {
            "total_downloads": len(self.cache),
            "total_symbols": total_symbols,
            "total_files": total_files,
            "total_size_mb": total_size / (1024 * 1024),
            "oldest_download": min(
                (
                    self._parse_timestamp(info["timestamp"])
                    for info in self.cache.values()
                ),
                default=None,
            ),
            "newest_download": max(
                (
                    self._parse_timestamp(info["timestamp"])
                    for info in self.cache.values()
                ),
                default=None,
            ),
        }
