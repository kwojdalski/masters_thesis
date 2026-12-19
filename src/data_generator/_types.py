from __future__ import annotations

from enum import StrEnum


class PatternType(StrEnum):
    """Supported synthetic price data generation patterns."""

    SINE_WAVE = "sine_wave"
    UPWARD_DRIFT = "upward_drift"
    MEAN_REVERSION = "mean_reversion"
    TRENDING = "trending"
    HFT_SINE_WAVE_LOB = "hft_sine_wave_lob"
    RANDOM_WALK = "random_walk"


# Default start date for synthetic time indices.  The value is a label only —
# synthetic prices are generated independently of wall-clock time — so this
# never needs to track "today".  One constant means one place to update.
DEFAULT_SYNTHETIC_START_DATE = "2024-01-01"


# Loguru levels, not stdlib logging's: the generators log mostly at TRACE and
# stdlib's getLevelName() has no name for 5 or 25.
_LEVEL_MAP = {
    "CRITICAL": 50,
    "ERROR": 40,
    "WARNING": 30,
    "SUCCESS": 25,
    "INFO": 20,
    "DEBUG": 10,
    "TRACE": 5,
    "NOTSET": 0,
}


def _log_level_name(level: int | str | None) -> str:
    """Loguru level name for a name or number (nearest named level at or below)."""
    number = _parse_log_level(level)
    return next(name for name, value in _LEVEL_MAP.items() if value <= number)


def _parse_log_level(level: int | str | None) -> int:
    """Convert log level provided as string or int into numeric constant."""
    level_map = _LEVEL_MAP
    if isinstance(level, int):
        return level
    if isinstance(level, str):
        # Env vars are strings, so DATA_GENERATOR_LOG_LEVEL=5 must mean the
        # number 5, not an unknown name falling back to INFO (#1707).
        if level.strip().isdigit():
            return int(level)
        return level_map.get(level.upper(), 20)
    return 20
