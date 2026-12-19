"""Cache directory utilities: inspect and clear cached feature/data artifacts."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

# The only cache directory with a fixed, well-known default location (see
# EnvConfig.feature_cache_dir in trading_rl/config.py). prepared_data_dir and
# memmap_dir are per-experiment configured with no fixed default, so they are
# not included here -- clearing them blindly could delete arbitrary experiment
# output rather than a cache.
DEFAULT_CACHE_DIRS = (".cache/feature_transformation",)


def get_cache_info(path: str) -> dict:
    """Return existence, total file size (MB), and entry count for a cache directory."""
    cache_dir = Path(path)
    if not cache_dir.exists():
        return {"exists": False, "size_mb": 0, "num_files": 0}
    entries = list(cache_dir.rglob("*"))
    size_bytes = sum(f.stat().st_size for f in entries if f.is_file())
    return {
        "exists": True,
        "size_mb": size_bytes / (1024 * 1024),
        "num_files": len(entries),
    }


def clear_all_caches(path: str | None = None) -> None:
    """Remove a specific cache directory, or all default project cache dirs if none given."""
    paths = [path] if path is not None else list(DEFAULT_CACHE_DIRS)
    for p in paths:
        cache_dir = Path(p)
        if cache_dir.is_symlink():
            # shutil.rmtree refuses symlinks, and removing the link target
            # would leave a dangling link that a later mkdir rejects. Empty the
            # linked directory instead (#1728).
            if not cache_dir.is_dir():
                continue
            for child in cache_dir.iterdir():
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        elif cache_dir.exists():
            shutil.rmtree(cache_dir)


def clear_configured_caches(config: Any) -> list[str]:
    """Clear the feature cache the given experiment config actually uses.

    Scenarios and experiment sets often point ``data.feature_cache_dir`` away
    from the default, so clearing only DEFAULT_CACHE_DIRS would leave the cache
    the run is about to reuse. Returns the directories that were targeted.
    """
    data_cfg = getattr(config, "data", None)
    cleared: list[str] = []
    cache_dir = getattr(data_cfg, "feature_cache_dir", None)
    if cache_dir:
        clear_all_caches(str(cache_dir))
        cleared.append(str(cache_dir))

    prepared_dir = invalidate_prepared_splits_cache(config)
    if prepared_dir:
        cleared.append(prepared_dir)
    return cleared


def invalidate_prepared_splits_cache(config: Any) -> str | None:
    """Invalidate the prepared-splits cache the config would load from.

    ``build_prepared_dataset`` checks the prepared-splits cache before the
    feature cache, so with ``lazy_load`` a hit there serves the old features
    unchanged. Only its files are removed (not the whole directory, which may
    hold other experiment output); the next run rebuilds them and the memmaps
    (#1334).

    Parameters
    ----------
    config : Any
        Experiment config with a ``data`` section.

    Returns
    -------
    str or None
        The prepared-data directory if any cache file was removed, else None.
    """
    data_cfg = getattr(config, "data", None)
    prepared_dir = getattr(data_cfg, "prepared_data_dir", None)
    if not (getattr(data_cfg, "lazy_load", False) and prepared_dir):
        return None
    from trading_rl.data.cache import _invalidate_prepared_cache, logger

    if _invalidate_prepared_cache(Path(prepared_dir), logger):
        return str(prepared_dir)
    return None
