"""StreamingTradingEnv: episode-window loading from numpy memmap files.

Instead of holding the full training DataFrame in memory, each reset() picks a
random symbol file and a random start position, then loads exactly
``episode_length`` rows via numpy memmap.  Peak memory is therefore proportional
to the episode length, not the total dataset size.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from gym_trading_env.environments import TradingEnv

from logger import get_logger
from trading_rl.data_loading import MemmapPaths, memmap_window_index

logger = get_logger(__name__)


class StreamingTradingEnv(TradingEnv):
    """TradingEnv that streams episode windows from per-symbol numpy memmap files.

    On each ``reset()`` call the environment:
    1. Picks one symbol file at random from ``memmap_paths``.
    2. Picks a random start row such that ``start + episode_length <= n_rows``.
    3. Reads that slice from the memmap (tiny copy; the rest stays on disk).
    4. Reconstructs a DataFrame and calls ``_set_df`` to update internal arrays.

    The parent ``TradingEnv`` then runs its normal reset logic on the small
    window with ``max_episode_duration='max'`` so it walks the whole window.

    Args:
        memmap_paths: One :class:`~trading_rl.data_loading.MemmapPaths` per
            symbol, produced by :func:`~trading_rl.data_loading.save_symbol_memmap`.
        episode_length: Number of rows per episode window.
        **gym_kwargs: Forwarded to :class:`gym_trading_env.environments.TradingEnv`
            (positions, trading_fees, reward_function, etc.).
        obs_clip: When set, 'feature*' columns are clipped to
            ``[-obs_clip, obs_clip]``.
            Do *not* pass ``df`` or ``max_episode_duration``.
    """

    def __init__(
        self,
        memmap_paths: list[MemmapPaths],
        episode_length: int,
        seed: int | None = None,
        feature_columns: list[str] | None = None,
        obs_clip: float | None = None,
        **gym_kwargs,
    ) -> None:
        if not memmap_paths:
            raise ValueError("memmap_paths must contain at least one entry")
        if int(episode_length) < 2:
            # One reset row plus one step row is the minimum for gym_trading_env;
            # smaller windows IndexError in the first step (#1536).
            raise ValueError(f"episode_length must be >= 2, got {episode_length}")

        self._memmap_paths = memmap_paths
        self._episode_length = episode_length
        self._feature_columns = feature_columns
        self._obs_clip = obs_clip
        self._symbol_queue: list[int] = []
        self._symbol_rng = np.random.default_rng(seed)

        if feature_columns:
            # A typo would otherwise drop every feature column silently (#1466).
            known = set.intersection(*(set(mp.columns) for mp in memmap_paths))
            if (
                "feature_position" in feature_columns
                and "feature_position" not in known
            ):
                # Same rule as the in-memory builder (#1730): this env serves
                # gym_trading_env only, which never supplies feature_position,
                # so _load_window would drop it silently (#1750).
                raise ValueError(
                    "env.feature_columns lists 'feature_position', the runtime "
                    "position feature of the tradingenv backends. gym_trading_env "
                    "does not supply it (its dynamic features already carry the "
                    "position); remove it from env.feature_columns."
                )
            missing = sorted(set(feature_columns) - known)
            if missing:
                raise ValueError(
                    f"env.feature_columns missing from memmap data: {missing}"
                )

        for mp in memmap_paths:
            if mp.n_rows < episode_length:
                logger.warning(
                    "symbol file {} has {} rows < episode_length {}; "
                    "it will be skipped at reset time",
                    mp.data_path,
                    mp.n_rows,
                    episode_length,
                )

        # Bootstrap with a concrete window so the parent can set observation_space.
        bootstrap_df = self._load_window(0, 0)
        super().__init__(df=bootstrap_df, max_episode_duration="max", **gym_kwargs)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_window(self, file_idx: int, start: int) -> pd.DataFrame:
        """Load ``episode_length`` rows starting at ``start`` from symbol ``file_idx``."""
        mp = self._memmap_paths[file_idx]
        end = start + self._episode_length

        # mmap_mode='r' keeps the file on disk; slicing forces only the window
        # into RAM as a contiguous array. try/finally guarantees GC even on
        # exception so file descriptors are not leaked under rapid resets.
        data_mm = np.load(mp.data_path, mmap_mode="r")
        index_mm = np.load(mp.index_path, mmap_mode="r")
        try:
            window_data = np.array(data_mm[start:end], dtype=np.float32)
            window_index_ns = np.array(index_mm[start:end])
        finally:
            del data_mm, index_mm

        try:
            index = memmap_window_index(window_index_ns)
        except (ValueError, OverflowError) as e:
            logger.warning(
                "Could not parse timestamps for symbol {}, using RangeIndex: {}",
                file_idx,
                e,
            )
            index = pd.RangeIndex(len(window_data))

        window = pd.DataFrame(window_data, columns=mp.columns, index=index)
        feature_columns = getattr(self, "_feature_columns", None)
        if feature_columns:
            # gym_trading_env observes every 'feature*' column; keep only the
            # configured subset (#1407).
            keep = set(feature_columns)
            window = window.drop(
                columns=[
                    c for c in window.columns if "feature" in str(c) and c not in keep
                ]
            )
        obs_clip = getattr(self, "_obs_clip", None)
        if obs_clip is not None:
            # Same bound the tradingenv and anytrading backends apply (#1464).
            cols = [c for c in window.columns if "feature" in str(c)]
            if cols:
                window[cols] = window[cols].clip(-obs_clip, obs_clip)
        return window

    # ------------------------------------------------------------------
    # Override reset to swap in a fresh window each episode
    # ------------------------------------------------------------------

    def _next_symbol_idx(self) -> int:
        if not self._symbol_queue:
            # Only files long enough for a full window are ever queued. Drawing
            # from all files and counting skips made reset() raise "no symbol
            # has enough rows" whenever short files were drawn back to back
            # across a queue refill, although a valid file existed.
            order = [
                i
                for i, mp in enumerate(self._memmap_paths)
                if mp.n_rows >= self._episode_length
            ]
            if not order:
                raise RuntimeError(
                    f"No symbol files have enough rows for episode_length={self._episode_length}. "
                    "Reduce episode_length or provide longer data files."
                )
            self._symbol_rng.shuffle(order)
            self._symbol_queue = order
        idx = self._symbol_queue.pop()
        if self._memmap_paths[idx].n_rows < self._episode_length:
            # Stale entry (queue prefilled before episode_length was known).
            return self._next_symbol_idx()
        return idx

    def reset(self, seed=None, options=None, **kwargs):
        if seed is not None:
            self._symbol_rng = np.random.default_rng(seed)
            self._symbol_queue = []

        # Skip files that are too short to fill a full episode window.
        file_idx = self._next_symbol_idx()
        mp = self._memmap_paths[file_idx]
        max_start = mp.n_rows - self._episode_length
        # max_start + 1 because numpy integers() upper bound is exclusive
        start = int(self._symbol_rng.integers(0, max_start + 1))

        window_df = self._load_window(file_idx, start)
        self._set_df(window_df)

        logger.trace(
            "StreamingTradingEnv reset: symbol={} start={} length={}",
            file_idx,
            start,
            self._episode_length,
        )
        return super().reset(seed=seed, options=options, **kwargs)
