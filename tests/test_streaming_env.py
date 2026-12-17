"""Tests for streaming environments backed by per-symbol memmaps."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_rl.data_loading import MemmapPaths, save_symbol_memmap
from trading_rl.envs.latency import ActionThrottle
from trading_rl.envs.streaming_env import StreamingTradingEnv
from trading_rl.envs.tradingenvxy_wrapper import StreamingTradingEnvXY


def _make_memmap(
    tmp_path,
    n_rows: int,
    n_cols: int = 3,
    prefix: str = "0",
    fill_value: float | None = None,
) -> MemmapPaths:
    """Write a memmap with data[i, j] = i*n_cols + j (or fill_value if given)."""
    if fill_value is not None:
        data = np.full((n_rows, n_cols), fill_value, dtype=np.float32)
    else:
        data = np.arange(n_rows * n_cols, dtype=np.float32).reshape(n_rows, n_cols)
    df = pd.DataFrame(
        data,
        columns=[f"col_{j}" for j in range(n_cols)],
        index=pd.date_range("2024-01-01", periods=n_rows, freq="s"),
    )
    return save_symbol_memmap(df, tmp_path, prefix)


def _bare_env(
    memmap_paths: list[MemmapPaths], episode_length: int
) -> StreamingTradingEnv:
    """Construct StreamingTradingEnv with no TradingEnv constructor side effects."""
    env = object.__new__(StreamingTradingEnv)
    env._memmap_paths = memmap_paths
    env._episode_length = episode_length
    env._symbol_queue: list[int] = []
    env._symbol_rng = np.random.default_rng(0)
    return env


def _bare_xy_env(
    memmap_paths: list[MemmapPaths], episode_length: int
) -> StreamingTradingEnvXY:
    """Construct StreamingTradingEnvXY with no TradingEnv constructor side effects."""
    env = object.__new__(StreamingTradingEnvXY)
    env._memmap_paths = memmap_paths
    env._episode_length = episode_length
    env._symbol_queue = []
    env._symbol_rng = np.random.default_rng(0)
    env._inner_env = None
    env._persistent_dsr = None
    env._dsr_per_symbol = {}
    env._dsr_persist_across_symbols = False
    env._reward_type = "log_return"
    env._episode_final_nlv_queue = []
    env._episode_context_queue = []
    env._current_episode_symbol = None
    env._current_episode_start_ts = None
    env._current_episode_end_ts = None
    env._current_episode_latency_ticks = 0
    env._episode_latency_queue = []
    env._warned_latency_vanished = False
    env._obs_clip = None
    env._obs_latency = None
    env._exec_latency = None
    # reset() calls self._throttle.reset(); every_n=1 leaves it disabled, which
    # matches the default and keeps these reset tests about symbol selection.
    env._throttle = ActionThrottle(1)
    env.bankrupt = False
    return env


class _FakeInnerEnv:
    broker = None

    def reset(self):
        return {"CustomFeature": np.array([1.0], dtype=np.float32)}


class _SteppedBroker:
    """A broker whose episode took two steps and ended at NLV 105."""

    track_record = (object(), object())

    def net_liquidation_value(self, raise_if_broke=True):
        return 105.0


class _SteppedInnerEnv(_FakeInnerEnv):
    broker = _SteppedBroker()


def _make_trading_memmap(tmp_path) -> MemmapPaths:
    prices = np.array([100.0, 101.0, 102.0, 103.0], dtype=np.float32)
    df = pd.DataFrame(
        {
            "open": prices,
            "high": prices + 1.0,
            "low": prices - 1.0,
            "close": prices,
            "volume": np.full(len(prices), 1000.0, dtype=np.float32),
            "feature_signal": np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
        },
        index=pd.date_range("2024-01-01", periods=len(prices), freq="s"),
    )
    return save_symbol_memmap(df, tmp_path, "tradable")


class TestLoadWindow:
    def test_shape(self, tmp_path):
        mp = _make_memmap(tmp_path, n_rows=20, n_cols=3)
        env = _bare_env([mp], episode_length=5)
        df = env._load_window(0, 0)
        assert df.shape == (5, 3)

    def test_column_names(self, tmp_path):
        mp = _make_memmap(tmp_path, n_rows=20, n_cols=3)
        env = _bare_env([mp], episode_length=5)
        df = env._load_window(0, 0)
        assert list(df.columns) == ["col_0", "col_1", "col_2"]

    def test_start_offset_first_row_values(self, tmp_path):
        """Window starting at row 7 must contain values from row 7 onward."""
        n_cols = 3
        mp = _make_memmap(tmp_path, n_rows=20, n_cols=n_cols)
        env = _bare_env([mp], episode_length=5)
        df = env._load_window(0, start=7)
        # row 7: values are 7*n_cols, 7*n_cols+1, 7*n_cols+2
        np.testing.assert_allclose(df.iloc[0].values, [21.0, 22.0, 23.0], atol=1e-6)

    def test_values_match_source(self, tmp_path):
        """All cells in the window must exactly match the original array."""
        n_cols = 3
        mp = _make_memmap(tmp_path, n_rows=20, n_cols=n_cols)
        env = _bare_env([mp], episode_length=5)
        df = env._load_window(0, start=3)
        expected = np.arange(3 * n_cols, 8 * n_cols, dtype=np.float32).reshape(
            5, n_cols
        )
        np.testing.assert_allclose(df.values, expected, atol=1e-6)

    def test_two_symbols_load_independently(self, tmp_path):
        """Symbol 0 and symbol 1 must each return their own data."""
        mp0 = _make_memmap(tmp_path, n_rows=20, n_cols=2, prefix="0")
        mp1 = _make_memmap(tmp_path, n_rows=20, n_cols=2, prefix="1", fill_value=99.0)
        env = _bare_env([mp0, mp1], episode_length=5)

        df0 = env._load_window(0, 0)
        df1 = env._load_window(1, 0)

        # Symbol 0 starts at 0, symbol 1 is all 99s
        assert df0.iloc[0, 0] == pytest.approx(0.0)
        np.testing.assert_allclose(df1.values, 99.0, atol=1e-6)

    def test_end_boundary(self, tmp_path):
        """Window that ends exactly at n_rows must have full episode_length rows."""
        n_rows = 10
        episode_length = 5
        mp = _make_memmap(tmp_path, n_rows=n_rows, n_cols=2)
        env = _bare_env([mp], episode_length=episode_length)
        df = env._load_window(0, start=n_rows - episode_length)
        assert len(df) == episode_length


class TestNextSymbolIdx:
    def test_single_symbol_always_returns_zero(self, tmp_path):
        mp = _make_memmap(tmp_path, n_rows=20)
        env = _bare_env([mp], episode_length=5)
        for _ in range(6):
            assert env._next_symbol_idx() == 0

    def test_all_symbols_seen_once_per_cycle(self, tmp_path):
        N = 5
        mps = [_make_memmap(tmp_path, n_rows=20, prefix=str(i)) for i in range(N)]
        env = _bare_env(mps, episode_length=5)
        seen = [env._next_symbol_idx() for _ in range(N)]
        assert sorted(seen) == list(range(N))

    def test_queue_empty_after_one_cycle(self, tmp_path):
        N = 3
        mps = [_make_memmap(tmp_path, n_rows=20, prefix=str(i)) for i in range(N)]
        env = _bare_env(mps, episode_length=5)
        for _ in range(N):
            env._next_symbol_idx()
        assert env._symbol_queue == []

    def test_queue_refills_for_second_cycle(self, tmp_path):
        """After one full cycle all N symbols appear again in the second cycle."""
        N = 4
        mps = [_make_memmap(tmp_path, n_rows=20, prefix=str(i)) for i in range(N)]
        env = _bare_env(mps, episode_length=5)
        first = sorted(env._next_symbol_idx() for _ in range(N))
        second = sorted(env._next_symbol_idx() for _ in range(N))
        assert first == list(range(N))
        assert second == list(range(N))

    def test_two_cycles_cover_all_symbols_twice(self, tmp_path):
        N = 3
        mps = [_make_memmap(tmp_path, n_rows=20, prefix=str(i)) for i in range(N)]
        env = _bare_env(mps, episode_length=5)
        all_draws = [env._next_symbol_idx() for _ in range(2 * N)]
        from collections import Counter

        counts = Counter(all_draws)
        for sym in range(N):
            assert counts[sym] == 2, f"symbol {sym} appeared {counts[sym]} times"


class TestStreamingTradingEnvReset:
    def test_real_constructor_reset_and_step_use_memmap_window(self, tmp_path):
        memmap = _make_trading_memmap(tmp_path)
        env = StreamingTradingEnv(
            memmap_paths=[memmap],
            episode_length=4,
            positions=[0, 1],
            initial_position=1,
            trading_fees=0.0,
            borrow_interest_rate=0.0,
            seed=0,
        )

        obs, info = env.reset(seed=0)
        next_obs, reward, terminated, truncated, step_info = env.step(1)

        np.testing.assert_allclose(obs, [0.1, 1.0, 1.0], rtol=1e-6)
        np.testing.assert_allclose(next_obs, [0.2, 1.0, 1.0], rtol=1e-6)
        assert info["data_close"] == pytest.approx(100.0)
        assert step_info["data_close"] == pytest.approx(101.0)
        assert reward == pytest.approx(np.log(101.0 / 100.0), abs=1e-7)
        assert terminated is False
        assert truncated is False

    def test_reset_skips_short_files_loads_window_and_calls_parent_reset(
        self, tmp_path, monkeypatch
    ):
        short_mp = _make_memmap(tmp_path, n_rows=3, n_cols=2, prefix="0")
        long_mp = _make_memmap(tmp_path, n_rows=8, n_cols=2, prefix="1")
        env = _bare_env([short_mp, long_mp], episode_length=5)
        env._symbol_queue = [1, 0]
        loaded: list[tuple[int, int]] = []
        set_frames: list[pd.DataFrame] = []

        def fake_load_window(file_idx: int, start: int) -> pd.DataFrame:
            loaded.append((file_idx, start))
            return pd.DataFrame(
                np.full((5, 2), fill_value=float(file_idx), dtype=np.float32),
                columns=["col_0", "col_1"],
                index=pd.date_range("2024-01-01", periods=5, freq="s"),
            )

        def fake_parent_reset(self, seed=None, options=None, **kwargs):
            return np.array([42.0], dtype=np.float32), {
                "seed": seed,
                "options": options,
            }

        monkeypatch.setattr(env, "_load_window", fake_load_window)
        monkeypatch.setattr(env, "_set_df", lambda frame: set_frames.append(frame))
        monkeypatch.setattr(
            "trading_rl.envs.streaming_env.TradingEnv.reset",
            fake_parent_reset,
        )

        obs, info = env.reset(options={"mode": "test"})

        np.testing.assert_allclose(obs, [42.0])
        assert info == {"seed": None, "options": {"mode": "test"}}
        assert len(loaded) == 1
        assert loaded[0][0] == 1
        assert 0 <= loaded[0][1] <= 3
        assert len(set_frames) == 1
        np.testing.assert_allclose(set_frames[0].to_numpy(), 1.0)

    def test_reset_raises_when_all_symbol_files_are_short(self, tmp_path):
        memmaps = [
            _make_memmap(tmp_path, n_rows=3, n_cols=2, prefix="0"),
            _make_memmap(tmp_path, n_rows=4, n_cols=2, prefix="1"),
        ]
        env = _bare_env(memmaps, episode_length=5)
        env._symbol_queue = [1, 0]

        with pytest.raises(RuntimeError, match="No symbol files have enough rows"):
            env.reset()


class TestStreamingTradingEnvXYReset:
    def test_reset_skips_short_symbol_files(self, tmp_path, monkeypatch):
        short_mp = _make_memmap(tmp_path, n_rows=3, n_cols=2, prefix="0")
        long_mp = _make_memmap(tmp_path, n_rows=8, n_cols=2, prefix="1")
        env = _bare_xy_env([short_mp, long_mp], episode_length=5)
        env._symbol_queue = [1, 0]
        loaded: list[tuple[int, int]] = []

        def fake_load_window(file_idx: int, start: int) -> pd.DataFrame:
            loaded.append((file_idx, start))
            return pd.DataFrame(
                np.ones((5, 2), dtype=np.float32),
                columns=["col_0", "col_1"],
                index=pd.date_range("2024-01-01", periods=5, freq="s"),
            )

        monkeypatch.setattr(env, "_load_window", fake_load_window)
        monkeypatch.setattr(
            env,
            "_build_inner_env",
            lambda window_df, symbol="", reward=None, **_kwargs: _FakeInnerEnv(),
        )

        obs, info = env.reset()

        assert info == {}
        np.testing.assert_allclose(obs, [1.0])
        assert len(loaded) == 1
        assert loaded[0][0] == 1
        assert 0 <= loaded[0][1] <= 3

    def test_reset_raises_when_all_symbol_files_are_short(self, tmp_path):
        memmaps = [
            _make_memmap(tmp_path, n_rows=3, n_cols=2, prefix="0"),
            _make_memmap(tmp_path, n_rows=4, n_cols=2, prefix="1"),
        ]
        env = _bare_xy_env(memmaps, episode_length=5)
        env._symbol_queue = [1, 0]

        with pytest.raises(RuntimeError, match="No symbol files have enough rows"):
            env.reset()

    def test_reset_queues_ending_episode_context_before_overwriting(
        self, tmp_path, monkeypatch
    ):
        """The context queued for the ending episode must be its own
        symbol/date-range, not the new episode's -- issue #439."""
        mp_a = _make_memmap(tmp_path, n_rows=8, n_cols=2, prefix="0")
        mp_b = _make_memmap(tmp_path, n_rows=8, n_cols=2, prefix="1")
        env = _bare_xy_env([mp_a, mp_b], episode_length=5)
        env._symbol_queue = [1, 0]
        env._inner_env = _SteppedInnerEnv()
        env._current_episode_symbol = "SYMBOL_A"
        env._current_episode_start_ts = "2024-01-01T00:00:00"
        env._current_episode_end_ts = "2024-01-01T00:00:04"

        monkeypatch.setattr(
            env,
            "_load_window",
            lambda file_idx, start: pd.DataFrame(
                np.ones((5, 2), dtype=np.float32),
                columns=["col_0", "col_1"],
                index=pd.date_range("2024-06-01", periods=5, freq="s"),
            ),
        )
        monkeypatch.setattr(
            env,
            "_build_inner_env",
            lambda window_df, symbol="", reward=None, **_kwargs: _FakeInnerEnv(),
        )

        env.reset()

        assert env._episode_context_queue == [
            ("SYMBOL_A", "2024-01-01T00:00:00", "2024-01-01T00:00:04")
        ]
        assert env._current_episode_symbol != "SYMBOL_A"
        assert env._current_episode_start_ts == "2024-06-01T00:00:00"
        # Paired with the ending episode's post-move NLV (#909, #935).
        assert env._episode_final_nlv_queue == [(105.0, 2)]

        # The new episode took no step: another reset must queue nothing.
        env.reset()
        assert len(env._episode_context_queue) == 1
        assert len(env._episode_final_nlv_queue) == 1

    def test_reset_queues_zero_final_nlv_after_bankruptcy_1872(
        self, tmp_path, monkeypatch
    ):
        """A ruined episode is queued at 0, not at the broker's NLV (#1872)."""
        mp_a = _make_memmap(tmp_path, n_rows=8, n_cols=2, prefix="0")
        env = _bare_xy_env([mp_a], episode_length=5)
        env._inner_env = _SteppedInnerEnv()
        env.bankrupt = True
        monkeypatch.setattr(
            env,
            "_load_window",
            lambda file_idx, start: pd.DataFrame(
                np.ones((5, 2), dtype=np.float32),
                columns=["col_0", "col_1"],
                index=pd.date_range("2024-06-01", periods=5, freq="s"),
            ),
        )
        monkeypatch.setattr(
            env,
            "_build_inner_env",
            lambda window_df, symbol="", reward=None, **_kwargs: _FakeInnerEnv(),
        )

        env.reset()

        assert env._episode_final_nlv_queue == [(0.0, 2)]
        assert env.bankrupt is False


def test_streaming_load_window_clips_feature_columns_1464(tmp_path):
    df = pd.DataFrame(
        {"close": np.full(10, 100.0), "feature_a": np.full(10, 50.0)},
        index=pd.date_range("2024-01-01", periods=10, freq="s"),
    )
    mp = save_symbol_memmap(df, tmp_path, "clip")
    env = _bare_env([mp], 10)
    env._obs_clip = 5.0
    window = env._load_window(0, 0)
    assert window["feature_a"].max() == 5.0
    assert window["close"].max() == 100.0


def test_streaming_rejects_unknown_feature_columns_1466(tmp_path):
    mp = _make_memmap(tmp_path, 20)
    with pytest.raises(ValueError, match="feature_typo"):
        StreamingTradingEnv([mp], 10, feature_columns=["feature_typo"])


def test_streaming_rejects_runtime_position_feature_1750(tmp_path):
    # gym_trading_env never supplies feature_position; the in-memory builder
    # rejects it (#1730), and the streaming env must not drop it silently.
    df = pd.DataFrame(
        {"close": np.full(20, 100.0), "feature_a": np.full(20, 1.0)},
        index=pd.date_range("2024-01-01", periods=20, freq="s"),
    )
    mp = save_symbol_memmap(df, tmp_path, "pos")
    with pytest.raises(ValueError, match="feature_position"):
        StreamingTradingEnv([mp], 10, feature_columns=["feature_a", "feature_position"])
