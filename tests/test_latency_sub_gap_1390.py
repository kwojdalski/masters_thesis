"""Regression tests for #1390: a sub-gap microsecond latency resolves to k=0.

With the last-event-at-or-before rule, a 10 us delay on a window whose events
are further apart than 10 us applies no shift. That is correct behavior, but
the run then reports a non-zero latency while running at zero, so the
resolved offset must be logged per episode and a warning emitted.
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import pandas as pd
import torch
from loguru import logger as loguru_logger
from tensordict import TensorDict
from torchrl.data import Bounded

from trading_rl.envs.latency import (
    FixedLatency,
    FixedTimedLatency,
    resolve_total_latency_ticks,
    timed_latency_us,
    warn_if_timed_latency_vanished,
)
from trading_rl.trainers.episode_stats import EpisodeStatsTracker

# One event per millisecond: 10 us is far below the gap, 5 ms spans five rows.
_INDEX = pd.date_range("2024-01-01", periods=200, freq="ms")


def _capture_warnings() -> tuple[list[str], int]:
    messages: list[str] = []
    sink_id = loguru_logger.add(lambda m: messages.append(str(m)), level="WARNING")
    return messages, sink_id


def test_sub_gap_exec_latency_resolves_to_zero_and_warns() -> None:
    env = SimpleNamespace(exec_latency_us=10.0)
    messages, sink_id = _capture_warnings()
    try:
        k = resolve_total_latency_ticks(env, _INDEX, warn_context="in-memory")
    finally:
        loguru_logger.remove(sink_id)
    assert k == 0
    assert any("resolved to k=0" in m for m in messages)


def test_sub_gap_exec_latency_next_to_obs_ticks_is_not_a_zero_latency_arm() -> None:
    # obs ticks keep the applied offset at k=3; the warning must say so (#1757).
    env = SimpleNamespace(obs_latency_ticks=3, exec_latency_us=10.0)
    messages, sink_id = _capture_warnings()
    try:
        k = resolve_total_latency_ticks(env, _INDEX, warn_context="in-memory")
    finally:
        loguru_logger.remove(sink_id)
    assert k == 3
    assert any("applied offset is k=3" in m for m in messages)
    assert not any("zero-latency arm" in m for m in messages)


def test_supra_gap_exec_latency_does_not_warn() -> None:
    env = SimpleNamespace(exec_latency_us=5000.0)
    messages, sink_id = _capture_warnings()
    try:
        k = resolve_total_latency_ticks(env, _INDEX, warn_context="in-memory")
    finally:
        loguru_logger.remove(sink_id)
    assert k == 5
    assert not any("resolved to k=0" in m for m in messages)


def test_no_warning_without_context_or_for_tick_latency() -> None:
    # Benchmark frames resolve the same window repeatedly and pass no context.
    messages, sink_id = _capture_warnings()
    try:
        resolve_total_latency_ticks(SimpleNamespace(exec_latency_us=10.0), _INDEX)
    finally:
        loguru_logger.remove(sink_id)
    assert not messages
    assert timed_latency_us(FixedLatency(1)) == 0.0
    assert timed_latency_us(FixedTimedLatency(10.0)) == 10.0
    assert not warn_if_timed_latency_vanished(0.0, 0, context="x")


class _Callback:
    initial_portfolio_value = 10_000.0
    reward_type = "log_return"
    reward_scale = 1.0

    def log_episode_stats(self, **_kwargs) -> None:
        pass


def test_episode_stats_records_resolved_latency_ticks_per_episode() -> None:
    logs: dict = defaultdict(list)
    queue = [0, 3]
    tracker = EpisodeStatsTracker(
        env=SimpleNamespace(
            action_spec=Bounded(low=-1.0, high=1.0, shape=(1,), dtype=torch.float32)
        ),
        logs=logs,
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: ("AAPL", None, None),
        get_episode_latency_ticks=lambda: queue.pop(0) if queue else None,
    )
    n = 4
    batch = TensorDict(
        {
            "action": torch.zeros(n, 1),
            "next": TensorDict(
                {
                    "reward": torch.zeros(n, 1),
                    "done": torch.tensor([False, True, False, True]).reshape(n, 1),
                    "terminated": torch.zeros(n, 1, dtype=torch.bool),
                },
                batch_size=[n],
            ),
        },
        batch_size=[n],
    )
    tracker.process_batch(batch, _Callback())
    assert logs["episode_latency_ticks"] == [0, 3]
    assert queue == []


def test_streaming_env_queues_latency_and_warns_once(tmp_path, monkeypatch) -> None:
    from tests.test_streaming_env import (
        _bare_xy_env,
        _make_memmap,
        _SteppedInnerEnv,
    )

    mp = _make_memmap(tmp_path, n_rows=20, n_cols=2, prefix="0")
    env = _bare_xy_env([mp], episode_length=5)
    env._exec_latency = FixedTimedLatency(10.0)
    monkeypatch.setattr(
        env,
        "_build_inner_env",
        lambda window_df, symbol="", reward=None, **_kwargs: _SteppedInnerEnv(),
    )

    messages, sink_id = _capture_warnings()
    try:
        env.reset()
        env.reset()
        env.reset()
    finally:
        loguru_logger.remove(sink_id)

    # Rows are one second apart, so 10 us is sub-gap on every window.
    assert env._current_episode_latency_ticks == 0
    assert env._episode_latency_queue == [0, 0]
    assert len(env._episode_context_queue) == len(env._episode_latency_queue)
    assert sum("resolved to k=0" in m for m in messages) == 1
