from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from torchrl.data import Bounded

from trading_rl.config import DEFAULT_INITIAL_PORTFOLIO_VALUE
from trading_rl.constants import RewardType
from trading_rl.trainers.base import BaseTrainer
from trading_rl.trainers.episode_stats import EpisodeStatsTracker


class _DummyTrainer(BaseTrainer):
    @staticmethod
    def build_models(n_obs: int, n_act: int, config, env):
        raise NotImplementedError

    def _optimization_step(
        self, batch_idx: int, max_length: int, buffer_len: int
    ) -> None:
        raise NotImplementedError

    def _evaluate(self) -> None:
        raise NotImplementedError

    @property
    def _algo_label(self) -> str:
        return "test"

    def _get_checkpoint_network_state(self) -> dict:
        return {}

    def _load_checkpoint_network_state(self, checkpoint: dict) -> None:
        pass


class _Callback:
    initial_portfolio_value = DEFAULT_INITIAL_PORTFOLIO_VALUE
    reward_type = RewardType.LOG_RETURN

    def __init__(self, reward_scale: float = 1.0) -> None:
        self.reward_scale = reward_scale
        self.calls: list[dict] = []

    def log_episode_stats(
        self,
        *,
        episode_reward: float,
        portfolio_valuation: float,
        actions: list,
        exploration_ratio: float,
        saturation_rate: float | None = None,
    ) -> None:
        self.calls.append(
            {
                "episode_reward": episode_reward,
                "portfolio_valuation": portfolio_valuation,
                "actions": actions,
                "exploration_ratio": exploration_ratio,
                "saturation_rate": saturation_rate,
            }
        )


def _trainer() -> _DummyTrainer:
    trainer = object.__new__(_DummyTrainer)
    trainer.logs = defaultdict(list)
    trainer.env = object()
    trainer.episode_stats = EpisodeStatsTracker(
        env=trainer.env,
        logs=trainer.logs,
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
    )
    return trainer


def _batch(rewards: list[float], done: list[bool], actions: list[float]) -> TensorDict:
    n = len(rewards)
    return TensorDict(
        {
            "action": torch.tensor(actions, dtype=torch.float32).reshape(n, 1),
            "next": TensorDict(
                {
                    "reward": torch.tensor(rewards, dtype=torch.float32).reshape(n, 1),
                    "done": torch.tensor(done, dtype=torch.bool).reshape(n, 1),
                },
                batch_size=[n],
            ),
        },
        batch_size=[n],
    )


def _vector_batch(
    rewards: list[float], done: list[bool], actions: list[list[float]]
) -> TensorDict:
    n = len(rewards)
    return TensorDict(
        {
            "action": torch.tensor(actions, dtype=torch.float32),
            "next": TensorDict(
                {
                    "reward": torch.tensor(rewards, dtype=torch.float32).reshape(n, 1),
                    "done": torch.tensor(done, dtype=torch.bool).reshape(n, 1),
                },
                batch_size=[n],
            ),
        },
        batch_size=[n],
    )


def test_episode_stats_keeps_vector_actions_grouped_by_transition() -> None:
    trainer = _trainer()
    trainer.episode_stats._env = type(
        "Env",
        (),
        {"action_spec": Bounded(low=-1.0, high=1.0, shape=(3,), dtype=torch.float32)},
    )()
    callback = _Callback()

    trainer._log_episode_stats(
        _vector_batch(
            rewards=[1.0, 2.0, 3.0],
            done=[False, True, False],
            actions=[[0.8, -0.1, 0.3], [-0.5, 0.2, 0.9], [0.1, 0.2, 0.3]],
        ),
        callback,
    )

    np.testing.assert_allclose(
        callback.calls[0]["actions"], [[0.8, -0.1, 0.3], [-0.5, 0.2, 0.9]]
    )
    np.testing.assert_allclose(trainer._pending_episode_actions, [[0.1, 0.2, 0.3]])


class _SpyHealthMonitor:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def record_episode(self, actions, pct_extreme=None) -> None:
        self.calls.append({"actions": actions, "pct_extreme": pct_extreme})


def test_pct_extreme_uses_bound_proximity_not_exact_nonzero_for_continuous_actions() -> (
    None
):
    """For a Bounded (continuous) action spec, pct_extreme must be based on
    proximity to the actual action bound, not "any nonzero value" -- issue
    #476. Small real exposure (0.05 on a [-1, 1] spec) must not count as
    extreme; only actions actually near the bound should."""
    health_monitor = _SpyHealthMonitor()
    env = type(
        "Env",
        (),
        {"action_spec": Bounded(low=-1.0, high=1.0, shape=(1,), dtype=torch.float32)},
    )()
    tracker = EpisodeStatsTracker(
        env=env,
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
        health_monitor=health_monitor,
    )
    callback = _Callback()

    tracker._log_completed_episode(
        episode_rewards=[1.0, 1.0, 1.0, 1.0],
        actions=[0.05, -0.03, 0.02, 0.04],
        callback=callback,
    )

    assert health_monitor.calls[0]["pct_extreme"] == pytest.approx(0.0)


def test_pct_extreme_flags_actions_actually_near_the_bound() -> None:
    health_monitor = _SpyHealthMonitor()
    env = type(
        "Env",
        (),
        {"action_spec": Bounded(low=-1.0, high=1.0, shape=(1,), dtype=torch.float32)},
    )()
    tracker = EpisodeStatsTracker(
        env=env,
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
        health_monitor=health_monitor,
    )
    callback = _Callback()

    tracker._log_completed_episode(
        episode_rewards=[1.0, 1.0, 1.0, 1.0],
        actions=[0.99, -0.98, 0.02, 0.97],
        callback=callback,
    )

    assert health_monitor.calls[0]["pct_extreme"] == pytest.approx(0.75)


def test_pct_extreme_uses_exact_nonzero_for_discrete_action_spec() -> None:
    """Discrete action specs keep the original any-nonzero definition."""
    health_monitor = _SpyHealthMonitor()
    env = type("Env", (), {"action_spec": None})()
    tracker = EpisodeStatsTracker(
        env=env,
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
        health_monitor=health_monitor,
    )
    callback = _Callback()

    tracker._log_completed_episode(
        episode_rewards=[1.0, 1.0, 1.0, 1.0],
        actions=[1, -1, 0, 1],
        callback=callback,
    )

    assert health_monitor.calls[0]["pct_extreme"] == pytest.approx(0.75)


def test_episode_stats_split_multiple_completed_episodes_and_buffer_trailing() -> None:
    trainer = _trainer()
    callback = _Callback()
    data = _batch(
        rewards=[1.0, 2.0, 10.0, 20.0, 100.0],
        done=[False, True, False, True, False],
        actions=[0.0, 1.0, 0.0, 1.0, -1.0],
    )

    trainer._log_episode_stats(data, callback)

    assert [call["episode_reward"] for call in callback.calls] == pytest.approx(
        [3.0, 30.0]
    )
    assert [call["actions"] for call in callback.calls] == [[0.0, 1.0], [0.0, 1.0]]
    assert trainer._pending_episode_rewards == [100.0]
    assert trainer._pending_episode_actions == [-1.0]
    assert trainer.logs["episode_log_count"] == [1, 2]


def test_episode_stats_carry_incomplete_episode_across_batches() -> None:
    trainer = _trainer()
    callback = _Callback()

    trainer._log_episode_stats(
        _batch(
            rewards=[1.0, 2.0],
            done=[False, False],
            actions=[0.0, 0.0],
        ),
        callback,
    )
    assert callback.calls == []

    trainer._log_episode_stats(
        _batch(
            rewards=[3.0, 4.0, 5.0],
            done=[True, False, True],
            actions=[1.0, 1.0, 0.0],
        ),
        callback,
    )

    assert [call["episode_reward"] for call in callback.calls] == pytest.approx(
        [6.0, 9.0]
    )
    assert [call["actions"] for call in callback.calls] == [
        [0.0, 0.0, 1.0],
        [1.0, 0.0],
    ]
    assert trainer._pending_episode_rewards == []
    assert trainer._pending_episode_actions == []
    assert trainer.logs["episode_log_count"] == [1, 2]


def test_log_return_portfolio_valuation_undoes_reward_scale() -> None:
    """tradingenv's LogReturn divides the reward by reward_scale, so the
    collected episode_reward must be multiplied back by reward_scale before
    exponentiating to recover the true cumulative log return (see
    episode_stats.py's LOG_RETURN branch)."""
    trainer = _trainer()
    reward_scale = 4.0
    callback = _Callback(reward_scale=reward_scale)
    raw_cumulative_log_return = 0.02
    scaled_episode_reward = raw_cumulative_log_return / reward_scale

    data = _batch(
        rewards=[scaled_episode_reward],
        done=[True],
        actions=[0.0],
    )
    trainer._log_episode_stats(data, callback)

    expected = DEFAULT_INITIAL_PORTFOLIO_VALUE * np.exp(raw_cumulative_log_return)
    assert callback.calls[0]["portfolio_valuation"] == pytest.approx(expected)


class _FakeEnvWithContextQueue:
    def __init__(self, queue: list) -> None:
        self._episode_context_queue = queue


def test_get_current_episode_context_pops_fifo_in_completion_order() -> None:
    """Each call must consume one queued (symbol, start_ts, end_ts) entry, in
    the order episodes completed -- not read the live in-progress episode's
    attributes, which by log time already describe the NEXT episode
    (issue #439)."""
    trainer = object.__new__(_DummyTrainer)
    trainer.env = _FakeEnvWithContextQueue(
        [
            ("AAPL", "2024-01-01T00:00:00", "2024-01-01T00:00:04"),
            ("MSFT", "2024-01-02T00:00:00", "2024-01-02T00:00:04"),
        ]
    )

    first = trainer._get_current_episode_context()
    second = trainer._get_current_episode_context()
    third = trainer._get_current_episode_context()

    assert first == ("AAPL", "2024-01-01T00:00:00", "2024-01-01T00:00:04")
    assert second == ("MSFT", "2024-01-02T00:00:00", "2024-01-02T00:00:04")
    assert third == (None, None, None)


def test_continuous_saturation_rate_uses_action_bound_not_nonzero() -> None:
    # Small continuous actions are nonzero but far from the bound; counting
    # nonzero as saturated logged ~1.0 for every TD3/DDPG episode.
    trainer = _trainer()
    trainer.episode_stats._env = type(
        "Env",
        (),
        {"action_spec": Bounded(low=-1.0, high=1.0, shape=(1,), dtype=torch.float32)},
    )()
    callback = _Callback()

    trainer._log_episode_stats(
        _batch(
            rewards=[0.0, 0.0, 0.0],
            done=[False, False, True],
            actions=[0.1, -0.2, 0.05],
        ),
        callback,
    )

    assert callback.calls[0]["saturation_rate"] == 0.0
