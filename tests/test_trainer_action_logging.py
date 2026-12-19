from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch
from torchrl.data import Bounded

from trading_rl.trainers.base import BaseTrainer
from trading_rl.trainers.episode_stats import EpisodeStatsTracker


class _ConcreteTrainer(BaseTrainer):
    @staticmethod
    def build_models(n_obs, n_act, config, env):
        raise NotImplementedError

    def _optimization_step(self, batch_idx, max_length, buffer_len) -> None:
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


def test_extract_logged_actions_maps_one_hot_actions_to_callback_positions() -> None:
    trainer = _ConcreteTrainer.__new__(_ConcreteTrainer)
    trainer.episode_stats = EpisodeStatsTracker(
        env=object(),
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
    )
    actions = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    callback = SimpleNamespace(action_positions=[-1, 0, 1])

    logged_actions = trainer._extract_logged_actions(actions, callback)

    assert logged_actions == [-1, 0, 1]


def test_extract_logged_actions_does_not_argmax_continuous_portfolio_weights() -> None:
    """A continuous multi-asset portfolio weight vector (tradingenv's
    BoxPortfolio -> a Bounded action_spec) must not be treated as one-hot
    discrete just because shape[-1] > 1 -- issue #440."""
    env = SimpleNamespace(
        action_spec=Bounded(low=-1.0, high=1.0, shape=(3,), dtype=torch.float32)
    )
    trainer = _ConcreteTrainer.__new__(_ConcreteTrainer)
    trainer.episode_stats = EpisodeStatsTracker(
        env=env,
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
    )
    actions = torch.tensor(
        [
            [0.8, -0.1, 0.3],
            [-0.5, 0.2, 0.9],
        ]
    )
    callback = SimpleNamespace(action_positions=[-1, 0, 1])

    logged_actions = trainer._extract_logged_actions(actions, callback)

    np.testing.assert_allclose(logged_actions, [[0.8, -0.1, 0.3], [-0.5, 0.2, 0.9]])


def test_extract_logged_actions_keeps_fractional_positions() -> None:
    trainer = _ConcreteTrainer.__new__(_ConcreteTrainer)
    trainer.episode_stats = EpisodeStatsTracker(
        env=object(),
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
    )
    actions = torch.nn.functional.one_hot(torch.tensor([0, 1, 2, 3, 4, 3, 1]), 5)
    callback = SimpleNamespace(action_positions=[-1, -0.5, 0, 0.5, 1])

    logged = trainer._extract_logged_actions(actions.float(), callback)

    assert logged == [-1, -0.5, 0, 0.5, 1, 0.5, -0.5]


def test_ppo_action_labels_follow_env_positions() -> None:
    # Long-only [0, 1] was captioned Short/Long and [0, 0.5, 1] Short/Hold/Long (#1520).
    from trading_rl.trainers.ppo import _action_labels

    def cfg(backend: str, positions: list[float]) -> SimpleNamespace:
        return SimpleNamespace(env=SimpleNamespace(backend=backend, positions=positions))

    discrete = "gym_trading_env.discrete"
    assert _action_labels(None, cfg(discrete, [0, 1]), 2) == ["pos=0", "pos=1"]
    assert _action_labels(None, cfg(discrete, [0, 0.5, 1]), 3) == [
        "pos=0",
        "pos=0.5",
        "pos=1",
    ]
    assert _action_labels(None, cfg("gym_anytrading.forex", [-1, 0, 1]), 2) == [
        "Short",
        "Long",
    ]
    assert _action_labels(None, None, 3) == ["Short", "Hold", "Long"]
