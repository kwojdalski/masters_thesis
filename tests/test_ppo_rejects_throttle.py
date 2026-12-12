"""PPO trainers refuse a throttled env (#1333)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from trading_rl.trainers.ppo import PPOTrainer, reject_throttled_env
from trading_rl.trainers.recurrent_ppo import RecurrentPPOTrainer


def _config(n: int) -> SimpleNamespace:
    return SimpleNamespace(env=SimpleNamespace(action_every_n_steps=n))


def test_throttled_env_is_rejected() -> None:
    with pytest.raises(ValueError, match="action_every_n_steps=3"):
        reject_throttled_env(_config(3))
    with pytest.raises(ValueError, match="action_every_n_steps=3"):
        PPOTrainer.build_models(4, 1, _config(3), None)
    with pytest.raises(ValueError, match="action_every_n_steps=3"):
        RecurrentPPOTrainer.build_models(4, 1, _config(3), None)


def test_unthrottled_env_passes() -> None:
    reject_throttled_env(_config(1))
