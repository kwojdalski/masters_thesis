"""Warmup and exploration policies must reach a real TorchRL collector.

Uses no fakes on purpose: the previous tests checked ``collector.policy`` on a
stand-in and passed while the installed TorchRL ignored that attribute.
"""

from __future__ import annotations

import pytest
import torch
from tensordict.nn import TensorDictModule, TensorDictSequential
from torchrl.envs import GymEnv

from trading_rl.config import TrainingConfig
from trading_rl.trainers.base import _build_sync_data_collector
from trading_rl.trainers.warmup import WarmupController

_BATCH = 200


@pytest.fixture
def parts():
    torch.manual_seed(0)
    env = GymEnv("Pendulum-v1")
    layer = torch.nn.Linear(3, 1)
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.constant_(layer.bias, 0.5)
    actor = TensorDictModule(layer, in_keys=["observation"], out_keys=["action"])
    noisy = TensorDictSequential(
        actor,
        TensorDictModule(
            lambda a: a + 0.2 * torch.randn_like(a),
            in_keys=["action"],
            out_keys=["action"],
        ),
    )
    config = TrainingConfig(frames_per_batch=_BATCH, max_steps=10 * _BATCH)
    collector = _build_sync_data_collector(env=env, actor=actor, config=config)
    yield env, noisy, collector
    collector.shutdown()


def _controller(collector) -> WarmupController:
    return WarmupController(
        collector=collector, init_rand_steps=_BATCH, frames_per_batch=_BATCH
    )


def test_random_then_exploration_actions_are_collected(parts) -> None:
    env, noisy, collector = parts
    controller = _controller(collector)
    controller.initialize(noisy, env.action_spec, total_count=0)
    batches = iter(collector)

    warmup = next(batches)["action"]
    assert warmup.std() > 0.8  # uniform on [-2, 2]
    assert warmup.min() < -1.5 and warmup.max() > 1.5

    controller.maybe_switch(_BATCH)
    exploring = next(batches)["action"]
    assert exploring.mean() == pytest.approx(0.5, abs=0.06)
    assert exploring.std() == pytest.approx(0.2, abs=0.04)


def test_resumed_run_explores_from_the_first_batch(parts) -> None:
    env, noisy, collector = parts
    _controller(collector).initialize(noisy, env.action_spec, total_count=_BATCH)

    assert next(iter(collector))["action"].std() == pytest.approx(0.2, abs=0.04)
