"""Focused tests for PPO optimization-step mechanics."""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from trading_rl.trainers.ppo import PPOTrainer


class _FakeOptimizer:
    def __init__(self) -> None:
        self.zero_grad_calls = 0
        self.step_calls = 0

    def zero_grad(self) -> None:
        self.zero_grad_calls += 1

    def step(self) -> None:
        self.step_calls += 1


class _FakeCallback:
    def __init__(self) -> None:
        self.steps: list[tuple[int, float, float]] = []

    def log_training_step(
        self, step: int, actor_loss: float, value_loss: float
    ) -> None:
        self.steps.append((step, actor_loss, value_loss))


class _FakeNetworkParams:
    def to_module(self, _module) -> None:
        pass


class _FakePpoLoss:
    def __init__(self) -> None:
        self._cached_critic_network_params_detached = {"critic": "detached"}
        self.target_critic_network_params = {"critic": "target"}
        self.actor_network_params = _FakeNetworkParams()
        self.critic_network_params = _FakeNetworkParams()
        self.value_estimator_calls: list[dict] = []
        self.loss_samples: list[dict] = []

    def value_estimator(self, batch, params=None, target_params=None) -> None:
        self.value_estimator_calls.append(
            {
                "observations": batch["observation"].reshape(-1).tolist(),
                "params": params,
                "target_params": target_params,
            }
        )
        batch.set("value_target", torch.arange(batch.numel(), dtype=torch.float32))

    def __call__(self, sample):
        self.loss_samples.append(
            {
                "observations": sorted(sample["observation"].reshape(-1).tolist()),
                "has_value_target": "value_target" in sample.keys(),
                "n": sample.numel(),
            }
        )
        return {
            "loss_objective": torch.tensor(0.10, requires_grad=True),
            "loss_critic": torch.tensor(0.20, requires_grad=True),
            "loss_entropy": torch.tensor(0.03, requires_grad=True),
        }


def _ppo_batch() -> TensorDict:
    return TensorDict(
        {
            "observation": torch.arange(4, dtype=torch.float32).reshape(4, 1),
            "action": torch.zeros(4, 1, dtype=torch.int64),
            ("next", "reward"): torch.ones(4, 1),
            ("next", "done"): torch.zeros(4, 1, dtype=torch.bool),
            ("next", "terminated"): torch.zeros(4, 1, dtype=torch.bool),
            ("next", "step_count"): torch.arange(4, dtype=torch.int64).reshape(4, 1),
        },
        batch_size=[4],
    )


def test_ppo_optimization_step_builds_targets_before_sampling_fresh_batch() -> None:
    trainer = PPOTrainer.__new__(PPOTrainer)
    trainer.config = SimpleNamespace(
        ppo=SimpleNamespace(epochs=2),
        frames_per_batch=4,
        sample_size=4,
        log_interval=999,
        eval_interval=0,
        max_grad_norm=0,
    )
    trainer._current_batch = _ppo_batch()
    trainer.ppo_loss = _FakePpoLoss()
    trainer.optimizer = _FakeOptimizer()
    trainer.actor = object()
    trainer.value_net = object()
    trainer.logs = defaultdict(list)
    trainer.callback = _FakeCallback()
    trainer._log_step_offset = 0

    trainer._optimization_step(batch_idx=1, max_length=4, buffer_len=4)

    assert trainer.ppo_loss.value_estimator_calls == [
        {
            "observations": [0.0, 1.0, 2.0, 3.0],
            "params": {"critic": "detached"},
            "target_params": {"critic": "target"},
        }
    ]
    assert trainer.ppo_loss.loss_samples == [
        {"observations": [0.0, 1.0, 2.0, 3.0], "has_value_target": True, "n": 4},
        {"observations": [0.0, 1.0, 2.0, 3.0], "has_value_target": True, "n": 4},
    ]
    assert trainer.optimizer.step_calls == 2
    assert trainer.optimizer.zero_grad_calls == 3
    assert trainer.logs["loss_actor"] == pytest.approx([0.10, 0.10])
    assert trainer.logs["loss_value"] == pytest.approx([0.20, 0.20])
    assert trainer.logs["loss_entropy"] == pytest.approx([0.03, 0.03])
    assert [step for step, _, _ in trainer.callback.steps] == [2, 3]
    assert [actor for _, actor, _ in trainer.callback.steps] == pytest.approx(
        [0.10, 0.10]
    )
    assert [value for _, _, value in trainer.callback.steps] == pytest.approx(
        [0.20, 0.20]
    )


def test_ppo_optimization_step_covers_every_transition_each_epoch() -> None:
    """Regression test for #354: each epoch must independently see every
    transition in the rollout exactly once, via multiple minibatches when
    sample_size < frames_per_batch — not just one minibatch per epoch drawn
    from a sampler whose shuffle state is shared/depleted across epochs.
    """
    n_transitions = 8
    sample_size = 3
    ppo_epochs = 2
    # ceil(8 / 3) = 3 minibatches per epoch: sizes [3, 3, 2].
    n_minibatches = 3

    trainer = PPOTrainer.__new__(PPOTrainer)
    trainer.config = SimpleNamespace(
        ppo=SimpleNamespace(epochs=ppo_epochs),
        frames_per_batch=n_transitions,
        sample_size=sample_size,
        log_interval=999,
        eval_interval=0,
        max_grad_norm=0,
    )
    trainer._current_batch = TensorDict(
        {
            "observation": torch.arange(n_transitions, dtype=torch.float32).reshape(
                n_transitions, 1
            ),
            "action": torch.zeros(n_transitions, 1, dtype=torch.int64),
            ("next", "reward"): torch.ones(n_transitions, 1),
            ("next", "done"): torch.zeros(n_transitions, 1, dtype=torch.bool),
            ("next", "terminated"): torch.zeros(n_transitions, 1, dtype=torch.bool),
            ("next", "step_count"): torch.arange(
                n_transitions, dtype=torch.int64
            ).reshape(n_transitions, 1),
        },
        batch_size=[n_transitions],
    )
    trainer.ppo_loss = _FakePpoLoss()
    trainer.optimizer = _FakeOptimizer()
    trainer.actor = object()
    trainer.value_net = object()
    trainer.logs = defaultdict(list)
    trainer.callback = _FakeCallback()
    trainer._log_step_offset = 0

    trainer._optimization_step(
        batch_idx=0, max_length=n_transitions, buffer_len=n_transitions
    )

    # ppo_epochs * n_minibatches total optimizer steps, not just ppo_epochs.
    assert trainer.optimizer.step_calls == ppo_epochs * n_minibatches
    assert len(trainer.ppo_loss.loss_samples) == ppo_epochs * n_minibatches

    epochs = [
        trainer.ppo_loss.loss_samples[e * n_minibatches : (e + 1) * n_minibatches]
        for e in range(ppo_epochs)
    ]
    for epoch_calls in epochs:
        assert [call["n"] for call in epoch_calls] == [3, 3, 2]
        covered = sorted(obs for call in epoch_calls for obs in call["observations"])
        assert covered == list(range(n_transitions)), (
            "each epoch must cover every transition exactly once"
        )


def test_ppo_skips_batch_with_non_finite_reward() -> None:
    """Issue #900: a NaN reward must not reach the optimizer."""
    trainer = PPOTrainer.__new__(PPOTrainer)
    trainer.config = SimpleNamespace(
        ppo=SimpleNamespace(epochs=2),
        frames_per_batch=4,
        sample_size=4,
        log_interval=999,
        eval_interval=0,
        max_grad_norm=0,
    )
    batch = _ppo_batch()
    batch["next", "reward"][2] = float("nan")
    trainer._current_batch = batch
    trainer.ppo_loss = _FakePpoLoss()
    trainer.optimizer = _FakeOptimizer()
    skipped: list[str] = []
    trainer._record_skipped_batch = lambda reason, exc=None: skipped.append(reason)

    trainer._optimization_step(batch_idx=0, max_length=4, buffer_len=4)

    assert skipped == ["nan/inf in reward"]
    assert trainer.optimizer.step_calls == 0
    assert trainer.ppo_loss.value_estimator_calls == []


class _RealLinearPpoLoss(_FakePpoLoss):
    """Loss that depends on real actor/critic parameters, so backward fills grads."""

    def __init__(self, actor: torch.nn.Module, critic: torch.nn.Module) -> None:
        super().__init__()
        self._actor = actor
        self._critic = critic

    def __call__(self, sample):
        obs = sample["observation"]
        return {
            "loss_objective": self._actor(obs).pow(2).mean(),
            "loss_critic": self._critic(obs).pow(2).mean(),
            "loss_entropy": torch.tensor(0.0),
        }


def test_ppo_network_stats_see_gradients_of_applied_update(monkeypatch) -> None:
    """#1790: TRACE network_stats ran after zero_grad and always reported 0."""
    import trading_rl.trainers.ppo as ppo_module

    torch.manual_seed(0)
    actor = torch.nn.Linear(1, 1)
    critic = torch.nn.Linear(1, 1)
    trainer = PPOTrainer.__new__(PPOTrainer)
    trainer.config = SimpleNamespace(
        ppo=SimpleNamespace(epochs=1),
        frames_per_batch=4,
        sample_size=4,
        log_interval=1,
        eval_interval=0,
        max_grad_norm=0,
    )
    trainer._current_batch = _ppo_batch()
    trainer.ppo_loss = _RealLinearPpoLoss(actor, critic)
    trainer.optimizer = torch.optim.SGD(
        [*actor.parameters(), *critic.parameters()], lr=0.1
    )
    trainer.actor = actor
    trainer.value_net = critic
    trainer.logs = defaultdict(list)
    trainer.callback = _FakeCallback()
    trainer._log_step_offset = 0

    seen: list[float] = []

    def _capture(_log, _algo, net_actor, net_critic) -> None:
        seen.append(
            sum(
                float(p.grad.pow(2).sum())
                for net in (net_actor, net_critic)
                for p in net.parameters()
                if p.grad is not None
            )
        )

    monkeypatch.setattr(ppo_module, "is_level_enabled", lambda _level: True)
    monkeypatch.setattr(ppo_module, "_log_network_stats", _capture)

    trainer._optimization_step(batch_idx=0, max_length=4, buffer_len=4)

    assert seen and all(g > 0 for g in seen)
