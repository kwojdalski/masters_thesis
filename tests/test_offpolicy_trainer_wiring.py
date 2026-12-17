"""Focused tests for off-policy trainer warmup and real loss wiring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from torchrl.data import Bounded

from trading_rl.constants import LossFunction
from trading_rl.trainers import base as base_module
from trading_rl.trainers.ddpg import DDPGTrainer
from trading_rl.trainers.td3 import TD3Trainer
from trading_rl.trainers.warmup import WarmupController


def _action_spec(n_act: int = 1) -> Bounded:
    return Bounded(low=-0.5, high=0.5, shape=(n_act,), dtype=torch.float32)


def _network_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        network=SimpleNamespace(actor_hidden_dims=[8], value_hidden_dims=[8])
    )


def _patch_base_init(monkeypatch) -> None:
    def fake_init(self, actor, value_net, env, config, **_kwargs) -> None:
        self.actor = actor
        self.value_net = value_net
        self.env = env
        self.config = config
        self.logs = {}
        self.total_count = 0
        self.total_episodes = 0

    monkeypatch.setattr(base_module.BaseTrainer, "__init__", fake_init)


def _td3_config() -> SimpleNamespace:
    return SimpleNamespace(
        actor_lr=1e-3,
        value_lr=1e-3,
        actor_weight_decay=0.0,
        value_weight_decay=0.0,
        max_steps=100,
        tau=0.01,
        max_grad_norm=0.0,
        loss_function=LossFunction.L2,
        gamma=0.87,  # deliberately not TorchRL's 0.99 default so a regression
        # where gamma is silently dropped and falls back to that default
        # cannot pass this test by coincidence.
        td3=SimpleNamespace(
            exploration_noise_std=0.1,
            policy_noise=0.2,
            noise_clip=0.5,
            delay_actor=True,
            delay_qvalue=True,
            policy_delay=2,
        ),
    )


def _ddpg_config() -> SimpleNamespace:
    return SimpleNamespace(
        actor_lr=1e-3,
        value_lr=1e-3,
        actor_weight_decay=0.0,
        value_weight_decay=0.0,
        max_steps=100,
        tau=0.01,
        max_grad_norm=0.0,
        loss_function=LossFunction.L2,
        gamma=0.87,  # deliberately not TorchRL's 0.99 default; see _td3_config.
        buffer_size=100,
        td3=SimpleNamespace(exploration_noise_std=0.1),
    )


def _sample_for_loss(actor, n_obs: int, batch_size: int = 4) -> TensorDict:
    obs = torch.randn(batch_size, n_obs)
    action_td = actor(TensorDict({"observation": obs.clone()}, batch_size=[batch_size]))
    return TensorDict(
        {
            "observation": obs,
            "action": action_td["action"].detach(),
            ("next", "observation"): torch.randn(batch_size, n_obs),
            ("next", "reward"): torch.randn(batch_size, 1),
            ("next", "done"): torch.zeros(batch_size, 1, dtype=torch.bool),
            ("next", "terminated"): torch.zeros(batch_size, 1, dtype=torch.bool),
        },
        batch_size=[batch_size],
    )


def test_offpolicy_warmup_switches_only_after_threshold() -> None:
    collector = SimpleNamespace(policy=None)
    replay_buffer = [object(), object(), object()]
    exploration_policy = object()

    wc = WarmupController(
        collector=collector,
        init_rand_steps=5,
        replay_buffer=replay_buffer,
        use_replay_buffer=True,
    )
    wc.initialize(
        exploration_policy, _action_spec(), total_count=0, algorithm_label="DDPG"
    )

    assert wc.random_exploration_done is False
    assert collector.policy is not exploration_policy

    wc.maybe_switch(4, algorithm_label="DDPG")
    assert collector.policy is not exploration_policy
    assert wc.random_exploration_done is False

    wc.maybe_switch(5, algorithm_label="DDPG")
    assert collector.policy is exploration_policy
    assert wc.random_exploration_done is True


def test_offpolicy_warmup_quantizes_init_rand_steps_up_to_batch_boundary() -> None:
    collector = SimpleNamespace(policy=None)
    exploration_policy = object()

    # 1000 is not a multiple of 512 -- without quantization the random phase
    # would overshoot by up to frames_per_batch - 1 steps once the crossing
    # batch (513-1024) finishes collecting under the random policy.
    wc = WarmupController(
        collector=collector, init_rand_steps=1000, frames_per_batch=512
    )
    wc.initialize(
        exploration_policy, _action_spec(), total_count=0, algorithm_label="TD3"
    )

    wc.maybe_switch(1000, algorithm_label="TD3")
    assert collector.policy is not exploration_policy
    assert wc.random_exploration_done is False

    wc.maybe_switch(1024, algorithm_label="TD3")
    assert collector.policy is exploration_policy
    assert wc.random_exploration_done is True


def test_offpolicy_warmup_leaves_exact_multiple_unchanged() -> None:
    collector = SimpleNamespace(policy=None)
    wc = WarmupController(
        collector=collector, init_rand_steps=1024, frames_per_batch=512
    )
    assert wc._init_rand_steps == 1024


def test_offpolicy_warmup_starts_with_exploration_policy_when_already_complete() -> (
    None
):
    collector = SimpleNamespace(policy=None)
    exploration_policy = object()

    wc = WarmupController(collector=collector, init_rand_steps=5)
    wc.initialize(
        exploration_policy, _action_spec(), total_count=5, algorithm_label="TD3"
    )

    assert collector.policy is exploration_policy
    assert wc.random_exploration_done is True


def test_td3_build_models_and_real_loss_accept_expected_tensordict(monkeypatch) -> None:
    torch.manual_seed(0)
    _patch_base_init(monkeypatch)
    n_obs, n_act = 3, 1
    env = SimpleNamespace(action_spec=_action_spec(n_act))
    actor, value_net = TD3Trainer.build_models(n_obs, n_act, _network_cfg(), env)
    trainer = TD3Trainer(
        actor,
        value_net,
        env,
        _td3_config(),
        n_obs=n_obs,
        n_act=n_act,
        actor_hidden_dims=[8],
        value_hidden_dims=[8],
    )

    action_td = trainer.actor(
        TensorDict({"observation": torch.randn(4, n_obs)}, batch_size=[4])
    )
    assert action_td["action"].shape == torch.Size([4, n_act])
    assert torch.all(action_td["action"] <= 0.5)
    assert torch.all(action_td["action"] >= -0.5)
    assert trainer.td3_loss.qvalue_network_params.batch_size == torch.Size([2])

    # exploration_ratio must reflect collection-time exploration noise
    # (exploration_noise_std), not the critic's target-policy smoothing
    # stddev (policy_noise) -- the two are deliberately different in
    # _td3_config() (0.1 vs 0.2) so a regression flips this assertion.
    assert trainer._compute_exploration_ratio() == 0.1

    # config.gamma must reach the loss module's value estimator, not silently
    # fall back to TorchRL's own default (issue #417).
    assert trainer.td3_loss._value_estimator.gamma == pytest.approx(0.87)

    losses = trainer.td3_loss(_sample_for_loss(trainer.actor, n_obs))

    assert torch.isfinite(losses["loss_actor"])
    assert torch.isfinite(losses["loss_qvalue"])
    assert losses["pred_value"].shape == torch.Size([2, 4])


def test_ddpg_build_models_and_real_loss_accept_expected_tensordict(
    monkeypatch,
) -> None:
    torch.manual_seed(1)
    _patch_base_init(monkeypatch)
    n_obs, n_act = 3, 1
    env = SimpleNamespace(action_spec=_action_spec(n_act))
    actor, value_net = DDPGTrainer.build_models(n_obs, n_act, _network_cfg(), env)
    ddpg_config = _ddpg_config()
    trainer = DDPGTrainer(
        actor,
        value_net,
        env,
        ddpg_config,
        n_obs=n_obs,
        n_act=n_act,
        actor_hidden_dims=[8],
        value_hidden_dims=[8],
    )

    assert (
        trainer.exploration_module.sigma_init == ddpg_config.td3.exploration_noise_std
    )
    assert trainer._compute_exploration_ratio() == ddpg_config.td3.exploration_noise_std

    action_td = trainer.actor(
        TensorDict({"observation": torch.randn(4, n_obs)}, batch_size=[4])
    )
    assert action_td["action"].shape == torch.Size([4, n_act])
    assert torch.all(action_td["action"] <= 0.5)
    assert torch.all(action_td["action"] >= -0.5)
    assert trainer.ddpg_loss.target_actor_network_params is not None
    assert trainer.ddpg_loss.target_value_network_params is not None

    # config.gamma must reach the loss module's value estimator, not silently
    # fall back to TorchRL's own default (issue #417).
    assert trainer.ddpg_loss._value_estimator.gamma == pytest.approx(0.87)

    losses = trainer.ddpg_loss(_sample_for_loss(trainer.actor, n_obs))

    assert torch.isfinite(losses["loss_actor"])
    assert torch.isfinite(losses["loss_value"])
    assert losses["pred_value"].shape == torch.Size([4])


def _build_td3(monkeypatch, config=None) -> TD3Trainer:
    _patch_base_init(monkeypatch)
    n_obs, n_act = 3, 1
    env = SimpleNamespace(action_spec=_action_spec(n_act))
    actor, value_net = TD3Trainer.build_models(n_obs, n_act, _network_cfg(), env)
    return TD3Trainer(
        actor,
        value_net,
        env,
        config or _td3_config(),
        n_obs=n_obs,
        n_act=n_act,
        actor_hidden_dims=[8],
        value_hidden_dims=[8],
    )


def test_td3_rejects_config_without_any_target_network(monkeypatch) -> None:
    cfg = _td3_config()
    cfg.td3.delay_actor = False
    cfg.td3.delay_qvalue = False

    with pytest.raises(ValueError, match="target network"):
        _build_td3(monkeypatch, cfg)


def test_td3_value_net_stays_single_critic_and_pre_update_state_loads(
    monkeypatch,
) -> None:
    trainer = _build_td3(monkeypatch)
    # Snapshot taken before any critic update (e.g. Ctrl-C during warmup).
    saved_value_state = {
        k: v.clone() for k, v in trainer.value_net.state_dict().items()
    }
    network_state = trainer._get_checkpoint_network_state()

    trainer._load_checkpoint_network_state(network_state)

    trainer.value_net.load_state_dict(saved_value_state)
    q_in = TensorDict(
        {"observation": torch.randn(4, 3), "action": torch.zeros(4, 1)},
        batch_size=[4],
    )
    assert trainer.value_net(q_in)["state_action_value"].shape == torch.Size([4, 1])


def test_restore_skips_redundant_value_net_state_when_network_state_present(
    monkeypatch,
) -> None:
    trainer = _build_td3(monkeypatch)
    checkpoint = SimpleNamespace(
        network_state=trainer._get_checkpoint_network_state(),
        actor_state_dict=None,
        # Stacked twin-critic shapes from an older checkpoint would not load.
        value_net_state_dict={"bogus.weight": torch.zeros(2, 8, 4)},
        total_count=0,
        total_episodes=0,
        replay_buffer_max_step_count=0,
        last_optimization_step=None,
        critic_updates=7,
        logs={},
        mlflow_run_id=None,
        mlflow_run_name=None,
        mlflow_tracking_uri=None,
        mlflow_experiment_id=None,
        mlflow_experiment_name=None,
    )
    trainer.logs = {}
    trainer.checkpoint_manager = SimpleNamespace(_last_checkpoint_step=0)

    try:
        trainer._restore(checkpoint)
    except RuntimeError as exc:  # would be the state_dict mismatch
        pytest.fail(f"value_net state_dict must not be loaded: {exc}")
    # The delayed-actor phase continues across the resume boundary (#1344).
    assert trainer._critic_updates == 7


def test_td3_value_net_keeps_critic_parameters_after_updates(monkeypatch) -> None:
    """Critic diagnostics read value_net.parameters(), empty after updates (#1641)."""
    from collections import defaultdict

    torch.manual_seed(2)
    trainer = _build_td3(monkeypatch)
    trainer.logs = defaultdict(list)
    trainer.successful_batches = 0
    n_params = sum(p.numel() for p in trainer.value_net.parameters())
    sample = _sample_for_loss(trainer.actor, 3)

    for _ in range(2):
        assert trainer._update_critics(sample.clone()) is not None
        trainer._update_actor_and_targets(sample.clone())

    params = list(trainer.value_net.parameters())
    assert sum(p.numel() for p in params) == n_params
    assert len(trainer.value_net.state_dict()) > 0
    # value_net is critic 0 of the trained twin pair, not a stale copy.
    critic0 = trainer.td3_loss.qvalue_network_params[0]
    for key, value in trainer.value_net.state_dict().items():
        torch.testing.assert_close(value, critic0.get(tuple(key.split("."))))
