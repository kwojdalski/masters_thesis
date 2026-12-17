"""Checkpoint round-trip tests for trainer resume state."""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import torch

from trading_rl.trainers.checkpointing import CheckpointManager
from trading_rl.trainers.ddpg import DDPGTrainer
from trading_rl.trainers.ppo import PPOTrainer
from trading_rl.trainers.td3 import TD3Trainer


def _no_op_manager() -> CheckpointManager:
    """Minimal CheckpointManager for __new__-constructed trainers in tests."""
    return CheckpointManager(checkpoint_dir=None, checkpoint_prefix=None, interval=0)


class _FunctionalParams:
    def __init__(self, value: float) -> None:
        self.value = torch.tensor([value], dtype=torch.float32)
        self.loaded_state: dict[str, torch.Tensor] | None = None
        self.to_module_calls = 0

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"value": self.value.clone()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.loaded_state = {key: val.clone() for key, val in state.items()}
        self.value = self.loaded_state["value"].clone()

    def to_module(self, _module) -> None:
        self.to_module_calls += 1

    def __getitem__(self, _idx):
        return self

    def items(self, *_args):
        return iter(())


class _PpoLoss:
    def __init__(self) -> None:
        self.actor_network_params = _FunctionalParams(0.5)
        self.critic_network_params = _FunctionalParams(1.5)


class _DdpgLoss:
    def __init__(self) -> None:
        self.actor_network_params = _FunctionalParams(1.1)
        self.value_network_params = _FunctionalParams(2.2)
        self.target_actor_network_params = _FunctionalParams(3.3)
        self.target_value_network_params = _FunctionalParams(4.4)


class _Td3Loss:
    def __init__(self) -> None:
        self.actor_network_params = _FunctionalParams(5.5)
        self.qvalue_network_params = _FunctionalParams(6.6)
        self.target_actor_network_params = _FunctionalParams(7.7)
        self.target_qvalue_network_params = _FunctionalParams(8.8)


def _linear(value: float) -> torch.nn.Linear:
    layer = torch.nn.Linear(2, 1)
    with torch.no_grad():
        layer.weight.fill_(value)
        layer.bias.fill_(value)
    return layer


def _assert_module_equal(left: torch.nn.Module, right: torch.nn.Module) -> None:
    for left_param, right_param in zip(
        left.parameters(), right.parameters(), strict=True
    ):
        torch.testing.assert_close(left_param, right_param)


def test_ppo_checkpoint_round_trip_restores_module_optimizer_and_counters(
    tmp_path, monkeypatch
) -> None:
    import mlflow

    monkeypatch.setattr(mlflow, "active_run", lambda: None)
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: "file://unit-test")

    trainer = PPOTrainer.__new__(PPOTrainer)
    trainer.feature_pipeline_state = None
    trainer.checkpoint_manager = _no_op_manager()
    trainer.actor = _linear(0.5)
    trainer.value_net = _linear(1.5)
    trainer.optimizer = torch.optim.Adam(
        list(trainer.actor.parameters()) + list(trainer.value_net.parameters()),
        lr=0.01,
    )
    trainer.ppo_loss = _PpoLoss()
    trainer.total_count = 123
    trainer.total_episodes = 7
    trainer.logs = defaultdict(list, {"loss_actor": [0.1], "episode_log_count": [4]})
    trainer.n_obs = 2
    trainer.n_act = 1
    trainer.actor_hidden_dims = [16]
    trainer.value_hidden_dims = [32]
    trainer._replay_buffer_max_step_count = 0

    path = tmp_path / "ppo.pt"
    trainer.save_checkpoint(
        str(path), feature_pipeline_state={"feature_x": {"mean": 1.0}}
    )

    restored = PPOTrainer.__new__(PPOTrainer)
    restored.feature_pipeline_state = None
    restored.logs = defaultdict(list)
    restored.checkpoint_manager = _no_op_manager()
    restored.actor = _linear(0.0)
    restored.value_net = _linear(0.0)
    restored.optimizer = torch.optim.Adam(
        list(restored.actor.parameters()) + list(restored.value_net.parameters()),
        lr=0.01,
    )
    restored.ppo_loss = _PpoLoss()

    restored.load_checkpoint(str(path))

    _assert_module_equal(restored.actor, trainer.actor)
    _assert_module_equal(restored.value_net, trainer.value_net)
    assert restored.total_count == 123
    assert restored.total_episodes == 7
    assert restored.logs["loss_actor"] == [0.1]
    assert restored.mlflow_tracking_uri == "file://unit-test"
    assert restored.optimizer.state_dict()["param_groups"][0]["lr"] == 0.01


def test_ddpg_checkpoint_round_trip_restores_functional_params_and_syncs_modules(
    tmp_path, monkeypatch
) -> None:
    import mlflow

    monkeypatch.setattr(mlflow, "active_run", lambda: None)
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: "file://unit-test")

    trainer = DDPGTrainer.__new__(DDPGTrainer)
    trainer.feature_pipeline_state = None
    trainer.checkpoint_manager = _no_op_manager()
    trainer.actor = _linear(0.1)
    trainer.value_net = _linear(0.2)
    trainer.optimizer_actor = torch.optim.Adam(trainer.actor.parameters(), lr=0.01)
    trainer.optimizer_value = torch.optim.Adam(trainer.value_net.parameters(), lr=0.02)
    trainer.ddpg_loss = _DdpgLoss()
    trainer.env = SimpleNamespace(action_spec=None)
    trainer.config = SimpleNamespace(save_buffer=False)
    trainer.replay_buffer = None
    trainer.total_count = 456
    trainer.total_episodes = 8
    trainer.logs = defaultdict(list, {"loss_value": [0.2], "episode_log_count": [5]})
    trainer.n_obs = 2
    trainer.n_act = 1
    trainer.actor_hidden_dims = [8]
    trainer.value_hidden_dims = [16]
    trainer._replay_buffer_max_step_count = 0

    path = tmp_path / "ddpg.pt"
    trainer.save_checkpoint(
        str(path), feature_pipeline_state={"feature_y": {"var": 2.0}}
    )

    restored = DDPGTrainer.__new__(DDPGTrainer)
    restored.feature_pipeline_state = None
    restored.logs = defaultdict(list)
    restored.checkpoint_manager = _no_op_manager()
    restored.actor = _linear(0.0)
    restored.value_net = _linear(0.0)
    restored.optimizer_actor = torch.optim.Adam(restored.actor.parameters(), lr=0.01)
    restored.optimizer_value = torch.optim.Adam(
        restored.value_net.parameters(), lr=0.02
    )
    restored.ddpg_loss = _DdpgLoss()

    restored.load_checkpoint(str(path))

    torch.testing.assert_close(
        restored.ddpg_loss.actor_network_params.value, torch.tensor([1.1])
    )
    torch.testing.assert_close(
        restored.ddpg_loss.value_network_params.value, torch.tensor([2.2])
    )
    torch.testing.assert_close(
        restored.ddpg_loss.target_actor_network_params.value, torch.tensor([3.3])
    )
    torch.testing.assert_close(
        restored.ddpg_loss.target_value_network_params.value, torch.tensor([4.4])
    )
    assert restored.ddpg_loss.actor_network_params.to_module_calls == 1
    assert restored.ddpg_loss.value_network_params.to_module_calls == 1
    assert restored.total_count == 456
    assert restored.total_episodes == 8
    assert restored.logs["loss_value"] == [0.2]


def test_td3_checkpoint_round_trip_restores_functional_params_and_syncs_modules(
    tmp_path, monkeypatch
) -> None:
    import mlflow

    monkeypatch.setattr(mlflow, "active_run", lambda: None)
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: "file://unit-test")

    trainer = TD3Trainer.__new__(TD3Trainer)
    trainer.feature_pipeline_state = None
    trainer.checkpoint_manager = _no_op_manager()
    trainer.actor = _linear(0.3)
    trainer.value_net = _linear(0.4)
    trainer.optimizer_actor = torch.optim.Adam(trainer.actor.parameters(), lr=0.01)
    trainer.optimizer_value = torch.optim.Adam(trainer.value_net.parameters(), lr=0.02)
    trainer.td3_loss = _Td3Loss()
    trainer.env = SimpleNamespace(action_spec=None)
    trainer.config = SimpleNamespace(save_buffer=False)
    trainer.replay_buffer = None
    trainer.total_count = 789
    trainer.total_episodes = 9
    trainer.logs = defaultdict(list, {"loss_value": [0.3], "episode_log_count": [6]})
    trainer.n_obs = 2
    trainer.n_act = 1
    trainer.actor_hidden_dims = [8]
    trainer.value_hidden_dims = [16]
    trainer._replay_buffer_max_step_count = 0

    path = tmp_path / "td3.pt"
    trainer.save_checkpoint(
        str(path), feature_pipeline_state={"feature_z": {"std": 3.0}}
    )

    restored = TD3Trainer.__new__(TD3Trainer)
    restored.feature_pipeline_state = None
    restored.logs = defaultdict(list)
    restored.checkpoint_manager = _no_op_manager()
    restored.actor = _linear(0.0)
    restored.value_net = _linear(0.0)
    restored.optimizer_actor = torch.optim.Adam(restored.actor.parameters(), lr=0.01)
    restored.optimizer_value = torch.optim.Adam(
        restored.value_net.parameters(), lr=0.02
    )
    restored.td3_loss = _Td3Loss()

    restored.load_checkpoint(str(path))

    torch.testing.assert_close(
        restored.td3_loss.actor_network_params.value, torch.tensor([5.5])
    )
    torch.testing.assert_close(
        restored.td3_loss.qvalue_network_params.value, torch.tensor([6.6])
    )
    torch.testing.assert_close(
        restored.td3_loss.target_actor_network_params.value, torch.tensor([7.7])
    )
    torch.testing.assert_close(
        restored.td3_loss.target_qvalue_network_params.value, torch.tensor([8.8])
    )
    assert restored.td3_loss.actor_network_params.to_module_calls == 1
    assert restored.td3_loss.qvalue_network_params.to_module_calls == 1
    assert restored.total_count == 789
    assert restored.total_episodes == 9
    assert restored.logs["loss_value"] == [0.3]


class _FakeBuffer:
    """Replay buffer stub that records dumps/loads directories."""

    _storage = SimpleNamespace(max_size=10)

    def __init__(self) -> None:
        self.loaded_from: str | None = None

    def __len__(self) -> int:
        return 3

    def dumps(self, path) -> None:
        import os

        os.makedirs(path, exist_ok=True)

    def loads(self, path) -> None:
        self.loaded_from = str(path)


def test_replay_buffer_restored_when_resuming_from_other_cwd(
    tmp_path, monkeypatch
) -> None:
    import mlflow

    monkeypatch.setattr(mlflow, "active_run", lambda: None)
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: "file://unit-test")
    save_dir = tmp_path / "a"
    other_dir = tmp_path / "b"
    save_dir.mkdir()
    other_dir.mkdir()

    trainer = DDPGTrainer.__new__(DDPGTrainer)
    trainer.feature_pipeline_state = None
    trainer.checkpoint_manager = CheckpointManager(
        checkpoint_dir=None, checkpoint_prefix=None, interval=0, save_buffer=True
    )
    trainer.actor = _linear(0.1)
    trainer.value_net = _linear(0.2)
    trainer.optimizer_actor = torch.optim.Adam(trainer.actor.parameters(), lr=0.01)
    trainer.optimizer_value = torch.optim.Adam(trainer.value_net.parameters(), lr=0.02)
    trainer.ddpg_loss = _DdpgLoss()
    trainer.env = SimpleNamespace(action_spec=None)
    trainer.config = SimpleNamespace(save_buffer=True)
    trainer.replay_buffer = _FakeBuffer()
    trainer.total_count = 1
    trainer.total_episodes = 1
    trainer.logs = defaultdict(list)
    trainer.n_obs = 2
    trainer.n_act = 1
    trainer.actor_hidden_dims = [8]
    trainer.value_hidden_dims = [16]
    trainer._replay_buffer_max_step_count = 0

    monkeypatch.chdir(save_dir)
    trainer.save_checkpoint("ckpt.pt")  # relative path, as with a relative log_dir

    monkeypatch.chdir(other_dir)
    restored = DDPGTrainer.__new__(DDPGTrainer)
    restored.feature_pipeline_state = None
    restored.logs = defaultdict(list)
    restored.checkpoint_manager = _no_op_manager()
    restored.actor = _linear(0.0)
    restored.value_net = _linear(0.0)
    restored.optimizer_actor = torch.optim.Adam(restored.actor.parameters(), lr=0.01)
    restored.optimizer_value = torch.optim.Adam(
        restored.value_net.parameters(), lr=0.02
    )
    restored.ddpg_loss = _DdpgLoss()
    restored.replay_buffer = _FakeBuffer()

    restored.load_checkpoint(str(save_dir / "ckpt.pt"))

    assert restored.replay_buffer.loaded_from == str(save_dir / "ckpt_buffer")


def _ddpg_with_buffer(save_buffer: bool) -> DDPGTrainer:
    trainer = DDPGTrainer.__new__(DDPGTrainer)
    trainer.feature_pipeline_state = None
    trainer.checkpoint_manager = CheckpointManager(
        checkpoint_dir=None, checkpoint_prefix=None, interval=0, save_buffer=save_buffer
    )
    trainer.actor = _linear(0.1)
    trainer.value_net = _linear(0.2)
    trainer.optimizer_actor = torch.optim.Adam(trainer.actor.parameters(), lr=0.01)
    trainer.optimizer_value = torch.optim.Adam(trainer.value_net.parameters(), lr=0.02)
    trainer.ddpg_loss = _DdpgLoss()
    trainer.env = SimpleNamespace(action_spec=None)
    trainer.config = SimpleNamespace(save_buffer=save_buffer)
    trainer.replay_buffer = _FakeBuffer()
    trainer.total_count = 1
    trainer.total_episodes = 1
    trainer.logs = defaultdict(list)
    trainer.n_obs = 2
    trainer.n_act = 1
    trainer.actor_hidden_dims = [8]
    trainer.value_hidden_dims = [16]
    trainer._replay_buffer_max_step_count = 0
    return trainer


def test_stale_sibling_buffer_is_ignored_when_checkpoint_saved_none(
    tmp_path, monkeypatch
) -> None:
    """#1661: a rerun without save_buffer overwrites the .pt file but leaves the
    earlier run's buffer directory beside it; that buffer must not be loaded."""
    import mlflow

    monkeypatch.setattr(mlflow, "active_run", lambda: None)
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: "file://unit-test")
    path = tmp_path / "ckpt.pt"

    _ddpg_with_buffer(save_buffer=True).save_checkpoint(str(path))
    _ddpg_with_buffer(save_buffer=False).save_checkpoint(str(path))
    assert (tmp_path / "ckpt_buffer").exists()

    restored = _ddpg_with_buffer(save_buffer=False)
    restored.checkpoint_manager = _no_op_manager()
    restored.load_checkpoint(str(path))

    assert restored.replay_buffer.loaded_from is None


def test_load_optimizer_state_keeps_configured_lr_and_weight_decay() -> None:
    """#1881: resume must use the configured lr/weight decay, not the stored ones."""
    from trading_rl.trainers.checkpointing import load_optimizer_state

    old_layer = _linear(0.1)
    old = torch.optim.Adam(old_layer.parameters(), lr=0.05, weight_decay=0.0)
    old_layer(torch.ones(1, 2)).sum().backward()
    old.step()

    new_layer = _linear(0.1)
    new = torch.optim.Adam(new_layer.parameters(), lr=0.001, weight_decay=1e-4)
    load_optimizer_state(new, old.state_dict(), "actor")

    assert new.param_groups[0]["lr"] == 0.001
    assert new.param_groups[0]["weight_decay"] == 1e-4
    # The Adam moments still come from the checkpoint.
    first = next(iter(new.state.values()))
    assert int(first["step"]) == 1


def test_td3_resume_applies_configured_learning_rates(tmp_path, monkeypatch) -> None:
    """#1881: TD3 optimizers keep the config's lr after load_checkpoint."""
    import mlflow

    monkeypatch.setattr(mlflow, "active_run", lambda: None)
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: "file://unit-test")

    def _trainer(actor_lr: float, value_lr: float) -> TD3Trainer:
        trainer = TD3Trainer.__new__(TD3Trainer)
        trainer.feature_pipeline_state = None
        trainer.logs = defaultdict(list)
        trainer.checkpoint_manager = _no_op_manager()
        trainer.actor = _linear(0.3)
        trainer.value_net = _linear(0.4)
        trainer.optimizer_actor = torch.optim.Adam(
            trainer.actor.parameters(), lr=actor_lr
        )
        trainer.optimizer_value = torch.optim.Adam(
            trainer.value_net.parameters(), lr=value_lr
        )
        trainer.td3_loss = _Td3Loss()
        trainer.env = SimpleNamespace(action_spec=None)
        trainer.config = SimpleNamespace(save_buffer=False)
        trainer.replay_buffer = None
        trainer.total_count = 400
        trainer.total_episodes = 1
        trainer.n_obs = 2
        trainer.n_act = 1
        trainer.actor_hidden_dims = [8]
        trainer.value_hidden_dims = [16]
        trainer._replay_buffer_max_step_count = 0
        return trainer

    path = tmp_path / "td3.pt"
    _trainer(0.05, 0.02).save_checkpoint(str(path))

    restored = _trainer(0.001, 0.0001)
    restored.load_checkpoint(str(path))

    assert restored.optimizer_actor.param_groups[0]["lr"] == 0.001
    assert restored.optimizer_value.param_groups[0]["lr"] == 0.0001


def test_checkpoint_stores_feature_columns_and_rejects_reordered_config(
    tmp_path, monkeypatch
) -> None:
    """#1882: a reordered column list of the same length must be refused."""
    import mlflow
    import pytest

    from trading_rl.trainers.checkpointing import (
        _read_checkpoint,
        check_feature_columns_match,
        observed_feature_columns,
    )

    monkeypatch.setattr(mlflow, "active_run", lambda: None)
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: "file://unit-test")

    trained = SimpleNamespace(
        feature_columns=["feature_log_return", "feature_high", "feature_low"],
        include_position_feature=True,
    )
    trainer = TD3Trainer.__new__(TD3Trainer)
    trainer.feature_pipeline_state = None
    trainer.feature_columns = observed_feature_columns(trained)
    trainer.logs = defaultdict(list)
    trainer.checkpoint_manager = _no_op_manager()
    trainer.actor = _linear(0.3)
    trainer.value_net = _linear(0.4)
    trainer.optimizer_actor = torch.optim.Adam(trainer.actor.parameters())
    trainer.optimizer_value = torch.optim.Adam(trainer.value_net.parameters())
    trainer.td3_loss = _Td3Loss()
    trainer.env = SimpleNamespace(action_spec=None)
    trainer.config = SimpleNamespace(save_buffer=False)
    trainer.replay_buffer = None
    trainer.total_count = 1
    trainer.total_episodes = 1
    trainer.n_obs = 4
    trainer.n_act = 1
    trainer.actor_hidden_dims = [8]
    trainer.value_hidden_dims = [16]
    trainer._replay_buffer_max_step_count = 0
    path = tmp_path / "td3.pt"
    trainer.save_checkpoint(str(path))

    stored = _read_checkpoint(path)["feature_columns"]
    assert stored == [
        "feature_log_return",
        "feature_high",
        "feature_low",
        "feature_position",
    ]
    check_feature_columns_match(stored, observed_feature_columns(trained), path)

    reordered = SimpleNamespace(
        feature_columns=["feature_log_return", "feature_low", "feature_high"],
        include_position_feature=True,
    )
    with pytest.raises(ValueError, match="observation columns"):
        check_feature_columns_match(stored, observed_feature_columns(reordered), path)
    # Checkpoints written before the field existed are not refused.
    check_feature_columns_match(None, observed_feature_columns(reordered), path)


def test_gym_trading_env_columns_follow_frame_order() -> None:
    """#1967: gym_trading_env observes the selection in the frame's order."""
    import pytest

    from trading_rl.trainers.checkpointing import (
        FEATURE_COLUMNS_ORDER,
        check_feature_columns_match,
        check_frame_feature_order,
        observed_feature_columns,
    )

    frame = ["close", "feature_lag1", "feature_lag2", "feature_trend", "feature_x"]
    trained = SimpleNamespace(
        backend="gym_trading_env.discrete",
        feature_columns=["feature_trend", "feature_lag2", "feature_lag1"],
    )
    stored = observed_feature_columns(trained, frame)
    assert stored == ["feature_lag1", "feature_lag2", "feature_trend"]
    meta = {"feature_columns": stored, "feature_columns_order": FEATURE_COLUMNS_ORDER}

    # A permuted env.feature_columns leaves the observation unchanged.
    permuted = SimpleNamespace(
        backend="gym_trading_env.discrete",
        feature_columns=["feature_lag1", "feature_trend", "feature_lag2"],
    )
    check_feature_columns_match(
        stored, observed_feature_columns(permuted), "ckpt", ordered=False
    )
    check_frame_feature_order(meta, permuted, frame, "ckpt")

    # A reordered feature file permutes the observation and is refused.
    reordered = ["close", "feature_lag2", "feature_lag1", "feature_trend"]
    with pytest.raises(ValueError, match="observation columns"):
        check_frame_feature_order(meta, permuted, reordered, "ckpt")

    # Older checkpoints stored the configured order: only the set is checked.
    legacy = {"feature_columns": ["feature_trend", "feature_lag2", "feature_lag1"]}
    check_frame_feature_order(legacy, permuted, reordered, "ckpt")
    with pytest.raises(ValueError, match="observation columns"):
        check_frame_feature_order(legacy, permuted, ["feature_lag1"], "ckpt")

    # tradingenv observes the configured order; the frame is irrelevant.
    tradingenv = SimpleNamespace(backend="tradingenv", feature_columns=["b", "a"])
    assert observed_feature_columns(tradingenv, ["a", "b"]) == ["b", "a"]


def test_action_mapping_stored_and_reordered_positions_refused(
    tmp_path, monkeypatch
) -> None:
    """#1972: a reversed env.positions list of the same length is refused."""
    import mlflow
    import pytest

    from trading_rl.trainers.checkpointing import (
        _read_checkpoint,
        action_mapping,
        check_action_mapping_match,
    )

    monkeypatch.setattr(mlflow, "active_run", lambda: None)
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: "file://unit-test")

    trained = SimpleNamespace(
        backend="gym_trading_env.continuous",
        positions=[-1, 0, 1],
        continuous_action_thresholds=[-0.33, 0.33],
    )
    trainer = TD3Trainer.__new__(TD3Trainer)
    trainer.feature_pipeline_state = None
    trainer.feature_columns = None
    trainer.action_mapping = action_mapping(trained)
    trainer.logs = defaultdict(list)
    trainer.checkpoint_manager = _no_op_manager()
    trainer.actor = _linear(0.3)
    trainer.value_net = _linear(0.4)
    trainer.optimizer_actor = torch.optim.Adam(trainer.actor.parameters())
    trainer.optimizer_value = torch.optim.Adam(trainer.value_net.parameters())
    trainer.td3_loss = _Td3Loss()
    trainer.env = SimpleNamespace(action_spec=None)
    trainer.config = SimpleNamespace(save_buffer=False)
    trainer.replay_buffer = None
    trainer.total_count = 1
    trainer.total_episodes = 1
    trainer.n_obs = 4
    trainer.n_act = 1
    trainer.actor_hidden_dims = [8]
    trainer.value_hidden_dims = [16]
    trainer._replay_buffer_max_step_count = 0
    path = tmp_path / "td3.pt"
    trainer.save_checkpoint(str(path))

    stored = _read_checkpoint(path)["action_mapping"]
    assert stored == {"positions": [-1.0, 0.0, 1.0], "thresholds": [-0.33, 0.33]}
    check_action_mapping_match(stored, action_mapping(trained), path)

    reversed_positions = SimpleNamespace(**{**vars(trained), "positions": [1, 0, -1]})
    with pytest.raises(ValueError, match="action mapping"):
        check_action_mapping_match(stored, action_mapping(reversed_positions), path)
    moved = SimpleNamespace(**{**vars(trained), "continuous_action_thresholds": [0, 1]})
    with pytest.raises(ValueError, match="action mapping"):
        check_action_mapping_match(stored, action_mapping(moved), path)
    # Older checkpoints and backends without a positions mapping pass.
    check_action_mapping_match(None, action_mapping(reversed_positions), path)
    assert action_mapping(SimpleNamespace(backend="tradingenv")) is None


def test_schedule_state_omits_checkpoint_step_when_periodic_saving_is_off() -> None:
    """#1966: a run with checkpoint_interval=0 must not anchor a later cadence at 0."""
    off = TD3Trainer.__new__(TD3Trainer)
    off.checkpoint_manager = CheckpointManager(None, None, interval=0)
    assert "checkpoint" not in off._schedule_state()

    on = TD3Trainer.__new__(TD3Trainer)
    on.checkpoint_manager = CheckpointManager(None, None, interval=100)
    on.checkpoint_manager._last_checkpoint_step = 300
    assert on._schedule_state()["checkpoint"] == 300


def test_legacy_checkpoint_recovers_critic_updates_from_logs(tmp_path) -> None:
    """#1968: files without critic_updates must not restart the policy_delay phase."""
    base = {
        "algorithm": "td3",
        "actor_params_state": {},
        "value_params_state": {},
        "logs": {"loss_value": [0.1] * 5, "loss_actor": [0.2] * 2},
    }
    manager = _no_op_manager()

    legacy = tmp_path / "legacy.pt"
    torch.save(base, legacy)
    assert manager.load(str(legacy)).critic_updates == 5

    with_steps = tmp_path / "steps.pt"
    torch.save(
        {**base, "logs": {"loss_value": [0.1] * 3, "loss_value_step": [50, 51, 52]}},
        with_steps,
    )
    assert manager.load(str(with_steps)).critic_updates == 3

    stored = tmp_path / "stored.pt"
    torch.save({**base, "critic_updates": 7}, stored)
    assert manager.load(str(stored)).critic_updates == 7

    empty = tmp_path / "empty.pt"
    torch.save({**base, "logs": {}}, empty)
    assert manager.load(str(empty)).critic_updates == 0


def test_restore_backfills_loss_steps_of_pre_1104_checkpoints() -> None:
    """#1970: resumed losses keep their steps instead of falling back to positions."""
    from trading_rl.plotting import loss_frame

    trainer = TD3Trainer.__new__(TD3Trainer)
    trainer._use_replay_buffer = True
    trainer.policy_delay = 2
    trainer.logs = defaultdict(list, {"loss_value": [0.1] * 6, "loss_actor": [0.2] * 3})
    trainer._backfill_loss_steps(last_optimization_step=55)
    assert trainer.logs["loss_value_step"] == [50, 51, 52, 53, 54, 55]
    assert trainer.logs["loss_actor_step"] == [51, 53, 55]

    # Post-resume updates append real steps; the plot uses steps throughout.
    trainer.logs["loss_value"].append(0.1)
    trainer.logs["loss_value_step"].append(56)
    frame = loss_frame(trainer.logs)
    assert frame[frame["Loss Type"] == "Value Loss"]["step"].tolist()[-2:] == [55, 56]
    assert frame[frame["Loss Type"] == "Actor Loss"]["step"].tolist() == [51, 53, 55]

    # Files that already have the lists, and on-policy trainers, are untouched.
    modern = TD3Trainer.__new__(TD3Trainer)
    modern._use_replay_buffer = True
    modern.logs = defaultdict(list, {"loss_value": [0.1], "loss_value_step": [9]})
    modern._backfill_loss_steps(last_optimization_step=100)
    assert modern.logs["loss_value_step"] == [9]
    ppo = PPOTrainer.__new__(PPOTrainer)
    ppo._use_replay_buffer = False
    ppo.logs = defaultdict(list, {"loss_value": [0.1]})
    ppo._backfill_loss_steps(last_optimization_step=100)
    assert "loss_value_step" not in ppo.logs
