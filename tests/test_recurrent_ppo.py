"""Recurrent PPO must act, learn and be evaluated with the same memory (#444)."""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
from tensordict import TensorDict
from torchrl.data import Bounded
from torchrl.envs.utils import ExplorationType, set_exploration_type

from trading_rl import train_trading_agent as agent
from trading_rl.config import ExperimentConfig
from trading_rl.evaluation.policy_loader import PolicyLoader
from trading_rl.models import create_recurrent_ppo_actor
from trading_rl.pipeline.evaluation import build_evaluation_context_for_split


def _config(root: Path, algorithm: str = "RECURRENT_PPO", **training):
    rng = np.random.default_rng(0)
    close = 100 * np.exp(rng.normal(0, 0.01, 400).cumsum())
    frame = pd.DataFrame(
        dict.fromkeys(("open", "high", "low", "close"), close) | {"volume": 1.0},
        index=pd.date_range("2024-01-01", periods=400, freq="h"),
    )
    frame.to_parquet(root / "d.parquet")
    (root / "f.yaml").write_text(
        "features:\n"
        "  - {name: x, feature_type: return_lag, params: {column: close, lag: 1}}\n"
    )
    return ExperimentConfig.from_dict(
        {
            "experiment_name": "recurrent",
            "seed": 1,
            "data": {
                "data_path": str(root / "d.parquet"),
                "train_size": 90,  # several episodes per rollout
                "validation_size": 100,
                "feature_config": str(root / "f.yaml"),
                "feature_cache_dir": None,
                "warmup_rows": 0,
            },
            "env": {
                "backend": "tradingenv",
                "price_column": "close",
                "feature_columns": ["feature_x"],
            },
            "network": {
                "actor_hidden_dims": [16],
                "value_hidden_dims": [16],
                "gru_num_layers": 2,
            },
            "training": {
                "algorithm": algorithm,
                "max_steps": 600,
                "frames_per_batch": 200,
                "init_rand_steps": 100,
                "sample_size": 32,
                "optim_steps_per_batch": 1,
                "eval_interval": 0,
                "skip_guardrails": True,
                "ipc_enabled": False,
                **training,
            },
            "evaluation": {"eval_steps": 50, "skip_final_eval": True},
            "logging": {"log_dir": str(root / "runs"), "save_plots": False},
            "tracking": {"tracking_uri": f"sqlite:///{root / 'mlflow.db'}"},
        }
    )


def test_update_reproduces_the_distribution_the_policy_acted_with(tmp_path) -> None:
    """With unchanged weights the PPO ratio is 1, also across episode starts."""
    context = agent.build_training_context(
        _config(tmp_path), create_mlflow_callback=False
    )
    trainer = context["trainer"]
    with torch.no_grad():  # enlarge the head so that memory changes the output
        trainer.actor.module[0].head.weight.mul_(300)
    # TorchRL names this key after a process-wide flag that other trainers set.
    log_prob_key = trainer.ppo_loss.tensor_keys.sample_log_prob
    batches = iter(trainer.collector)

    for _ in range(2):  # the second rollout starts in the middle of an episode
        batch = next(batches).clone()
        with torch.no_grad():
            replayed = trainer.actor.get_dist(batch.clone()).log_prob(batch["action"])
        assert batch["is_init"][1:].any()
        torch.testing.assert_close(
            replayed.reshape(-1),
            batch[log_prob_key].reshape(-1),
            atol=1e-4,
            rtol=0,
        )


def test_policy_depends_on_earlier_observations() -> None:
    torch.manual_seed(0)
    spec = Bounded(low=-1.0, high=1.0, shape=(1,))
    actor = create_recurrent_ppo_actor(1, 1, [8], spec)

    def _loc(observations: list[float]) -> torch.Tensor:
        state, start = torch.zeros(1, 8), True
        for value in observations:
            td = TensorDict(
                {
                    "observation": torch.tensor([value]),
                    "recurrent_state": state,
                    "is_init": torch.tensor([start]),
                }
            )
            out = actor(td)
            state, start = out["next", "recurrent_state"], False
        return out["loc"]

    assert not torch.equal(_loc([5.0, 0.0]), _loc([-5.0, 0.0]))


def test_trains_resumes_and_loads_for_evaluation(tmp_path) -> None:
    result = agent.run_single_experiment(_config(tmp_path, checkpoint_interval=400))
    trainer = result["trainer"]
    assert trainer.total_count == 600
    assert np.isfinite(trainer.logs["loss_value"]).all()

    mlflow.end_run()

    (path,) = (tmp_path / "runs").glob("*_step_400.pt")
    config = _config(tmp_path, checkpoint_interval=400)
    resumed = agent.run_single_experiment(
        config, checkpoint_path=str(path), additional_steps=400
    )
    assert resumed["trainer"].total_count == 800


@pytest.mark.parametrize("algorithm", ["RECURRENT_PPO", "SAC", "PPO", "TD3"])
def test_loaded_policy_acts_like_the_trained_one(tmp_path, algorithm: str) -> None:
    config = _config(tmp_path, algorithm)
    context = agent.build_training_context(config, create_mlflow_callback=False)
    trainer = context["trainer"]
    trainer.train()
    path = tmp_path / "policy.pt"
    trainer.save_checkpoint(str(path))
    loaded = PolicyLoader.from_checkpoint(str(path))

    def _actions(policy) -> torch.Tensor:
        split = build_evaluation_context_for_split(
            split="val", df=context["val_df"], config=config
        )
        with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
            return split.env.rollout(40, policy)["action"]

    torch.testing.assert_close(_actions(loaded), _actions(trainer.actor))


def test_learns_a_task_that_needs_memory() -> None:
    """The cue is shown only at the first step and has to be repeated at the last."""
    torch.manual_seed(0)
    length, n = 5, 64
    actor = create_recurrent_ppo_actor(1, 1, [16], Bounded(-1.0, 1.0, shape=(1,)))
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-2)
    for _ in range(150):
        cue = torch.randint(0, 2, (n,)) * 2.0 - 1.0
        obs = torch.zeros(n, length, 1)
        obs[:, 0, 0] = cue
        is_init = torch.zeros(n, length, 1, dtype=torch.bool)
        is_init[:, 0] = True
        rollout = TensorDict(
            {
                "observation": obs.reshape(-1, 1),
                "recurrent_state": torch.zeros(n * length, 1, 16),
                "is_init": is_init.reshape(-1, 1),
            },
            batch_size=[n * length],
        )
        final = actor.get_dist(rollout).deterministic_sample.reshape(n, length)[:, -1]
        loss = ((final - 0.8 * cue) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss < 0.05  # without memory the best possible loss is 0.64


def test_stale_policy_monitor_skips_recurrent_actor():
    """#1248: the GRU actor lists only "observation" in in_keys, so the monitor
    must detect it another way rather than score it from a zero state."""
    from types import SimpleNamespace

    from trading_rl.trainers.base import BaseTrainer

    actor = create_recurrent_ppo_actor(4, 1, [8], Bounded(-1.0, 1.0, shape=(1,)))
    trainer = SimpleNamespace(actor=actor)
    assert BaseTrainer._deterministic_policy_actions(trainer, torch.randn(5, 4)) is None
