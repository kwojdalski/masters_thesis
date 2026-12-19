"""Tests for the LINEAR ridge-regression baseline (issue #861)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from tensordict import TensorDict

from trading_rl.config import ExperimentConfig, LinearConfig
from trading_rl.evaluation.policy_loader import PolicyLoader
from trading_rl.trainers.linear_trainer import (
    LinearSignPolicy,
    LinearTrainer,
    build_linear_actor,
    fit_ridge,
    horizon_pairs,
    n_runtime_features,
)
from trading_rl.trainers.registry import TrainerRegistry


def test_ridge_recovers_known_weights() -> None:
    rng = np.random.default_rng(0)
    true_w = np.array([2.0, -1.0, 0.5])
    X = rng.normal(3.0, 2.0, size=(20_000, 3))
    Z = (X - X.mean(0)) / X.std(0)
    y = Z @ true_w + 0.7 + rng.normal(0, 0.1, size=len(X))
    fit = fit_ridge(X, y, alpha=1e-6)
    np.testing.assert_allclose(fit.weight, true_w, atol=0.01)
    assert fit.bias == pytest.approx(0.7, abs=0.01)
    np.testing.assert_allclose(fit.mean, X.mean(0))


def test_ridge_alpha_shrinks_weights_and_constant_feature_is_safe() -> None:
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(size=500), np.full(500, 4.0)])
    y = X[:, 0] + rng.normal(0, 0.1, 500)
    small = fit_ridge(X, y, 0.0)
    big = fit_ridge(X, y, 1e6)
    assert abs(big.weight[0]) < abs(small.weight[0])
    assert np.isfinite(small.weight).all() and small.weight[1] == pytest.approx(0.0)


def test_sign_actor_outputs_and_ignores_position_feature() -> None:
    actor = build_linear_actor(n_features=2, n_obs=3, n_act=1)
    actor.module.set_parameters([1.0, -1.0], 0.0, [0.0, 0.0], [1.0, 1.0])
    obs = torch.tensor([[2.0, 1.0, 0.9], [1.0, 2.0, -0.9], [1.0, 1.0, 0.5]])
    out = actor(TensorDict({"observation": obs}, batch_size=[3]))["action"]
    assert out.shape == (3, 1)
    assert out.squeeze(-1).tolist() == [1.0, -1.0, 0.0]
    # Changing only the trailing position feature never changes the action.
    obs2 = obs.clone()
    obs2[:, -1] = -5.0
    out2 = actor(TensorDict({"observation": obs2}, batch_size=[3]))["action"]
    assert torch.equal(out, out2)


def test_sign_actor_standardises_with_fitted_stats() -> None:
    policy = LinearSignPolicy(1, 1, 1)
    policy.set_parameters([1.0], 0.0, [10.0], [2.0])
    assert policy(torch.tensor([[11.0]]))[0].item() == 1.0
    assert policy(torch.tensor([[9.0]]))[0].item() == -1.0


def test_horizon_pairs_alignment_and_boundary() -> None:
    obs = np.arange(5, dtype=np.float32).reshape(5, 1)
    log_nlv = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0])
    x, y = horizon_pairs(obs, log_nlv, 1)
    assert y.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    x, y = horizon_pairs(obs, log_nlv, 3)
    # Rows whose 3-step window would leave the episode are dropped.
    assert x[:, 0].tolist() == [0.0, 1.0, 2.0]
    assert y.tolist() == [6.0, 9.0, 12.0]
    x, y = horizon_pairs(obs, log_nlv, 9)
    assert len(x) == 0 and len(y) == 0


def test_horizon_pairs_drops_non_finite_targets() -> None:
    obs = np.zeros((3, 1), dtype=np.float32)
    log_nlv = np.array([0.0, 1.0, np.nan, np.nan])
    _, y = horizon_pairs(obs, log_nlv, 1)
    assert y.tolist() == [1.0]


def test_checkpoint_round_trip_through_policy_loader(tmp_path: Path) -> None:
    trainer = LinearTrainer.__new__(LinearTrainer)
    trainer.actor = build_linear_actor(3, 4, 1)
    trainer.actor.module.set_parameters(
        [0.5, -2.0, 1.0], 0.1, [1.0, 2.0, 3.0], [1.5, 0.5, 2.0]
    )
    trainer.n_obs, trainer.n_act = 4, 1
    trainer.total_count, trainer.total_episodes = 100, 2
    trainer.horizon, trainer.ridge_alpha = 5, 2.5
    trainer._fitted = True
    trainer.feature_pipeline_state = None
    path = str(tmp_path / "linear.pt")
    pipeline_state = {"f": {"mean": 1.0, "std": 2.0}}
    trainer.save_checkpoint(path, feature_pipeline_state=pipeline_state)

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert ckpt["algorithm"] == "LINEAR"
    assert ckpt["horizon"] == 5 and ckpt["ridge_alpha"] == 2.5
    assert ckpt["n_obs"] == 4 and ckpt["n_act"] == 1
    assert ckpt["feature_pipeline_state"] == pipeline_state

    loaded = PolicyLoader.from_checkpoint(path)
    obs = torch.randn(16, 4)
    td = lambda: TensorDict({"observation": obs.clone()}, batch_size=[16])  # noqa: E731
    assert torch.equal(trainer.actor(td())["action"], loaded(td())["action"])

    restored = LinearTrainer.__new__(LinearTrainer)
    restored.actor = build_linear_actor(3, 4, 1)
    restored.load_checkpoint(path)
    assert torch.equal(restored.actor(td())["action"], loaded(td())["action"])
    assert restored.horizon == 5 and restored.feature_pipeline_state == pipeline_state


def test_registry_and_config_wiring() -> None:
    assert TrainerRegistry.get("linear", is_continuous=True) is LinearTrainer
    assert TrainerRegistry.get("LINEAR") is LinearTrainer
    assert "LINEAR" in TrainerRegistry.list_algorithms()
    cfg = ExperimentConfig.from_dict(
        {
            "env": {"backend": "tradingenv"},
            "training": {
                "algorithm": "LINEAR",
                "linear": {"ridge_alpha": 3.0, "horizon": 4},
            },
        }
    )
    assert cfg.training.linear == LinearConfig(ridge_alpha=3.0, horizon=4)
    assert LinearConfig().ridge_alpha == 1.0 and LinearConfig().horizon == 1
    for bad in ({"ridge_alpha": -1.0}, {"horizon": 0}):
        with pytest.raises(ValueError, match="linear"):
            ExperimentConfig.from_dict(
                {
                    "env": {"backend": "tradingenv"},
                    "training": {"algorithm": "LINEAR", "linear": bad},
                }
            )


@pytest.mark.parametrize(
    "backend", ["gym_trading_env.discrete", "gym_trading_env.continuous"]
)
def test_linear_rejects_non_tradingenv_backend_1748(backend: str) -> None:
    with pytest.raises(ValueError, match="LINEAR requires env"):
        ExperimentConfig.from_dict(
            {"env": {"backend": backend}, "training": {"algorithm": "LINEAR"}}
        )


def test_backend_policy_restricts_linear_to_tradingenv_1748() -> None:
    from trading_rl.envs.builder import BackendResolutionPolicy

    policy = BackendResolutionPolicy()
    assert policy.allowed_backends["LINEAR"] == frozenset({"tradingenv"})
    assert policy.algorithm_defaults["LINEAR"] == "tradingenv"


def test_n_runtime_features() -> None:
    cfg = ExperimentConfig.from_dict({"env": {"include_position_feature": True}})
    assert n_runtime_features(cfg.env) == 1
    cfg = ExperimentConfig.from_dict({"env": {"feature_columns": ["feature_a"]}})
    assert n_runtime_features(cfg.env) == 0
    cfg = ExperimentConfig.from_dict(
        {"env": {"feature_columns": ["feature_a", "feature_position"]}}
    )
    assert n_runtime_features(cfg.env) == 1


# -- end to end on a tiny synthetic frame ------------------------------------


def _make_config(tmp_path: Path, horizon: int = 1) -> ExperimentConfig:
    periods = 120
    idx = pd.date_range("2024-01-01", periods=periods, freq="h")
    rng = np.random.default_rng(3)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.003, periods)))
    close_s = pd.Series(close, index=idx)
    data_path = tmp_path / "data.parquet"
    pd.DataFrame(
        {
            "open": close_s - 0.1,
            "high": close_s + 0.2,
            "low": close_s - 0.2,
            "close": close_s,
            "volume": 1000.0,
        }
    ).to_parquet(data_path)
    feature_config = tmp_path / "features.yaml"
    feature_config.write_text(
        "features:\n"
        '  - name: "lag1"\n'
        '    feature_type: "return_lag"\n'
        "    normalize: true\n"
        "    params:\n"
        '      column: "close"\n'
        "      lag: 1\n"
        '  - name: "trend"\n'
        '    feature_type: "trend"\n'
        "    normalize: false\n",
        encoding="utf-8",
    )
    return ExperimentConfig.from_dict(
        {
            "experiment_name": "linear_smoke",
            "data": {
                "data_path": str(data_path),
                "train_size": 80,
                "validation_size": 20,
                "download_data": False,
                "feature_config": str(feature_config),
                "warmup_rows": 0,
            },
            "env": {
                "backend": "tradingenv",
                "price_column": "close",
                "feature_columns": ["feature_lag1", "feature_trend"],
                "include_position_feature": True,
                "trading_fees": 0.0,
            },
            "training": {
                "algorithm": "LINEAR",
                "max_steps": 150,
                "frames_per_batch": 10,
                "skip_guardrail_prompts": True,
                "linear": {"horizon": horizon, "ridge_alpha": 1.0},
            },
            "evaluation": {"eval_steps": 10},
            "logging": {
                "log_dir": str(tmp_path / "logs"),
                "log_level": "WARNING",
                "save_plots": False,
            },
            "tracking": {"tracking_uri": f"file://{tmp_path / 'mlruns'}"},
        }
    )


@pytest.mark.smoke
@pytest.mark.parametrize("horizon", [1, 3])
def test_end_to_end_fit_save_load_and_target_matches_price(
    tmp_path: Path, horizon: int
) -> None:
    from trading_rl.train_trading_agent import build_training_context

    config = _make_config(tmp_path, horizon)
    ctx = build_training_context(config=config, create_mlflow_callback=False)
    trainer = ctx["trainer"]
    assert isinstance(trainer, LinearTrainer)
    assert trainer.actor.module.n_features == 2  # position feature excluded
    assert ctx["n_obs"] == 3

    X, y = trainer.collect_dataset(horizon)
    assert X.shape[1] == 2 and len(X) == len(y) > 0
    assert np.isfinite(y).all()
    # Target equals the instrument's forward log return at the matching row:
    # recover it from the (undistorted) close prices of the training frame.
    train_df = ctx["train_df"]
    log_close = np.log(train_df["close"].to_numpy())
    candidates = log_close[horizon:] - log_close[:-horizon]
    assert any(np.isclose(y[0], c, atol=1e-6) for c in candidates)

    logs = trainer.train()
    assert trainer.fit.n_samples > 0
    # Recorded like TrainingLoop does for the RL trainers (#1642).
    assert len(logs["training_duration_s"]) == 1
    assert logs["training_duration_s"][0] > 0
    # Resume contract: a finished run trains nothing and keeps its counters.
    done_count, done_eps = trainer.total_count, trainer.total_episodes
    n_fit = trainer.fit.n_samples
    trainer.train()
    assert (trainer.total_count, trainer.total_episodes) == (done_count, done_eps)
    assert trainer.fit.n_samples == n_fit
    assert len(trainer.logs["training_duration_s"]) == 1
    # A rollout is cut short by the wall-clock budget instead of ignoring it.
    trainer.config.max_train_seconds = 0
    with pytest.raises(RuntimeError, match=r"no .*pairs"):
        trainer.collect_dataset(horizon)
    assert trainer.logs["early_stop_reason"][-1].startswith("timeout:")
    trainer.config.max_train_seconds = None
    path = str(tmp_path / "ckpt.pt")
    trainer.save_checkpoint(path)
    loaded = PolicyLoader.from_checkpoint(path)
    obs = torch.tensor(X[:20], dtype=torch.float32)
    obs = torch.cat([obs, torch.zeros(20, 1)], dim=-1)
    a = trainer.actor(TensorDict({"observation": obs}, batch_size=[20]))["action"]
    b = loaded(TensorDict({"observation": obs.clone()}, batch_size=[20]))["action"]
    assert torch.equal(a, b)
    assert set(a.unique().tolist()) <= {-1.0, 0.0, 1.0}


def test_rollout_pairs_observation_with_the_move_it_would_capture() -> None:
    """Row k pairs obs at price[k] with log(price[k+1] / price[k]), exactly."""
    from types import SimpleNamespace

    from tests.test_nlv_calculation import PRICES, _make_df, _make_env

    env = _make_env(_make_df(PRICES))
    trainer = LinearTrainer.__new__(LinearTrainer)
    trainer.env = env
    trainer.config = SimpleNamespace(max_steps=len(PRICES) - 1, linear=LinearConfig())
    trainer.actor = build_linear_actor(1, 1, 1)
    trainer.total_count = trainer.total_episodes = 0

    X, y = trainer.collect_dataset(1)
    n = len(y)
    assert n >= 3
    # Feature of row k is k / 100 (see _make_df); target is the next price move.
    np.testing.assert_allclose(X[:, 0], np.arange(n) / 100.0, atol=1e-6)
    expected = np.log(np.array(PRICES[1 : n + 1]) / np.array(PRICES[:n]))
    np.testing.assert_allclose(y, expected, atol=1e-6)


@pytest.mark.smoke
def test_streaming_env_pairs_never_cross_episodes_or_symbols(tmp_path: Path) -> None:
    """Two symbols at very different price levels: a cross-episode pairing would
    show up as a log return near log(5) in the target."""
    from types import SimpleNamespace

    from torchrl.envs import GymWrapper

    from trading_rl.data_loading import save_symbol_memmap
    from trading_rl.envs.tradingenvxy_wrapper import StreamingTradingEnvXY

    paths = []
    for i, level in enumerate((100.0, 500.0)):
        rng = np.random.default_rng(i)
        close = level * np.exp(np.cumsum(rng.normal(0, 0.002, 400)))
        df = pd.DataFrame(
            {"close": close, "feature_price": close},
            index=pd.date_range("2024-01-01", periods=400, freq="s"),
        )
        paths.append(save_symbol_memmap(df, tmp_path, str(i), symbol=f"S{i}"))

    base = StreamingTradingEnvXY(
        memmap_paths=paths,
        episode_length=50,
        feature_columns=["feature_price"],
        price_column="close",
        reward_type="differential_sharpe",
        runtime_feature_columns=["feature_position"],
        seed=0,
    )
    env = GymWrapper(base)
    trainer = LinearTrainer.__new__(LinearTrainer)
    trainer.env = env
    trainer.config = SimpleNamespace(max_steps=400, linear=LinearConfig())
    trainer.actor = build_linear_actor(1, 2, 1)
    trainer.total_count = trainer.total_episodes = 0

    X, y = trainer.collect_dataset(1)
    assert trainer.total_episodes >= 6
    assert np.abs(y).max() < 0.1  # no jump between the 100 and 500 price levels
    # Within an episode, the target is the log move to the next row's feature.
    nxt = np.log(X[1:, 0] / X[:-1, 0])
    matches = np.isclose(y[:-1], nxt, atol=1e-4)
    assert (~matches).sum() <= trainer.total_episodes


def test_save_refuses_unfitted_and_stores_mlflow_keys(tmp_path: Path) -> None:
    from types import SimpleNamespace

    trainer = LinearTrainer.__new__(LinearTrainer)
    trainer.actor = build_linear_actor(2, 3, 1)
    trainer.n_obs, trainer.n_act = 3, 1
    trainer.total_count = trainer.total_episodes = 0
    trainer.feature_pipeline_state = None
    trainer.config = SimpleNamespace(linear=SimpleNamespace(horizon=1, ridge_alpha=1.0))
    with pytest.raises(RuntimeError, match="never fitted"):
        trainer.save_checkpoint(str(tmp_path / "a.pt"))
    trainer._fitted = True
    meta = {"run_id": "r1", "experiment_name": "exp", "tracking_uri": "u"}
    trainer.save_checkpoint(str(tmp_path / "b.pt"), mlflow_meta=meta)
    ckpt = torch.load(tmp_path / "b.pt", weights_only=True)
    assert ckpt["mlflow_run_id"] == "r1"
    assert ckpt["mlflow_experiment_name"] == "exp"


def test_actor_exposes_differentiable_score_as_loc() -> None:
    actor = build_linear_actor(2, 3, 1)
    actor.module.set_parameters([1.0, -2.0], 0.0, [0.0, 0.0], [1.0, 1.0])
    obs = torch.tensor([[1.0, 1.0, 0.0]], requires_grad=True)
    out = actor(TensorDict({"observation": obs}, batch_size=[1]))
    out["loc"].sum().backward()
    assert torch.allclose(obs.grad, torch.tensor([[1.0, -2.0, 0.0]]))
