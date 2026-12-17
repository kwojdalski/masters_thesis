from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from tensordict import TensorDict

from trading_rl.config import EvaluationRunParams
from trading_rl.constants import RewardType
from trading_rl.evaluation.returns import ReturnKind, ReturnSeries
from trading_rl.trainers.base import _run_evaluation
from trading_rl.trainers.ddpg import DDPGTrainer
from trading_rl.trainers.ppo import PPOTrainer
from trading_rl.trainers.td3 import TD3Trainer


class _EvalConfig:
    eval_steps = 2

    def __init__(self, resolved_steps: int = 3) -> None:
        # periodic_eval_steps is what the in-training _evaluate() must read;
        # resolve_eval_steps/requested_lengths stay so the tests can assert the
        # periodic path never consults eval_fraction (#515).
        self.periodic_eval_steps = resolved_steps
        self.resolved_steps = resolved_steps
        self.requested_lengths: list[int] = []

    def resolve_eval_steps(self, data_len: int) -> int:
        self.requested_lengths.append(data_len)
        return self.resolved_steps


class _RolloutEnv:
    def __init__(self, rewards: list[float], step_counts: list[int]) -> None:
        self.rewards = rewards
        self.step_counts = step_counts
        self.calls: list[tuple[int, Any]] = []

    def rollout(self, n_eval: int, actor: Any) -> TensorDict:
        self.calls.append((n_eval, actor))
        n = len(self.rewards)
        return TensorDict(
            {
                "next": TensorDict(
                    {
                        "step_count": torch.tensor(self.step_counts, dtype=torch.int64),
                        "reward": torch.tensor(self.rewards, dtype=torch.float32),
                    },
                    batch_size=[n],
                ),
            },
            batch_size=[n],
        )


def _minimal_experiment_config() -> SimpleNamespace:
    return SimpleNamespace(
        env=SimpleNamespace(
            reward_type=RewardType.LOG_RETURN,
            backend="tradingenv",
            price_column="close",
            name="eval-env",
            positions=[-1, 0, 1],
            mode="mft",
            trading_fees=0.0,
            borrow_interest_rate=0.0,
            initial_portfolio_value=1234.0,
        ),
        training=SimpleNamespace(
            max_plot_points=7,
            show_allocation_ma=False,
            allocation_ma_window=4,
        ),
        evaluation=SimpleNamespace(
            eval_plots=("rewards", "positions", "portfolio_value")
        ),
        benchmarks=None,
        data=SimpleNamespace(data_paths=["AAA/a.csv", "BBB/b.csv"]),
    )


def test_evaluation_run_params_from_config_extracts_narrow_fields() -> None:
    """EvaluationRunParams.from_config must extract exactly the fields
    _run_evaluation needs from an ExperimentConfig, matching the DI pattern
    already used by LoggingParams/MLflowCallbackParams/TrainerConstructionParams."""
    params = EvaluationRunParams.from_config(_minimal_experiment_config())

    assert params.reward_type == RewardType.LOG_RETURN
    assert params.backend == "tradingenv"
    assert params.price_column == "close"
    assert params.max_plot_points == 7
    assert params.show_allocation_ma is False
    assert params.allocation_ma_window == 4
    assert params.eval_plots == ("rewards", "positions", "portfolio_value")
    assert params.n_total_symbols == 2
    assert params.env_name == "eval-env"
    assert params.positions == [-1, 0, 1]
    assert params.initial_portfolio_value == pytest.approx(1234.0)


def test_evaluation_run_params_price_column_falls_back_to_close() -> None:
    config = _minimal_experiment_config()
    config.env.price_column = None

    params = EvaluationRunParams.from_config(config)

    assert params.price_column == "close"


def test_run_evaluation_returns_expected_plots_and_records_result(monkeypatch) -> None:
    calls: dict[str, Any] = {}

    class FakeEvaluator:
        def __init__(self, env_factory, policy, config):
            calls["env_factory_env"] = env_factory(None, None)
            calls["policy"] = policy
            calls["config"] = config

        def _equity_value_source(self):
            return "fake-source"

        def evaluate_split(self, split, df, env):
            calls["evaluate_split"] = (split, df, env)
            return SimpleNamespace(
                plots={"reward_plot": "reward-plot", "action_plot": "action-plot"},
                final_reward=1.25,
                last_positions=[-1.0, 0.0, 1.0],
                simple_returns=np.array([0.01, -0.02]),
                return_series=ReturnSeries(np.array([0.01, -0.02]), ReturnKind.SIMPLE),
            )

    def fake_equity_curve_plot(*args, **kwargs):
        calls["equity_kwargs"] = kwargs
        return "equity-plot"

    def fake_merged_plot(reward_plot, action_plot, equity_plot):
        calls["merged_args"] = (reward_plot, action_plot, equity_plot)
        return "merged-plot"

    import trading_rl.evaluation.evaluator as evaluator_module
    import trading_rl.utils as utils_module

    monkeypatch.setattr(evaluator_module, "StrategyEvaluator", FakeEvaluator)
    monkeypatch.setattr(
        utils_module, "create_equity_curve_plot", fake_equity_curve_plot
    )
    monkeypatch.setattr(utils_module, "create_merged_comparison_plot", fake_merged_plot)

    trainer = SimpleNamespace(
        actor="actor",
        env="train-env",
        total_count=11,
        total_episodes=3,
    )
    df = pd.DataFrame({"close": [100.0, 101.0, 102.0, 103.0, 104.0]})

    result = _run_evaluation(
        trainer,
        df,
        max_steps=4,
        config=_minimal_experiment_config(),
        algorithm="PPO",
        eval_env="dedicated-eval-env",
    )

    assert tuple(result) == (
        "reward-plot",
        "action-plot",
        None,
        pytest.approx(1.25),
        [-1.0, 0.0, 1.0],
        "equity-plot",
        "merged-plot",
    )
    assert result.result.final_reward == pytest.approx(1.25)
    assert calls["env_factory_env"] == "dedicated-eval-env"
    assert calls["policy"] == "actor"
    assert calls["evaluate_split"] == ("eval", df, "dedicated-eval-env")
    assert calls["equity_kwargs"]["max_plot_points"] == 7
    assert calls["equity_kwargs"]["initial_portfolio_value"] == pytest.approx(1234.0)
    assert calls["equity_kwargs"]["value_source"] == "fake-source"
    assert calls["equity_kwargs"]["training_steps"] == 11
    assert calls["equity_kwargs"]["training_episodes"] == 3
    assert calls["equity_kwargs"]["n_total_symbols"] == 2
    assert calls["merged_args"] == ("reward-plot", "action-plot", "equity-plot")


@pytest.mark.parametrize(
    ("backend", "expected"),
    [("gym_trading_env.discrete", True), ("tradingenv", False)],
)
def test_run_evaluation_equity_plot_holds_static_short_on_gym_trading_env(
    monkeypatch, backend: str, expected: bool
) -> None:
    """#1878: the training-time equity plot drew Short-and-Hold at constant
    exposure on gym_trading_env, unlike the benchmark table (#1850)."""
    calls: dict[str, Any] = {}

    class FakeEvaluator:
        def __init__(self, env_factory, policy, config):
            pass

        def evaluate_split(self, split, df, env):
            return SimpleNamespace(
                plots={},
                final_reward=0.0,
                last_positions=[0.0],
                simple_returns=np.array([0.01, -0.02]),
                return_series=ReturnSeries(np.array([0.01, -0.02]), ReturnKind.SIMPLE),
            )

    def fake_equity_curve_plot(*args, **kwargs):
        calls["equity_kwargs"] = kwargs
        return "equity-plot"

    import trading_rl.evaluation.evaluator as evaluator_module
    import trading_rl.utils as utils_module

    monkeypatch.setattr(evaluator_module, "StrategyEvaluator", FakeEvaluator)
    monkeypatch.setattr(
        utils_module, "create_equity_curve_plot", fake_equity_curve_plot
    )
    config = _minimal_experiment_config()
    config.env.backend = backend
    trainer = SimpleNamespace(actor="actor", env="env", total_count=0, total_episodes=0)
    df = pd.DataFrame({"close": [100.0, 101.0, 102.0, 103.0, 104.0]})

    _run_evaluation(
        trainer, df, max_steps=4, config=config, algorithm="PPO", eval_env="env"
    )

    assert calls["equity_kwargs"]["static_short"] is expected


def test_run_evaluation_skips_equity_plot_without_strategy_series(
    monkeypatch,
) -> None:
    """An empty strategy series must not yield a benchmarks-only figure (#1618)."""
    equity_calls: list[dict[str, Any]] = []

    class FakeEvaluator:
        def __init__(self, env_factory, policy, config):
            pass

        def evaluate_split(self, split, df, env):
            # Mirrors evaluate_split when the broker NLV path is unusable.
            return SimpleNamespace(
                plots={"reward_plot": "reward-plot", "action_plot": "action-plot"},
                final_reward=0.0,
                last_positions=[],
                simple_returns=np.array([]),
                return_series=None,
            )

    import trading_rl.evaluation.evaluator as evaluator_module
    import trading_rl.utils as utils_module

    monkeypatch.setattr(evaluator_module, "StrategyEvaluator", FakeEvaluator)
    monkeypatch.setattr(
        utils_module,
        "create_equity_curve_plot",
        lambda *a, **kw: equity_calls.append(kw) or "equity-plot",
    )
    monkeypatch.setattr(
        utils_module, "create_merged_comparison_plot", lambda *a: "merged-plot"
    )

    trainer = SimpleNamespace(actor="actor", env="env", total_count=1, total_episodes=1)
    df = pd.DataFrame({"close": [100.0, 101.0, 102.0, 103.0, 104.0]})
    result = _run_evaluation(
        trainer,
        df,
        max_steps=4,
        config=_minimal_experiment_config(),
        algorithm="PPO",
        eval_env="eval-env",
    )

    assert equity_calls == []
    assert result.equity_curve_plot is None


def test_ppo_evaluate_falls_back_after_mode_rollout_error() -> None:
    class FallbackEnv(_RolloutEnv):
        def rollout(self, n_eval: int, actor: Any) -> TensorDict:
            self.calls.append((n_eval, actor))
            if len(self.calls) == 1:
                raise RuntimeError("mode unavailable")
            n = len(self.rewards)
            return TensorDict(
                {
                    "next": TensorDict(
                        {
                            "step_count": torch.tensor(
                                self.step_counts, dtype=torch.int64
                            ),
                            "reward": torch.tensor(self.rewards, dtype=torch.float32),
                        },
                        batch_size=[n],
                    ),
                },
                batch_size=[n],
            )

    trainer = PPOTrainer.__new__(PPOTrainer)
    trainer.eval_config = _EvalConfig(resolved_steps=5)
    trainer._eval_data_len = 17
    trainer._eval_env = FallbackEnv([1.0, 3.0], [1, 2])
    trainer.env = _RolloutEnv([9.0], [1])
    trainer.actor = "actor"
    trainer.logs = defaultdict(list)

    PPOTrainer._evaluate(trainer)

    assert trainer.eval_config.requested_lengths == []
    assert trainer._eval_env.calls == [(5, "actor"), (5, "actor")]
    assert trainer.env.calls == []
    assert trainer.logs["eval_reward_mean"] == pytest.approx([2.0])
    assert trainer.logs["eval_reward_sum"] == pytest.approx([4.0])
    assert trainer.logs["eval_step_count"] == [2]


def test_td3_evaluate_uses_dedicated_eval_env_and_logs_rollout_stats() -> None:
    trainer = TD3Trainer.__new__(TD3Trainer)
    trainer.eval_config = _EvalConfig(resolved_steps=4)
    trainer._eval_data_len = 23
    trainer._eval_env = _RolloutEnv([0.5, 1.5, -0.5], [1, 2, 3])
    trainer.env = _RolloutEnv([9.0], [1])
    trainer.actor = "td3-actor"
    trainer.logs = defaultdict(list)

    TD3Trainer._evaluate(trainer)

    assert trainer.eval_config.requested_lengths == []
    assert trainer._eval_env.calls == [(4, "td3-actor")]
    assert trainer.env.calls == []
    assert trainer.logs["eval_reward_mean"] == pytest.approx([0.5])
    assert trainer.logs["eval_reward_sum"] == pytest.approx([1.5])
    assert trainer.logs["eval_step_count"] == [3]


def test_ddpg_evaluate_uses_dedicated_eval_env_and_logs_rollout_stats() -> None:
    trainer = DDPGTrainer.__new__(DDPGTrainer)
    trainer.eval_config = _EvalConfig(resolved_steps=6)
    trainer._eval_data_len = 31
    trainer._eval_env = _RolloutEnv([2.0, -1.0, 4.0], [2, 4, 6])
    trainer.env = _RolloutEnv([9.0], [1])
    trainer.actor = "ddpg-actor"
    trainer.logs = defaultdict(list)

    DDPGTrainer._evaluate(trainer)

    assert trainer.eval_config.requested_lengths == []
    assert trainer._eval_env.calls == [(6, "ddpg-actor")]
    assert trainer.env.calls == []
    assert trainer.logs["eval_reward_mean"] == pytest.approx([5.0 / 3.0])
    assert trainer.logs["eval_reward_sum"] == pytest.approx([5.0])
    assert trainer.logs["eval_step_count"] == [6]


class _MetricRecorder:
    def __init__(self) -> None:
        self.metrics: list[tuple[str, float, int | None]] = []

    def log_metric(self, key: str, value: float, *, step: int | None = None) -> None:
        self.metrics.append((key, value, step))


@pytest.mark.parametrize("trainer_cls", [TD3Trainer, PPOTrainer])
def test_periodic_evaluate_logs_reward_metrics_at_optimization_step_1924(
    trainer_cls: type,
) -> None:
    trainer = trainer_cls.__new__(trainer_cls)
    trainer.eval_config = _EvalConfig(resolved_steps=3)
    trainer._eval_data_len = 7
    trainer._eval_env = _RolloutEnv([1.0, 2.0, 3.0], [1, 2, 3])
    trainer.env = _RolloutEnv([9.0], [1])
    trainer.actor = "actor"
    trainer.logs = defaultdict(list)
    recorder = _MetricRecorder()
    trainer.callback = recorder
    trainer._last_optimization_step = 4000

    trainer_cls._evaluate(trainer)

    assert recorder.metrics == [
        ("eval_reward_mean", pytest.approx(2.0), 4000),
        ("eval_reward_sum", pytest.approx(6.0), 4000),
    ]


def test_periodic_evaluate_tolerates_callback_without_log_metric_1924() -> None:
    trainer = TD3Trainer.__new__(TD3Trainer)
    trainer.eval_config = _EvalConfig(resolved_steps=3)
    trainer._eval_data_len = 7
    trainer._eval_env = _RolloutEnv([1.0], [1])
    trainer.actor = "actor"
    trainer.logs = defaultdict(list)
    trainer.callback = None
    trainer._last_optimization_step = 10

    TD3Trainer._evaluate(trainer)

    assert trainer.logs["eval_reward_mean"] == pytest.approx([1.0])
