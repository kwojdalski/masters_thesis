from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from tensordict import TensorDict

from trading_rl.evaluation.evaluator import (
    EvaluatorEnvConfig,
    StrategyEvaluator,
    StrategyEvaluatorConfig,
)
from trading_rl.evaluation.returns import ReturnKind


class _RolloutEnv:
    def __init__(self) -> None:
        self.rollout_calls = 0

    def rollout(
        self, *, max_steps: int, policy: object, callback=None, **_kwargs
    ) -> TensorDict:
        self.rollout_calls += 1
        return TensorDict(
            {
                "action": torch.zeros(max_steps, 1),
                "next": TensorDict(
                    {
                        "reward": torch.zeros(max_steps, 1),
                        "terminated": torch.zeros(max_steps, 1, dtype=torch.bool),
                    },
                    batch_size=[max_steps],
                ),
            },
            batch_size=[max_steps],
        )


def test_evaluate_split_uses_provided_environment_without_rebuilding() -> None:
    def forbidden_factory(
        _df: pd.DataFrame, _config: StrategyEvaluatorConfig
    ) -> object:
        raise AssertionError("evaluation should use the already-built split env")

    env = _RolloutEnv()
    evaluator = StrategyEvaluator(
        env_factory=forbidden_factory,
        policy=object(),
        config=StrategyEvaluatorConfig(
            # Not tradingenv: there a missing NLV path no longer falls back to the scaled reward.
            backend="gym_anytrading.forex",
            max_steps=2,
            enable_plots=False,
            enable_metrics=False,
        ),
    )

    result = evaluator.evaluate_split(
        "test",
        pd.DataFrame({"close": [100.0, 101.0, 102.0]}),
        env=env,
    )

    assert env.rollout_calls == 1
    assert result.rollout is not None
    assert result.return_series is not None
    assert result.return_series.kind == ReturnKind.LOG
    np.testing.assert_allclose(result.simple_returns, np.zeros(2))


def test_shaped_rewards_without_broker_do_not_become_returns() -> None:
    def forbidden_factory(
        _df: pd.DataFrame, _config: StrategyEvaluatorConfig
    ) -> object:
        raise AssertionError("evaluation should use the already-built split env")

    env = _RolloutEnv()
    evaluator = StrategyEvaluator(
        env_factory=forbidden_factory,
        policy=object(),
        config=StrategyEvaluatorConfig(
            reward_type="differential_sharpe",
            backend="tradingenv",
            max_steps=2,
            enable_plots=False,
            enable_metrics=False,
        ),
    )

    result = evaluator.evaluate_split(
        "test",
        pd.DataFrame({"close": [100.0, 101.0, 102.0]}),
        env=env,
    )

    assert env.rollout_calls == 1
    assert result.simple_returns.size == 0


def test_extract_last_positions_maps_one_hot_actions_to_configured_positions() -> None:
    evaluator = StrategyEvaluator(
        env_factory=lambda _df, _config: object(),
        policy=object(),
        config=StrategyEvaluatorConfig(
            backend="gym_trading_env.discrete",
            env=EvaluatorEnvConfig(positions=[-1, 0, 1]),
        ),
    )
    actions = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    positions = evaluator._extract_last_positions(actions, max_steps=3)

    assert positions == [-1, 0, 1]

    single_position = evaluator._extract_last_positions(
        torch.tensor([[0.0, 0.0, 1.0]]),
        max_steps=1,
    )

    assert single_position == [1]


def test_extract_last_positions_keeps_multi_asset_weight_vectors_grouped_by_transition() -> (
    None
):
    """A [T, A] portfolio weight tensor must yield one vector per transition,
    not a flat reshape(-1) that pairs asset components with unrelated
    timesteps (issue #473)."""
    evaluator = StrategyEvaluator(
        env_factory=lambda _df, _config: object(),
        policy=object(),
        config=StrategyEvaluatorConfig(backend="tradingenv"),
    )
    actions = torch.tensor([[0.8, -0.1], [-0.5, 0.2], [0.1, 0.9]])

    positions = evaluator._extract_last_positions(actions, max_steps=2)

    np.testing.assert_allclose(positions, [[0.8, -0.1], [-0.5, 0.2]], atol=1e-6)


def test_extract_last_positions_scalar_portfolio_stays_flat() -> None:
    evaluator = StrategyEvaluator(
        env_factory=lambda _df, _config: object(),
        policy=object(),
        config=StrategyEvaluatorConfig(backend="tradingenv"),
    )
    actions = torch.tensor([[0.8], [-0.5], [0.1]])

    positions = evaluator._extract_last_positions(actions, max_steps=2)

    assert positions == pytest.approx([0.8, -0.5], abs=1e-6)


def test_anytrading_buy_and_hold_agent_has_no_alpha_against_buy_and_hold() -> None:
    # gym_anytrading starts flat, so an always-long agent earns no move at
    # step 0. Its relative metrics must pair it with a flat-start buy-and-hold,
    # as the benchmark table does, or it reports alpha and an IR (#1762).
    rng = np.random.default_rng(0)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 200)))
    df = pd.DataFrame({"close": close})
    moves = df["close"].pct_change().iloc[1:].to_numpy()
    agent = np.r_[0.0, moves[1:]]
    evaluator = StrategyEvaluator(
        env_factory=lambda _df, _cfg: None,
        policy=object(),
        config=StrategyEvaluatorConfig(
            backend="gym_anytrading.stocks",
            enable_plots=False,
        ),
    )

    report = evaluator._compute_metrics(agent, df, positions=[1.0] * len(agent))

    assert report.beta == pytest.approx(1.0)
    assert report.tracking_error == pytest.approx(0.0, abs=1e-12)
    assert report.alpha == pytest.approx(0.0, abs=1e-12)
