"""Discrete action indices become held positions in report, evaluator and plots.

gym_anytrading encodes short as 0 and long as 1 whatever env.positions lists
(#1042 fixed this in training stats; #1102 in the evaluation code), and integer
index actions must be mapped like one-hot ones. The continuous backend plots
the executed position, not the raw actor output (#1125).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from trading_rl.evaluation.evaluator import (
    EvaluatorEnvConfig,
    StrategyEvaluator,
    StrategyEvaluatorConfig,
)
from trading_rl.evaluation.plots import build_rollout_plot_data
from trading_rl.evaluation.report import _extract_action_array

ANY = "gym_anytrading.forex"


def _td(action):
    return TensorDict({"action": action}, batch_size=[action.shape[0]])


@pytest.mark.parametrize("positions", [[-1, 0, 1], [0, 1]])
def test_report_anytrading_one_hot_short_is_minus_one(positions) -> None:
    one_hot = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    out = _extract_action_array(_td(one_hot), False, positions, backend=ANY)
    np.testing.assert_array_equal(out, [-1.0, 1.0, 1.0])


def test_report_integer_index_actions_map_to_positions() -> None:
    out = _extract_action_array(
        _td(torch.tensor([0, 1, 2, 2, 0])),
        False,
        [-1, 0, 1],
        backend="gym_trading_env.discrete",
    )
    np.testing.assert_array_equal(out, [-1, 0, 1, 1, -1])


def test_evaluator_last_positions_anytrading() -> None:
    ev = StrategyEvaluator(
        env_factory=lambda _df, _config: object(),
        policy=object(),
        config=StrategyEvaluatorConfig(
            backend=ANY, env=EvaluatorEnvConfig(positions=[-1, 0, 1])
        ),
    )
    out = ev._extract_last_positions(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), 2)
    assert out == [-1, 1]


def test_plot_anytrading_and_continuous_executed_positions() -> None:
    n = 3
    roll = {
        "action": torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
        "next": {"reward": torch.zeros(n, 1)},
    }
    data = build_rollout_plot_data([roll], n, positions=[-1, 0, 1], backend=ANY)
    assert data["actions"]["Actions"].tolist() == [-1, 1, 1]

    cont = {
        "action": torch.tensor([0.2, 0.9, -0.9]),
        "next": {"reward": torch.zeros(n, 1)},
    }
    data = build_rollout_plot_data(
        [cont],
        n,
        positions=[-1, 0, 1],
        backend="gym_trading_env.continuous",
        continuous_action_thresholds=[-0.33, 0.33],
    )
    assert data["actions"]["Actions"].tolist() == [0, 1, -1]
