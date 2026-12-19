"""Discrete actions are plotted as the position they hold (#1076)."""

from __future__ import annotations

import pytest
import torch

from trading_rl.evaluation.plots import build_rollout_plot_data


def _rollout(action: torch.Tensor, n: int) -> dict:
    return {"action": action, "next": {"reward": torch.zeros(n, 1)}}


def test_discrete_actions_plotted_as_positions() -> None:
    n = 6
    idx = torch.tensor([0, 1, 2, 2, 1, 0])
    one_hot = torch.nn.functional.one_hot(idx, 3).float()
    for action in (one_hot, idx):
        data = build_rollout_plot_data([_rollout(action, n)], n, positions=[-1, 0, 1])
        assert data["actions"]["Actions"].tolist() == [-1, 0, 1, 1, 0, -1]
        assert data["actions_are_positions"] is True


def test_discrete_actions_unchanged_without_positions() -> None:
    n = 3
    data = build_rollout_plot_data([_rollout(torch.tensor([0, 1, 2]), n)], n)
    assert data["actions"]["Actions"].tolist() == [0, 1, 2]
    assert data["actions_are_positions"] is False


def test_one_step_rollout_keeps_its_time_axis() -> None:
    """squeeze() read a one-step one-hot row as action indices (#1616)."""
    from tensordict import TensorDict

    def _td(action: torch.Tensor) -> TensorDict:
        n = action.shape[0]
        return TensorDict(
            {
                "action": action,
                "next": TensorDict({"reward": torch.zeros(n, 1)}, batch_size=[n]),
            },
            batch_size=[n],
        )

    long_one_hot = _td(torch.tensor([[0, 0, 1]]))
    data = build_rollout_plot_data(
        [long_one_hot], 1, positions=[-1, 0, 1], backend="gym_trading_env.discrete"
    )
    assert data["actions"]["Actions"].tolist() == [1.0]

    anytrading_long = _td(torch.tensor([[0, 1]]))
    data = build_rollout_plot_data(
        [anytrading_long], 1, positions=[0, 1], backend="gym_anytrading.forex"
    )
    assert data["actions"]["Actions"].tolist() == [1.0]

    weights = _td(torch.tensor([[0.3, 0.4]]))
    data = build_rollout_plot_data(
        [weights], 1, is_portfolio=True, backend="tradingenv"
    )
    assert data["actions"]["Actions"].tolist() == [pytest.approx(0.7)]

    scalar = _td(torch.tensor([[0.5]]))
    data = build_rollout_plot_data([scalar], 1, is_portfolio=True, backend="tradingenv")
    assert data["actions"]["Actions"].tolist() == [0.5]
