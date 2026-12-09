"""Discrete actions are plotted as the position they hold (#1076)."""

from __future__ import annotations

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
