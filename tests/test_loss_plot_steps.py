"""Delayed actor losses are drawn at the step they were computed (#1104)."""

from __future__ import annotations

from trading_rl.plotting import loss_frame


def test_actor_loss_uses_its_own_steps() -> None:
    logs = {
        "loss_value": [1.0, 1.1, 1.2, 1.3],
        "loss_value_step": [0, 1, 2, 3],
        "loss_actor": [0.5, 0.6],
        "loss_actor_step": [0, 2],
    }
    df = loss_frame(logs)
    actor = df[df["Loss Type"] == "Actor Loss"]
    assert actor["step"].tolist() == [0, 2]


def test_logs_without_steps_fall_back_to_position() -> None:
    df = loss_frame({"loss_value": [1.0, 2.0], "loss_actor": [0.1]})
    assert df[df["Loss Type"] == "Value Loss"]["step"].tolist() == [0, 1]
    assert loss_frame({}).empty
