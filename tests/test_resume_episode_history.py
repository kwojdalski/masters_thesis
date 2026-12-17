"""Whole-run episode summaries of runs resumed from checkpoints before #1395."""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import mlflow
import pandas as pd
import pytest

from trading_rl.pipeline.checkpoint import (
    RESUMED_FROM_RUN_TAG,
    _create_resumption_callback,
    _episode_history_from_mlflow,
)


class _CallbackProbe:
    def __init__(self, *_args, **_kwargs) -> None:
        self.training_stats = defaultdict(list)
        self.position_change_counts = []
        self.prior_action_count = 0
        self._episode_count = 0


_CONFIG = SimpleNamespace(
    env=SimpleNamespace(
        price_column="close",
        initial_portfolio_value=1000.0,
        reward_type="log_return",
        reward_scale=1.0,
        positions=[-1, 0, 1],
        backend="tradingenv",
        continuous_action_thresholds=[-0.33, 0.33],
    ),
    tracking=SimpleNamespace(tracking_uri=None),
)


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("resume_history")
    yield
    while mlflow.active_run() is not None:
        mlflow.end_run()


def _log_episodes(episodes: list[tuple[float, int, int]]) -> None:
    for step, (reward, changes, length) in enumerate(episodes, start=1):
        mlflow.log_metric("episode_reward", reward, step=step)
        mlflow.log_metric("episode_position_changes", changes, step=step)
        mlflow.log_metric(
            "episode_position_change_ratio", changes / (length - 1), step=step
        )


def test_reopened_run_seeds_callback_from_metric_history(tracking, monkeypatch):
    """#1971: summaries cover the earlier episode, not only the new segment."""
    monkeypatch.setattr(
        "trading_rl.pipeline.checkpoint.MLflowTrainingCallback", _CallbackProbe
    )
    mlflow.start_run()
    _log_episodes([(-0.07754, 236, 400)])
    trainer = SimpleNamespace(logs={}, total_episodes=1)

    callback = _create_resumption_callback(
        trainer, _CONFIG, pd.DataFrame({"close": [1.0]}), "exp", None
    )

    assert callback.training_stats["episode_rewards"] == [pytest.approx(-0.07754)]
    assert callback.training_stats["position_change_counts"] == [236]
    assert callback.prior_action_count == 400
    assert getattr(callback, "whole_run_summaries_available", True)


def test_branch_run_reads_the_run_it_was_resumed_from(tracking):
    with mlflow.start_run() as original:
        _log_episodes([(1.0, 3, 11), (2.0, 0, 5), (9.0, 9, 10)])
    mlflow.start_run(tags={RESUMED_FROM_RUN_TAG: original.info.run_id})

    rewards, changes, n_actions = _episode_history_from_mlflow(2)

    assert rewards == [1.0, 2.0]
    assert changes == [3, 0]
    # The second episode had no position change, so its length is unknown.
    assert n_actions is None


def test_missing_history_disables_whole_run_summaries(tracking, monkeypatch):
    monkeypatch.setattr(
        "trading_rl.pipeline.checkpoint.MLflowTrainingCallback", _CallbackProbe
    )
    mlflow.start_run()
    trainer = SimpleNamespace(logs={}, total_episodes=3)

    callback = _create_resumption_callback(
        trainer, _CONFIG, pd.DataFrame({"close": [1.0]}), "exp", None
    )

    assert callback.whole_run_summaries_available is False
    assert callback.training_stats["episode_rewards"] == []
