"""Regression tests for artifacts_evaluation.py bugfinder fixes (#458, #462)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from trading_rl.callbacks import artifacts_evaluation as ae


class TestAvgPositionChangeRatioTransitionNormalization:
    def test_ratio_normalizes_by_transitions_not_raw_step_count(self, monkeypatch):
        # Two episodes of length 4 (n=4, n-1=3 transitions each), each with
        # 3 recorded position changes -- i.e. every possible transition
        # changed position, so the ratio must be able to reach 1.0.
        logged_metrics: dict[str, float] = {}
        monkeypatch.setattr(
            ae.mlflow,
            "log_metric",
            lambda name, value, **_: logged_metrics.__setitem__(name, value),
        )
        monkeypatch.setattr(ae.mlflow, "log_artifact", MagicMock())

        training_callback = SimpleNamespace(
            get_training_curves=lambda: {
                "episode_rewards": [1.0, 1.0],
                "portfolio_valuations": [100.0, 100.0],
                "position_change_counts": [3, 3],
            },
            training_stats={"actions_taken": [0.0] * 8},
        )

        ae.log_final_metrics(
            {}, {"final_reward": 1.0}, training_callback=training_callback
        )

        assert logged_metrics["episode_avg_position_change_ratio"] == 1.0

    def test_single_step_episodes_fall_back_to_one_without_zero_division(
        self, monkeypatch
    ):
        logged_metrics: dict[str, float] = {}
        monkeypatch.setattr(
            ae.mlflow,
            "log_metric",
            lambda name, value, **_: logged_metrics.__setitem__(name, value),
        )
        monkeypatch.setattr(ae.mlflow, "log_artifact", MagicMock())

        training_callback = SimpleNamespace(
            get_training_curves=lambda: {
                "episode_rewards": [1.0],
                "portfolio_valuations": [100.0],
                "position_change_counts": [0],
            },
            training_stats={"actions_taken": [0.0]},
        )

        ae.log_final_metrics(
            {}, {"final_reward": 1.0}, training_callback=training_callback
        )

        assert np.isfinite(logged_metrics["episode_avg_position_change_ratio"])


class TestLogEvaluationReportLogsMetrics:
    def test_finite_fields_are_logged_as_metrics(self, monkeypatch):
        logged_metrics: dict[str, float] = {}
        monkeypatch.setattr(ae.mlflow, "active_run", lambda: True)
        monkeypatch.setattr(
            ae.mlflow,
            "log_metric",
            lambda name, value, **_: logged_metrics.__setitem__(name, value),
        )
        monkeypatch.setattr(ae.mlflow, "log_artifact", MagicMock())

        ae.log_evaluation_report(
            {"sharpe": 1.5, "max_drawdown": -0.2}, split_prefix="val"
        )

        assert logged_metrics["val_sharpe"] == 1.5
        assert logged_metrics["val_max_drawdown"] == -0.2

    def test_non_finite_fields_are_logged_as_nan(self, monkeypatch):
        """#1937: a skipped key kept a resumed run's earlier value."""
        logged_metrics: dict[str, float] = {}
        monkeypatch.setattr(ae.mlflow, "active_run", lambda: True)
        monkeypatch.setattr(
            ae.mlflow,
            "log_metric",
            lambda name, value, **_: logged_metrics.__setitem__(name, value),
        )
        monkeypatch.setattr(ae.mlflow, "log_artifact", MagicMock())

        ae.log_evaluation_report({"sharpe": float("nan"), "sortino": 2.0})

        assert np.isnan(logged_metrics["sharpe"])
        assert logged_metrics["sortino"] == 2.0


def test_resumed_run_does_not_keep_earlier_metrics(tmp_path, monkeypatch):
    """#1937: undefined values in a reopened run must not keep old values."""
    import mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/m.db")
    mlflow.set_experiment("resume_nan")
    with mlflow.start_run() as run:
        ae.log_evaluation_report(
            {"total_return": 0.05, "sharpe_ratio": 0.12}, split_prefix="test"
        )
        ae.log_statistical_tests(_stat_results("volume", 0.2), split_prefix="test")
    # Resumed segment: Sharpe undefined, the vwap baseline now errors.
    with mlflow.start_run(run_id=run.info.run_id):
        ae.log_evaluation_report(
            {"total_return": 0.0, "sharpe_ratio": float("nan")}, split_prefix="test"
        )
        ae.log_statistical_tests(
            {
                "enabled": True,
                "tests_configured": ["t_test"],
                "baselines": [{"baseline": "vwap", "error": "boom"}],
            },
            split_prefix="test",
        )

    metrics = mlflow.MlflowClient().get_run(run.info.run_id).data.metrics
    assert metrics["test_total_return"] == 0.0
    assert np.isnan(metrics["test_sharpe_ratio"])
    assert np.isnan(metrics["stat_test_vwap_t_test_p_value"])


def test_log_statistical_tests_skips_non_dict_baseline(monkeypatch):
    """X25: .get was called on a baseline entry before its type was checked."""
    from trading_rl.callbacks import artifacts_evaluation

    mlflow = artifacts_evaluation.mlflow
    metrics: dict[str, float] = {}
    monkeypatch.setattr(mlflow, "active_run", lambda: True)
    monkeypatch.setattr(mlflow, "log_param", lambda *a, **k: None)
    monkeypatch.setattr(mlflow, "set_tag", lambda *a, **k: None)
    monkeypatch.setattr(mlflow, "log_artifact", lambda *a, **k: None)
    monkeypatch.setattr(mlflow, "log_metric", lambda k, v, **_: metrics.update({k: v}))

    artifacts_evaluation.log_statistical_tests(
        {
            "enabled": True,
            "baselines": [
                "malformed",
                {"baseline": "bh", "t_test": {"p_value": 0.01, "significant": True}},
            ],
        },
        log_to_research_artifacts=True,
    )

    assert metrics["stat_bh_t_test_p_value"] == 0.01


def _stat_results(volume_source: str, p_value: float = 0.5) -> dict:
    return {
        "enabled": True,
        "tests_configured": ["t_test"],
        "baselines": [
            {
                "baseline": "vwap",
                "t_test": {"p_value": p_value, "significant": p_value < 0.05},
            }
        ],
        "vwap_volume_source": volume_source,
        "vwap_schedule": "ex_post",
        "benchmark_comparison_table": [{"benchmark": "vwap", "sharpe": 1.0}],
    }


def test_log_statistical_tests_differing_vwap_source_per_split(tmp_path, monkeypatch):
    """#1439: a split-specific VWAP volume source must not abort later splits."""
    import mlflow

    # Via the env var so monkeypatch restores the tracking URI for later tests.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/m.db")
    mlflow.set_experiment("stat_split_params")
    with mlflow.start_run() as run:
        ae.log_statistical_tests(_stat_results("volume"), split_prefix="train")
        ae.log_statistical_tests(
            _stat_results("size[action=='T'] (traded volume)"), split_prefix="val"
        )
        run_id = run.info.run_id

    client = mlflow.MlflowClient()
    params = client.get_run(run_id).data.params
    assert params["stat_train_vwap_volume_source"] == "volume"
    assert params["stat_val_vwap_volume_source"].startswith("size[")
    assert params["stat_val_vwap_schedule"] == "ex_post"
    val_paths = [a.path for a in client.list_artifacts(run_id, "statistical_tests/val")]
    assert any(p.endswith(".csv") for p in val_paths)


def test_research_summary_is_split_scoped(tmp_path, monkeypatch):
    """#1440: val and test research summaries must identify their split."""
    import json

    import mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/m.db")
    mlflow.set_experiment("stat_research_split")
    with mlflow.start_run() as run:
        for split, p_value in (("val", 0.01), ("test", 0.7)):
            ae.log_statistical_tests(
                _stat_results("volume", p_value=p_value),
                split_prefix=split,
                log_to_research_artifacts=True,
            )
        run_id = run.info.run_id

    client = mlflow.MlflowClient()
    for split, p_value in (("val", 0.01), ("test", 0.7)):
        artifact = f"research_artifacts/statistical_tests/{split}/summary.json"
        local = client.download_artifacts(run_id, artifact, str(tmp_path))
        with open(local) as fh:
            payload = json.load(fh)
        assert payload["split"] == split
        assert payload["findings"][0]["p_value"] == p_value


def test_combined_plot_logged_without_action_probabilities(monkeypatch):
    """#1558: continuous-action runs (no probability plot) get a combined plot."""
    import pandas as pd
    from plotnine import aes, geom_line, ggplot

    logged: list[str] = []
    monkeypatch.setattr(ae.mlflow, "active_run", lambda: True)
    monkeypatch.setattr(
        ae.mlflow, "log_artifact", lambda path, *a, **k: logged.append(path)
    )
    df = pd.DataFrame({"x": [1, 2, 3], "y": [1.0, 2.0, 3.0]})
    plot = ggplot(df, aes("x", "y")) + geom_line()
    ae.log_evaluation_plots(
        reward_plot=plot,
        action_plot=plot,
        action_probs_plot=None,
        equity_curve_plot=None,
        artifact_path_prefix="evaluation_plots/test",
    )
    assert any(p.endswith("_combined_evaluation.png") for p in logged)


def test_log_statistical_tests_logs_top_level_baseline_scalars(monkeypatch):
    """#1559: the random-baseline trial summary reaches the run's metrics."""
    mlflow = ae.mlflow
    metrics: dict[str, float] = {}
    monkeypatch.setattr(mlflow, "active_run", lambda: True)
    monkeypatch.setattr(mlflow, "log_param", lambda *a, **k: None)
    monkeypatch.setattr(mlflow, "set_tag", lambda *a, **k: None)
    monkeypatch.setattr(mlflow, "log_artifact", lambda *a, **k: None)
    monkeypatch.setattr(mlflow, "log_metric", lambda k, v, **_: metrics.update({k: v}))

    ae.log_statistical_tests(
        {
            "enabled": True,
            "baselines": [
                {
                    "baseline": "random_actions",
                    "n_strategy_samples": 10,
                    "random_trials_sharpe_mean": -0.05,
                    "random_trials_sharpe_std": 0.08,
                    "random_trials_sharpe_per_step_mean": float("nan"),
                    "flag": True,
                    "t_test": {"p_value": 0.2},
                }
            ],
        },
        split_prefix="test",
    )

    assert metrics["stat_test_random_actions_random_trials_sharpe_mean"] == -0.05
    assert metrics["stat_test_random_actions_random_trials_sharpe_std"] == 0.08
    # #1937: logged as NaN so a reopened run drops the earlier value.
    assert np.isnan(
        metrics["stat_test_random_actions_random_trials_sharpe_per_step_mean"]
    )
    assert "stat_test_random_actions_flag" not in metrics
    assert "stat_test_random_actions_n_strategy_samples" not in metrics
    assert metrics["stat_test_random_actions_n_strategy"] == 10
    assert metrics["stat_test_random_actions_t_test_p_value"] == 0.2


def test_artifacts_use_stable_file_names(monkeypatch):
    """#1560: re-logged artifacts overwrite by name instead of tmpXXXX copies."""
    import os

    mlflow = ae.mlflow
    logged: list[tuple[str, str]] = []
    monkeypatch.setattr(mlflow, "active_run", lambda: True)
    monkeypatch.setattr(mlflow, "log_param", lambda *a, **k: None)
    monkeypatch.setattr(mlflow, "set_tag", lambda *a, **k: None)
    monkeypatch.setattr(mlflow, "log_metric", lambda *a, **k: None)
    monkeypatch.setattr(
        mlflow,
        "log_artifact",
        lambda path, dir_=None: logged.append((os.path.basename(path), dir_)),
    )

    ae.log_statistical_tests(
        {
            "enabled": True,
            "baselines": [{"baseline": "bh", "t_test": {"p_value": 0.2}}],
            "benchmark_comparison_table": [{"benchmark": "bh", "sharpe": 1.0}],
        },
        split_prefix="test",
    )
    ae.log_final_metrics(
        {}, {"final_reward": 1.0, "last_position_per_episode": [0, 1, -1]}
    )

    assert ("statistical_tests.json", "statistical_tests/test") in logged
    assert ("benchmark_comparison_table.csv", "statistical_tests/test") in logged
    assert ("last_positions.json", "position_data") in logged
    assert not any(name.startswith("tmp") for name, _ in logged)


def test_resume_with_changed_test_list_still_logs_tests(tmp_path, monkeypatch):
    """#1939: a changed statistical_testing.tests must not block logging."""
    import mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/m.db")
    mlflow.set_experiment("stat_resume_params")
    with mlflow.start_run() as run:
        ae.log_statistical_tests(_stat_results("volume", 0.5), split_prefix="test")
    second = _stat_results("size", 0.01)
    second["tests_configured"] = ["t_test", "sharpe_bootstrap"]
    second["vwap_schedule"] = "ex_ante"
    with mlflow.start_run(run_id=run.info.run_id):
        ae.log_statistical_tests(second, split_prefix="test")

    data = mlflow.MlflowClient().get_run(run.info.run_id).data
    assert data.metrics["stat_test_vwap_t_test_p_value"] == 0.01
    assert data.tags["stat_tests_configured"] == "t_test,sharpe_bootstrap"


def test_unrecoverable_resume_history_skips_whole_run_summaries(monkeypatch):
    """#1971: no segment-only values under whole-run summary names."""
    logged: dict[str, float] = {}
    monkeypatch.setattr(
        ae.mlflow,
        "log_metric",
        lambda name, value, **_: logged.__setitem__(name, value),
    )
    curves = {
        "episode_rewards": [1.0],
        "portfolio_valuations": [100.0],
        "position_change_counts": [3],
    }
    unknown = SimpleNamespace(
        get_training_curves=lambda: curves,
        training_stats={"actions_taken": [0.0] * 4},
        whole_run_summaries_available=False,
    )
    ae.log_final_metrics({}, {"final_reward": 1.0}, training_callback=unknown)
    assert "episode_avg_reward" not in logged
    assert "total_position_changes" not in logged

    no_lengths = SimpleNamespace(
        get_training_curves=lambda: curves,
        training_stats={"actions_taken": [0.0] * 4},
        prior_action_count=None,
    )
    ae.log_final_metrics({}, {"final_reward": 1.0}, training_callback=no_lengths)
    assert logged["total_position_changes"] == 3
    assert "episode_avg_position_change_ratio" not in logged
