from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts import export_eval_to_thesis


def _touch(path: Path, timestamp_ns: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    os.utime(path, ns=(timestamp_ns, timestamp_ns))


def _args(
    output_dir: Path, results_root: Path, *, allow_stale: bool
) -> argparse.Namespace:
    return argparse.Namespace(
        scenario=None,
        input=output_dir,
        experiment_name="test_experiment",
        plots_dir=None,
        thesis_results_root=results_root,
        allow_split_fallback=False,
        allow_stale_results=allow_stale,
        allow_training_results=False,
        verbose=False,
    )


def test_newer_checkpoint_ignores_older_and_missing_checkpoints(tmp_path: Path) -> None:
    results_file = tmp_path / "results.json"
    _touch(results_file, 2_000_000_000)

    assert export_eval_to_thesis._newer_checkpoint(results_file) is None

    _touch(tmp_path / "run_checkpoint_step_1.pt", 1_000_000_000)
    assert export_eval_to_thesis._newer_checkpoint(results_file) is None


def test_main_refuses_results_older_than_newest_checkpoint(
    tmp_path: Path, monkeypatch
) -> None:
    eval_dir = tmp_path / "logs" / "experiment"
    eval_dir.mkdir(parents=True)
    results_file = eval_dir / "results.json"
    results_file.write_text(json.dumps({"test": {"metrics": {"total_return": 0.1}}}))
    _touch(results_file, 1_000_000_000)
    _touch(eval_dir / "run_checkpoint_step_2.pt", 2_000_000_000)
    results_root = tmp_path / "thesis-results"
    monkeypatch.setattr(
        export_eval_to_thesis,
        "_parse_args",
        lambda: _args(eval_dir, results_root, allow_stale=False),
    )

    assert export_eval_to_thesis.main() == 1
    assert not results_root.exists()


def test_main_allows_explicit_stale_results_override(
    tmp_path: Path, monkeypatch
) -> None:
    eval_dir = tmp_path / "logs" / "experiment"
    eval_dir.mkdir(parents=True)
    results_file = eval_dir / "results.json"
    results_file.write_text(json.dumps({"test": {"metrics": {"total_return": 0.1}}}))
    _touch(results_file, 1_000_000_000)
    _touch(eval_dir / "run_checkpoint_step_2.pt", 2_000_000_000)
    results_root = tmp_path / "thesis-results"
    monkeypatch.setattr(
        export_eval_to_thesis,
        "_parse_args",
        lambda: _args(eval_dir, results_root, allow_stale=True),
    )

    assert export_eval_to_thesis.main() == 0
    run_json_path = results_root / "test_experiment" / "latest_finished" / "run.json"
    assert run_json_path.exists()

    run_json = json.loads(run_json_path.read_text())
    # #11: do not synthesise an unverifiable FINISHED status or a fake run start.
    assert run_json["status"] != "FINISHED"
    assert run_json["start_time"] is None
    # end_time is results.json's mtime, not the export time.
    assert run_json["end_time"] != run_json["source"]["exported_at_utc"]
    assert run_json["source"]["results_file_mtime_utc"] == run_json["end_time"]


def _write_scenario_yaml(repo_root: Path, scenario: str, body: str) -> None:
    path = repo_root / "src" / "configs" / "scenarios" / scenario / "train.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def test_load_hyperparams_reads_nested_algo_block(tmp_path: Path) -> None:
    # #774: TD3 knobs live under training.td3.* in the scenario schema; a flat
    # training.get("policy_delay") returns None and the appendix then silently
    # substitutes code defaults.
    _write_scenario_yaml(
        tmp_path,
        "pooled/td3_example",
        """
training:
  algorithm: TD3
  gamma: 0.9
  td3:
    policy_delay: 2
    policy_noise: 0.2
    noise_clip: 0.3
    exploration_noise_std: 0.3
""",
    )

    hp = export_eval_to_thesis._load_scenario_hyperparams(
        "pooled/td3_example", tmp_path
    )

    assert hp["policy_delay"] == 2
    assert hp["policy_noise"] == 0.2
    assert hp["noise_clip"] == 0.3
    assert hp["exploration_noise_std"] == 0.3


def test_ddpg_hyperparams_read_exploration_noise_from_td3_block(
    tmp_path: Path,
) -> None:
    # #1098: the DDPG trainer reads training.td3.exploration_noise_std; there is
    # no training.ddpg block, so the export used to record null.
    _write_scenario_yaml(
        tmp_path,
        "pooled/ddpg_example",
        """
training:
  algorithm: DDPG
  td3:
    exploration_noise_std: 0.3
""",
    )

    hp = export_eval_to_thesis._load_scenario_hyperparams(
        "pooled/ddpg_example", tmp_path
    )

    assert hp["exploration_noise_std"] == 0.3
    assert hp["policy_delay"] is None


def test_load_hyperparams_falls_back_to_flat_layout(tmp_path: Path) -> None:
    _write_scenario_yaml(
        tmp_path,
        "pooled/td3_flat",
        """
training:
  algorithm: TD3
  policy_delay: 3
  policy_noise: 0.1
""",
    )

    hp = export_eval_to_thesis._load_scenario_hyperparams("pooled/td3_flat", tmp_path)

    assert hp["policy_delay"] == 3
    assert hp["policy_noise"] == 0.1
    assert hp["noise_clip"] is None


def test_trained_steps_reads_highest_checkpoint(tmp_path: Path) -> None:
    # #797: the H2/H3/H4 sweeps ran at 500k via a launch-time override while
    # their configs still say 3,000,000. Checkpoint filenames are the only
    # on-disk record of how far a run actually got.
    for step in (100_000, 500_000, 300_000):
        (tmp_path / f"run_checkpoint_step_{step}.pt").touch()

    assert export_eval_to_thesis._trained_steps_from_checkpoints(tmp_path) == 500_000


def test_trained_steps_is_none_without_step_stamped_checkpoints(
    tmp_path: Path,
) -> None:
    # A bare "_checkpoint.pt" carries no step, so there is nothing to report and
    # the caller must keep the configured value rather than guess.
    (tmp_path / "run_checkpoint.pt").touch()

    assert export_eval_to_thesis._trained_steps_from_checkpoints(tmp_path) is None


def test_export_records_trained_steps_over_configured_max_steps(
    tmp_path: Path, monkeypatch
) -> None:
    # With --scenario set, the eval dir is derived from the scenario's last
    # component, so it must be named to match.
    eval_dir = tmp_path / export_eval_to_thesis.EXPERIMENT_OUTPUT_DIR / "td3_swept"
    eval_dir.mkdir(parents=True)
    results_file = eval_dir / "results.json"
    results_file.write_text(json.dumps({"test": {"metrics": {"total_return": 0.1}}}))
    _touch(results_file, 2_000_000_000)
    _touch(eval_dir / "run_checkpoint_step_500000.pt", 1_000_000_000)
    _write_scenario_yaml(
        tmp_path,
        "pooled/td3_swept",
        """
training:
  algorithm: TD3
  max_steps: 3000000
""",
    )
    results_root = tmp_path / "thesis-results"

    args = _args(eval_dir, results_root, allow_stale=False)
    args.scenario = "pooled/td3_swept"
    args.input = None
    monkeypatch.setattr(export_eval_to_thesis, "_parse_args", lambda: args)
    monkeypatch.setattr(export_eval_to_thesis, "_repo_root", lambda: tmp_path)

    assert export_eval_to_thesis.main() == 0

    hp = json.loads(
        (
            results_root / "test_experiment" / "latest_finished" / "hyperparams.json"
        ).read_text()
    )
    # max_steps reports what ran; the YAML figure survives alongside it.
    assert hp["max_steps"] == 500_000
    assert hp["trained_steps"] == 500_000
    assert hp["max_steps_configured"] == 3_000_000


def _write_results(eval_dir: Path, payload: dict, generator: str | None) -> Path:
    eval_dir.mkdir(parents=True, exist_ok=True)
    results_file = eval_dir / "results.json"
    results_file.write_text(json.dumps(payload))
    if generator is not None:
        (eval_dir / "results.json.meta.json").write_text(
            json.dumps({"generator": generator})
        )
    return results_file


def test_training_written_results_are_refused(tmp_path: Path, monkeypatch) -> None:
    """Issue #974."""
    eval_dir = tmp_path / "logs" / "experiment"
    _write_results(
        eval_dir,
        {"test": {"metrics": {"total_return": 0.1}}},
        "pipeline/experiment_runner.py",
    )
    results_root = tmp_path / "thesis-results"
    args = _args(eval_dir, results_root, allow_stale=False)
    monkeypatch.setattr(export_eval_to_thesis, "_parse_args", lambda: args)
    assert export_eval_to_thesis.main() == 1
    assert not results_root.exists()

    args.allow_training_results = True
    assert export_eval_to_thesis.main() == 0
    run = json.loads(
        (results_root / "test_experiment" / "latest_finished" / "run.json").read_text()
    )
    assert run["source"]["type"] == "training_final_eval"


def test_training_benchmark_table_is_not_paired_with_evaluate_metrics(
    tmp_path: Path, monkeypatch
) -> None:
    """Issue #987: benchmark_tables/ is training's pooled table."""
    eval_dir = tmp_path / "logs" / "experiment"
    _write_results(
        eval_dir,
        {
            "test_AAPL": {"metrics": {"total_return": 0.1}},
            "test_MSFT": {"metrics": {"total_return": 0.2}},
        },
        "cli/commands/evaluate_command.py",
    )
    bench = eval_dir / "benchmark_tables" / "test_benchmark_table.json"
    bench.parent.mkdir()
    bench.write_text(json.dumps({"rows": [{"name": "Strategy", "sharpe": 4.33}]}))
    results_root = tmp_path / "thesis-results"
    snapshot = results_root / "test_experiment" / "latest_finished"
    snapshot.mkdir(parents=True)
    (snapshot / "statistical_tests.json").write_text("{}")
    monkeypatch.setattr(
        export_eval_to_thesis,
        "_parse_args",
        lambda: _args(eval_dir, results_root, allow_stale=False),
    )

    assert export_eval_to_thesis.main() == 0
    assert not (snapshot / "statistical_tests.json").exists()
    run = json.loads((snapshot / "run.json").read_text())
    assert run["files"]["statistical_tests"] is None

    table, split = export_eval_to_thesis._load_benchmark_table(
        eval_dir, include_training_tables=True
    )
    assert split == "test" and table is not None


def test_scenario_with_input_exports_hyperparams_and_drops_stale_ones(
    tmp_path: Path, monkeypatch
) -> None:
    """Issue #975: thesis-experiments passes --input, which lost hyperparams."""
    eval_dir = tmp_path / "set_output" / "td3_x"
    _write_results(eval_dir, {"test": {"metrics": {"total_return": 0.1}}}, None)
    _write_scenario_yaml(
        tmp_path, "pooled/td3_x", "training:\n  algorithm: TD3\n  gamma: 0.9\n"
    )
    results_root = tmp_path / "thesis-results"
    hp_path = results_root / "test_experiment" / "latest_finished" / "hyperparams.json"
    hp_path.parent.mkdir(parents=True)
    hp_path.write_text(json.dumps({"trained_steps": 111}))
    monkeypatch.setattr(export_eval_to_thesis, "_repo_root", lambda: tmp_path)

    args = _args(eval_dir, results_root, allow_stale=False)
    monkeypatch.setattr(export_eval_to_thesis, "_parse_args", lambda: args)
    assert export_eval_to_thesis.main() == 0
    assert not hp_path.exists()

    args.scenario = "pooled/td3_x"
    assert export_eval_to_thesis.main() == 0
    assert json.loads(hp_path.read_text())["gamma"] == 0.9


def test_hyperparams_come_from_the_runs_effective_config(
    tmp_path: Path, monkeypatch
) -> None:
    """Issue #1024: a launch override must reach hyperparams.json."""
    eval_dir = tmp_path / "set_output" / "td3_x"
    _write_results(eval_dir, {"test": {"metrics": {"total_return": 0.1}}}, None)
    _write_scenario_yaml(
        tmp_path,
        "pooled/td3_x",
        "training:\n  algorithm: TD3\n  td3:\n    policy_noise: 0.2\n",
    )
    seed_dir = eval_dir / "seed_1"
    seed_dir.mkdir()
    (seed_dir / "effective_config.yaml").write_text(
        "training:\n  algorithm: TD3\n  td3:\n    policy_noise: 0.1\n"
    )
    (eval_dir / "evaluated_checkpoint.json").write_text(
        json.dumps(
            {"checkpoint": str(seed_dir / "a_checkpoint.pt"), "trained_steps": None}
        )
    )
    results_root = tmp_path / "thesis-results"
    monkeypatch.setattr(export_eval_to_thesis, "_repo_root", lambda: tmp_path)
    args = _args(eval_dir, results_root, allow_stale=False)
    args.scenario = "pooled/td3_x"
    monkeypatch.setattr(export_eval_to_thesis, "_parse_args", lambda: args)

    assert export_eval_to_thesis.main() == 0
    hp_path = results_root / "test_experiment" / "latest_finished" / "hyperparams.json"
    hp = json.loads(hp_path.read_text())
    assert hp["policy_noise"] == 0.1
    assert hp["hyperparams_source"].endswith("effective_config.yaml")


def test_log_config_artifact_writes_effective_config_to_log_dir(
    tmp_path: Path, monkeypatch
) -> None:
    import yaml

    from trading_rl.callbacks import artifacts_config
    from trading_rl.config import ExperimentConfig

    monkeypatch.setattr(artifacts_config.mlflow, "log_artifact", lambda *a, **k: None)
    config = ExperimentConfig()
    config.logging.log_dir = str(tmp_path / "run")
    config.training.max_steps = 1234
    artifacts_config.log_config_artifact(config)
    saved = yaml.safe_load((tmp_path / "run" / "effective_config.yaml").read_text())
    assert saved["training"]["max_steps"] == 1234


def test_per_symbol_plots_are_not_exported_as_scenario_plots(
    tmp_path: Path, monkeypatch
) -> None:
    """Issue #1026: AAPL's plots stood unlabelled for the six-symbol mean."""
    eval_dir = tmp_path / "logs" / "experiment"
    _write_results(eval_dir, {"test_AAPL": {"metrics": {"total_return": 0.1}}}, None)
    for name in ("reward", "action", "portfolio_value"):
        path = eval_dir / "per_symbol" / "AAPL" / f"test_AAPL_{name}_plot.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")
    results_root = tmp_path / "thesis-results"
    monkeypatch.setattr(
        export_eval_to_thesis,
        "_parse_args",
        lambda: _args(eval_dir, results_root, allow_stale=False),
    )

    assert export_eval_to_thesis.main() == 0
    snapshot = results_root / "test_experiment" / "latest_finished"
    run = json.loads((snapshot / "run.json").read_text())
    assert run["evaluation_plots"] == {}
    assert not (snapshot / "plots").exists()


def test_hyperparams_fall_back_to_the_mlflow_effective_config(tmp_path: Path) -> None:
    """Runs trained before effective_config.yaml was written beside checkpoints
    still have the resolved config in MLflow; prefer it over train.yaml (#818)."""
    import yaml

    eval_dir = tmp_path / "output" / "exp"
    eval_dir.mkdir(parents=True)

    def _logged(run_id: str, max_steps: int, weight_decay: float) -> None:
        path = tmp_path / "mlruns" / "1" / run_id / "artifacts" / "config"
        path.mkdir(parents=True)
        config = {
            "experiment_name": "pooled_exp",
            "training": {"max_steps": max_steps, "actor_weight_decay": weight_decay},
        }
        (path / "effective_config_abc.yaml").write_text(yaml.safe_dump(config))

    _logged("run_short", 1000, 0.0)
    _logged("run_full", 3000, 2e-6)

    hyperparams = export_eval_to_thesis._load_run_hyperparams(
        None, tmp_path, eval_dir, "pooled_exp", trained_steps=3000
    )
    assert hyperparams["hyperparams_source"] == "mlflow_effective_config:run_full"
    assert hyperparams["max_steps"] == 3000


def test_statistical_tests_are_carried_per_symbol_into_the_snapshot() -> None:
    """evaluate stores the significance tests per split entry; the export kept
    only the benchmark table and dropped them (#707)."""

    def _entry(p: float) -> dict:
        return {
            "metrics": {"total_return": 0.0},
            "statistical_tests": {
                "enabled": True,
                "tests_configured": ["t_test"],
                "baselines": [
                    {
                        "baseline": "buy_and_hold",
                        "t_test": {"p_value": p, "significant": p < 0.05},
                    }
                ],
            },
        }

    results = {"test__AAPL": _entry(0.01), "test__TSLA": _entry(0.40)}
    payload = export_eval_to_thesis._load_statistical_tests(results, "test")

    assert payload["tests_configured"] == ["t_test"]
    assert [b["symbol"] for b in payload["baselines"]] == ["AAPL", "TSLA"]
    assert [b["t_test"]["p_value"] for b in payload["baselines"]] == [0.01, 0.40]
    assert export_eval_to_thesis._load_statistical_tests({}, "test") is None


def test_pooled_entry_wins_like_load_split_entry(tmp_path: Path) -> None:
    """X13: the exporter and the report scripts must pick the same entry."""
    from trading_rl.evaluation.results_io import load_split_entry

    results = {
        "test": {"metrics": {"total_return": 0.5}},
        "test_AAPL": {"metrics": {"total_return": 0.1}},
        "test_MSFT": {"metrics": {"total_return": 0.3}},
    }
    path = tmp_path / "results.json"
    path.write_text(json.dumps(results))

    metrics, split, keys = export_eval_to_thesis._aggregate_split_metrics(results)

    assert (split, keys) == ("test", ["test"])
    assert metrics["total_return"] == 0.5
    resolved = load_split_entry(path, "test")
    assert resolved.kind == "pooled"
    assert resolved.entry["metrics"]["total_return"] == 0.5


def test_stale_top_level_benchmark_table_is_not_averaged_in(tmp_path: Path) -> None:
    """X14: an old top-level table must not be counted again beside per_symbol/."""

    def _table(path: Path, value: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"rows": [{"name": "Agent", "sharpe": value}]}))

    _table(tmp_path / "per_symbol" / "AAPL" / "test_AAPL_benchmark_table.json", 1.0)
    _table(tmp_path / "test_AAPL_benchmark_table.json", 5.0)

    table, split = export_eval_to_thesis._load_benchmark_table(tmp_path)

    assert split == "test"
    assert table["benchmark_comparison_table"] == [{"strategy": "Agent", "sharpe": 1.0}]


def test_benchmark_cell_missing_in_one_symbol_is_none(tmp_path: Path) -> None:
    """#1756: one symbol's Sortino was published as the cross-symbol mean."""
    rows = {
        "AAPL": [{"name": "Strategy", "sortino_ratio": None, "sharpe_ratio": 1.0}],
        "META": [{"name": "Strategy", "sortino_ratio": 0.774, "sharpe_ratio": 3.0}],
    }
    for sym, sym_rows in rows.items():
        path = tmp_path / "per_symbol" / sym / f"test_{sym}_benchmark_table.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"rows": sym_rows}))

    table, _ = export_eval_to_thesis._load_benchmark_table(tmp_path)

    assert table["benchmark_comparison_table"] == [
        {"strategy": "Strategy", "sortino_ratio": None, "sharpe_ratio": 2.0}
    ]


def test_pooled_evaluate_benchmark_table_is_loaded(tmp_path: Path) -> None:
    """#1323: a pooled evaluate writes <out>/test_benchmark_table.json."""
    (tmp_path / "test_benchmark_table.json").write_text(
        json.dumps({"rows": [{"name": "Agent", "is_strategy": True, "sharpe": 2.0}]})
    )

    table, split = export_eval_to_thesis._load_benchmark_table(tmp_path)

    assert split == "test"
    assert table["benchmark_comparison_table"] == [{"strategy": "Agent", "sharpe": 2.0}]


def test_run_json_records_the_mlflow_run_behind_the_hyperparams(
    tmp_path: Path, monkeypatch
) -> None:
    """When MLflow's logged effective config supplies the hyperparameters,
    run.json names that run instead of null (#816)."""
    eval_dir = tmp_path / "logs" / "experiment"
    eval_dir.mkdir(parents=True)
    (eval_dir / "results.json").write_text(
        json.dumps({"test": {"metrics": {"total_return": 0.1}}})
    )
    results_root = tmp_path / "thesis-results"
    monkeypatch.setattr(
        export_eval_to_thesis,
        "_parse_args",
        lambda: _args(eval_dir, results_root, allow_stale=True),
    )
    monkeypatch.setattr(
        export_eval_to_thesis,
        "_load_run_hyperparams",
        lambda *a, **k: {"hyperparams_source": "mlflow_effective_config:abc123"},
    )

    assert export_eval_to_thesis.main() == 0
    run_json = json.loads(
        (results_root / "test_experiment" / "latest_finished" / "run.json").read_text()
    )
    assert run_json["run_id"] == "abc123"


def test_hyperparams_follow_the_evaluated_checkpoints_mlflow_run(
    tmp_path: Path, monkeypatch
) -> None:
    """The checkpoint's mlflow_run_id picks the config, not the newest file (#1173)."""
    import yaml

    eval_dir = tmp_path / "output" / "exp"
    eval_dir.mkdir(parents=True)
    ckpt = tmp_path / "logs" / "final.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"x")
    (eval_dir / "evaluated_checkpoint.json").write_text(
        json.dumps({"checkpoint": str(ckpt), "trained_steps": 3000})
    )
    monkeypatch.setattr(
        export_eval_to_thesis,
        "_read_checkpoint",
        lambda path: {"mlflow_run_id": "run_old"},
    )

    def _logged(run_id: str, weight_decay: float) -> None:
        path = tmp_path / "mlruns" / "1" / run_id / "artifacts" / "config"
        path.mkdir(parents=True)
        config = {
            "experiment_name": "pooled_exp",
            "training": {"max_steps": 3000, "actor_weight_decay": weight_decay},
        }
        (path / "effective_config_abc.yaml").write_text(yaml.safe_dump(config))

    _logged("run_old", 1e-6)
    _logged("run_new", 9e-6)  # newer, same budget: the old heuristic picked this

    hyperparams = export_eval_to_thesis._load_run_hyperparams(
        None, tmp_path, eval_dir, "pooled_exp", trained_steps=3000
    )
    assert hyperparams["hyperparams_source"] == "mlflow_effective_config:run_old"


def test_effective_config_newer_than_checkpoint_is_refused(tmp_path: Path) -> None:
    eval_dir = tmp_path / "output" / "exp"
    eval_dir.mkdir(parents=True)
    ckpt = tmp_path / "logs" / "final.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"x")
    cfg = ckpt.parent / "effective_config.yaml"
    cfg.write_text("training: {}\n")
    (eval_dir / "evaluated_checkpoint.json").write_text(
        json.dumps({"checkpoint": str(ckpt), "trained_steps": 1})
    )
    os.utime(ckpt, (1000, 1000))
    os.utime(cfg, (2000, 2000))

    assert export_eval_to_thesis._effective_config_path(eval_dir) == (
        eval_dir / "effective_config.yaml"
    )


def test_refused_effective_config_beside_eval_dir_is_not_returned(
    tmp_path: Path,
) -> None:
    """#1409: evaluate writes into the training log dir by default, so the
    refused file and the eval-dir fallback were the same file."""
    run_dir = tmp_path / "logs" / "exp"
    run_dir.mkdir(parents=True)
    ckpt = run_dir / "final.pt"
    ckpt.write_bytes(b"x")
    cfg = run_dir / "effective_config.yaml"
    cfg.write_text("training: {}\n")
    (run_dir / "evaluated_checkpoint.json").write_text(
        json.dumps({"checkpoint": str(ckpt), "trained_steps": 1})
    )
    os.utime(ckpt, (1000, 1000))
    os.utime(cfg, (2000, 2000))

    assert export_eval_to_thesis._effective_config_path(run_dir) is None


def test_find_plots_prefers_pooled_over_per_symbol_names(tmp_path: Path) -> None:
    """Top-level test_AAPL_* files are one symbol's; pooled ones win (#1174)."""
    for name in ("test_reward_plot.png", "test_action_plot.png"):
        (tmp_path / name).write_bytes(b"pooled")
    for name in ("test_AAPL_reward_plot.png", "test_AAPL_action_plot.png"):
        (tmp_path / name).write_bytes(b"aapl")

    found = export_eval_to_thesis._find_plots([tmp_path])

    assert found["rewards"].read_bytes() == b"pooled"
    assert found["positions"].read_bytes() == b"pooled"


def test_find_plots_ignores_top_level_per_symbol_only(tmp_path: Path) -> None:
    (tmp_path / "test_AAPL_reward_plot.png").write_bytes(b"aapl")

    assert export_eval_to_thesis._find_plots([tmp_path]) == {}


def test_results_without_metrics_do_not_overwrite_the_snapshot(
    tmp_path: Path, monkeypatch
) -> None:
    # Shape left by `evaluate --only plots`: split entries but no metrics dict.
    eval_dir = tmp_path / "logs" / "experiment"
    eval_dir.mkdir(parents=True)
    (eval_dir / "results.json").write_text(
        json.dumps({"test_AAPL": {"plots": {}}, "test_AMZN": {"plots": {}}})
    )
    results_root = tmp_path / "thesis-results"
    snapshot = results_root / "test_experiment" / "latest_finished"
    snapshot.mkdir(parents=True)
    report = snapshot / "evaluation_report.json"
    report.write_text(json.dumps({"sharpe_ratio": 1.23}))
    monkeypatch.setattr(
        export_eval_to_thesis,
        "_parse_args",
        lambda: _args(eval_dir, results_root, allow_stale=False),
    )

    assert export_eval_to_thesis.main() == 1
    assert json.loads(report.read_text()) == {"sharpe_ratio": 1.23}


def test_reexport_rewrites_params_and_latest_metrics(
    tmp_path: Path, monkeypatch
) -> None:
    """#1414: files kept from an older MLflow export mixed two runs' provenance."""
    eval_dir = tmp_path / "logs" / "experiment"
    eval_dir.mkdir(parents=True)
    (eval_dir / "results.json").write_text(
        json.dumps({"test": {"metrics": {"total_return": 0.1}}})
    )
    results_root = tmp_path / "thesis-results"
    snapshot = results_root / "test_experiment" / "latest_finished"
    snapshot.mkdir(parents=True)
    (snapshot / "params.json").write_text(json.dumps({"training_max_steps": 3}))
    (snapshot / "latest_metrics.json").write_text(json.dumps({"total_env_steps": 1}))
    monkeypatch.setattr(
        export_eval_to_thesis,
        "_parse_args",
        lambda: _args(eval_dir, results_root, allow_stale=False),
    )

    assert export_eval_to_thesis.main() == 0
    assert json.loads((snapshot / "params.json").read_text()) == {}
    assert json.loads((snapshot / "latest_metrics.json").read_text()) == {}


def _write_symbol_tables(eval_dir: Path, values: dict[str, float]) -> None:
    for symbol, value in values.items():
        path = eval_dir / "per_symbol" / symbol / f"test_{symbol}_benchmark_table.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "rows": [
                        {"name": "Strategy", "is_strategy": True, "total_return": value}
                    ]
                }
            )
        )


def test_benchmark_table_averages_only_the_metric_source_symbols(
    tmp_path: Path,
) -> None:
    """#1436: a symbol the current evaluate dropped must not enter the mean."""
    _write_symbol_tables(tmp_path, {"AAPL": 0.1, "MSFT": 0.2, "NVDA": 9.0})

    table, split = export_eval_to_thesis._load_benchmark_table(
        tmp_path, source_split="test", source_keys=["test_AAPL", "test_MSFT"]
    )

    assert split == "test"
    row = table["benchmark_comparison_table"][0]
    assert abs(row["total_return"] - 0.15) < 1e-12


def test_pooled_metrics_use_the_pooled_benchmark_table(tmp_path: Path) -> None:
    """#1436: pooled metrics pair with the pooled table, as #1413 does for tests."""
    _write_symbol_tables(tmp_path, {"AAPL": 5.0})
    (tmp_path / "test_benchmark_table.json").write_text(
        json.dumps({"rows": [{"name": "Strategy", "total_return": 0.3}]})
    )

    table, _ = export_eval_to_thesis._load_benchmark_table(
        tmp_path, source_split="test", source_keys=["test"]
    )

    assert table["benchmark_comparison_table"][0]["total_return"] == 0.3


def test_strategy_row_mismatch_flags_stale_tables() -> None:
    """#1436: a Strategy row from an earlier evaluation disagrees with metrics."""
    table = {
        "benchmark_comparison_table": [{"strategy": "Strategy", "total_return": 6.0}]
    }

    assert export_eval_to_thesis._strategy_row_mismatches(
        table, {"total_return": 0.15}
    ) == ["total_return"]
    assert (
        export_eval_to_thesis._strategy_row_mismatches(table, {"total_return": 6.0})
        == []
    )


def test_per_symbol_stash_holds_only_the_exported_entries(
    tmp_path: Path, monkeypatch
) -> None:
    """#1473: a pooled export must not stash per-symbol entries beside it."""
    eval_dir = tmp_path / "logs" / "experiment"
    eval_dir.mkdir(parents=True)
    (eval_dir / "results.json").write_text(
        json.dumps(
            {
                "test": {"metrics": {"total_return": 0.5}},
                "test_AAPL": {"metrics": {"total_return": 0.2}},
                "test_MSFT": {"metrics": {"total_return": 0.9}},
            }
        )
    )
    results_root = tmp_path / "thesis-results"
    monkeypatch.setattr(
        export_eval_to_thesis,
        "_parse_args",
        lambda: _args(eval_dir, results_root, allow_stale=False),
    )

    assert export_eval_to_thesis.main() == 0
    report = json.loads(
        (
            results_root
            / "test_experiment"
            / "latest_finished"
            / "evaluation_report.json"
        ).read_text()
    )
    assert report["__source_keys__"] == ["test"]
    assert "__per_symbol__" not in report


def test_per_symbol_stash_holds_the_aggregated_symbols(
    tmp_path: Path, monkeypatch
) -> None:
    """#1473: per-symbol exports still carry their entries for Table 5."""
    eval_dir = tmp_path / "logs" / "experiment"
    eval_dir.mkdir(parents=True)
    (eval_dir / "results.json").write_text(
        json.dumps(
            {
                "test_AAPL": {"metrics": {"total_return": 0.2}},
                "test_MSFT": {"metrics": {"total_return": 0.9}},
                "test_NVDA": {"plots": {}},
            }
        )
    )
    results_root = tmp_path / "thesis-results"
    monkeypatch.setattr(
        export_eval_to_thesis,
        "_parse_args",
        lambda: _args(eval_dir, results_root, allow_stale=False),
    )

    assert export_eval_to_thesis.main() == 0
    report = json.loads(
        (
            results_root
            / "test_experiment"
            / "latest_finished"
            / "evaluation_report.json"
        ).read_text()
    )
    assert sorted(report["__per_symbol__"]) == ["test_AAPL", "test_MSFT"]


def test_scenario_path_forms_normalize_to_the_scenario_name() -> None:
    """#1477: a path-form scenario must map to the same snapshot and eval dir."""
    from trading_rl.config import scenario_experiment_name

    name = "pooled/td3_x_dsr"
    for form in (
        name,
        f"{name}/",
        f"src/configs/scenarios/{name}",
        f"src/configs/scenarios/{name}/",
        f"./src/configs/scenarios/{name}/train.yaml",
    ):
        canonical = export_eval_to_thesis._canonical_scenario(form)
        assert canonical == name, form
        assert canonical.replace("/", "_") == scenario_experiment_name(form)


def test_plots_older_than_the_evaluated_checkpoint_are_not_exported(
    tmp_path: Path, monkeypatch
) -> None:
    """Issue #1582: evaluate --only metrics leaves the previous plots in place."""
    eval_dir = tmp_path / "logs" / "experiment"
    results_file = _write_results(
        eval_dir, {"test": {"metrics": {"total_return": 0.1}}}, None
    )
    for name in ("reward", "action", "portfolio_value"):
        _touch(eval_dir / f"test_{name}_plot.png", 1_000_000_000_000_000_000)
    checkpoint = eval_dir / "x_checkpoint_step_500000.pt"
    _touch(checkpoint, 1_100_000_000_000_000_000)
    (eval_dir / "evaluated_checkpoint.json").write_text(
        json.dumps({"checkpoint": str(checkpoint), "trained_steps": 500_000})
    )
    _touch(results_file, 1_200_000_000_000_000_000)
    results_root = tmp_path / "thesis-results"
    monkeypatch.setattr(
        export_eval_to_thesis,
        "_parse_args",
        lambda: _args(eval_dir, results_root, allow_stale=False),
    )

    assert export_eval_to_thesis.main() == 0
    snapshot = results_root / "test_experiment" / "latest_finished"
    run = json.loads((snapshot / "run.json").read_text())
    assert run["evaluation_plots"] == {}


def test_find_plots_keeps_plots_written_after_the_checkpoint(tmp_path: Path) -> None:
    for name in ("test_reward_plot.png", "test_action_plot.png"):
        _touch(tmp_path / name, 2_000_000_000)

    found = export_eval_to_thesis._find_plots([tmp_path], not_before=1.0)
    assert set(found) == {"rewards", "positions"}
    assert export_eval_to_thesis._find_plots([tmp_path], not_before=3.0) == {}


def test_training_results_read_training_benchmark_table(tmp_path: Path) -> None:
    """Issue #1583: an earlier evaluate's val tables shadowed training's test one."""

    def table(path: Path, strategy: float, bench: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "rows": [
                        {"name": "Strategy", "total_return": strategy},
                        {"name": "buy_and_hold", "total_return": bench},
                    ]
                }
            )
        )

    eval_dir = tmp_path / "eval"
    for sym in ("AAPL", "MSFT"):
        for split in ("val", "test"):
            table(
                eval_dir / "per_symbol" / sym / f"{split}_{sym}_benchmark_table.json",
                9.0,
                8.0,
            )
    table(eval_dir / "benchmark_tables" / "test_benchmark_table.json", 0.05, 0.02)

    got, split = export_eval_to_thesis._load_benchmark_table(
        eval_dir,
        include_training_tables=True,
        source_split="test",
        source_keys=["test"],
    )
    assert split == "test"
    assert got["benchmark_comparison_table"][0] == {
        "strategy": "Strategy",
        "total_return": 0.05,
    }


def test_main_refuses_stale_results_in_a_separate_eval_dir(
    tmp_path: Path, monkeypatch
) -> None:
    """Issue #1584: evaluate --output elsewhere hid the newer checkpoint."""
    train_dir = tmp_path / "train_logdir"
    evaluated = train_dir / "x_checkpoint_step_100000.pt"
    _touch(evaluated, 1_000_000_000)
    eval_dir = tmp_path / "eval_results"
    results_file = _write_results(
        eval_dir, {"test": {"metrics": {"total_return": 0.1}}}, None
    )
    (eval_dir / "evaluated_checkpoint.json").write_text(
        json.dumps({"checkpoint": str(evaluated), "trained_steps": 100_000})
    )
    _touch(results_file, 2_000_000_000)
    _touch(train_dir / "x_checkpoint_step_3000000.pt", 3_000_000_000)
    results_root = tmp_path / "thesis-results"
    monkeypatch.setattr(
        export_eval_to_thesis,
        "_parse_args",
        lambda: _args(eval_dir, results_root, allow_stale=False),
    )

    assert export_eval_to_thesis.main() == 1
    assert not results_root.exists()


def test_partially_finite_metric_is_not_averaged_over_a_subset(tmp_path: Path) -> None:
    """#1320: a per-symbol mean must cover every symbol it is labelled with.

    Sortino is NaN (or null) on symbols with no losing bar; averaging the
    finite remainder published one symbol's value as the mean of three.
    """
    from trading_rl.evaluation.results_io import load_split_entry

    results = {
        "test_AAPL": {
            "metrics": {"total_return": 0.1, "sortino_ratio": None},
            "benchmarks": {"buy_and_hold": {"total_return": 0.2}},
        },
        "test_META": {
            "metrics": {"total_return": 0.2, "sortino_ratio": 0.774},
            "benchmarks": {"buy_and_hold": {"total_return": 0.4}},
        },
        "test_MSFT": {
            "metrics": {"total_return": 0.3, "sortino_ratio": float("nan")},
            "benchmarks": {},
        },
    }
    path = tmp_path / "results.json"
    path.write_text(json.dumps(results))

    metrics, split, keys = export_eval_to_thesis._aggregate_split_metrics(results)

    assert (split, len(keys)) == ("test", 3)
    assert abs(metrics["total_return"] - 0.2) < 1e-12
    assert metrics["sortino_ratio"] is None

    resolved = load_split_entry(path, "test")
    assert resolved.symbols == ["AAPL", "META", "MSFT"]
    assert abs(resolved.entry["metrics"]["total_return"] - 0.2) < 1e-12
    assert "sortino_ratio" not in resolved.entry["metrics"]
    # A nested leaf missing on one symbol is just as partial.
    assert "total_return" not in resolved.entry["benchmarks"].get("buy_and_hold", {})


def test_relative_evaluate_checkpoint_is_found_from_another_cwd(
    tmp_path: Path, monkeypatch
) -> None:
    """#1951: a cwd-relative --checkpoint disabled the newer-checkpoint guard."""
    from trading_rl.trainers.checkpointing import record_evaluated_checkpoint

    train = tmp_path / "train"
    work = tmp_path / "work"
    eval_dir = tmp_path / "eval"
    for d in (train, work, eval_dir):
        d.mkdir()
    old = train / "x_checkpoint_step_100000.pt"
    old.write_bytes(b"old")
    monkeypatch.chdir(work)
    record_evaluated_checkpoint(eval_dir, Path("../train") / old.name, 100000)
    results_file = eval_dir / "results.json"
    results_file.write_text("{}")
    newer = train / "x_checkpoint_step_3000000.pt"
    newer.write_bytes(b"new")
    os.utime(results_file, (1, 1))

    monkeypatch.chdir(tmp_path)
    evaluated = export_eval_to_thesis._evaluated_checkpoint(eval_dir)

    assert evaluated == old.resolve()
    assert export_eval_to_thesis._newer_checkpoint(results_file, evaluated) == newer
