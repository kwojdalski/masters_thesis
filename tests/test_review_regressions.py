"""Gaps a review found in the December 2026 bug fixes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from cli.services.training_config_service import (
    TrainingConfigRequest,
    TrainingConfigService,
)
from masters_thesis import experiments
from scripts import export_eval_to_thesis
from trading_rl.config import EXPERIMENT_OUTPUT_DIR, ExperimentConfig
from trading_rl.config_guardrails_checks import Severity, check_config_guardrails
from trading_rl.constants import BenchmarkName
from trading_rl.continuous_action_wrapper import executed_positions
from trading_rl.data.cache import _feature_cache_key
from trading_rl.data_fetchers.stock_fetcher import StockDataFetcher
from trading_rl.data_loading import load_memmap_paths, save_symbol_memmap
from trading_rl.envs.builder import AlgorithmicEnvironmentBuilder, EnvBuildParams
from trading_rl.evaluation.evaluator import (
    EvaluatorEnvConfig,
    StrategyEvaluator,
    StrategyEvaluatorConfig,
)
from trading_rl.evaluation.results_io import load_run_entry
from trading_rl.evaluation.statistical_benchmarks import (
    build_benchmark_comparison_table,
)
from trading_rl.evaluation.statistical_test_registry import SharpeBootstrapTest
from trading_rl.features.base import FeatureConfig
from trading_rl.features.groups import FeatureGroupResolver
from trading_rl.features.selector import FeatureSelector
from trading_rl.signals import sigint_as_keyboard_interrupt
from trading_rl.trainers.checkpointing import (
    CheckpointManager,
    experiment_checkpoints,
    record_evaluated_checkpoint,
)

_SCENARIOS = Path(__file__).resolve().parents[1] / "src" / "configs" / "scenarios"


def test_runner_evaluates_the_policy_it_just_trained(tmp_path: Path) -> None:
    old, new = tmp_path / "old_checkpoint.pt", tmp_path / "new_checkpoint.pt"
    torch.save({"total_count": 3_000_000}, old)
    torch.save({"total_count": 2_000}, new)
    os.utime(old, (1_000, 1_000))
    os.utime(new, (3_000, 3_000))
    flags = experiments._checkpoint_flags

    trained = flags(tmp_path, SimpleNamespace(trained_since=2_000.0))
    assert trained == ["--checkpoint", str(new)]
    assert flags(tmp_path, SimpleNamespace(trained_since=None)) == []


def test_final_checkpoints_are_found_by_experiment(tmp_path: Path) -> None:
    files = {
        "mine_checkpoint_step_5.pt": "mine",
        "amber-fox_checkpoint.pt": "mine",
        "blue-owl_checkpoint.pt": "other",
    }
    for name, experiment in files.items():
        torch.save({"mlflow_experiment_name": experiment}, tmp_path / name)

    found = {path.name for path in experiment_checkpoints(tmp_path, "mine")}

    assert found == {"mine_checkpoint_step_5.pt", "amber-fox_checkpoint.pt"}


def test_baseline_draws_have_the_length_of_one_trial(monkeypatch) -> None:
    rng = np.random.default_rng(0)
    strategy, pooled = rng.normal(0, 1, 50), rng.normal(0, 1, 500)
    test, sizes = SharpeBootstrapTest(), []
    compute = test.compute_metric
    monkeypatch.setattr(
        test, "compute_metric", lambda r: sizes.append(len(r)) or compute(r)
    )

    test.run(strategy, pooled, n_bootstrap=5, seed=0)

    assert sizes[2:] == [50] * 10  # the first two are the observed samples


def test_comparison_table_averages_random_metrics_over_trials() -> None:
    rng = np.random.default_rng(0)
    trials = [rng.normal(0, 0.01, 500) for _ in range(20)]

    *_, row = build_benchmark_comparison_table(np.zeros(500), {}, random_trials=trials)

    assert row["strategy"] == BenchmarkName.RANDOM_ACTIONS
    assert row["annualized_volatility"] == pytest.approx(0.01 * np.sqrt(252), rel=0.05)


def test_interrupt_guard_works_in_a_worker_thread() -> None:
    outcome: list[str] = []

    def _run() -> None:
        with sigint_as_keyboard_interrupt():
            outcome.append("ran")

    thread = threading.Thread(target=_run)
    thread.start()
    thread.join()

    assert outcome == ["ran"]


def test_metrics_export_without_a_test_benchmark_table(
    tmp_path: Path, monkeypatch
) -> None:
    """H5 runs have test metrics but only train/val benchmark tables."""
    run = tmp_path / "run"
    (run / "benchmark_tables").mkdir(parents=True)
    (run / "results.json").write_text('{"test": {"metrics": {"total_return": 0.1}}}')
    (run / "benchmark_tables" / "val_benchmark_table.json").write_text(
        '{"rows": [{"name": "twap", "total_return": 0.2}]}'
    )
    out = tmp_path / "snapshots"
    argv = ["x", "--output-dir", str(run), "--thesis-results-root", str(out)]
    monkeypatch.setattr(sys, "argv", argv)

    assert export_eval_to_thesis.main() == 0

    assert list(out.rglob("evaluation_report.json"))
    assert not list(out.rglob("statistical_tests.json"))


@pytest.mark.parametrize(
    "name", ["synthetic/mean_reversion", "synthetic/upward_trend_ddpg"]
)
def test_repaired_scenarios_pass_the_guardrails(name: str) -> None:
    findings = check_config_guardrails(ExperimentConfig.load(_SCENARIOS / name))

    assert not [f.message for f in findings if f.severity == Severity.FATAL]


def _shards(directory: Path, n_files: int, n_rows: int = 100) -> None:
    for i in range(n_files):
        frame = pd.DataFrame(
            {"close": np.arange(n_rows, dtype=float)},
            index=pd.date_range("2026-03-02", periods=n_rows, freq="s"),
        )
        save_symbol_memmap(frame, directory, str(i), symbol=f"S{i}")


def test_training_env_reads_only_this_configs_files_and_rows(tmp_path: Path) -> None:
    _shards(tmp_path, n_files=12)
    config = ExperimentConfig()
    config.data.memmap_dir = str(tmp_path)
    config.data.data_paths = ["a", "b", "c"]
    config.data.train_size = 50
    config.data.warmup_rows = 10

    def _paths():
        params = EnvBuildParams.from_config(config)
        return AlgorithmicEnvironmentBuilder()._resolve_memmap_paths(params)

    assert [(p.symbol, p.n_rows) for p in _paths()] == [
        ("S0", 40),
        ("S1", 40),
        ("S2", 40),
    ]

    config.data.val_data_paths = ["v"]  # per-day mode trains on whole files
    assert [p.n_rows for p in _paths()] == [100] * 3


def test_memmap_writes_leave_no_partial_files(tmp_path: Path) -> None:
    _shards(tmp_path, n_files=1)
    _shards(tmp_path, n_files=1, n_rows=30)

    assert load_memmap_paths(tmp_path)[0].n_rows == 30
    assert not [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_reports_average_over_seeds(
    tmp_path: Path,
) -> None:
    for name, sharpe in (("seed_42", 1.0), ("seed_43", 3.0)):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / "results.json").write_text(
            json.dumps({"test": {"metrics": {"sharpe_ratio": sharpe}}})
        )

    entry = load_run_entry(tmp_path, "test")

    assert entry.entry["metrics"]["sharpe_ratio"] == 2.0
    assert entry.label == "pooled, 2 seeds"


_TINY_RUN = """
import sys
import numpy as np, pandas as pd
from pathlib import Path
from trading_rl.config import ExperimentConfig
from trading_rl.train_trading_agent import build_training_context

root, algorithm = Path(sys.argv[1]), sys.argv[2]
close = 100 + np.random.default_rng(0).normal(0, 0.4, 400).cumsum()
frame = pd.DataFrame({c: close for c in ("open", "high", "low", "close")})
frame["volume"] = 1.0
frame.index = pd.date_range("2024-01-01", periods=400, freq="h")
frame.to_parquet(root / "d.parquet")
(root / "f.yaml").write_text(
    "features:\\n  - {name: x, feature_type: return_lag, params: {column: close, lag: 1}}\\n"
)
config = ExperimentConfig.from_dict({
    "data": {"data_path": str(root / "d.parquet"), "train_size": 200,
             "validation_size": 100, "feature_config": str(root / "f.yaml"),
             "feature_cache_dir": None, "warmup_rows": 0},
    "env": {"backend": "tradingenv", "price_column": "close",
            "feature_columns": ["feature_x"]},
    "training": {"algorithm": algorithm, "max_steps": 300, "frames_per_batch": 100,
                 "init_rand_steps": 100, "sample_size": 32, "optim_steps_per_batch": 1,
                 "eval_interval": 0, "ipc_enabled": False, "ppo": {"entropy_bonus": 0.0}},
    "logging": {"log_dir": str(root / "logs")},
})
context = build_training_context(config, create_mlflow_callback=False)
context["trainer"].train()
assert context["trainer"].total_count == 300
"""


@pytest.mark.parametrize("algorithm", ["SAC", "PPO"])
def test_algorithm_trains_in_a_fresh_process(tmp_path: Path, algorithm: str) -> None:
    """SAC needed another trainer first; PPO crashed with a zero entropy weight."""
    result = subprocess.run(  # noqa: S603 -- fixed interpreter and script
        [sys.executable, "-c", _TINY_RUN, str(tmp_path), algorithm],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr[-2_000:]


def test_reported_positions_are_the_executed_ones() -> None:
    raw = np.array([-0.9, -0.2, 0.2, 0.9])

    assert executed_positions(raw, [-1, 0, 1], [-0.33, 0.33]).tolist() == [-1, 0, 0, 1]

    config = StrategyEvaluatorConfig(
        backend="gym_trading_env.continuous",
        env=EvaluatorEnvConfig(positions=[-1, 1], continuous_action_thresholds=(0.0,)),
    )
    evaluator = StrategyEvaluator(env_factory=None, policy=None, config=config)
    positions = evaluator._extract_last_positions(torch.tensor(raw)[:, None], 4)
    assert positions == [-1, -1, 1, 1]


def test_epsilon_survives_every_route(tmp_path: Path) -> None:
    feature = {
        "name": "x",
        "feature_type": "return_lag",
        "normalization_epsilon": yaml.safe_load("1e-12"),  # a str in PyYAML
    }
    assert FeatureConfig(**feature).normalization_epsilon == 1e-12
    config = FeatureGroupResolver._dict_to_feature_config(feature)
    assert config.normalization_epsilon == 1e-12

    path = FeatureSelector.write_selected_yaml(
        SimpleNamespace(selected_configs=[config]),
        tmp_path / "selected.yaml",
    )
    (written,) = yaml.safe_load(path.read_text())["features"]
    assert float(written["normalization_epsilon"]) == 1e-12


def test_cache_key_tracks_train_size_when_statistics_carry_over(tmp_path: Path) -> None:
    data = tmp_path / "d.parquet"
    data.touch()

    def _keys_differ(reset: bool) -> bool:
        feature = FeatureConfig(
            name="x", feature_type="return_lag", reset_on_session_break=reset
        )
        pipeline = SimpleNamespace(feature_configs=[feature])
        keys = {
            _feature_cache_key(str(data), None, pipeline, train_size=n)
            for n in (600, 1_800)
        }
        return len(keys) == 2

    assert _keys_differ(reset=False)
    assert not _keys_differ(reset=True)


def test_book_data_without_trades_gives_no_bars(tmp_path: Path) -> None:
    events = pd.DataFrame(
        {"action": ["A"], "price": [1.0], "volume": [1], "symbol": ["X"]},
        index=pd.DatetimeIndex(["2026-03-02 14:30"], tz="UTC"),
    )

    bars = StockDataFetcher(output_dir=str(tmp_path))._convert_to_ohlcv(
        events, "mbp-10", "1h"
    )

    assert bars.empty


def test_resuming_a_sweep_continues_that_trial(tmp_path: Path) -> None:
    trial = tmp_path / "seed_11"
    trial.mkdir()
    (trial / "run_checkpoint_step_900.pt").touch()
    config = ExperimentConfig()
    config.experiment_name = "run"
    config.logging.log_dir = str(tmp_path)
    request = TrainingConfigRequest(scenario="x", from_last_checkpoint=True)

    TrainingConfigService._resolve_checkpoint(config, request)

    assert config.logging.log_dir == str(trial)
    assert config.seed == 11


def _save_checkpoint(path: Path, run_id: str, steps: int, mtime: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mlflow_run_id": run_id,
            "total_count": steps,
            "mlflow_experiment_name": "run",
        },
        path,
    )
    os.utime(path, (mtime, mtime))
    return path


def test_resume_continues_the_interrupted_run_not_a_longer_finished_one(
    tmp_path: Path,
) -> None:
    _save_checkpoint(tmp_path / "seed_10" / "trial_0_checkpoint.pt", "a", 600, 100)
    expected = _save_checkpoint(
        tmp_path / "seed_11" / "run_checkpoint_interrupt_step_300_x.pt", "b", 300, 200
    )
    _save_checkpoint(tmp_path / "seed_11" / "run_checkpoint_step_200.pt", "b", 200, 150)
    config = ExperimentConfig()
    config.experiment_name = "run"
    config.logging.log_dir = str(tmp_path)

    for request in (
        TrainingConfigRequest(scenario="x", from_last_checkpoint=True),
        TrainingConfigRequest(scenario="x", from_checkpoint=expected),
    ):
        config.logging.log_dir, config.seed = str(tmp_path), 10
        assert TrainingConfigService._resolve_checkpoint(config, request) == expected
        assert (config.logging.log_dir, config.seed) == (str(expected.parent), 11)


def test_reports_use_whichever_evaluation_is_newer(tmp_path: Path) -> None:
    run = tmp_path / "td3"

    def _write(directory: Path, sharpe: float, mtime: int) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "results.json"
        path.write_text(json.dumps({"test": {"metrics": {"sharpe_ratio": sharpe}}}))
        os.utime(path, (mtime, mtime))

    def _sharpe() -> float:
        return load_run_entry(run, "test").entry["metrics"]["sharpe_ratio"]

    _write(run / "seed_1", 1.0, 100)
    _write(run / "seed_2", 3.0, 100)
    assert _sharpe() == 2.0
    _write(run, -9.0, 200)
    assert _sharpe() == -9.0
    _write(tmp_path / "pooled_td3" / "seed_1", 5.0, 300)  # plain `cli.py train`
    assert _sharpe() == 5.0


def test_export_reports_the_steps_of_the_evaluated_policy(
    tmp_path: Path, monkeypatch
) -> None:
    run = tmp_path / EXPERIMENT_OUTPUT_DIR / "short"
    run.mkdir(parents=True)
    (run / "old_checkpoint_step_1024.pt").touch()
    (run / "results.json").write_text('{"test": {"metrics": {"total_return": 0.1}}}')
    record_evaluated_checkpoint(run, run / "new_checkpoint.pt", 512)
    scenario = tmp_path / "src/configs/scenarios/pooled/short"
    scenario.mkdir(parents=True)
    (scenario / "train.yaml").write_text("training: {algorithm: TD3, max_steps: 9000}")
    out = tmp_path / "out"
    argv = ["x", "--scenario", "pooled/short", "--thesis-results-root", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(export_eval_to_thesis, "_repo_root", lambda: tmp_path)

    assert export_eval_to_thesis.main() == 0

    (path,) = out.rglob("hyperparams.json")
    assert json.loads(path.read_text())["max_steps"] == 512


def test_resuming_from_a_final_checkpoint_still_drops_the_old_buffer(
    tmp_path: Path,
) -> None:
    periodic = _save_checkpoint(tmp_path / "run_checkpoint_step_600.pt", "a", 600, 1)
    other = _save_checkpoint(tmp_path / "run_checkpoint_step_900.pt", "b", 900, 1)
    final = _save_checkpoint(tmp_path / "amber-fox_checkpoint.pt", "a", 600, 2)
    manager = CheckpointManager(tmp_path, "run", interval=100)
    for path in (periodic, other):
        manager.buffer_dir(path).mkdir()

    manager.continue_from(final)
    manager.maybe_save(1_000, lambda _path: None)

    assert not manager.buffer_dir(periodic).exists()
    assert manager.buffer_dir(other).exists()  # belongs to another run


def test_continue_from_accepts_an_absolute_path_with_a_relative_log_dir(
    tmp_path: Path, monkeypatch
) -> None:
    periodic = _save_checkpoint(tmp_path / "run_checkpoint_step_600.pt", "a", 600, 1)
    manager = CheckpointManager(Path("."), "run", interval=100)
    monkeypatch.chdir(tmp_path)
    manager.buffer_dir(periodic).mkdir()

    manager.continue_from(periodic)
    manager.maybe_save(1_000, lambda _path: None)

    assert not manager.buffer_dir(periodic).exists()


def test_checkpoint_delete_removes_the_meta_sidecar(tmp_path: Path) -> None:
    import typer
    from rich.console import Console

    from cli.commands.checkpoints_command import (
        CheckpointsCommand,
        CheckpointsParams,
    )
    from trading_rl.evaluation.asset_meta import meta_path

    ckpt = tmp_path / "amber-fox_checkpoint.pt"
    ckpt.write_bytes(b"x")
    meta_path(ckpt).write_text("{}")

    with pytest.raises(typer.Exit):
        CheckpointsCommand(Console()).execute(
            CheckpointsParams(log_dir=tmp_path, delete="amber-fox", force=True)
        )

    assert not ckpt.exists()
    assert not meta_path(ckpt).exists()


def test_resume_without_scenario_is_rejected() -> None:
    from cli.services.training_config_service import (
        TrainingConfigRequest,
        TrainingConfigService,
    )

    request = TrainingConfigRequest(from_checkpoint=Path("x.pt"))
    with pytest.raises(ValueError, match="SCENARIO"):
        TrainingConfigService._load(request, lambda *a, **k: None)
