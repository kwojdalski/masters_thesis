"""Regressions found by the December 2026 audit of the CLI and export tools."""

from __future__ import annotations

import importlib
import io
import runpy
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import typer
from rich.console import Console
from typer.testing import CliRunner

from cli.commands.data_generator_command import DataGeneratorCommand
from cli.commands.peek_command import PeekCommand
from cli.commands.scenarios_command import ScenariosCommand, ScenariosParams
from masters_thesis import experiments
from masters_thesis.export import stages as _stages  # noqa: F401  (registers stages)
from masters_thesis.export.registry import ThesisExportRegistry
from mcp_server.support import require_force_for_delete
from scripts import export_all_to_thesis, export_eval_to_thesis
from trading_rl.config import EXPERIMENT_OUTPUT_DIR

_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app():
    return runpy.run_path(str(_ROOT / "src" / "cli.py"))["app"]


def _console() -> Console:
    return Console(file=io.StringIO(), width=200)


@pytest.mark.parametrize("name", ThesisExportRegistry.names())
def test_export_stage_arguments_parse(name: str, monkeypatch) -> None:
    """A stage missing a required argument aborts every local render."""
    stage = next(s for s in ThesisExportRegistry.stages() if s.name == name)
    script, *args = stage.command[stage.command.index("python") + 1 :]
    module = runpy.run_path(str(_ROOT / script))
    parse = module.get("_parse_args")
    if parse is None:
        pytest.skip("script takes no arguments")
    monkeypatch.setattr(sys, "argv", [script, *args])

    parse()


def test_failed_exports_are_not_reported_as_success(monkeypatch) -> None:
    assert export_all_to_thesis.EXIT_NO_RESULTS == export_eval_to_thesis.EXIT_NO_RESULTS
    monkeypatch.setattr(sys, "argv", ["export_all", "--hypothesis", "h4"])

    codes = {"failed": 1, "missing": export_all_to_thesis.EXIT_NO_RESULTS, "fine": 0}
    outcome = {}
    for label, code in codes.items():
        monkeypatch.setattr(
            export_all_to_thesis, "_export_scenario", lambda _s, c=code: c
        )
        outcome[label] = export_all_to_thesis.main()

    assert outcome == {"failed": 1, "missing": 0, "fine": 0}


def test_results_with_negative_infinity_load(tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    path.write_text('{"a": -Infinity, "b": NaN, "c": 1.5, "d": "NaN text"}')

    assert export_eval_to_thesis._load_results_json(path) == {
        "a": None,
        "b": None,
        "c": 1.5,
        "d": "NaN text",
    }


def test_runs_are_written_where_they_are_read() -> None:
    full = experiments._load_experiment_set("full")

    assert full.output_root == _ROOT / EXPERIMENT_OUTPUT_DIR


def test_runner_commands_are_accepted_by_the_cli(app, monkeypatch, tmp_path) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(experiments, "_run_tee", lambda cmd, _log: commands.append(cmd))
    monkeypatch.setattr(
        experiments.subprocess,
        "run",
        lambda cmd, **_: commands.append(cmd) or SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(experiments, "_log_file", lambda *_: tmp_path / "x.log")
    args = experiments.RunArgs(
        experiment_set=SimpleNamespace(output_root=tmp_path, overrides=[]),
        verbose=True,
        overrides=["training.max_steps=7000"],
    )
    experiments._check_guardrails(["btc/x"], args)
    experiments._train_all(["btc/x"], args)
    experiments._evaluate_all(["btc/x"], ["metrics"], args)

    assert len(commands) == 3
    for command in commands:
        assert "training.max_steps=7000" in command
        cli_args = command[len(experiments._CLI) :]
        # --help is eager: it prints after options are parsed, without running.
        result = CliRunner().invoke(app, [*cli_args, "--help"])
        assert result.exit_code == 0, result.output
        assert "No such option" not in result.output


def test_guardrails_fail_for_a_config_that_does_not_load(app) -> None:
    scenario = "pooled/td3_h2_fees_0_dsr"
    result = CliRunner().invoke(
        app, ["guardrail", "check", scenario, "--config-override", "training.bogus=1"]
    )

    assert result.exit_code == 1


def test_scenarios_are_matched_by_scenario_not_file_name(tmp_path, monkeypatch) -> None:
    root = tmp_path / "src" / "configs" / "scenarios"
    for name in ("btc/td3", "sine/ppo"):
        (root / name).mkdir(parents=True)
        (root / name / "train.yaml").write_text("{}")
    monkeypatch.chdir(tmp_path)
    console = _console()

    def _dry_run(pattern: str) -> str:
        console.file = io.StringIO()
        with pytest.raises(Exception):  # noqa: B017 -- typer.Exit
            ScenariosCommand(console).execute(
                ScenariosParams(delete=pattern, dry_run=True)
            )
        return console.file.getvalue()

    assert "btc/td3/train.yaml" in _dry_run("btc")
    assert "sine" not in _dry_run("btc")
    assert "No scenarios matched" in _dry_run("train")


def test_scenarios_fail_when_root_is_missing(tmp_path, monkeypatch) -> None:
    """#1740: a missing scenario root returned normally (MCP ok=True)."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(typer.Exit) as exc:
        ScenariosCommand(_console()).execute(ScenariosParams())
    assert exc.value.exit_code == 1


def test_data_generator_accepts_a_scenario_directory(monkeypatch) -> None:
    monkeypatch.chdir(_ROOT)
    path = DataGeneratorCommand(_console())._resolve_config_path(
        "sine_wave/ppo_no_trend_tradingenv"
    )

    assert path.name == "train.yaml"


def test_mcp_purge_needs_force() -> None:
    with pytest.raises(ValueError, match="force"):
        require_force_for_delete(None, False, False, False, purge=True)


def test_mcp_delete_rejects_pattern_with_delete_all() -> None:
    """Issue #1524: a pattern plus delete_all must not widen to everything."""
    with pytest.raises(ValueError, match="not both"):
        require_force_for_delete("expA", True, True, False)


def test_peek_correlates_features_with_their_own_rows() -> None:
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 500)))
    # The feature known at t is paired with the return from t to t+1; pairing
    # it with the return that ended at t would be look-ahead (#1099).
    own_return = np.r_[np.diff(np.log(close)), 0.0]
    dataset = SimpleNamespace(
        train_df=pd.DataFrame({"close": close, "feature_r": own_return}),
        feature_columns=["feature_r"],
    )
    config = SimpleNamespace(
        env=SimpleNamespace(price_column="close", feature_columns=None),
        data=SimpleNamespace(data_path="unused: filtering changed the row order"),
    )

    table = PeekCommand(_console())._print_reward_correlations(dataset, config, 0)

    assert table.set_index("feature").loc["feature_r", "pearson"] == pytest.approx(1.0)


def test_peek_falls_back_to_close_when_price_column_is_unset() -> None:
    """#1296: EnvConfig.price_column defaults to None, not 'close'."""
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 200)))
    dataset = SimpleNamespace(
        train_df=pd.DataFrame({"close": close, "feature_r": rng.normal(size=200)}),
        feature_columns=["feature_r"],
    )
    config = SimpleNamespace(
        env=SimpleNamespace(price_column=None, feature_columns=None),
        data=SimpleNamespace(data_path="unused"),
    )

    table = PeekCommand(_console())._print_reward_correlations(dataset, config, 0)

    assert table is not None and "feature_r" in set(table["feature"])


def test_exported_plots_belong_to_the_scenario(tmp_path: Path) -> None:
    own = tmp_path / "per_symbol" / "AAPL"
    own.mkdir(parents=True)
    (own / "test_AAPL_reward_plot.png").write_bytes(b"own")

    found = export_eval_to_thesis._find_plots([tmp_path, own])

    assert found["rewards"].read_bytes() == b"own"
    source = Path(export_eval_to_thesis.__file__).read_text()
    assert 'repo_root / "eval_results"' not in source


def test_installed_commands_exist() -> None:
    """``train-agent`` pointed at a module that does not exist."""
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text())
    for target in project["project"]["scripts"].values():
        module, attribute = target.split(":")
        assert hasattr(importlib.import_module(module), attribute)


def test_peek_warmup_ignores_the_normalizer_window(tmp_path: Path) -> None:
    """#1332: the running z-score window is not an indicator warm-up."""
    features = tmp_path / "f.yaml"
    features.write_text(
        "features:\n"
        '  - name: "lag1"\n'
        '    feature_type: "return_lag"\n'
        "    normalize: true\n"
        "    normalization_method: running\n"
        "    params:\n"
        '      column: "close"\n'
        "      lag: 1\n"
    )
    config = SimpleNamespace(data=SimpleNamespace(feature_config=str(features)))

    assert PeekCommand(_console())._detect_warmup(config) == 0


def test_options_are_spelled_with_hyphens(app) -> None:
    def _commands(command):
        yield command
        for child in getattr(command, "commands", {}).values():
            yield from _commands(child)

    for command in _commands(typer.main.get_command(app)):
        for parameter in command.params:
            assert "_" not in parameter.opts[0] or parameter.opts[0].isidentifier()


def test_data_generate_passes_legacy_ohlc_to_the_drift_generator() -> None:
    """#1271: the CLI route dropped the legacy_ohlc pin of the drift configs."""
    from cli.commands.data_generator_command import UpwardDriftParams

    command = DataGeneratorCommand(_console())
    pinned = command._collect_upward_drift_params(
        UpwardDriftParams(), {"legacy_ohlc": True}
    )
    default = command._collect_upward_drift_params(UpwardDriftParams(), {})

    assert pinned["legacy_ohlc"] is True and default["legacy_ohlc"] is False


def test_data_generate_rejects_options_the_pattern_drops() -> None:
    """#1292: pattern options were silently ignored for most config patterns."""
    from cli.commands.data_generator_command import SineWaveParams, UpwardDriftParams

    reject = DataGeneratorCommand._reject_unused_pattern_options
    with pytest.raises(typer.BadParameter, match="--base-price"):
        reject(SineWaveParams(base_price=100.0), UpwardDriftParams(), "mean_reversion")
    with pytest.raises(typer.BadParameter, match="--volatility"):
        reject(
            SineWaveParams(volatility=0.05),
            UpwardDriftParams(enabled=True),
            "upward_drift",
        )
    # Options the pattern uses, and no options at all, pass.
    reject(SineWaveParams(volatility=0.05), UpwardDriftParams(), "random_walk")
    reject(SineWaveParams(), UpwardDriftParams(), "mean_reversion")


def test_data_generate_kind_must_match_the_config_pattern() -> None:
    """#1378: --kind contradicting any config pattern is an error."""
    derive = DataGeneratorCommand(_console())._derive_generation_flags
    for pattern in ("random_walk", "mean_reversion", "trending", "hft_sine_wave_lob"):
        with pytest.raises(typer.BadParameter, match="--kind"):
            derive(True, False, pattern)
    assert derive(False, False, "random_walk") == (False, False)
