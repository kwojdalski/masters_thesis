"""Command-line names: the convention, the documentation and the old spellings."""

from __future__ import annotations

import re
import runpy
import shlex
import sys
from pathlib import Path

import click
import pytest
import typer
from typer.testing import CliRunner

import cli.commands as commands
from cli.legacy import POSITIONAL, rename_command, rename_options
from masters_thesis import experiments

_ROOT = Path(__file__).resolve().parents[2]
_GROUPED = {
    "Artifacts",
    "Attach",
    "Checkpoints",
    "CollectResults",
    "DataGenerator",
    "Evaluate",
    "Experiment",
    "Experiments",
    "FeatureResearch",
    "Peek",
    "Ps",
    "Scenarios",
    "Training",
    "ValidateData",
    "Validation",
}


@pytest.fixture(scope="module")
def app():
    return runpy.run_path(str(_ROOT / "src" / "cli.py"))["app"]


@pytest.fixture
def run(app, monkeypatch):
    """Return what a command line would execute, without executing it."""
    calls: list[tuple] = []
    for name in _GROUPED:
        monkeypatch.setattr(
            getattr(commands, f"{name}Command"),
            "execute",
            lambda _self, *args, _name=name: calls.append((_name, args)),
        )
    monkeypatch.chdir(_ROOT)

    def _run(line: str) -> tuple[list[tuple], str]:
        calls.clear()
        result = CliRunner().invoke(app, shlex.split(line))
        assert result.exit_code == 0, f"{line}\n{result.output}"
        return list(calls), result.output

    return _run


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("ps", "run list"),
        ("attach abc --watch", "run status abc --watch"),
        ("checkpoints", "checkpoint list"),
        ("checkpoints --delete x --force", "checkpoint remove x --yes"),
        ("checkpoints --delete=x --dry-run", "checkpoint remove x --dry-run"),
        ("checkpoints --delete-all", "checkpoint remove --all"),
        ("-v --log-regex a checkpoints", "-v --log-regex a checkpoint list"),
        ("experiments --tracking-uri u", "experiment list --tracking-uri u"),
        ("experiments --delete x", "experiment remove x"),
        ("experiments --purge", "experiment prune"),
        ("experiments --purge --delete x", "experiment prune x"),
        ("experiments --delete-all --purge", "experiment prune"),
        ("scenarios", "scenario list"),
        ("scenarios --delete x", "scenario remove x"),
        ("artifacts --run-id r --max-runs 3", "artifact list r --limit 3"),
        ("artifacts --run-id r --delete x", "artifact remove x --run-id r"),
        ("train -c a/b -o x=1 -n y", "train a/b --config-override x=1 --name y"),
        ("train --config=a/b --trials 2", "train a/b --trials 2"),
        ("train -ca/b", "train a/b"),
        (
            "evaluate -c a/b -s test --output-dir d --data-path f -o x=1",
            "evaluate a/b --split test --output d --input f --config-override x=1",
        ),
        ("collect-results -a A -d d --output-dir o", "result collect -a A -d d -o o"),
        ("feature-research --scenario a/b", "feature select a/b"),
        ("feature-research --experiment-config f", "feature select f"),
        ("feature-research --config f", "feature select --config f"),
        ("validate config -s a/b", "config check a/b"),
        (
            "validate data -c a/b --no-nan --no-sizes -v",
            "data check a/b --no-nan-check --no-size-check --details",
        ),
        ("peek dataset -s a/b --top 5", "data preview a/b --limit 5"),
        ("data generate --list --source-dir d", "data list --input d"),
        (
            "data generate --copy --source-dir d --source-file a.parquet",
            "data copy --input d/a.parquet",
        ),
        (
            "data generate --sine-wave --samples-per_period 5",
            "data generate --kind sine-wave --samples-per-period 5",
        ),
        (
            "data generate -s a --upward-drift --output-dir d --output-file b.parquet",
            "data generate a --kind upward-drift --output d/b.parquet",
        ),
    ],
)
def test_old_names_do_the_same_as_new_ones(run, old: str, new: str) -> None:
    old_calls, old_output = run(old)
    new_calls, new_output = run(new)

    assert old_calls == new_calls
    assert len(new_calls) == 1
    assert "deprecated" in old_output
    assert "deprecated" not in new_output


@pytest.mark.parametrize("noun", ["checkpoint", "experiment", "scenario", "artifact"])
@pytest.mark.parametrize("selection", [[], ["x", "--all"]])
def test_removing_needs_exactly_one_selection(app, noun, selection) -> None:
    """``checkpoints --delete x --delete-all`` used to delete everything."""
    result = CliRunner().invoke(app, [noun, "remove", *selection])

    assert result.exit_code == 2
    assert "either a PATTERN or --all" in result.output


def test_short_override_is_never_an_output(app, run) -> None:
    [(_, (params,))], _ = run("evaluate a/b -o seed=1")

    assert params.config_overrides == ["seed=1"]
    assert params.output_dir == Path("eval_results")


def test_renamed_value_is_not_swallowed_by_a_list_option() -> None:
    renames = {"--scenario": POSITIONAL}

    assert rename_options(["--files", "a", "--scenario", "s"], renames) == [
        "s",
        "--files",
        "a",
    ]
    assert rename_options(["--", "--scenario"], renames) == ["--", "--scenario"]


def test_current_commands_are_left_alone() -> None:
    for line in (["data", "generate", "a"], ["train", "ps"], ["--help"], []):
        assert rename_command(line) == line


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (["--skip-train", "--skip-eval"], ["--no-train", "--no-evaluate"]),
        (["--debug", "--skip-guardrails"], ["--set", "debug", "--no-guardrails"]),
        (
            ["--max-train-seconds", "9", "-o", "a=1"],
            ["--train-timeout", "9", "--config-override", "a=1"],
        ),
    ],
)
def test_experiment_runner_accepts_old_names(monkeypatch, old, new) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(experiments, "run_hypothesis", lambda *a: calls.append(a))
    for options in (old, new):
        result = CliRunner().invoke(experiments.app, ["h1", *options])
        assert result.exit_code == 0, result.output

    assert calls[0] == calls[1]


@pytest.mark.parametrize(
    ("script", "old", "new"),
    [
        ("export_eval_to_thesis", "--scenario a/b", "a/b"),
        ("export_eval_to_thesis", "--output-dir d", "--input d"),
        ("export_peek_to_thesis", "--files splits.json --scenario a/b", None),
        ("export_streaming_feature_stats_to_thesis", "--scenario a/b", "a/b"),
        ("export_streaming_feature_correlations_to_thesis", "--scenario a/b", "a/b"),
        (
            "export_observation_sample_to_thesis",
            "--source f --split test --max-rows 3",
            "--input f --split test --limit 3",
        ),
        ("download_stocks_from_gdrive", "--dest d", "--output d"),
    ],
)
def test_scripts_accept_old_names(monkeypatch, script, old, new) -> None:
    module = runpy.run_path(str(_ROOT / "scripts" / f"{script}.py"))
    parse = module.get("_parse_args") or module["parse_args"]

    def _parse(line: str):
        monkeypatch.setattr(sys, "argv", [script, *line.split()])
        return parse()

    assert _parse(old) == _parse(new or "a/b --files splits.json")


def _documented_commands() -> list[str]:
    files = [
        _ROOT / "README.md",
        *(_ROOT / "docs").glob("*.md"),
        *(_ROOT / "docs" / "cli").glob("*.md"),
        *(_ROOT / "src" / "configs").glob("*.yaml"),
        _ROOT / "src" / "cli.py",
    ]
    found = set()
    for path in files:
        if path.name == "naming-comparison.md":
            continue  # quotes the old names
        text = re.sub(r"\\+\n\s*", " ", path.read_text())
        for match in re.finditer(r"python src/cli\.py ([^\n`]+)", text):
            line = match[1].split("  #")[0].strip()
            in_diagram = line.count("[") != line.count("]")
            if not in_diagram and "command>" not in line and line != "--help":
                found.add(line)
    return sorted(found)


@pytest.mark.parametrize("line", _documented_commands())
def test_documented_commands_parse(app, line: str) -> None:
    words = shlex.split(re.sub(r"<([\w-]+)>", r"\1", line))
    words = [w for w in words if not w.startswith("[") and not w.endswith("]")]
    command = typer.main.get_command(app)
    context = command.make_context("cli.py", words, resilient_parsing=False)
    # Descend to the leaf; parsing it raises on an unknown option or argument.
    # typer >= 0.27 bundles its own click, so test for the group API instead
    # of isinstance(click.Group).
    while hasattr(command, "resolve_command"):
        rest = [*context._protected_args, *context.args]
        name, command, rest = command.resolve_command(context, rest)
        assert name in words, f"{line}: uses an old command name"
        current = list(rest)
        if "--help" in rest:
            return
        context = command.make_context(name, rest, parent=context)
    renames = set(_old_options(command))
    assert not renames & {w.partition("=")[0] for w in current}, line


def _old_options(command: click.Command) -> list[str]:
    closure = type(command).parse_args.__closure__ or ()
    tables = [c.cell_contents for c in closure if isinstance(c.cell_contents, dict)]
    return [old for table in tables for old in table]


def test_option_terminator_ends_verb_detection() -> None:
    """#2000: ``experiments -- --delete`` was routed to remove."""
    assert rename_command(["experiments", "--", "--delete"]) == [
        "experiment",
        "list",
        "--",
        "--delete",
    ]


@pytest.mark.parametrize("args", [["--config", "--help"], ["--config"]])
def test_renamed_option_without_a_value_is_an_error(args, capsys) -> None:
    """#2075: the next flag became the positional value."""
    with pytest.raises(SystemExit) as exc:
        rename_options(args, {"--config": POSITIONAL})

    assert exc.value.code == 2
    assert "'--config' requires an argument" in capsys.readouterr().err
    # Shell completion parses unfinished lines and must not exit.
    rename_options(args, {"--config": POSITIONAL}, warn=False)


def test_old_flag_rejects_an_attached_value(capsys) -> None:
    """#2127: --list=false asked for the listing."""
    with pytest.raises(SystemExit) as exc:
        rename_options(["--list=false"], {"--list": ()})

    assert exc.value.code == 2
    assert "'--list' does not take a value" in capsys.readouterr().err
