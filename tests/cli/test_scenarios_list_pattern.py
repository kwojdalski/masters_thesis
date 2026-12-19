"""``scenario list`` reads the generator pattern from data.data_config (#1985)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
import typer
from rich.console import Console

from cli.commands.scenarios_command import ScenariosCommand, ScenariosParams

_ROOT = Path(__file__).resolve().parents[2]


def test_shipped_synthetic_scenario_lists_its_generator_pattern(monkeypatch) -> None:
    monkeypatch.chdir(_ROOT)
    console = Console(file=io.StringIO(), width=300)

    ScenariosCommand(console).execute(ScenariosParams())

    out = console.file.getvalue()
    block = out.split("sine_wave/td3_no_trend (train.yaml):", 1)[1].split("\n\n")[0]
    assert "Pattern: sine_wave" in block


def test_pattern_resolves_relative_to_scenario_folder(tmp_path, monkeypatch) -> None:
    root = tmp_path / "src" / "configs" / "scenarios" / "demo"
    root.mkdir(parents=True)
    (root / "gen.yaml").write_text("data_generator:\n  pattern_type: upward_drift\n")
    (root / "train.yaml").write_text("data:\n  data_config: gen.yaml\n")
    monkeypatch.chdir(tmp_path)
    console = Console(file=io.StringIO(), width=300)

    ScenariosCommand(console).execute(ScenariosParams())

    assert "Pattern: upward_drift" in console.file.getvalue()


def test_flat_files_in_one_folder_are_separate_scenarios(tmp_path, monkeypatch) -> None:
    """#2006: family/a.yaml and family/b.yaml were both named ``family``."""
    root = tmp_path / "src" / "configs" / "scenarios"
    (root / "family").mkdir(parents=True)
    for name in ("a", "b"):
        (root / "family" / f"{name}.yaml").write_text("{}")
    monkeypatch.chdir(tmp_path)
    console = Console(file=io.StringIO(), width=300)

    ScenariosCommand(console).execute(ScenariosParams())
    assert "family/a (a.yaml)" in console.file.getvalue()
    assert "family/b (b.yaml)" in console.file.getvalue()

    with pytest.raises(typer.Exit):
        ScenariosCommand(console).execute(
            ScenariosParams(delete="family/a", force=True)
        )
    assert [p.name for p in root.rglob("*.yaml")] == ["b.yaml"]


def test_removal_counts_scenarios_not_files(tmp_path, monkeypatch) -> None:
    """#2188"""
    root = tmp_path / "src" / "configs" / "scenarios" / "demo"
    root.mkdir(parents=True)
    for name in ("train", "evaluate", "observation"):
        (root / f"{name}.yaml").write_text("{}")
    monkeypatch.chdir(tmp_path)
    console = Console(file=io.StringIO(), width=300)

    with pytest.raises(typer.Exit):
        ScenariosCommand(console).execute(ScenariosParams(delete_all=True, force=True))

    assert "Deleted 1 scenarios" in console.file.getvalue()
