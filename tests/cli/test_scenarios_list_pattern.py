"""``scenario list`` reads the generator pattern from data.data_config (#1985)."""

from __future__ import annotations

import io
from pathlib import Path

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
