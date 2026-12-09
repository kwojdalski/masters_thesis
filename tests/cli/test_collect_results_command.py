"""``result collect`` must honour --overwrite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import typer
from rich.console import Console

from cli.commands.collect_results_command import (
    CollectResultsCommand,
    CollectResultsParams,
)


def _source(tmp_path: Path, name: str) -> str:
    src = tmp_path / f"src_{name}"
    src.mkdir()
    (src / "results.json").write_text(
        json.dumps({"test": {"n_steps": 1, "metrics": {"total_return": 0.1}}})
    )
    return str(src)


def _run(tmp_path: Path, algos: list[str], overwrite: bool) -> None:
    CollectResultsCommand(Console()).execute(
        CollectResultsParams(
            algorithms=algos,
            dirs=[
                _source(tmp_path, a)
                if not (tmp_path / f"src_{a}").exists()
                else str(tmp_path / f"src_{a}")
                for a in algos
            ],
            output_dir=tmp_path / "out",
            overwrite=overwrite,
        )
    )


def test_existing_output_is_refused_without_overwrite(tmp_path: Path) -> None:
    _run(tmp_path, ["ppo", "dqn"], overwrite=False)
    before = (tmp_path / "out" / "manifest.json").read_text()

    with pytest.raises(typer.Exit):
        _run(tmp_path, ["ppo"], overwrite=False)

    assert (tmp_path / "out" / "manifest.json").read_text() == before


def test_overwrite_replaces_previous_output(tmp_path: Path) -> None:
    _run(tmp_path, ["ppo", "dqn"], overwrite=False)
    _run(tmp_path, ["ppo"], overwrite=True)

    assert (tmp_path / "out" / "ppo").is_dir()
    assert not (tmp_path / "out" / "dqn").exists()
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["algorithms"] == ["ppo"]
