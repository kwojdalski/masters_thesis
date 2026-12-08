"""``checkpoints`` must look where runs are written."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest
from typer.testing import CliRunner

import cli.commands
import trading_rl.config

_CLI_SCRIPT = Path(__file__).resolve().parents[2] / "src" / "cli.py"


@pytest.mark.parametrize(
    ("args", "expected"),
    [([], Path("runs/here")), (["--log-dir", "elsewhere"], Path("elsewhere"))],
)
def test_checkpoints_scans_the_configured_output_dir(
    monkeypatch: pytest.MonkeyPatch, args: list[str], expected: Path
) -> None:
    seen: list[Path] = []
    monkeypatch.setattr(trading_rl.config, "EXPERIMENT_OUTPUT_DIR", Path("runs/here"))
    monkeypatch.setattr(
        cli.commands.CheckpointsCommand,
        "execute",
        lambda self, params: seen.append(params.log_dir),
    )

    # src/cli.py is shadowed by the cli package, so it is loaded by path.
    app = runpy.run_path(str(_CLI_SCRIPT))["app"]
    result = CliRunner().invoke(app, ["checkpoints", *args])

    assert result.exit_code == 0, result.output
    assert seen == [expected]
