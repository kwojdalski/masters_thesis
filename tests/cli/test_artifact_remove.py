"""``artifact remove`` scope and reporting."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest
from typer.testing import CliRunner

import cli.commands

_CLI_SCRIPT = Path(__file__).resolve().parents[2] / "src" / "cli.py"


@pytest.mark.parametrize(("extra", "expected"), [([], None), (["--limit", "7"], 7)])
def test_remove_covers_every_run_unless_limited(
    monkeypatch: pytest.MonkeyPatch, extra: list[str], expected: int | None
) -> None:
    seen = []
    monkeypatch.setattr(
        cli.commands.ArtifactsCommand,
        "execute",
        lambda self, params: seen.append(params.max_runs),
    )
    app = runpy.run_path(str(_CLI_SCRIPT))["app"]

    result = CliRunner().invoke(app, ["artifact", "remove", "--all", *extra])

    assert result.exit_code == 0, result.output
    assert seen == [expected]
