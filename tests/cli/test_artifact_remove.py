"""``artifact remove`` scope and reporting."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

import cli.commands
from cli.commands.artifacts_command import ArtifactsCommand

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


def test_unsupported_scheme_is_not_reported_as_deleted() -> None:
    command = ArtifactsCommand(Console(record=True))
    client = object()  # no delete_artifacts

    done = command._delete_artifact_path(
        client, "run1", "a/b.txt", "s3://bucket/run1/artifacts"
    )

    assert done is False


def test_file_store_delete_reports_the_removed_file(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b.txt").write_text("x")
    command = ArtifactsCommand(Console(record=True))

    assert command._delete_artifact_path(object(), "run1", "a/b.txt", str(tmp_path))
    assert not (tmp_path / "a" / "b.txt").exists()


@pytest.mark.parametrize("command", ["list", "remove"])
@pytest.mark.parametrize("limit", ["0", "-1"])
def test_non_positive_limit_is_rejected(command: str, limit: str) -> None:
    """#1650: --limit 0 used to select every run on the server path."""
    app = runpy.run_path(str(_CLI_SCRIPT))["app"]
    argv = ["artifact", command, "--limit", limit]
    if command == "remove":
        argv.insert(2, "--all")

    result = CliRunner().invoke(app, argv)

    assert result.exit_code == 2, result.output


def test_params_reject_non_positive_max_runs() -> None:
    from cli.commands.artifacts_command import ArtifactsParams

    with pytest.raises(ValueError, match="max_runs"):
        ArtifactsParams(max_runs=0)
