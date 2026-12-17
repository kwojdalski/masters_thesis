"""Option handling of ``train`` in src/cli.py."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest
from typer.testing import CliRunner

_CLI_SCRIPT = Path(__file__).resolve().parents[2] / "src" / "cli.py"


def _cli() -> dict:
    # src/cli.py is shadowed by the cli package, so it is loaded by path.
    return runpy.run_path(str(_CLI_SCRIPT))


def test_additional_steps_without_a_checkpoint_is_rejected() -> None:
    result = CliRunner().invoke(
        _cli()["app"], ["train", "some/scenario", "--additional-steps", "5000"]
    )

    assert result.exit_code != 0
    assert "--from-checkpoint" in result.output


@pytest.mark.parametrize("steps", ["0", "-300"])
def test_non_positive_additional_steps_is_rejected(steps: str) -> None:
    """#1647: a non-positive budget must not be read as a successful resume."""
    result = CliRunner().invoke(
        _cli()["app"],
        ["train", "x", "--from-last-checkpoint", "--additional-steps", steps],
    )

    assert result.exit_code == 2, result.output


def test_local_logging_flags_keep_the_global_ones(monkeypatch) -> None:
    import cli.commands
    import logger

    calls: list[tuple[str, str | None]] = []
    # _configure_logging writes these; setenv makes pytest restore them.
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    monkeypatch.setenv("LOG_REGEX", "")
    monkeypatch.setattr(
        logger,
        "setup_logging",
        lambda level, log_regex: calls.append((level, log_regex)),
    )
    monkeypatch.setattr(
        cli.commands.TrainingCommand, "execute", lambda self, params: None
    )

    # The module is loaded after the patch so it binds the recording function.
    app = _cli()["app"]
    result = CliRunner().invoke(
        app, ["--log-regex", "foo", "train", "some/scenario", "-v"]
    )

    assert result.exit_code == 0, result.output
    assert calls[-1] == ("DEBUG", "foo")
