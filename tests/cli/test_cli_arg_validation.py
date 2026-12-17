"""Argument validation in cli.py (#1400, #1401)."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest
from typer.testing import CliRunner

_CLI = Path(__file__).resolve().parents[2] / "src" / "cli.py"


@pytest.fixture(scope="module")
def app():
    return runpy.run_path(str(_CLI))["app"]


@pytest.mark.parametrize(
    "argv",
    [
        ["train", "x", "--trials", "0"],
        ["train", "x", "--trials", "3", "--interactive"],
        ["guardrail", "check", "foo", "--all"],
        ["data", "preview", "x", "--skip", "-100"],
        ["data", "preview", "x", "--limit", "-1"],
        ["run", "status", "x", "--watch", "--interval", "-1"],  # #1652
        ["run", "status", "x", "--watch", "--interval", "0"],
        ["data", "check", "x", "--lob-levels", "0"],  # #1654
        ["data", "check", "x", "--lob-levels", "-1"],
        ["config", "list", "--limit", "-1"],  # #1656
    ],
)
def test_rejected(app, argv):
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 2, result.output


def test_resolve_effective_skip_rejects_negative():
    """#1492: a negative skip would slice the tail via iloc[-N:]."""
    from cli.commands.peek_command import resolve_effective_skip

    with pytest.raises(ValueError, match="--skip"):
        resolve_effective_skip(-100, 50)


def test_guardrail_all_finds_scenarios_outside_repo_root(app, tmp_path, monkeypatch):
    """#1655: --all resolved the scenario root against the cwd."""
    from trading_rl import ExperimentConfig

    seen: list[Path] = []

    def fake_load(path, **_kwargs):
        seen.append(Path(path))
        raise RuntimeError("stop")

    monkeypatch.setattr(ExperimentConfig, "load", staticmethod(fake_load))
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, ["guardrail", "check", "--all"])

    assert "No scenarios found" not in result.output
    assert seen, result.output
    assert result.exit_code == 1  # every (stubbed) scenario fails to load


def test_config_list_outside_repo_root(app, tmp_path, monkeypatch):
    """#1950: the default config dir was resolved against the cwd."""
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, ["config", "list", "--limit", "1"])

    assert result.exit_code == 0, result.output
    assert "top 1 of" in result.output


def test_config_list_rejects_missing_dir(app, tmp_path):
    result = CliRunner().invoke(app, ["config", "list", "--dir", str(tmp_path / "no")])
    assert result.exit_code == 2, result.output


def test_data_list_creates_no_directories(app, tmp_path, monkeypatch):
    """#1950: listing created ./data/raw/synthetic and exited 0 on a missing dir."""
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, ["data", "list", "--input", str(tmp_path / "no")])

    assert result.exit_code != 0, result.output
    assert list(tmp_path.iterdir()) == []


def test_cli_help_leaves_no_matplotlib_cache_in_cwd(tmp_path):
    """#1954: importing cli.py created ./.cache/matplotlib wherever it ran."""
    import os
    import subprocess
    import sys

    cwd = tmp_path / "cwd"
    cwd.mkdir()
    env = {k: v for k, v in os.environ.items() if k != "MPLCONFIGDIR"}
    env["XDG_CACHE_HOME"] = str(tmp_path / "xdg")

    result = subprocess.run(  # noqa: S603 -- fixed interpreter and repo script
        [sys.executable, str(_CLI), "--help"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert list(cwd.iterdir()) == []
