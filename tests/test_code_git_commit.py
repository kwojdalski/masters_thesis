"""Issue #1941: the logged git commit must come from the package, not the cwd."""

from __future__ import annotations

import subprocess
from pathlib import Path

from trading_rl.callbacks.artifacts_config import _code_git_commit


def test_commit_is_independent_of_cwd(tmp_path: Path, monkeypatch) -> None:
    repo = Path(__file__).resolve().parent
    expected = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo)  # noqa: S607
        .decode()
        .strip()
    )
    monkeypatch.chdir(tmp_path)

    assert _code_git_commit() == expected
