"""The asset audit must not attribute an uncommitted figure to a commit (#1804)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(  # noqa: S603 -- fixed git arguments
        [shutil.which("git") or "git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_modified_tracked_asset_is_reported_dirty(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(_SRC))
    import thesis_asset_debug

    _git(tmp_path, "init", "-q")
    fig = tmp_path / "fig.svg"
    fig.write_text("<svg/>")
    _git(tmp_path, "add", "fig.svg")
    _git(
        tmp_path,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "-m",
        "add",
    )
    head = _git(tmp_path, "rev-parse", "HEAD")

    clean = thesis_asset_debug._git_provenance(fig, tmp_path)
    assert clean["commit"] == head and clean["generator"] == "git history"

    fig.write_text("<svg><g/></svg>")
    dirty = thesis_asset_debug._git_provenance(fig, tmp_path)
    assert dirty["commit"] == f"{head[:8]}+dirty"
    assert dirty["generator"] == "file mtime"
