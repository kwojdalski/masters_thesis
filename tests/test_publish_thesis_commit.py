"""Issue #1027: publish_thesis commits only the PDF."""

import subprocess
import sys
from pathlib import Path

from scripts import publish_thesis


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(  # noqa: S603 -- fixed git args in a tmp repo
        [publish_thesis._GIT, *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def test_other_staged_files_are_not_committed(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "seed.txt").write_text("x")
    _git(repo, "add", "seed.txt")
    _git(repo, "commit", "-qm", "seed")
    (repo / "other.txt").write_text("staged elsewhere")
    _git(repo, "add", "other.txt")
    pdf = repo / "thesis.pdf"
    pdf.write_bytes(b"%PDF")

    monkeypatch.setattr(publish_thesis, "_REPO_ROOT", repo)
    monkeypatch.setattr(publish_thesis, "_PDF", pdf)
    real_run = subprocess.run

    def fake_run(cmd, *, env=None, check=True):
        if "quarto" in cmd or "push" in cmd:
            return subprocess.CompletedProcess(cmd, 0)
        return real_run(cmd, cwd=repo, check=check)

    monkeypatch.setattr(publish_thesis, "_run", fake_run)
    monkeypatch.setattr(sys, "argv", ["publish_thesis.py"])

    assert publish_thesis.main() == 0
    committed = _git(repo, "show", "--name-only", "--format=", "HEAD").split()
    assert committed == ["thesis.pdf"]
    assert "other.txt" in _git(repo, "diff", "--cached", "--name-only")

    # PDF unchanged, other file still staged: nothing is committed.
    head = _git(repo, "rev-parse", "HEAD")
    assert publish_thesis.main() == 0
    assert _git(repo, "rev-parse", "HEAD") == head


def test_rerun_pushes_a_commit_whose_push_failed(tmp_path: Path, monkeypatch) -> None:
    """Issue #1714: a re-run after a failed push must still push the PDF."""
    import pytest

    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "seed.txt").write_text("x")
    _git(repo, "add", "seed.txt")
    _git(repo, "commit", "-qm", "seed")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    pdf = repo / "thesis.pdf"
    pdf.write_bytes(b"%PDF")

    monkeypatch.setattr(publish_thesis, "_REPO_ROOT", repo)
    monkeypatch.setattr(publish_thesis, "_PDF", pdf)
    real_run = subprocess.run
    push_ok = {"value": False}

    def fake_run(cmd, *, env=None, check=True):
        if "quarto" in cmd:
            return subprocess.CompletedProcess(cmd, 0)
        if "push" in cmd and not push_ok["value"]:
            raise subprocess.CalledProcessError(128, cmd)
        return real_run(cmd, cwd=repo, check=check)

    monkeypatch.setattr(publish_thesis, "_run", fake_run)
    monkeypatch.setattr(sys, "argv", ["publish_thesis.py"])

    with pytest.raises(subprocess.CalledProcessError):
        publish_thesis.main()
    head = _git(repo, "rev-parse", "HEAD")
    assert _git(remote, "rev-parse", "main") != head

    push_ok["value"] = True
    assert publish_thesis.main() == 0
    assert _git(repo, "rev-parse", "HEAD") == head
    assert _git(remote, "rev-parse", "main") == head
