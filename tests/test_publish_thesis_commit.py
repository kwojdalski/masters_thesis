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


def _clone_pair(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A bare origin, a local clone with a pushed PDF, and a collaborator clone."""
    remote, repo, other = tmp_path / "remote.git", tmp_path / "repo", tmp_path / "other"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "thesis.pdf").write_bytes(b"%PDF")
    _git(repo, "add", "thesis.pdf")
    _git(repo, "commit", "-qm", "init")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    _git(tmp_path, "clone", "-q", str(remote), str(other))
    _git(other, "config", "user.email", "c@example.com")
    _git(other, "config", "user.name", "c")
    return remote, repo, other


def _patch_main(repo: Path, monkeypatch) -> list[list[str]]:
    monkeypatch.setattr(publish_thesis, "_REPO_ROOT", repo)
    monkeypatch.setattr(publish_thesis, "_PDF", repo / "thesis.pdf")
    real_run = subprocess.run
    calls: list[list[str]] = []

    def fake_run(cmd, *, env=None, check=True):
        calls.append(cmd)
        if "quarto" in cmd:
            return subprocess.CompletedProcess(cmd, 0)
        return real_run(cmd, cwd=repo, check=check)

    monkeypatch.setattr(publish_thesis, "_run", fake_run)
    monkeypatch.setattr(sys, "argv", ["publish_thesis.py"])
    return calls


def test_unchanged_pdf_never_pushes_unrelated_commits(
    tmp_path: Path, monkeypatch
) -> None:
    """Issue #1751: an unchanged PDF must not publish or force over origin."""
    remote, repo, other = _clone_pair(tmp_path)
    (other / "collab.txt").write_text("c")
    _git(other, "add", "collab.txt")
    _git(other, "commit", "-qm", "collaborator commit")
    _git(other, "push", "-q", "origin", "main")
    collab_head = _git(remote, "rev-parse", "main")
    (repo / "wip.txt").write_text("w")
    _git(repo, "add", "wip.txt")
    _git(repo, "commit", "-qm", "local wip")
    calls = _patch_main(repo, monkeypatch)

    assert publish_thesis.main() == 0
    assert _git(remote, "rev-parse", "main") == collab_head
    assert not any("push" in c for c in calls)


def test_diverged_origin_aborts_without_force(tmp_path: Path, monkeypatch) -> None:
    """Issue #1751: a new PDF commit on a diverged branch is not force-pushed."""
    remote, repo, other = _clone_pair(tmp_path)
    (other / "collab.txt").write_text("c")
    _git(other, "add", "collab.txt")
    _git(other, "commit", "-qm", "collaborator commit")
    _git(other, "push", "-q", "origin", "main")
    collab_head = _git(remote, "rev-parse", "main")
    (repo / "thesis.pdf").write_bytes(b"%PDF new")
    calls = _patch_main(repo, monkeypatch)

    assert publish_thesis.main() == 1
    assert _git(remote, "rev-parse", "main") == collab_head
    assert not any("push" in c for c in calls)

    # After integrating origin, a re-run recovers the PDF commit as a fast-forward.
    _git(repo, "pull", "-q", "--rebase", "origin", "main")
    assert publish_thesis.main() == 0
    assert _git(remote, "rev-parse", "main") == _git(repo, "rev-parse", "HEAD")
    pushes = [c for c in calls if "push" in c]
    assert pushes and all(not any(a.startswith("--force") for a in c) for c in pushes)
