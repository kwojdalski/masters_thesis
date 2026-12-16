#!/usr/bin/env python3
"""Render the thesis PDF, commit it, and push to origin.

Steps
-----
1. ``uv run quarto render … --to pdf``  (optionally with AUDIT_PLOTS=1)
2. ``git add thesis/qmd/src/masters_thesis.pdf``
3. ``git commit`` with an auto-generated timestamped message
4. plain ``git push`` (never forced); aborts if ``origin/<branch>`` has
   commits that HEAD lacks

Usage
-----
    uv run python scripts/publish_thesis.py
    uv run python scripts/publish_thesis.py --audit
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_QMD = _REPO_ROOT / "thesis" / "qmd" / "src" / "masters-thesis.qmd"
_PDF = _REPO_ROOT / "thesis" / "qmd" / "src" / "masters_thesis.pdf"
_GIT = shutil.which("git") or "git"
_UV = shutil.which("uv") or "uv"


def _run(
    cmd: list[str], *, env: dict | None = None, check: bool = True
) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(  # noqa: S603 -- callers only pass fixed, hardcoded command lists
        cmd, cwd=_REPO_ROOT, env=env, check=check
    )


def _git_quiet(*args: str) -> subprocess.CompletedProcess:
    """Run a read-only git query in the repo without raising on failure."""
    return subprocess.run(  # noqa: S603 -- resolved via shutil.which, fixed args
        [_GIT, *args],
        cwd=_REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def _current_branch() -> str:
    return _git_quiet("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()


def _has_remote_branch(branch: str) -> bool:
    return (
        _git_quiet(
            "rev-parse", "--verify", "--quiet", f"refs/remotes/origin/{branch}"
        ).returncode
        == 0
    )


def _remote_is_ancestor(branch: str) -> bool:
    """Whether a push of HEAD to ``origin/<branch>`` is a fast-forward."""
    return (
        _git_quiet("merge-base", "--is-ancestor", f"origin/{branch}", "HEAD").returncode
        == 0
    )


def _has_unpushed_pdf_commit(branch: str) -> bool:
    """Whether an earlier run's PDF commit is on HEAD but not on origin (#1714).

    The PDF is committed before the push, so a failed push leaves a local PDF
    commit that a re-run's empty staged diff would otherwise never push. Only
    that case justifies a push with an unchanged PDF: other unpushed commits
    are not ours to publish (#1751). A missing remote-tracking branch means
    there is nothing to recover, so it does not count.
    """
    if not _has_remote_branch(branch):
        return False
    log = _git_quiet("log", "--format=%H", f"origin/{branch}..HEAD", "--", str(_PDF))
    return log.returncode == 0 and bool(log.stdout.strip())


def main() -> int:
    p = argparse.ArgumentParser(
        description="Render thesis PDF, commit, and push.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--audit",
        action="store_true",
        help="Set AUDIT_PLOTS=1 during the Quarto render.",
    )
    args = p.parse_args()

    # --- render ---
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    if args.audit:
        env["AUDIT_PLOTS"] = "1"
        print("AUDIT_PLOTS=1 enabled")

    _run(
        [_UV, "run", "quarto", "render", str(_QMD), "--to", "pdf"],
        env=env,
    )

    if not _PDF.exists():
        print(f"ERROR: expected PDF not found at {_PDF}", file=sys.stderr)
        return 1

    print(f"PDF size: {_PDF.stat().st_size:,} bytes")

    # --- commit ---
    _run([_GIT, "add", str(_PDF)])

    # Pathspec-limited: other staged files must neither count as a PDF change
    # nor be swept into this commit and force-pushed under its message.
    diff = subprocess.run(  # noqa: S603 -- resolved via shutil.which, fixed args
        [_GIT, "diff", "--cached", "--quiet", "--", str(_PDF)],
        cwd=_REPO_ROOT,
        check=False,
    )
    branch = _current_branch()
    # Refresh origin/<branch> so the recovery and divergence checks below
    # see what the push will actually meet.
    _git_quiet("fetch", "--quiet", "origin", branch)
    if diff.returncode == 0:
        if not _has_unpushed_pdf_commit(branch):
            print("Nothing changed in the PDF — skipping commit and push.")
            return 0
        # A previous run committed but failed to push (#1714).
        print("PDF unchanged, but an earlier PDF commit is not on origin — pushing.")
    else:
        timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        msg = f"Chore: update rendered thesis PDF ({timestamp})"
        _run([_GIT, "commit", "-m", msg, "--only", "--", str(_PDF)])

    # --- push ---
    # Never force: a diverged origin holds commits (e.g. a collaborator's)
    # that a forced push would delete (#1751).
    if _has_remote_branch(branch) and not _remote_is_ancestor(branch):
        print(
            f"ERROR: origin/{branch} has commits that HEAD lacks; refusing to "
            "push. Integrate them (git pull --rebase) and re-run.",
            file=sys.stderr,
        )
        return 1
    _run([_GIT, "push", "origin", "HEAD"])

    print("Done — thesis PDF published.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
