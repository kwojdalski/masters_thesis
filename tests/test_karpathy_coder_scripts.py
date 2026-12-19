"""Tests for the stdlib-only scripts shipped with the karpathy-coder skill."""

import sys
from pathlib import Path

SCRIPTS = Path(__file__).parent.parent / ".claude/skills/karpathy-coder/scripts"
sys.path.insert(0, str(SCRIPTS))

import assumption_linter  # noqa: E402


def _missing_verification(text: str) -> list[str]:
    findings = assumption_linter.lint_text(text)
    return [f["matched"] for f in findings if f["category"] == "missing-verification"]


def test_indented_continuation_belongs_to_numbered_item():
    assert not _missing_verification("1. Add cache\n   Verify: run pytest\n2. Ship\n")
    assert not _missing_verification("1. Add cache\n\n   Verify: run pytest\n")
    # Unindented prose after the list is not part of the plan block.
    assert _missing_verification("1. Add cache\n   with a TTL\nVerify nothing\n")
