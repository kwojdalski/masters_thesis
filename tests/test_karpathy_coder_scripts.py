"""Tests for the stdlib-only scripts shipped with the karpathy-coder skill."""

import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).parent.parent / ".claude/skills/karpathy-coder/scripts"
sys.path.insert(0, str(SCRIPTS))

import assumption_linter  # noqa: E402
import goal_verifier  # noqa: E402
import pytest  # noqa: E402


def _missing_verification(text: str) -> list[str]:
    findings = assumption_linter.lint_text(text)
    return [f["matched"] for f in findings if f["category"] == "missing-verification"]


def test_indented_continuation_belongs_to_numbered_item():
    assert not _missing_verification("1. Add cache\n   Verify: run pytest\n2. Ship\n")
    assert not _missing_verification("1. Add cache\n\n   Verify: run pytest\n")
    # Unindented prose after the list is not part of the plan block.
    assert _missing_verification("1. Add cache\n   with a TTL\nVerify nothing\n")


@pytest.mark.parametrize(
    ("text", "titles"),
    [
        ("- Run pytest\n  - on 3.13\n* Ship\n", ["- Run pytest", "* Ship"]),
        # Bullets below an explicit step are its details, not extra steps.
        ("1. Add cache\n- verify: pytest\n2. Ship\n", ["1. Add cache", "2. Ship"]),
        ("1. Run\n```\n1. sample\n- x\n```\n2. Ship\n", ["1. Run", "2. Ship"]),
        ("~~~\n```\n1. sample\n~~~\n", []),
        ("- ```sh\n  1. sample\n  ```\n1. Ship\n", ["1. Ship"]),
    ],
)
def test_extract_steps(text, titles):
    assert [s["title"] for s in goal_verifier.extract_steps(text)] == titles


def test_fenced_command_still_counts_as_verification():
    (step,) = goal_verifier.extract_steps("1. Add cache\n```\npytest -q\n```\n")
    assert goal_verifier.score_step(step) == (3, "concrete")


@pytest.mark.parametrize(
    "target", ["latency < 10", "latency <10ms", "throughput >= 500"]
)
def test_numeric_performance_target_is_concrete(target):
    step = {"title": f"1. Tune: {target}", "body": ""}
    assert goal_verifier.score_step(step) == (3, "concrete")


def test_strong_advice_requires_strong_verdict():
    weak = goal_verifier.analyze_plan("1. Final review\n", "t")
    assert weak["verdict"] == "WEAK"
    assert "strong" not in " ".join(weak["recommendations"])
    strong = goal_verifier.analyze_plan("1. Final pytest run\n", "t")
    assert strong["verdict"] == "STRONG"
    assert "strong" in strong["recommendations"][0]


def test_title_and_body_are_both_searched():
    result = goal_verifier.analyze_plan(
        "1. Ship. Verify: pytest\n2. Final\nchecks", "t"
    )
    assert [s["has_verify_label"] for s in result["step_results"]] == [True, False]
    assert result["has_final_verification"]


def _run(script: str, *args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 - runs a script of this repository
        [sys.executable, str(SCRIPTS / script), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_failed_git_diff_is_an_error_not_clean(tmp_path):
    result = _run("diff_surgeon.py", "--diff", "no-such-rev", cwd=tmp_path)
    assert result.returncode == 1
    assert "git diff failed" in result.stderr
    assert "CLEAN" not in result.stdout + result.stderr
