"""Tests for the stdlib-only scripts shipped with the karpathy-coder skill."""

import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).parent.parent / ".claude/skills/karpathy-coder/scripts"
sys.path.insert(0, str(SCRIPTS))

import assumption_linter  # noqa: E402
import complexity_checker  # noqa: E402
import diff_surgeon  # noqa: E402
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


def test_text_report_handles_a_file_without_steps(tmp_path):
    (tmp_path / "notes.md").write_text("just some prose\n")
    result = _run("goal_verifier.py", "notes.md", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "NO_PLAN" in result.stdout


def test_failed_git_diff_is_an_error_not_clean(tmp_path):
    result = _run("diff_surgeon.py", "--diff", "no-such-rev", cwd=tmp_path)
    assert result.returncode == 1
    assert "git diff failed" in result.stderr
    assert "CLEAN" not in result.stdout + result.stderr


def _diff(*body: str, name: str = "a.js") -> str:
    """Build a one-hunk plain unified diff around the given body lines."""
    old = sum(not line.startswith("+") for line in body)
    new = sum(not line.startswith("-") for line in body)
    head = [f"--- {name}\t2026-01-01", f"+++ {name}\t2026-01-02"]
    return "\n".join([*head, f"@@ -1,{old} +1,{new} @@", *body, ""])


def _changes(file_data: dict) -> list[str]:
    return [ln["text"] for ln in file_data["lines"] if ln["type"] == "change"]


@pytest.mark.parametrize(
    ("header", "name"),
    [
        (r'diff --git "a/caf\303\251.py" "b/caf\303\251.py"', "café.py"),
        ("diff --git a/x y.py b/x y.py", "x y.py"),
        (
            'diff --git a/x b/x\n--- "a/q\\"t.py"\n+++ "b/q\\"t.py"\n@@ -1 +1 @@\n-a\n+b',
            'q"t.py',
        ),
        ("diff --git a/x b/x\n--- a/x\n+++ /dev/null\n@@ -1 +0,0 @@\n-a", "x"),
    ],
)
def test_parse_hunks_file_names(header, name):
    assert [f["file"] for f in diff_surgeon.parse_hunks(header + "\n")] == [name]


def test_parse_hunks_reads_plain_unified_diffs():
    text = _diff("-a", "+b", name="one.py") + _diff("+c", name="two.py")
    files = diff_surgeon.parse_hunks(text)
    assert [f["file"] for f in files] == ["one.py", "two.py"]
    assert [_changes(f) for f in files] == [["-a", "+b"], ["+c"]]


def test_parse_hunks_keeps_changes_that_look_like_headers():
    body = ["--- count", "+++ count", "+x\fy"]
    (file_data,) = diff_surgeon.parse_hunks(_diff(*body))
    assert _changes(file_data) == body


def _categories(*body: str) -> list[str]:
    (file_data,) = diff_surgeon.parse_hunks(_diff(*body))
    return [f["category"] for f in diff_surgeon.analyze_file_diff(file_data)]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ([" f(", "+    **kwargs,", " )"], []),
        ([" /**", "+ * Doc.", "  */"], ["comment-only"]),
        # The hunk starts inside the comment.
        (["  * Old.", "+ * Doc.", "  */", "+  * factor"], ["comment-only"]),
    ],
)
def test_star_lines_are_comments_only_inside_block_comments(body, expected):
    assert _categories(*body) == expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (["+doWork();"], []),
        (["-doWork()", "+doWork();"], ["semicolon-style"] * 2),
        (["-a();", "+a();"], []),
        # An earlier-sorting addition must not shift the pairs.
        (["-b = 'x'", "+a = 1", '+b = "x"'], ["quote-style-swap"] * 2),
        # Each changed line counts once, even when two rules match it.
        (["-# 'x'", '+# "x"'], ["comment-only"] * 2),
    ],
)
def test_style_findings_need_a_matching_counterpart(body, expected):
    assert _categories(*body) == expected


def test_collect_files_filters_single_file_and_deduplicates(tmp_path):
    path = tmp_path / "a.py"
    path.touch()
    assert not list(complexity_checker.collect_files(path, ["js"]))
    assert list(complexity_checker.collect_files(path, ["py"])) == [path]
    assert list(complexity_checker.collect_files(tmp_path, ["py", "py"])) == [path]


def _analyze(tmp_path: Path, text: str, name: str = "a.py", **limits) -> dict:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    thresholds = complexity_checker.THRESHOLDS["medium"] | limits
    return complexity_checker.analyze_file(path, thresholds)


def _rules(result: dict) -> list[str]:
    return [f["rule"] for f in result["findings"]]


@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        ("a.py", "def f():\n    return 1\n", 1),
        ("a.py", "if x:\n    pass\nif y:\n    pass\ndef f():\n    return 1\n", 1),
        ("a.py", "def f(a, b):\n    if a and b:\n        pass\n", 3),
        ("a.py", "def f(a):\n    match a:\n        case 1:\n            pass\n", 2),
        ("a.py", "if x:\n    pass\n", 2),
        ("a.ts", "if (x) {\n}\nfunction f() {\n  if (y) {\n  }\n}\n", 2),
    ],
)
def test_cyclomatic_complexity_is_per_function(tmp_path, name, text, expected):
    assert _analyze(tmp_path, text, name)["avg_cyclomatic"] == expected


@pytest.mark.parametrize(
    ("name", "text", "depth"),
    [
        ("a.py", "def f():\n\tif x:\n\t\treturn 1\n", 2),
        ("a.py", "f(\n            1,\n)\n", 0),
        ("a.ts", "function f() {\n\tif (x) {\n\t\ty()\n\t}\n}\n", 2),
    ],
)
def test_nesting_counts_blocks_not_spaces(tmp_path, name, text, depth):
    assert _analyze(tmp_path, text, name)["max_nesting"] == depth


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("a.py", "\n\ndef f():\n    a = 1\n    return a\n\n\nX = 1\nY = 2\n"),
        ("a.ts", "\n\nfunction f() {\n  a()\n}\n\nconst X = 1\nconst Y = 2\n"),
        ("a.ts", "\n\nconst f = ({\n  a,\n}) => a\nconst X = 1\nconst Y = 2\n"),
    ],
)
def test_function_extent_excludes_surrounding_lines(tmp_path, name, text):
    result = _analyze(tmp_path, text, name, max_function_lines=2)
    (finding,) = result["findings"]
    assert finding["line"] == 3
    assert "is 3 lines" in finding["message"]


@pytest.mark.parametrize(
    ("text", "count"),
    [
        ("const x = (1 + 2)\n", 0),
        ("const x = (1 + 2)\nconst f = (a) => a\n", 1),
        ("const f = async (cb: (n: number) => void): Promise<void> => {\n}\n", 1),
    ],
)
def test_typescript_function_needs_an_arrow(tmp_path, text, count):
    assert _analyze(tmp_path, text, "a.ts")["functions"] == count


@pytest.mark.parametrize(
    ("name", "text", "flagged"),
    [
        ("a.py", 'class A:\n    x = "ABC Protocol"\n', False),
        ("a.py", "class A(abc.ABC):\n    pass\n", True),
        ("a.py", "class A(Protocol[T]):\n    pass\n", True),
        ("a.py", "class A:\n    @abstractmethod\n    def f(self): ...\n", True),
        ("a.ts", 'class A {\n  x = "ABC"\n}\n', False),
        ("a.ts", "export abstract class A {\n}\n", True),
    ],
)
def test_premature_abstraction_inspects_declarations(tmp_path, name, text, flagged):
    rules = _rules(_analyze(tmp_path, text, name, max_classes_per_100_lines=100))
    assert rules == (["premature-abstraction"] if flagged else [])


def test_unparsable_python_is_reported(tmp_path):
    assert _rules(_analyze(tmp_path, "def f(:\n")) == ["syntax-error"]
    # A byte order mark is valid in Python source.
    assert _rules(_analyze(tmp_path, "\ufeffx = 1\n")) == []
