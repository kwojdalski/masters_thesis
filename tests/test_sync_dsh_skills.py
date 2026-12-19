"""Tests for scripts/sync_dsh_skills.py, run against temp dirs only."""

from pathlib import Path

import pytest
import yaml

from scripts import sync_dsh_skills


def _skill(path: Path, name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: d\n---\nbody\n")


@pytest.fixture
def dirs(tmp_path: Path, monkeypatch) -> dict[str, Path]:
    d = {
        "skills": tmp_path / "skills",
        "agents": tmp_path / "agents",
        "dest": tmp_path / "dest",
    }
    d["agents"].mkdir()
    monkeypatch.setattr(sync_dsh_skills, "SOURCE_SKILLS", d["skills"])
    monkeypatch.setattr(sync_dsh_skills, "SOURCE_AGENTS", d["agents"])
    monkeypatch.setattr(sync_dsh_skills, "DEST", d["dest"])
    return d


def test_collects_both_skill_md_spellings(dirs):
    """Issue #1115: only skill.md was globbed, so SKILL.md was lost on Linux."""
    _skill(dirs["skills"] / "lower" / "skill.md", "lower")
    _skill(dirs["skills"] / "upper" / "SKILL.md", "upper")
    assert set(sync_dsh_skills.collect()) == {"lower", "upper"}


def test_check_flags_orphaned_dest_skill(dirs):
    """Issue #1116: --check passed while a write would delete an orphan dir."""
    _skill(dirs["skills"] / "kept" / "skill.md", "kept")
    assert sync_dsh_skills.sync(check_only=False) == 0
    assert sync_dsh_skills.sync(check_only=True) == 0

    (dirs["dest"] / "gone").mkdir()
    (dirs["dest"] / "gone" / "SKILL.md").write_text("x")
    assert sync_dsh_skills.sync(check_only=True) == 1


def test_support_files_are_copied_and_checked(dirs):
    """Issue #1386: only SKILL.md reached .dsh/skills, and --check said ok."""
    _skill(dirs["skills"] / "tool" / "SKILL.md", "tool")
    script = dirs["skills"] / "tool" / "scripts" / "run.py"
    script.parent.mkdir()
    script.write_text("print(1)\n")
    (dirs["skills"] / "tool" / "scripts" / "__pycache__").mkdir()
    (dirs["skills"] / "tool" / "scripts" / "__pycache__" / "run.pyc").write_bytes(b"")

    assert sync_dsh_skills.sync(check_only=False) == 0
    copied = dirs["dest"] / "tool" / "scripts"
    assert (copied / "run.py").read_text() == "print(1)\n"
    assert not (copied / "__pycache__").exists()
    assert sync_dsh_skills.sync(check_only=True) == 0

    (copied / "run.py").unlink()
    assert sync_dsh_skills.sync(check_only=True) == 1


def test_skill_and_agent_with_one_name_are_rejected(dirs):
    """Issue #2036: the agent silently replaced the skill and its files."""
    _skill(dirs["skills"] / "same" / "SKILL.md", "same")
    _skill(dirs["agents"] / "same.md", "same")
    with pytest.raises(SystemExit, match="defined by both"):
        sync_dsh_skills.collect()


def test_provenance_names_the_source_directory(dirs):
    """Issue #2174: provenance used the metadata name, a path that may not exist."""
    _skill(dirs["skills"] / "old" / "SKILL.md", "new")
    content, provenance, _ = sync_dsh_skills.collect()["new"]
    assert provenance == ".claude/skills/old"
    assert "from .claude/skills/old." in content


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (">\n  folded\n  text", "folded text"),
        (r"'a literal \n and \d'", r"a literal \n and \d"),
        ('say "hi"', 'say "hi"'),
        ("unquoted: colon", "unquoted: colon"),
    ],
)
def test_description_survives_the_yaml_round_trip(dirs, source: str, expected: str):
    """Issues #2086, #2087: block and backslash descriptions were corrupted."""
    path = dirs["skills"] / "s" / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(f"---\nname: s\ndescription: {source}\n---\nbody\n")
    assert sync_dsh_skills.sync(check_only=False) == 0
    text = (dirs["dest"] / "s" / "SKILL.md").read_text()
    assert yaml.safe_load(text.split("---\n")[1]) == {
        "name": "s",
        "description": expected,
    }


def test_check_compares_executable_bits(dirs):
    """Issue #2147: a lost executable bit passed --check."""
    _skill(dirs["skills"] / "tool" / "SKILL.md", "tool")
    script = dirs["skills"] / "tool" / "run.sh"
    script.write_text("true\n")
    script.chmod(0o755)
    assert sync_dsh_skills.sync(check_only=False) == 0
    assert sync_dsh_skills.sync(check_only=True) == 0
    (dirs["dest"] / "tool" / "run.sh").chmod(0o644)
    assert sync_dsh_skills.sync(check_only=True) == 1


def test_missing_skill_is_listed_once(dirs, capsys):
    """Issue #2185: a missing destination was both missing and stale."""
    _skill(dirs["skills"] / "absent" / "SKILL.md", "absent")
    assert sync_dsh_skills.sync(check_only=True) == 1
    assert capsys.readouterr().out.count("absent") == 1
