"""Tests for scripts/check_yaml_data_consistency.py."""

from pathlib import Path

import pytest

from scripts.check_yaml_data_consistency import check_consistency


def _config(tmp_path: Path, text: str) -> Path:
    config_dir = tmp_path / "scenarios"
    (config_dir / "s").mkdir(parents=True)
    (config_dir / "s" / "train.yaml").write_text(text)
    return config_dir


def test_existing_file_passes(tmp_path: Path):
    data = tmp_path / "data.parquet"
    data.touch()
    assert check_consistency(_config(tmp_path, f"data: {{data_paths: ['{data}']}}\n"))


@pytest.mark.parametrize("text", [None, "seed: 1\n"])
def test_nothing_to_check_fails(tmp_path: Path, capsys, text: str | None):
    """Issue #2118: a missing tree reported success with zero paths."""
    config_dir = _config(tmp_path, text) if text else tmp_path / "absent"
    assert not check_consistency(config_dir)
    assert "no data paths found" in capsys.readouterr().out


def test_directory_is_not_a_dataset(tmp_path: Path):
    """Issue #2119: a directory named data.parquet passed."""
    data = tmp_path / "data.parquet"
    data.mkdir()
    assert not check_consistency(_config(tmp_path, f"data: {{data_path: '{data}'}}\n"))


@pytest.mark.parametrize("key", ["data_paths", "val_data_paths"])
def test_scalar_path_list_is_rejected(tmp_path: Path, capsys, key: str):
    """Issue #2120: data_paths: abc checked the files a, b and c."""
    assert not check_consistency(_config(tmp_path, f"data: {{{key}: abc}}\n"))
    assert f"data.{key} must be a list, got 'abc'" in capsys.readouterr().out
