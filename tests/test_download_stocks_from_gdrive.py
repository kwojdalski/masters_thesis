"""File selection and download of scripts/download_stocks_from_gdrive.py."""

import subprocess
import sys
from pathlib import Path

import pytest

from scripts import download_stocks_from_gdrive as gd


def _fake_fzf(monkeypatch, positions: list[int], returncode: int = 0) -> list[str]:
    """Stub fzf to return the input records at *positions*; gives its arguments."""
    arguments: list[str] = []

    def run(cmd, **kwargs):
        arguments.extend(cmd)
        records = kwargs["input"].split("\0")
        stdout = "".join(f"{records[i]}\0" for i in positions)
        return subprocess.CompletedProcess(cmd, returncode, stdout, "boom")

    monkeypatch.setattr(gd.shutil, "which", lambda _: "/bin/fzf")
    monkeypatch.setattr(gd.subprocess, "run", run)
    return arguments


def test_selection_returns_the_chosen_file_not_its_name(monkeypatch):
    """Issues #1999, #2071: equal names and leading spaces chose other files."""
    names = ["prices", "prices", " prices", "a\tb\nc"]
    files = [{"id": str(i), "name": name} for i, name in enumerate(names)]
    for i in range(len(files)):
        arguments = _fake_fzf(monkeypatch, [i])
        assert gd.pick_files_with_fzf(files) == [files[i]]
    assert {"--read0", "--print0"} <= set(arguments)


@pytest.mark.parametrize("returncode", [1, 130])
def test_cancelled_selection_is_empty(monkeypatch, returncode: int):
    _fake_fzf(monkeypatch, [], returncode)
    assert gd.pick_files_with_fzf([{"id": "1", "name": "a"}]) == []


def _main(monkeypatch, tmp_path: Path, names: list[str], *args: str) -> int:
    files = [{"id": f"id{i}", "name": name} for i, name in enumerate(names)]
    monkeypatch.setenv("GDRIVE_SERVICE_ACCOUNT_FILE", "unused")
    monkeypatch.setattr(gd, "get_drive_service", lambda: None)
    monkeypatch.setattr(gd, "list_folder_files", lambda *_: files)
    monkeypatch.setattr(
        gd, "download_file_via_api", lambda _s, file_id, path: path.write_text(file_id)
    )
    url = "https://drive.google.com/drive/folders/x"
    argv = ["x", "--url", url, "--output", str(tmp_path), *args]
    monkeypatch.setattr(sys, "argv", argv)
    return gd.main()


def test_fzf_error_is_a_failure(monkeypatch, tmp_path: Path):
    """Issue #2122: exit 2 looked like an empty selection and exited 0."""
    _fake_fzf(monkeypatch, [], 2)
    assert _main(monkeypatch, tmp_path, ["a"], "--interactive") == 2


@pytest.mark.parametrize("second", ["prices", "Prices", "./prices"])
def test_files_sharing_a_destination_are_refused(
    monkeypatch, tmp_path: Path, second: str
):
    """Issue #2032: the second file replaced the first and both counted."""
    assert _main(monkeypatch, tmp_path, ["prices", second, "other"]) == 2
    assert list(tmp_path.iterdir()) == []


def test_one_of_two_equal_names_can_be_downloaded(monkeypatch, tmp_path: Path):
    _fake_fzf(monkeypatch, [1])
    assert _main(monkeypatch, tmp_path, ["prices", "prices"], "--interactive") == 0
    assert (tmp_path / "prices").read_text() == "id1"


def test_equal_names_in_different_folders_are_downloaded(monkeypatch, tmp_path: Path):
    assert _main(monkeypatch, tmp_path, ["a/prices", "b/prices"]) == 0
    assert (tmp_path / "b/prices").read_text() == "id1"
