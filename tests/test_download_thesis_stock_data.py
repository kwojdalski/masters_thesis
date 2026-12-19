"""Summary and exit status of scripts/download_thesis_stock_data.py."""

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from scripts import download_thesis_stock_data as dl

JOB = dl.THESIS_DOWNLOADS[0]


def _run(monkeypatch, tmp_path: Path, files: dict[str, int], *args: str):
    """Run for one symbol whose commands leave *files* (name -> rows) behind."""

    def execute(_command, *, dry_run: bool) -> None:
        for name, rows in {} if dry_run else files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"x": range(rows)}).to_parquet(path)

    messages: list[str] = []
    monkeypatch.setenv("DATABENTO_API_KEY", "unused")
    monkeypatch.setattr(dl, "THESIS_DOWNLOADS", [JOB])
    monkeypatch.setattr(dl, "run_command", execute)
    monkeypatch.setattr(dl.console, "width", 200, raising=False)
    sink = dl.logger.add(messages.append, level="INFO", format="{message}")
    try:
        result = CliRunner().invoke(dl.app, ["--output", str(tmp_path), *args])
    finally:
        dl.logger.remove(sink)
    return result, "".join(messages)


def _filtered(daily_rows: int) -> dict[str, int]:
    daily = [str(p) for p in JOB.daily_files(Path("."))]
    return {JOB.filtered_filename: 5, **dict.fromkeys(daily, daily_rows)}


def test_complete_dataset_succeeds(monkeypatch, tmp_path: Path):
    result, log = _run(monkeypatch, tmp_path, _filtered(1))
    assert result.exit_code == 0, result.output
    assert "download complete downloaded=1 filtered=1" in log


@pytest.mark.parametrize(
    ("files", "status"),
    [
        (_filtered(0), "empty or unreadable"),  # issue #2033
        ({JOB.filtered_filename: 5}, "missing"),  # issue #2123
    ],
)
def test_unusable_dataset_fails(monkeypatch, tmp_path: Path, files, status: str):
    result, _ = _run(monkeypatch, tmp_path, files)
    assert result.exit_code == 1
    assert status in result.output


def test_dry_run_reports_a_plan(monkeypatch, tmp_path: Path):
    """Issue #2160: nothing ran, but the log said the download was complete."""
    result, log = _run(monkeypatch, tmp_path, {}, "--dry-run")
    assert result.exit_code == 0
    assert "planned downloaded=1 filtered=1" in log
    assert "complete" not in log


def test_raw_only_mode_summarizes_raw_files(monkeypatch, tmp_path: Path):
    """Issue #2161: raw mode reported the filtered files it never makes."""
    result, _ = _run(monkeypatch, tmp_path, {JOB.raw_filename: 7}, "--no-filter")
    assert result.exit_code == 0, result.output
    assert "ok" in result.output and "missing" not in result.output
