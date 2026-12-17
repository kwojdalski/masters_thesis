from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import export_observation_sample_to_thesis as exporter


def _export(monkeypatch: pytest.MonkeyPatch, src: Path, root: Path, limit: int) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_observation_sample_to_thesis.py",
            "--input",
            str(src),
            "--split",
            "test",
            "--symbol",
            "AAPL",
            "--limit",
            str(limit),
            "--thesis-results-root",
            str(root),
        ],
    )
    assert exporter.main() == 0


def test_reexport_replaces_the_earlier_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #1117: the reader picks the largest match, so a longer earlier snapshot
    # left beside a new one would keep being rendered.
    src = tmp_path / "src.parquet"
    pd.DataFrame({"x": range(50)}).to_parquet(src)
    root = tmp_path / "results"
    other = root / "observation_samples" / "test_MSFT_observations_head_9.parquet"
    other.parent.mkdir(parents=True)
    pd.DataFrame({"x": [1]}).to_parquet(other)

    _export(monkeypatch, src, root, 40)
    _export(monkeypatch, src, root, 10)

    names = sorted(p.name for p in (root / "observation_samples").iterdir())
    assert names == [
        "test_AAPL_observations_head_10.parquet",
        "test_MSFT_observations_head_9.parquet",
    ]


@pytest.mark.parametrize("limit", [0, -1])
def test_nonpositive_limit_keeps_the_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    # #1580: head(0) wrote an empty snapshot and head(-1) an untrimmed one,
    # both after deleting the committed file.
    src = tmp_path / "src.parquet"
    pd.DataFrame({"x": range(50)}).to_parquet(src)
    root = tmp_path / "results"
    _export(monkeypatch, src, root, 10)
    monkeypatch.setattr(sys, "argv", [*sys.argv[:-3], str(limit), *sys.argv[-2:]])
    with pytest.raises(SystemExit):
        exporter.main()
    names = [p.name for p in (root / "observation_samples").iterdir()]
    assert names == ["test_AAPL_observations_head_10.parquet"]


def test_empty_source_keeps_the_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src.parquet"
    pd.DataFrame({"x": range(50)}).to_parquet(src)
    root = tmp_path / "results"
    _export(monkeypatch, src, root, 10)
    pd.DataFrame({"x": pd.Series([], dtype=int)}).to_parquet(src)
    assert exporter.main() == 1
    names = [p.name for p in (root / "observation_samples").iterdir()]
    assert names == ["test_AAPL_observations_head_10.parquet"]
