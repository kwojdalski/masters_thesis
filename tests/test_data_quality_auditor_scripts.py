"""Regression tests for the data-quality-auditor skill scripts."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = (
    Path(__file__).resolve().parents[1] / ".claude/skills/data-quality-auditor/scripts"
)


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


profiler = _load("data_profiler")
missing = _load("missing_value_analyzer")
outliers = _load("outlier_detector")


def _run(module: ModuleType, monkeypatch, capsys, csv_file: Path, *args: str) -> str:
    """Run a script's main() on a CSV file and return its stdout."""
    argv = [module.__name__, "--file", str(csv_file), *args]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    return capsys.readouterr().out


@pytest.mark.parametrize("module", [profiler, missing, outliers])
def test_duplicate_headers_are_rejected(module, tmp_path: Path, monkeypatch, capsys):
    """Issue #2001: header a,a with row 1,2 read the value 2 twice."""
    csv_file = tmp_path / "d.csv"
    csv_file.write_text("a,a\n1,2\n")
    with pytest.raises(SystemExit) as exc:
        _run(module, monkeypatch, capsys, csv_file)
    assert exc.value.code == 1
    assert "duplicate column names: a" in capsys.readouterr().err


@pytest.mark.parametrize(
    "name", ["data_profiler", "missing_value_analyzer", "outlier_detector"]
)
def test_short_rows_read_as_missing_cells(name: str, tmp_path: Path):
    csv_file = tmp_path / "short.csv"
    csv_file.write_text("a,b,c\n1,2,3\n4,5\n")
    _, rows = _load(name).load_csv(str(csv_file))
    assert rows[1] == {"a": "4", "b": "5", "c": ""}


def test_large_integers_keep_their_spread():
    """Issue #2052: float() merged adjacent integers above 2**53."""
    profile = profiler.profile_column("a", [str(2**53), str(2**53 + 1)])
    assert (profile["min"], profile["max"]) == (2**53, 2**53 + 1)
    assert profile["std"] == pytest.approx(0.5**0.5)


def test_dirty_cells_are_counted_not_fatal(tmp_path: Path, monkeypatch, capsys):
    """Issue #2128: one dirty token dropped every statistic without a warning."""
    profile = profiler.profile_column("a", ["1", "2", "3", "oops", "inf"])
    assert profile["invalid_count"] == 2
    assert (profile["min"], profile["max"], profile["mean"]) == (1, 3, 2)

    csv_file = tmp_path / "d.csv"
    csv_file.write_text("a\n1\n2\n3\noops\n")
    out = _run(profiler, monkeypatch, capsys, csv_file)
    assert "1 non-numeric or non-finite value(s)" in out


def test_single_number_has_no_deviation(tmp_path: Path, monkeypatch, capsys):
    csv_file = tmp_path / "d.csv"
    csv_file.write_text("a\n5\n")
    assert "Std: n/a" in _run(profiler, monkeypatch, capsys, csv_file)


@pytest.mark.parametrize("value", ["0.001", "0.00001", str(2**53 + 1)])
def test_monitoring_interval_contains_the_observed_mean(value: str):
    """Issue #2053: a constant 0.001 got the interval [0.00, 0.00]."""
    profile = profiler.profile_column("a", [value] * 3)
    (bounds,) = profiler.monitoring_thresholds([profile])
    assert bounds["mean_min"] <= profiler.to_number(value) <= bounds["mean_max"]


def test_monitor_thresholds_reach_both_formats(tmp_path: Path, monkeypatch, capsys):
    """Issue #2177: --monitor was ignored with --format json."""
    csv_file = tmp_path / "d.csv"
    csv_file.write_text("a,b\n0.001,x\n0.001,\n")
    text = _run(profiler, monkeypatch, capsys, csv_file, "--monitor")
    assert "a: mean within [0.001, 0.001]" in text
    assert "b: null_pct <= 75%" in text

    args = ("--monitor", "--format", "json")
    report = json.loads(_run(profiler, monkeypatch, capsys, csv_file, *args))
    assert report["monitoring_thresholds"] == [
        {"column": "a", "mean_min": 0.001, "mean_max": 0.001},
        {"column": "b", "null_pct_max": 75.0},
    ]


@pytest.mark.parametrize("module", [profiler, missing])
def test_mixed_integers_and_fractions_are_float(module):
    """Issue #2076: 1, 2, 3.5 was typed as int."""
    assert module.infer_type(["1", "2", "3.5"]) == "float"
    assert module.infer_type(["1", "2", "3"]) == "int"


def test_constant_check_does_not_lower_severity(tmp_path: Path, monkeypatch, capsys):
    """Issue #2077: a 90% missing constant column fell from red to yellow."""
    csv_file = tmp_path / "d.csv"
    csv_file.write_text("a,b\n" + "x,1\n" + ",2\n" * 9)
    out = _run(profiler, monkeypatch, capsys, csv_file)
    assert "\N{LARGE RED CIRCLE} a" in out


def test_rare_null_still_needs_action():
    """Issue #2054: one null in 30000 rounded to 0% and "No action needed"."""
    stats = missing.null_stats([True] + [False] * 29999)
    assert missing.recommend_strategy(stats["pct"], "int").startswith("Drop rows")


@pytest.mark.parametrize(
    ("nulls", "expected"),
    [
        ([10, 11, 12, 90], "MNAR"),
        ([10, 12, 14, 16], "MNAR"),
        ([10, 36, 63, 90], "MCAR"),
    ],
)
def test_clustered_nulls_differ_from_spaced_ones(nulls: list[int], expected: str):
    """Issue #2055: the average gap ignored where the nulls in between sit."""
    mask = [i in nulls for i in range(100)]
    assert missing.classify_mechanism("a", mask, {"a": mask}).startswith(expected)


def test_threshold_applies_to_text_and_json(tmp_path: Path, monkeypatch, capsys):
    """Issues #2129, #2130: complete columns were listed and JSON ignored it."""
    csv_file = tmp_path / "d.csv"
    rows = [f"1,{'' if i == 0 else 1},{'' if i < 60 else 1}\n" for i in range(100)]
    csv_file.write_text("full,rare,sparse\n" + "".join(rows))

    text = _run(missing, monkeypatch, capsys, csv_file, "--threshold", "0.5")
    assert "Nulls: 60 (60.0%)" in text
    assert text.count("Nulls:") == 1

    args = ("--threshold", "0.5", "--format", "json")
    report = json.loads(_run(missing, monkeypatch, capsys, csv_file, *args))
    assert [c["column"] for c in report["columns"]] == ["sparse"]


def test_explicit_iqr_multiplier_is_used():
    """Issue #2002: a multiplier of 3 was replaced by 1.5."""
    result = outliers.analyze_column("a", [1, 2, 3, 4], "iqr", 3.0)
    assert (result["lower_bound"], result["upper_bound"]) == (-2.75, 7.75)


def test_zero_mad_is_indeterminate_unless_constant(tmp_path, monkeypatch, capsys):
    """Issue #2131: [1, 1, 1, 100] was declared clean although never scored."""
    result = outliers.analyze_column("a", [1, 1, 1, 100], "mzscore", 3.5)
    assert result["outlier_count"] is None
    assert result["risk_assessment"].startswith("Indeterminate")
    constant = outliers.analyze_column("a", [1, 1, 1, 1], "mzscore", 3.5)
    assert constant["risk_assessment"].startswith("Clean")

    csv_file = tmp_path / "d.csv"
    csv_file.write_text("a\n1\n1\n1\n100\n")
    out = _run(outliers, monkeypatch, capsys, csv_file, "--method", "mzscore")
    assert "INDETERMINATE COLUMNS" in out
    assert "Clean columns" not in out


@pytest.mark.parametrize("method", ["iqr", "zscore", "mzscore"])
def test_excluded_values_are_reported(method: str, tmp_path: Path, monkeypatch, capsys):
    """Issues #2056, #2133: infinity gave a clean verdict, bad cells vanished."""
    csv_file = tmp_path / "d.csv"
    rows = ["1,1", "2,2", "3,3", "4,4", "inf,oops", "5,oops"]
    csv_file.write_text("a,b\n" + "\n".join(rows) + "\n")
    args = ("--method", method)

    text = _run(outliers, monkeypatch, capsys, csv_file, *args)
    assert "a: 0 non-numeric, 1 non-finite" in text
    assert "b: 2 non-numeric, 0 non-finite" in text
    assert "Clean columns: b" in text

    report = _run(outliers, monkeypatch, capsys, csv_file, *args, "--format", "json")
    a, b = json.loads(report)
    assert (a["nonfinite_count"], a["outlier_count"]) == (1, 0)
    assert a["risk_assessment"].startswith("Non-finite")
    assert b["invalid_count"] == 2


@pytest.mark.parametrize("threshold", ["-1", "0", "nan", "inf"])
def test_threshold_must_be_finite_and_positive(
    threshold: str, tmp_path: Path, monkeypatch, capsys
):
    """Issue #2132: a negative threshold flagged even a point at the mean."""
    csv_file = tmp_path / "d.csv"
    csv_file.write_text("a\n1\n2\n3\n4\n")
    with pytest.raises(SystemExit) as exc:
        _run(outliers, monkeypatch, capsys, csv_file, f"--threshold={threshold}")
    assert exc.value.code == 2
