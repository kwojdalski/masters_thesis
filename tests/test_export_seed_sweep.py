"""Multi-seed sweeps in the thesis exporter (#859)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pytest

from scripts import export_eval_to_thesis
from trading_rl.evaluation.results_io import SEED_SWEEP_MANIFEST

_KEY = export_eval_to_thesis.SEED_DISTRIBUTION_KEY


def _args(input_dir: Path, results_root: Path) -> argparse.Namespace:
    return argparse.Namespace(
        scenario=None,
        input=input_dir,
        experiment_name="sweep",
        plots_dir=None,
        thesis_results_root=results_root,
        allow_split_fallback=False,
        allow_stale_results=False,
        allow_training_results=False,
        verbose=False,
    )


def _per_symbol_results(aapl: float, msft: float, symbols=("AAPL", "MSFT")) -> dict:
    values = {"AAPL": aapl, "MSFT": msft}
    return {
        f"test_{sym}": {"metrics": {"total_return": values[sym], "win_rate": 0.5}}
        for sym in symbols
    }


def _write(path: Path, payload: dict, mtime: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    os.utime(path, (mtime, mtime))


def _export(monkeypatch, input_dir: Path, results_root: Path) -> int:
    monkeypatch.setattr(
        export_eval_to_thesis, "_parse_args", lambda: _args(input_dir, results_root)
    )
    return export_eval_to_thesis.main()


def _snapshot(results_root: Path, name: str) -> dict:
    return json.loads((results_root / "sweep" / "latest_finished" / name).read_text())


def test_multi_seed_export_writes_the_seed_distribution(
    tmp_path: Path, monkeypatch
) -> None:
    sweep = tmp_path / "sweep"
    # Seed 100 sorts before 42 as a string; the reference must still be 42.
    seeds = {42: (0.1, 0.3), 43: (0.3, 0.5), 100: (0.5, 0.7)}
    for seed, (aapl, msft) in seeds.items():
        _write(
            sweep / f"seed_{seed}" / "results.json",
            _per_symbol_results(aapl, msft),
            2_000,
        )
    # A seed from an earlier sweep that the manifest excludes.
    _write(sweep / "seed_7" / "results.json", _per_symbol_results(9.0, 9.0), 2_000)
    (sweep / SEED_SWEEP_MANIFEST).write_text(json.dumps({"seeds": [42, 43, 100]}))
    results_root = tmp_path / "thesis"

    assert _export(monkeypatch, sweep, results_root) == 0

    report = _snapshot(results_root, "evaluation_report.json")
    # The existing fields are the reference seed's, as a single-run export.
    assert report["total_return"] == pytest.approx(0.2)
    assert report["__source_keys__"] == ["test_AAPL", "test_MSFT"]
    assert set(report["__per_symbol__"]) == {"test_AAPL", "test_MSFT"}

    block = report[_KEY]
    assert block["n_seeds"] == 3
    assert block["seeds"] == [42, 43, 100]
    assert block["reference_seed"] == 42
    assert block["source_split"] == "test"
    assert block["confidence_level"] == 0.95
    assert block["per_seed"]["43"]["total_return"] == pytest.approx(0.4)

    stats = block["summary"]["total_return"]
    # Seed means 0.2, 0.4, 0.6: sd 0.2, t(0.975, 2) = 4.302652729911275.
    half = 4.302652729911275 * 0.2 / 3**0.5
    assert stats["n"] == 3
    assert stats["mean"] == pytest.approx(0.4)
    assert stats["std"] == pytest.approx(0.2)
    assert (stats["min"], stats["max"]) == (pytest.approx(0.2), pytest.approx(0.6))
    assert stats["ci_low"] == pytest.approx(0.4 - half)
    assert stats["ci_high"] == pytest.approx(0.4 + half)
    assert block["summary"]["win_rate"]["std"] == pytest.approx(0.0)

    run = _snapshot(results_root, "run.json")
    assert run["seed_sweep"]["n_seeds"] == 3
    assert run["seed_sweep"]["reference_seed"] == 42
    assert run["source"]["results_file"].endswith("seed_42/results.json")


def test_seed_on_another_symbol_set_is_refused(tmp_path: Path, monkeypatch) -> None:
    sweep = tmp_path / "sweep"
    _write(sweep / "seed_1" / "results.json", _per_symbol_results(0.1, 0.2), 2_000)
    _write(
        sweep / "seed_2" / "results.json",
        _per_symbol_results(0.1, 0.2, symbols=("AAPL",)),
        2_000,
    )
    results_root = tmp_path / "thesis"

    assert _export(monkeypatch, sweep, results_root) == 1
    assert not (results_root / "sweep" / "latest_finished").exists()


def test_single_run_export_has_no_seed_block(tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "sweep"
    _write(run_dir / "results.json", _per_symbol_results(0.1, 0.3), 3_000)
    # An older sweep beside a newer single run: the single run is exported.
    for seed in (1, 2):
        _write(
            run_dir / f"seed_{seed}" / "results.json", _per_symbol_results(5, 5), 1_000
        )
    results_root = tmp_path / "thesis"

    assert _export(monkeypatch, run_dir, results_root) == 0

    report = _snapshot(results_root, "evaluation_report.json")
    assert _KEY not in report
    assert list(report) == [
        "total_return",
        "win_rate",
        "__source_split__",
        "__source_keys__",
        "__per_symbol__",
    ]
    assert report["total_return"] == pytest.approx(0.2)
    assert "seed_sweep" not in _snapshot(results_root, "run.json")


def test_sweep_of_one_seed_exports_without_a_block(tmp_path: Path, monkeypatch) -> None:
    sweep = tmp_path / "sweep"
    _write(sweep / "seed_42" / "results.json", _per_symbol_results(0.1, 0.3), 2_000)
    results_root = tmp_path / "thesis"

    assert _export(monkeypatch, sweep, results_root) == 0
    assert _KEY not in _snapshot(results_root, "evaluation_report.json")


def _test_results(total_return: float) -> dict:
    return {"test": {"metrics": {"total_return": total_return}}}


def test_newer_sweep_in_the_fallback_dir_beats_an_older_single_run(
    tmp_path: Path,
) -> None:
    """#1753: the export took primary/results.json whatever its age."""
    from trading_rl.evaluation.results_io import seed_result_files

    primary = tmp_path / "td3_x"
    pooled = tmp_path / "pooled_td3_x"
    _write(primary / "results.json", _test_results(0.1), 1_000)
    for seed, value in ((1, 0.5), (2, 0.7)):
        _write(pooled / f"seed_{seed}" / "results.json", _test_results(value), 2_000)

    files, is_sweep = export_eval_to_thesis._results_group((primary, pooled))

    assert is_sweep
    assert files == seed_result_files(primary, "test")


def test_newer_single_run_in_the_fallback_dir_beats_an_older_sweep(
    tmp_path: Path,
) -> None:
    primary = tmp_path / "td3_x"
    pooled = tmp_path / "pooled_td3_x"
    for seed in (1, 2):
        _write(primary / f"seed_{seed}" / "results.json", _test_results(0.5), 1_000)
    _write(pooled / "results.json", _test_results(0.1), 2_000)

    files, is_sweep = export_eval_to_thesis._results_group((primary, pooled))

    assert (files, is_sweep) == ([pooled / "results.json"], False)


def test_newer_train_only_results_do_not_hide_the_test_sweep(tmp_path: Path) -> None:
    sweep = tmp_path / "sweep"
    for seed, value in ((1, 0.5), (2, 0.7)):
        _write(sweep / f"seed_{seed}" / "results.json", _test_results(value), 1_000)
    _write(
        sweep / "results.json", {"train": {"metrics": {"total_return": 9.0}}}, 2_000
    )

    files, is_sweep = export_eval_to_thesis._results_group((sweep, sweep))

    assert is_sweep
    assert [f.parent.name for f in files] == ["seed_1", "seed_2"]
