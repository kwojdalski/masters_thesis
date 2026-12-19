"""``result collect`` must honour --overwrite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import typer
from rich.console import Console

from cli.commands.collect_results_command import (
    CollectResultsCommand,
    CollectResultsParams,
)


def _source(tmp_path: Path, name: str) -> str:
    src = tmp_path / f"src_{name}"
    src.mkdir()
    (src / "results.json").write_text(
        json.dumps({"test": {"n_steps": 1, "metrics": {"total_return": 0.1}}})
    )
    return str(src)


def _run(tmp_path: Path, algos: list[str], overwrite: bool) -> None:
    CollectResultsCommand(Console()).execute(
        CollectResultsParams(
            algorithms=algos,
            dirs=[
                _source(tmp_path, a)
                if not (tmp_path / f"src_{a}").exists()
                else str(tmp_path / f"src_{a}")
                for a in algos
            ],
            output_dir=tmp_path / "out",
            overwrite=overwrite,
        )
    )


def test_existing_output_is_refused_without_overwrite(tmp_path: Path) -> None:
    _run(tmp_path, ["ppo", "dqn"], overwrite=False)
    before = (tmp_path / "out" / "manifest.json").read_text()

    with pytest.raises(typer.Exit):
        _run(tmp_path, ["ppo"], overwrite=False)

    assert (tmp_path / "out" / "manifest.json").read_text() == before


def test_overwrite_replaces_previous_output(tmp_path: Path) -> None:
    _run(tmp_path, ["ppo", "dqn"], overwrite=False)
    _run(tmp_path, ["ppo"], overwrite=True)

    assert (tmp_path / "out" / "ppo").is_dir()
    assert not (tmp_path / "out" / "dqn").exists()
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["algorithms"] == ["ppo"]


def test_all_benchmarks_in_results_get_a_row(tmp_path: Path) -> None:
    src = tmp_path / "src_ppo"
    src.mkdir()
    bench = {
        "benchmark_metrics": {"total_return": 0.01},
        "relative_metrics": {"information_ratio": 1.0},
    }
    names = ["buy_and_hold", "short_and_hold", "max_profit", "random_actions"]
    (src / "results.json").write_text(
        json.dumps(
            {
                "test": {
                    "n_steps": 1,
                    "metrics": {"total_return": 0.1},
                    "benchmarks": dict.fromkeys(names, bench),
                }
            }
        )
    )
    CollectResultsCommand(Console()).execute(
        CollectResultsParams(
            algorithms=["ppo"], dirs=[str(src)], output_dir=tmp_path / "out"
        )
    )
    rows = json.loads(
        (tmp_path / "out" / "comparison" / "benchmark_table.json").read_text()
    )
    assert [r["benchmark"] for r in rows] == names


def test_missing_source_fails_without_touching_previous_output(
    tmp_path: Path,
) -> None:
    """#1352: a typo in --dir wiped the earlier collection and exited 0."""
    _run(tmp_path, ["td3"], overwrite=False)
    with pytest.raises(typer.Exit):
        CollectResultsCommand(Console()).execute(
            CollectResultsParams(
                algorithms=["td3"],
                dirs=[str(tmp_path / "typo")],
                output_dir=tmp_path / "out",
                overwrite=True,
            )
        )
    assert (tmp_path / "out" / "td3" / "results.json").exists()


def test_per_symbol_plots_are_collected(tmp_path: Path) -> None:
    """#1298: evaluate --per-symbol writes PNGs under per_symbol/<SYM>/."""
    src = Path(_source(tmp_path, "td3"))
    png = src / "per_symbol" / "AAPL" / "test_AAPL_reward_plot.png"
    png.parent.mkdir(parents=True)
    png.write_bytes(b"png")
    CollectResultsCommand(Console()).execute(
        CollectResultsParams(
            algorithms=["td3"], dirs=[str(src)], output_dir=tmp_path / "out"
        )
    )
    copied = tmp_path / "out" / "td3" / "plots" / "per_symbol" / "AAPL"
    assert (copied / "test_AAPL_reward_plot.png").read_bytes() == b"png"


def test_duplicate_algorithm_names_are_rejected(tmp_path: Path) -> None:
    """#1633: TD3/td3 shared one output folder; the second source overwrote it."""
    _run(tmp_path, ["ppo"], overwrite=False)
    before = (tmp_path / "out" / "manifest.json").read_text()
    a = tmp_path / "a"
    b = tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        (d / "results.json").write_text(json.dumps({"test": {"metrics": {}}}))

    with pytest.raises(typer.Exit):
        CollectResultsCommand(Console()).execute(
            CollectResultsParams(
                algorithms=["TD3", "td3"],
                dirs=[str(a), str(b)],
                output_dir=tmp_path / "out",
                overwrite=True,
            )
        )
    assert (tmp_path / "out" / "manifest.json").read_text() == before


def test_unparseable_source_fails_without_touching_previous_output(
    tmp_path: Path,
) -> None:
    """#1733: a truncated results.json crashed after the old output was wiped."""
    _run(tmp_path, ["td3", "ddpg"], overwrite=False)
    before = (tmp_path / "out" / "manifest.json").read_text()
    bad = tmp_path / "src_ddpg" / "results.json"
    bad.write_text(bad.read_text()[:20])

    with pytest.raises(typer.Exit):
        _run(tmp_path, ["td3", "ddpg"], overwrite=True)

    assert (tmp_path / "out" / "manifest.json").read_text() == before
    assert (tmp_path / "out" / "td3" / "results.json").exists()
    assert (tmp_path / "out" / "ddpg" / "results.json").exists()


def test_non_object_source_is_rejected(tmp_path: Path) -> None:
    src = tmp_path / "src_ppo"
    src.mkdir()
    (src / "results.json").write_text(json.dumps({"test": [1, 2]}))
    with pytest.raises(typer.Exit):
        _run(tmp_path, ["ppo"], overwrite=False)
    assert not (tmp_path / "out").exists()


def test_source_inside_previous_output_is_kept(tmp_path: Path) -> None:
    """#1739: --dir out/td3 was deleted by --overwrite, then skipped (exit 0)."""
    src = Path(_source(tmp_path, "td3"))
    (src / "equity.png").write_bytes(b"png")
    _run(tmp_path, ["td3"], overwrite=False)
    collected = tmp_path / "out" / "td3"
    # Make the collected copy look like an evaluate output dir with a PNG.
    (collected / "equity.png").write_bytes(b"png2")

    CollectResultsCommand(Console()).execute(
        CollectResultsParams(
            algorithms=["TD3", "PPO"],
            dirs=[str(collected), _source(tmp_path, "ppo")],
            output_dir=tmp_path / "out",
            overwrite=True,
        )
    )
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["algorithms"] == ["td3", "ppo"]
    assert (collected / "results.json").exists()
    assert (collected / "plots" / "equity.png").read_bytes() == b"png2"
    rows = json.loads(
        (tmp_path / "out" / "comparison" / "metrics_table.json").read_text()
    )
    assert {r["algorithm"] for r in rows} == {"TD3", "PPO"}


@pytest.mark.parametrize("label", ["..", ".", "TD3/dsr", ""])
def test_path_like_algorithm_names_are_rejected(tmp_path: Path, label: str) -> None:
    """#1823: the label is a folder name; ".." wrote into the parent folder."""
    _run(tmp_path, ["ppo"], overwrite=False)
    before = (tmp_path / "out" / "manifest.json").read_text()
    src = tmp_path / "a"
    src.mkdir()
    (src / "results.json").write_text(json.dumps({"test": {"metrics": {}}}))

    with pytest.raises(typer.Exit):
        CollectResultsCommand(Console()).execute(
            CollectResultsParams(
                algorithms=[label],
                dirs=[str(src)],
                output_dir=tmp_path / "out",
                overwrite=True,
            )
        )
    assert (tmp_path / "out" / "manifest.json").read_text() == before
    assert not (tmp_path / "results.json").exists()


def test_overwrite_ignores_manifest_entries_outside_output(tmp_path: Path) -> None:
    """#1823: an old manifest naming ".." made --overwrite delete the parent."""
    _run(tmp_path, ["ppo"], overwrite=False)
    manifest_path = tmp_path / "out" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["algorithms"] = ["..", ".", "ppo"]
    manifest_path.write_text(json.dumps(manifest))
    notes = tmp_path / "user_notes.txt"
    notes.write_text("keep me")

    _run(tmp_path, ["dqn"], overwrite=True)

    assert notes.read_text() == "keep me"
    assert (tmp_path / "out" / "dqn").is_dir()
    assert not (tmp_path / "out" / "ppo").exists()


def test_empty_source_list_is_rejected_without_touching_output(
    tmp_path: Path,
) -> None:
    """#1980: empty algorithm/dir lists wiped the previous collection."""
    _run(tmp_path, ["td3"], overwrite=False)
    before = (tmp_path / "out" / "manifest.json").read_text()

    with pytest.raises(typer.Exit):
        CollectResultsCommand(Console()).execute(
            CollectResultsParams(
                algorithms=[], dirs=[], output_dir=tmp_path / "out", overwrite=True
            )
        )

    assert (tmp_path / "out" / "manifest.json").read_text() == before
    assert (tmp_path / "out" / "td3" / "results.json").exists()
