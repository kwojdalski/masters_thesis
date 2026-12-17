#!/usr/bin/env python3
"""Promote `peek dataset --export` output into a committed thesis snapshot.

`peek dataset --export` writes to reports/peek/{scenario_name}/, which is
gitignored local scratch (like eval_results/ and mlruns/). Chapter 5 of the
thesis reads its data-prep tables directly from that gitignored directory,
so a CI checkout — which never runs `peek dataset` — always renders the
"not found" fallback for those tables.

This script copies the small derived summary files (a few KB each: file
inventory, correlations, split boundaries, feature stats) into
thesis/qmd/results/{experiment_name}/peek/, the directory this repo already
treats as a source of committed, reproducible snapshot data for CI Quarto
renders (see export_eval_to_thesis.py for the same pattern applied to
evaluate CLI output).

Usage:
    uv run python src/cli.py data preview \\
        pooled/td3_hft_lob_state_space_pooled_streaming_selected --export
    uv run python src/cli.py data preview \\
        pooled/td3_hft_lob_state_space_pooled_streaming_selected --corr --export
    uv run python src/cli.py data preview \\
        src/configs/scenarios/pooled/td3_hft_lob_state_space_pooled_streaming_selected/ \\
        --skip 500 --export
    uv run python scripts/export_peek_to_thesis.py \\
        pooled/td3_hft_lob_state_space_pooled_streaming_selected

    git add thesis/qmd/results/pooled_td3_hft_lob_state_space_pooled_streaming_selected/peek
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from cli.legacy import POSITIONAL, rename_options
from logger import get_logger, setup_logging

_RENAMED = {"--scenario": POSITIONAL}


logger = get_logger(__name__)

# Only the files `data preview --export` is the authoritative source for. Its
# correlations.csv and feature_stats.csv come from the AAPL staging frame; the
# thesis tables use the streamed versions from the feature-correlations and
# feature-stats export scripts, which a default run must not overwrite.
_SNAPSHOT_FILES = (
    "raw_file_inventory.json",
    "splits.json",
)
# Still copyable on explicit request (--files), e.g. for a quick look.
_ALL_FILES = (*_SNAPSHOT_FILES, "correlations.csv", "feature_stats.csv")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _peek_export_name(scenario: str, repo_root: Path) -> str:
    """Directory name `data preview --export` uses for ``scenario``.

    Resolves the argument the way `data preview` does, so a scenario given as
    a name, a directory or a ``train.yaml`` path finds the directory that
    command wrote rather than e.g. ``reports/peek/train.yaml`` (#1437).
    """
    from cli.commands.peek_command import _scenario_export_name

    scenarios = repo_root / "src" / "configs" / "scenarios"
    search = [Path(scenario), scenarios / scenario, scenarios / f"{scenario}.yaml"]
    config_path = next((p for p in search if p.exists()), Path(scenario))
    return _scenario_export_name(config_path)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Copy peek dataset --export output into a committed thesis snapshot.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "scenario",
        help="Scenario passed to `data preview`, e.g. "
        "pooled/td3_hft_lob_state_space_pooled_streaming_selected.",
    )
    p.add_argument(
        "--peek-dir",
        type=Path,
        metavar="DIR",
        help="Override the reports/peek/{scenario_name} source directory.",
    )
    p.add_argument(
        "--thesis-results-root",
        type=Path,
        metavar="DIR",
        help="Override the thesis/qmd/results root directory.",
    )
    p.add_argument(
        "--files",
        nargs="+",
        choices=_ALL_FILES,
        help="Copy only these files. Default: splits.json and raw_file_inventory.json.",
    )
    return p.parse_args(rename_options(sys.argv[1:], _RENAMED))


def main() -> int:
    setup_logging(level="INFO")
    args = _parse_args()
    repo_root = _repo_root()

    scenario_name = _peek_export_name(args.scenario, repo_root)
    from trading_rl.config import scenario_experiment_name

    # A scenario path must land in the same dir as its name (#1387).
    experiment_name = scenario_experiment_name(args.scenario)

    source_dir = args.peek_dir or (repo_root / "reports" / "peek" / scenario_name)
    thesis_results_root = args.thesis_results_root or (
        repo_root / "thesis" / "qmd" / "results"
    )
    dest_dir = thesis_results_root / experiment_name / "peek"

    if not source_dir.exists():
        logger.error(
            "source directory not found: {} — run `data preview {} --export` "
            "(and `--corr`) first",
            source_dir,
            args.scenario,
        )
        return 1

    dest_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    missing: list[str] = []
    for name in args.files or _SNAPSHOT_FILES:
        src = source_dir / name
        if not src.exists():
            missing.append(name)
            continue
        shutil.copy2(src, dest_dir / name)
        copied.append(name)

    logger.info("copied {} file(s) to {}", len(copied), dest_dir)
    for name in copied:
        logger.info("  {}", name)
    if missing:
        logger.warning(
            "missing from {} (not copied): {}", source_dir, ", ".join(missing)
        )

    return 0 if copied else 1


if __name__ == "__main__":
    raise SystemExit(main())
