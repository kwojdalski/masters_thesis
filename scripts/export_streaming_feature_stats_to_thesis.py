#!/usr/bin/env python3
"""Recompute the engineered-feature distribution table over the streamed training set.

Chapter 5's feature-statistics table (Appendix, ``@tbl-feature-stats``) previously
read a ``feature_stats.csv`` produced by ``data preview``, which computes the
statistics from ``dataset.train_df``. For a streaming scenario that frame is a
small staging frame bounded by ``data.train_size`` (50,000 rows here); the policy
is actually trained by ``StreamingTradingEnv`` reading the memmap shards under
``data.memmap_dir``. The committed snapshot was therefore AAPL only, on a single
session, over roughly the first seven minutes after the open -- its tail
statistics (skew, kurtosis, min, max) understate the real training set by one to
three orders of magnitude.

This script computes the table from the memmap shards directly, limited to the
shards and rows the scenario trains on (``memmap_limits``). Each shard is one
symbol-session; the engineered ``feature_hft_*`` columns are stored already
normalized (causal running z-score, reset at session boundaries), exactly as the
env feeds them to the policy. The first ``--skip`` events of each shard are
dropped so the rolling-window features have reached steady state, matching the
note on the table.

Usage:
    uv run python scripts/export_streaming_feature_stats_to_thesis.py \\
        pooled/td3_hft_lob_state_space_pooled_streaming_selected

    git add thesis/qmd/results/pooled_td3_hft_lob_state_space_pooled_streaming_selected/peek/feature_stats.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from cli.legacy import POSITIONAL, rename_options
from trading_rl.data_loading import MemmapPaths, load_memmap_paths, memmap_limits

_RENAMED = {"--scenario": POSITIONAL}


_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCHEMA = [
    "feature",
    "selected",
    "mean",
    "std",
    "skew",
    "kurt",
    "q1",
    "q2",
    "q3",
    "min",
    "max",
    "nulls",
]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "scenario",
        nargs="?",
        default="pooled/td3_hft_lob_state_space_pooled_streaming_selected",
        metavar="NAME",
        help="Scenario directory under src/configs/scenarios/ (default: %(default)s).",
    )
    p.add_argument(
        "--skip",
        type=int,
        default=500,
        metavar="N",
        help="Events dropped from the start of each shard (default: %(default)s).",
    )
    p.add_argument(
        "--thesis-results-root",
        type=Path,
        default=_REPO_ROOT / "thesis" / "qmd" / "results",
        metavar="DIR",
    )
    args = p.parse_args(rename_options(sys.argv[1:], _RENAMED))
    # A negative skip slices from the end and keeps only the last rows (#1581).
    if args.skip < 0:
        p.error("--skip must be >= 0")
    return args


def _load_config(scenario: str) -> Any:
    """Load the scenario's ExperimentConfig."""
    from trading_rl import ExperimentConfig

    search = [
        Path(scenario),
        _REPO_ROOT / "src" / "configs" / "scenarios" / scenario,
    ]
    config_path = next((p for p in search if p.exists()), None)
    if config_path is None:
        raise SystemExit(f"scenario not found: {scenario}")
    return ExperimentConfig.load(config_path)


def _training_shards(config: Any) -> list[MemmapPaths]:
    """Return the memmap shards and row counts the scenario trains on.

    Scenarios share memmap directories, so a glob would also pick up shards
    left by a larger build and rows past this config's training split (#1577).
    """
    memmap_dir = Path(config.data.memmap_dir)
    if not memmap_dir.is_absolute():
        memmap_dir = _REPO_ROOT / memmap_dir
    shards = load_memmap_paths(memmap_dir, *memmap_limits(config.data))
    if not shards:
        raise SystemExit(f"no *_train_data.npy shards in {memmap_dir}")
    return shards


def main() -> int:
    args = _parse_args()
    config = _load_config(args.scenario)
    in_model = [str(c) for c in config.env.feature_columns]
    shards = _training_shards(config)

    columns = shards[0].columns
    for shard in shards[1:]:
        if shard.columns != columns:
            raise SystemExit(f"{shard.data_path.name} has a different column layout")
    feat_cols = [c for c in columns if c.startswith("feature_hft_")]
    col_idx = {c: columns.index(c) for c in feat_cols}

    mmaps = [np.load(sh.data_path, mmap_mode="r")[: sh.n_rows] for sh in shards]
    total_rows = sum(max(0, m.shape[0] - args.skip) for m in mmaps)
    print(
        f"{len(shards)} shards, {total_rows:,} events after skipping "
        f"{args.skip}/shard, {len(feat_cols)} engineered features"
    )

    rows = []
    for c in feat_cols:
        j = col_idx[c]
        v = np.concatenate(
            [np.asarray(m[args.skip :, j], dtype=np.float64) for m in mmaps]
        )
        finite = np.isfinite(v)
        nulls = int((~finite).sum())
        v = v[finite]
        q1, q2, q3 = (float(x) for x in np.percentile(v, [25, 50, 75]))
        rows.append(
            {
                "feature": c,
                "selected": c in in_model,
                "mean": float(v.mean()),
                "std": float(v.std(ddof=1)),
                "skew": float(skew(v, bias=False)),
                "kurt": float(kurtosis(v, fisher=True, bias=False)),
                "q1": q1,
                "q2": q2,
                "q3": q3,
                "min": float(v.min()),
                "max": float(v.max()),
                "nulls": nulls,
            }
        )

    df = pd.DataFrame(rows)[_SCHEMA]

    from trading_rl.config import scenario_experiment_name

    # A scenario path must land in the same dir as its name (#1387).
    experiment_name = scenario_experiment_name(args.scenario)
    dest = args.thesis_results_root / experiment_name / "peek" / "feature_stats.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    print(f"wrote {len(df)} rows to {dest}")

    show = df.copy()
    for col in ("mean", "std", "skew", "kurt", "q2", "min", "max"):
        show[col] = show[col].map(lambda x: f"{x:+.3f}")
    print(
        show[
            ["feature", "selected", "mean", "std", "skew", "kurt", "min", "max"]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
