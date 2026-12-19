"""Compare equity curves for the same symbol/split across multiple scenarios.

Edit SCENARIOS below to add or remove entries.  Each entry is a tuple of
(log_dir, display_label).  The script verifies that Buy-and-Hold final values
match across scenarios — a mismatch means different underlying data.

Usage:
    uv run python scripts/compare_equity_curves.py
    uv run python scripts/compare_equity_curves.py --symbols AAPL --split test
    uv run python scripts/compare_equity_curves.py --symbols AAPL META --split val --output plots
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd
from plotnine import (
    aes,
    geom_line,
    ggplot,
    labs,
    scale_color_manual,
    scale_linetype_manual,
)

# Import thesis visual style
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from cli.legacy import rename_options
from trading_rl.config import EXPERIMENT_OUTPUT_DIR
from trading_rl.evaluation.thesis_theme import (
    FIGURE_HEIGHT,
    FIGURE_WIDTH,
    LINETYPE,
    PALETTE,
    thesis_theme,
)

_RENAMED = {"--output-dir": "--output"}


# ---------------------------------------------------------------------------
# Configure scenarios here
# ---------------------------------------------------------------------------
# Log dirs as _derive_experiment_name builds them: every path part below
# scenarios/ joins the name, so scenarios under pooled/ carry a "pooled_"
# prefix, and the root honors EXPERIMENT_OUTPUT_DIR (#1718).
SCENARIOS: list[tuple[str, str]] = [
    (
        str(
            EXPERIMENT_OUTPUT_DIR
            / "pooled_td3_hft_lob_state_space_pooled_streaming_selected_dsr"
        ),
        "TD3",
    ),
    (
        str(
            EXPERIMENT_OUTPUT_DIR
            / "pooled_ddpg_hft_lob_state_space_pooled_streaming_selected_dsr"
        ),
        "DDPG",
    ),
    # (str(EXPERIMENT_OUTPUT_DIR / "<subdir>_<scenario>"), "Label"),
]

# Per-run labels of the evaluated policy, in order of preference: learners
# write "Deterministic", the RANDOM baseline is relabelled "Random" by
# policy_plot_identity (#1715). Every other Run in a portfolio_value_plot.csv
# is a benchmark; an allow-list silently dropped whichever ones it did not
# name, e.g. Short-and-Hold and Max Profit (#1438).
_POLICY_RUNS: tuple[str, ...] = ("Deterministic", "Random")

# Wong (2011) colorblind-safe colors for agent lines, in order
_AGENT_COLORS: list[str] = [
    "#CC0000",  # red
    "#0072B2",  # blue
    "#009E73",  # green
    "#F0E442",  # yellow
    "#CC79A7",  # pink
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _csv_path(log_dir: str | Path, split: str, symbol: str) -> Path:
    name = f"{split}_{symbol}_portfolio_value_plot.csv"
    # evaluate --per-symbol writes under per_symbol/<SYM>/; older runs wrote
    # at the top level.
    per_symbol = Path(log_dir) / "per_symbol" / symbol / name
    return per_symbol if per_symbol.exists() else Path(log_dir) / name


def _load_csv(log_dir: str | Path, split: str, symbol: str) -> pd.DataFrame:
    path = _csv_path(log_dir, split, symbol)
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _bah_final(df: pd.DataFrame) -> float | None:
    bah = df[df["Run"] == "Buy-and-Hold"]
    if bah.empty:
        return None
    return float(bah.sort_values("Steps")["Portfolio_Value"].iloc[-1])


def _policy_run(df: pd.DataFrame) -> str | None:
    """Run label of the evaluated policy in one equity CSV, if any.

    "Deterministic" wins when present, so a learner's extra "Random" rollout
    stays a baseline line rather than replacing the policy.
    """
    runs = set(df["Run"].astype(str))
    return next((r for r in _POLICY_RUNS if r in runs), None)


def build_merged_df(
    scenarios: list[tuple[str, str]],
    symbol: str,
    split: str,
    stride: int,
) -> pd.DataFrame:
    """Load and merge equity data, emitting warnings when data may differ."""
    labels = [label for _, label in scenarios]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"Scenario labels must be unique, got {labels}")
    frames: list[pd.DataFrame] = []
    reference_bah: float | None = None
    reference_steps: list | None = None
    benchmarks_added: set[str] = set()
    n_agents = 0

    for log_dir, label in scenarios:
        try:
            raw = _load_csv(log_dir, split, symbol)
        except FileNotFoundError as exc:
            print(f"WARNING: {exc} — skipping '{label}'")
            continue

        all_steps = sorted(raw["Steps"].unique())
        if not all_steps:
            print(f"WARNING: no rows in equity CSV for '{label}' — skipping")
            continue

        # Apples-to-apples: step grid check
        if reference_steps is None:
            reference_steps = all_steps
        elif all_steps != reference_steps:
            print(
                f"WARNING: '{label}' has {len(all_steps)} steps "
                f"({all_steps[0]}..{all_steps[-1]}) but reference has "
                f"{len(reference_steps)} ({reference_steps[0]}.."
                f"{reference_steps[-1]}) on another grid — may not be the same "
                "evaluation data"
            )

        # Apples-to-apples: Buy-and-Hold final value check
        bah = _bah_final(raw)
        if bah is not None:
            if not math.isfinite(bah):
                print(
                    f"WARNING: '{label}' Buy-and-Hold final is {bah} — cannot "
                    "check that scenarios use the same data"
                )
            elif reference_bah is None:
                reference_bah = bah
            elif abs(bah - reference_bah) > 0.01:
                print(
                    f"WARNING: '{label}' Buy-and-Hold final={bah:.2f} differs from "
                    f"reference={reference_bah:.2f} — scenarios may use different data"
                )

        # Always keep each run's final step: all_steps[::stride] drops it unless
        # the length is a multiple of the stride, which cut off the end of every
        # equity curve, the value the comparison is mostly read for. Runs can end
        # at different steps (#2043).
        last_steps = raw.groupby("Run")["Steps"].transform("max")
        thinned = raw[
            raw["Steps"].isin(all_steps[::stride]) | (raw["Steps"] == last_steps)
        ]

        policy_run = _policy_run(raw)

        # Add each benchmark once (identical across scenarios on the same data)
        bench = thinned[
            (thinned["Run"] != policy_run) & ~thinned["Run"].isin(benchmarks_added)
        ]
        if not bench.empty:
            frames.append(bench)
            benchmarks_added |= set(bench["Run"])

        # Add agent line with scenario label
        if policy_run is None:
            print(f"WARNING: no policy run {_POLICY_RUNS} in '{label}' — skipping")
            continue
        agent = thinned[thinned["Run"] == policy_run].copy()
        agent["Run"] = label
        frames.append(agent)
        n_agents += 1

    if not n_agents:
        raise SystemExit(
            "No agent data loaded — check SCENARIOS paths and --symbol / --split args"
        )
    if clash := benchmarks_added & set(labels):
        raise SystemExit(f"Scenario labels clash with benchmark names: {clash}")

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _build_palette(
    scenario_labels: list[str], benchmark_runs: list[str]
) -> dict[str, str]:
    palette: dict[str, str] = {}
    for i, label in enumerate(scenario_labels):
        palette[label] = _AGENT_COLORS[i % len(_AGENT_COLORS)]
    for run in benchmark_runs:
        palette[run] = PALETTE.get(run, "#888888")
    return palette


def _build_linetype(
    scenario_labels: list[str], benchmark_runs: list[str]
) -> dict[str, str]:
    lt: dict[str, str] = dict.fromkeys(scenario_labels, "solid")
    for run in benchmark_runs:
        lt[run] = LINETYPE.get(run, "dashed")
    return lt


def _positive_int(value: str) -> int:
    """Argparse type for ``--stride``: a slice step must be at least 1.

    0 made ``all_steps[::stride]`` raise after the CSVs were loaded, and a
    negative step silently sampled a different grid from the last step (#1719).
    """
    stride = int(value)
    if stride < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {stride}")
    return stride


def plot_equity_comparison(
    df: pd.DataFrame,
    scenario_labels: list[str],
    symbol: str,
    split: str,
) -> ggplot:
    benchmark_runs = [r for r in df["Run"].unique() if r not in scenario_labels]
    palette = _build_palette(scenario_labels, benchmark_runs)
    lt = _build_linetype(scenario_labels, benchmark_runs)

    return (
        ggplot(df, aes(x="Steps", y="Portfolio_Value", color="Run", linetype="Run"))
        + geom_line(size=0.32)
        + labs(
            title=f"Portfolio Value — {symbol} ({split})",
            x="Steps",
            y="Portfolio Value ($)",
        )
        + scale_color_manual(values=palette, name="Strategy")
        + scale_linetype_manual(values=lt, name="Strategy")
        + thesis_theme()
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare equity curves across scenarios for the same symbol/split"
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["META"],
        help="Symbol(s) to plot, one output file per symbol (default: META)",
    )
    parser.add_argument(
        "--split",
        default="val",
        choices=["val", "test", "train"],
        help="Data split (default: val)",
    )
    parser.add_argument(
        "--stride",
        type=_positive_int,
        default=50,
        help="Plot every Nth step to keep file size manageable (default: 50)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path(__file__).parent.parent / "thesis" / "qmd" / "src" / "_figures",
        help="Directory for output PNG files (default: thesis/qmd/src/_figures)",
    )
    args = parser.parse_args(rename_options(sys.argv[1:], _RENAMED))

    args.output.mkdir(parents=True, exist_ok=True)
    scenario_labels = [label for _, label in SCENARIOS]

    for symbol in args.symbols:
        print(f"\nBuilding {args.split} comparison for {symbol}...")
        df = build_merged_df(SCENARIOS, symbol, args.split, stride=args.stride)
        print(f"  Rows: {len(df)}  Runs: {sorted(df['Run'].unique())}")

        p = plot_equity_comparison(df, scenario_labels, symbol, args.split)

        out = args.output / f"compare_{args.split}_{symbol}.png"
        p.save(
            str(out), width=FIGURE_WIDTH, height=FIGURE_HEIGHT, dpi=225, verbose=False
        )
        print(f"  Saved: {out}")


if __name__ == "__main__":
    main()
