"""H3 feature sensitivity report.

Compares out-of-sample performance across three feature-specification levels
(minimal, selected, full) to evaluate whether richer microstructure features
improve TD3 performance.

H3: Extending the state representation from basic snapshot features to a
broader microstructure-aware feature set leads to improved out-of-sample
performance under identical training and evaluation conditions.

Multi-seed support: if a log_dir contains sub-directories named seed_<N>
that each hold a results.json, metrics are aggregated as mean ± std across
seeds. A single results.json in log_dir itself is treated as a single seed.

Usage:
    uv run python scripts/h3_feature_sensitivity_report.py
    uv run python scripts/h3_feature_sensitivity_report.py --split val
    uv run python scripts/h3_feature_sensitivity_report.py --config src/configs/h3_feature_sensitivity.yaml
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from rich.console import Console
from rich.table import Table

from trading_rl.evaluation.results_io import (
    SplitEntry,
    basis_warning,
    load_split_entry,
    seed_result_files,
    seeds_basis,
)

_DEFAULT_CONFIG = Path("src/configs/h3_feature_sensitivity.yaml")

_METRICS: list[tuple[str, str, str]] = [
    ("sharpe_ratio", "Sharpe", ".3f"),
    ("sortino_ratio", "Sortino", ".3f"),
    ("total_return", "Return", ".2%"),
    ("max_drawdown", "Max DD", ".2%"),
    ("win_rate", "Win Rate", ".2%"),
    ("profit_factor", "PF", ".3f"),
]

_HIGHER_IS_BETTER = {
    "sharpe_ratio": True,
    "sortino_ratio": True,
    "total_return": True,
    # Signed-negative on the stored scale (np.min of equity/running_max - 1),
    # so a shallower drawdown is the larger value. See #498.
    "max_drawdown": True,
    "win_rate": True,
    "profit_factor": True,
}


def _load_single(results_json: Path, split: str) -> tuple[dict[str, float], SplitEntry]:
    """Return one results.json's split metrics and their provenance."""
    resolved = load_split_entry(results_json, split)
    return (resolved.entry.get("metrics") or {}), resolved


def load_metrics_with_seeds(
    log_dir: Path, split: str
) -> tuple[dict[str, float], dict[str, float], int, SplitEntry, dict[str, int]]:
    """Load metrics, aggregating across seed sub-directories when present.

    Returns:
        (mean_metrics, std_metrics, n_seeds, basis, counts)
        std_metrics is empty when n_seeds == 1, and omits a metric with
        fewer than two finite seed values. ``basis`` records how each
        seed's split was resolved (pooled entry, or a mean over per-symbol
        entries) so the table can show it and flag a mixed comparison.
        ``counts`` maps each aggregated metric to the number of finite seed
        values behind its mean; it is empty for a single seed.
    """
    loaded = [
        _load_single(path, split) for path in seed_result_files(log_dir, split=split)
    ]
    loaded = [(m, b) for m, b in loaded if m]

    if not loaded:
        return {}, {}, 0, SplitEntry({}, "", []), {}

    seed_metrics = [m for m, _ in loaded]
    # Seeds of one scenario must share a basis; if they do not, the basis is
    # "mixed" so basis_warning flags the row (#1585).
    basis = seeds_basis([b for _, b in loaded])

    if len(seed_metrics) == 1:
        return seed_metrics[0], {}, 1, basis, {}

    # Aggregate: mean and std across seeds for each metric key
    all_keys = {k for m in seed_metrics for k in m}
    mean_m: dict[str, float] = {}
    std_m: dict[str, float] = {}
    counts: dict[str, int] = {}
    for key in all_keys:
        # Same rule as results_io._mean_numeric: one inf seed (profit factor
        # with no losing step) made the mean inf and the std nan.
        vals = [
            m[key]
            for m in seed_metrics
            if key in m
            and isinstance(m[key], int | float)
            and not isinstance(m[key], bool)
            and math.isfinite(m[key])
        ]
        if vals:
            mean_m[key] = float(np.mean(vals))
            # The row shows Seeds = n_seeds, so a mean over fewer finite seeds
            # must carry its own count (#1864).
            counts[key] = len(vals)
            # One finite value has no dispersion estimate; a 0.0 here printed
            # as "+-0.000" beside a Seeds count of 2 and read as two seeds
            # that agreed exactly (#1478).
            if len(vals) > 1:
                std_m[key] = float(np.std(vals, ddof=1))
    return mean_m, std_m, len(seed_metrics), basis, counts


def fmt_val(key: str, val: Any, fmt_str: str) -> str:
    if val is None or not isinstance(val, int | float):
        return "—"
    try:
        return f"{val:{fmt_str}}"
    except (ValueError, TypeError):
        return "—"


def fmt_delta(key: str, val: Any, baseline: Any, fmt_str: str) -> str:
    """Format the delta relative to baseline with a direction indicator."""
    if not isinstance(val, int | float) or not isinstance(baseline, int | float):
        return "—"
    delta = val - baseline
    higher_better = _HIGHER_IS_BETTER.get(key, True)
    if fmt_str.endswith("%"):
        delta_str = f"{delta:+.2%}"
    else:
        delta_str = f"{delta:+.3f}"
    if delta == 0.0:
        return f"[dim]{delta_str}[/dim]"
    wins = (delta > 0 and higher_better) or (delta < 0 and not higher_better)
    color = "green" if wins else "red"
    return f"[{color}]{delta_str}[/{color}]"


def build_report_table(
    scenarios: list[dict[str, Any]], split: str, console: Console
) -> Table | None:
    # Collect data for all scenarios
    rows: list[
        tuple[dict, dict[str, float], dict[str, float], int, SplitEntry, dict[str, int]]
    ] = []
    for sc in scenarios:
        log_dir = Path(sc.get("log_dir", ""))
        mean_m, std_m, n, basis, counts = load_metrics_with_seeds(log_dir, split)
        rows.append((sc, mean_m, std_m, n, basis, counts))

    if not any(m for _, m, *_ in rows):
        console.print(
            "[yellow]  No results.json found for any scenario — skipping.[/yellow]"
        )
        return None

    # Deltas against the baseline are meaningless when the arms were not
    # evaluated on the same symbol set, so say so before printing them.
    warning = basis_warning([r[4] for r in rows])
    if warning:
        console.print(f"[bold red]  {warning}[/bold red]")

    # Find baseline metrics for delta computation
    baseline_metrics: dict[str, float] = {}
    for sc, mean_m, *_ in rows:
        if sc.get("baseline") and mean_m:
            baseline_metrics = mean_m
            break

    t = Table(
        title="H3 Feature Specification Sensitivity",
        show_header=True,
        header_style="bold",
    )
    t.add_column("Feature Set", style="cyan", no_wrap=True)
    t.add_column("N", justify="right", style="dim")
    t.add_column("Seeds", justify="right", style="dim")
    for _, display, _ in _METRICS:
        t.add_column(display, justify="right")
    if baseline_metrics:
        for _, display, _ in _METRICS:
            t.add_column(f"Δ {display}", justify="right")

    for sc, mean_m, std_m, n_seeds, _basis, counts in rows:
        label = sc.get("label", "?")
        n_features = str(sc.get("n_features", "—"))
        seeds_str = str(n_seeds) if n_seeds > 0 else "—"
        is_baseline = sc.get("baseline", False)

        if not mean_m:
            empty = ["—"] * len(_METRICS)
            row_vals = empty
            delta_vals = empty if baseline_metrics else []
        else:
            row_vals = []
            for key, _, fmt_str in _METRICS:
                cell = fmt_val(key, mean_m.get(key), fmt_str)
                if std_m and key in std_m and n_seeds > 1:
                    std_val = std_m[key]
                    std_str = fmt_val(key, std_val, fmt_str)
                    cell = f"{cell} ±{std_str}"
                n_finite = counts.get(key, n_seeds)
                if n_seeds > 1 and key in mean_m and n_finite < n_seeds:
                    # Fewer finite seeds than the Seeds column shows (a single
                    # one has no std at all, #1478); say how many (#1864).
                    cell = f"{cell} (n={n_finite})"
                row_vals.append(cell)

            delta_vals = []
            if baseline_metrics:
                for key, _, fmt_str in _METRICS:
                    if is_baseline:
                        delta_vals.append("[dim]baseline[/dim]")
                    else:
                        delta_vals.append(
                            fmt_delta(
                                key, mean_m.get(key), baseline_metrics.get(key), fmt_str
                            )
                        )

        style = "bold green" if is_baseline else None
        t.add_row(label, n_features, seeds_str, *row_vals, *delta_vals, style=style)

    # This table is already 15 columns wide, so the basis goes in the caption
    # rather than a 16th column that would truncate every metric.
    bases = {r.key: r for r in (row[4] for row in rows) if r.kind}
    only = next(iter(bases.values())) if len(bases) == 1 else None
    if only is not None and only.kind != "mixed":
        t.caption = (
            f"Evaluated on {', '.join(only.symbols)} (equal-weight mean)"
            if only.kind == "per_symbol"
            else "Evaluated on the training-written first file only"
            if only.kind == "training"
            else "Evaluated on the pooled split"
        )
    elif bases:
        t.caption = "MIXED BASIS — see the warning above; rows are not comparable"

    return t


def main() -> None:
    parser = argparse.ArgumentParser(description="H3 feature sensitivity report")
    parser.add_argument("--config", "-c", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Read scenario result directories from this root.",
    )
    args = parser.parse_args()

    console = Console()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        console.print(f"[red]Config not found: {cfg_path}[/red]")
        sys.exit(1)

    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)

    scenarios = cfg.get("scenarios", [])
    if args.results_root is not None:
        for scenario in scenarios:
            log_dir = Path(scenario.get("log_dir", ""))
            scenario["log_dir"] = str(args.results_root / log_dir.name)
    split = args.split

    console.print()
    console.print(
        f"[bold]H3 Feature Sensitivity Report[/bold]  [dim](split: {split})[/dim]"
    )
    console.print(
        "[dim]H3: More microstructure features → stronger out-of-sample performance.[/dim]"
    )
    console.print()

    table = build_report_table(scenarios, split, console)
    if table is None:
        console.print(
            "[yellow]No results found. Run `cli.py train` for each H3 scenario first:[/yellow]"
        )
        for sc in scenarios:
            console.print(
                f"  [dim]uv run python src/cli.py train pooled/{Path(sc.get('log_dir', '')).name}[/dim]"
            )
        sys.exit(0)

    console.print(table)
    console.print()

    console.print("[dim]Legend[/dim]")
    console.print(
        "  [dim][bold green]Bold green[/bold green] = baseline (Selected / 10-feature) scenario.[/dim]"
    )
    console.print(
        "  [dim]Δ columns show deviation from baseline: [green]green[/green] = improvement, [red]red[/red] = regression.[/dim]"
    )
    console.print(
        "  [dim]Seeds column: number of independent runs aggregated (mean ± std when > 1).[/dim]"
    )
    console.print(
        "  [dim]Max DD: lower magnitude is better (negative values = drawdown below peak).[/dim]"
    )


if __name__ == "__main__":
    main()
