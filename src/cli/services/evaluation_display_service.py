"""Display helpers for standalone policy evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.table import Table

from trading_rl.evaluation.metric_meta import METRIC_META_BY_KEY

if TYPE_CHECKING:
    import pandas as pd

PERF_ROW_KEYS = [
    "total_return",
    "sharpe_ratio",
    "sortino_ratio",
    "max_drawdown",
    "win_rate",
    "lose_rate",
    "profit_factor",
    "omega_ratio",
    "pct_long",
    "pct_short",
]
PERF_ROWS = [
    (key, METRIC_META_BY_KEY[key].label, METRIC_META_BY_KEY[key].fmt)
    for key in PERF_ROW_KEYS
]


class EvaluationDisplayService:
    """Render evaluation tables for the CLI."""

    def __init__(self, console: Console) -> None:
        self.console = console

    def print_metrics_table(
        self,
        split: str,
        metrics: dict[str, float],
        split_df: pd.DataFrame | None = None,
        symbols: list[str] | None = None,
    ) -> None:
        table = Table(title=f"Metrics ({split})", show_header=True, header_style="bold")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green", justify="right")
        if split_df is not None and not split_df.empty:

            def _fmt(ts):
                if hasattr(ts, "strftime"):
                    return ts.strftime("%Y-%m-%d %H:%M:%S UTC")
                return str(ts)[:19]

            table.add_row("Start Datetime", _fmt(split_df.index[0]))
            table.add_row("End Datetime", _fmt(split_df.index[-1]))
        if symbols:
            table.add_row("Symbols", ", ".join(symbols))
        for key, label, fmt in PERF_ROWS:
            if key in metrics:
                val = metrics[key]
                table.add_row(label, f"{val:{fmt}}")
        self.console.print(table)

    def print_benchmark_table(
        self,
        split: str,
        bench_out: dict[str, Any],
        strategy_metrics: dict[str, Any] | None = None,
    ) -> None:
        """Print absolute and relative metrics, one row per metric.

        Metrics are rows and runs (the strategy, then each benchmark) are
        columns. With 15 metric columns rich shrank every cell to an ellipsis
        on an 80-column terminal (#1928). A run per column keeps the table
        narrow, columns are never narrower than their values, and runs that
        do not fit the console width go to a further table, so no value is
        shown as a partial number.
        """
        rel_cols = [
            ("alpha", "Alpha", ".4f"),
            ("beta", "Beta", ".3f"),
            ("information_ratio", "Info Ratio", ".3f"),
            ("tracking_error", "Track. Error", ".4f"),
        ]

        def _fmt(val: Any, fmt: str) -> str:
            return f"{val:{fmt}}" if val is not None else "-"

        # (header, style, {metric key: formatted value})
        runs: list[tuple[str, str | None, dict[str, str]]] = []
        if strategy_metrics:
            cells = {
                key: _fmt(strategy_metrics.get(key), fmt) for key, _, fmt in PERF_ROWS
            }
            runs.append(("Strategy", "bold green", cells))
        for bench_name, entry in bench_out.items():
            bench_metrics = entry.get("benchmark_metrics", entry)
            rel_metrics = entry.get("relative_metrics", {})
            cells = {
                key: _fmt(bench_metrics.get(key), fmt) for key, _, fmt in PERF_ROWS
            }
            cells.update(
                {key: _fmt(rel_metrics.get(key), fmt) for key, _, fmt in rel_cols}
            )
            runs.append((str(bench_name), None, cells))

        rows = [*PERF_ROWS, *rel_cols]
        label_width = max(len(label) for _, label, _ in rows)

        def _col_width(header: str, cells: dict[str, str]) -> int:
            return max(len(header), *(len(v) for v in cells.values()))

        # Split the runs into tables that fit the console: a run column is
        # never narrower than its widest value or its name, so a narrow
        # terminal gets more tables rather than truncated numbers. Each
        # column costs its width plus two padding characters and a border.
        chunks: list[list[tuple[str, str | None, dict[str, str]]]] = []
        used = label_width + 4
        for run in runs:
            cost = _col_width(run[0], run[2]) + 3
            if chunks and used + cost + 1 <= self.console.width:
                chunks[-1].append(run)
                used += cost
            else:
                chunks.append([run])
                used = label_width + 4 + cost
        if not chunks:
            chunks.append([])

        for i, chunk in enumerate(chunks):
            title = f"Benchmark performance ({split})"
            if len(chunks) > 1:
                title += f" [{i + 1}/{len(chunks)}]"
            table = Table(title=title, show_header=True, header_style="bold")
            table.add_column("Metric", style="cyan", no_wrap=True)
            for header, style, cells in chunk:
                table.add_column(
                    header,
                    style=style,
                    justify="right",
                    no_wrap=True,
                    overflow="fold",
                    min_width=_col_width(header, cells),
                )
            for key, label, _ in rows:
                table.add_row(label, *(cells.get(key, "-") for _, _, cells in chunk))
            self.console.print(table)
