"""Pipeline profiler — tracks wall-clock time per named stage and prints a summary table."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from rich.console import Console
from rich.table import Table


@dataclass
class _Record:
    calls: int = 0
    total_s: float = 0.0
    level: int = 1


class PipelineProfiler:
    """Accumulates timing records for named pipeline stages.

    Child stages (level 2) are automatically prefixed with their parent stage name:

        with profiler.stage("runtime_build"):
            with profiler.stage("data_preparation", 2):
                ...
        # recorded as "runtime_build.data_preparation"
    """

    def __init__(self, level: int = 1) -> None:
        self.level = level
        # Keyed by path, not joined name: a stage may have a dot in its name.
        self._records: dict[tuple[str, ...], _Record] = defaultdict(_Record)
        self._wall_start: float = time.monotonic()
        # Per thread: concurrent stages are not each other's parents.
        self._local = threading.local()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.level > 0

    @contextmanager
    def stage(self, name: str, level: int = 1) -> Generator[None, None, None]:
        if self.level < level:
            yield
            return

        parent = getattr(self._local, "stack", ())
        path = self._local.stack = (*parent, name)
        t0 = time.monotonic()
        try:
            yield
        finally:
            elapsed = time.monotonic() - t0
            self._local.stack = parent
            with self._lock:
                rec = self._records[path]
                rec.calls += 1
                rec.total_s += elapsed
                rec.level = level

    def top_level_seconds(self) -> float:
        return sum(r.total_s for path, r in self._records.items() if len(path) == 1)

    def print_table(self, console: Console | None = None) -> None:
        if not self.enabled or not self._records:
            return

        console = console or Console()
        wall_total = time.monotonic() - self._wall_start
        # Nested stages run inside their parent's wall time; summing them too
        # would double count and hide the unaccounted row.
        total_accounted = self.top_level_seconds()

        table = Table(
            title="Pipeline Timing", show_header=True, header_style="bold green"
        )
        # Redirected output renders at 80 columns and nested stage names are
        # long; let the name fold and keep the numbers whole, or Rich shrinks
        # every number to "1.…" and saved logs carry no timings (#1573).
        table.add_column("L", justify="center", style="dim", no_wrap=True)
        table.add_column("Stage", style="cyan", overflow="fold")
        for header in ("Calls", "Total (s)", "Avg (s)", "% of wall"):
            table.add_column(
                header, justify="right", no_wrap=True, min_width=len(header)
            )

        for path, rec in sorted(self._records.items(), key=lambda kv: -kv[1].total_s):
            pct = 100.0 * rec.total_s / wall_total if wall_total > 0 else 0.0
            avg = rec.total_s / rec.calls if rec.calls else 0.0
            table.add_row(
                str(rec.level),
                ".".join(path),
                str(rec.calls),
                f"{rec.total_s:.2f}",
                f"{avg:.2f}",
                f"{pct:.1f}%",
            )

        unaccounted = wall_total - total_accounted
        if unaccounted > 0:
            pct = 100.0 * unaccounted / wall_total
            table.add_row(
                "—",
                "[dim]unaccounted[/dim]",
                "—",
                f"{unaccounted:.2f}",
                "—",
                f"{pct:.1f}%",
            )

        table.add_section()
        table.add_row(
            "—", "[bold]wall total[/bold]", "—", f"{wall_total:.2f}", "—", "100.0%"
        )

        console.print(table)


# Module-level singleton — initialized once per experiment run.
_profiler: PipelineProfiler = PipelineProfiler(level=0)


def init_profiler(level: int) -> PipelineProfiler:
    """Initialize (or reset) the module-level profiler. Call once at experiment start."""
    global _profiler
    _profiler = PipelineProfiler(level=level)
    return _profiler


def get_profiler() -> PipelineProfiler:
    """Return the current module-level profiler."""
    return _profiler
