#!/usr/bin/env python
"""Download stock data required by the thesis experiments.

This is a thin wrapper around ``scripts/fetch_stocks.py``. It downloads the
raw Databento files needed by the thesis, filters them to US market hours and
splits them into the per-day files the scenario YAML files reference
(``<output>/daily/{SYM}/{SYM}_{DATE}_raw_mbp-10_us_hours.parquet``).

Usage:
    uv run python scripts/download_thesis_stock_data.py
    uv run python scripts/download_thesis_stock_data.py --skip-existing
    uv run python scripts/download_thesis_stock_data.py --force
    uv run python scripts/download_thesis_stock_data.py --dry-run
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from dotenv import find_dotenv, load_dotenv
from rich.console import Console
from rich.table import Table

from cli.legacy import renamed
from logger import get_logger, setup_logging

load_dotenv(find_dotenv())

REPO_ROOT = Path(__file__).resolve().parent.parent
console = Console()
DEFAULT_OUTPUT_DIR = Path("data/raw/stocks")

setup_logging(level="INFO")
logger = get_logger(__name__)

app = typer.Typer(help="Download Databento stock data required by the thesis.")


@dataclass(frozen=True)
class ThesisStockDownload:
    symbol: str
    start_date: str
    end_date: str
    dataset: str
    schema: str
    aggregate: bool
    filter_us_hours: bool

    @property
    def raw_filename(self) -> str:
        suffix = f"raw_{self.schema}" if not self.aggregate else "1h"
        return f"{self.symbol}_{self.start_date}_{self.end_date}_{suffix}.parquet"

    @property
    def filtered_filename(self) -> str:
        return f"{Path(self.raw_filename).stem}_us_hours.parquet"

    def daily_files(self, output_dir: Path) -> list[Path]:
        """Per-day files the scenario configs read, one per business day."""
        days = pd.bdate_range(self.start_date, self.end_date)
        return [
            output_dir
            / "daily"
            / self.symbol
            / f"{self.symbol}_{d:%Y-%m-%d}_raw_{self.schema}_us_hours.parquet"
            for d in days
        ]


THESIS_DOWNLOADS = [
    ThesisStockDownload(
        symbol="AAPL",
        start_date="2026-02-25",
        end_date="2026-03-03",
        dataset="XNAS.ITCH",
        schema="mbp-10",
        aggregate=False,
        filter_us_hours=True,
    ),
    ThesisStockDownload(
        symbol="MSFT",
        start_date="2026-02-25",
        end_date="2026-03-03",
        dataset="XNAS.ITCH",
        schema="mbp-10",
        aggregate=False,
        filter_us_hours=True,
    ),
    ThesisStockDownload(
        symbol="TSLA",
        start_date="2026-02-25",
        end_date="2026-03-03",
        dataset="XNAS.ITCH",
        schema="mbp-10",
        aggregate=False,
        filter_us_hours=True,
    ),
    ThesisStockDownload(
        symbol="META",
        start_date="2026-02-25",
        end_date="2026-03-03",
        dataset="XNAS.ITCH",
        schema="mbp-10",
        aggregate=False,
        filter_us_hours=True,
    ),
    ThesisStockDownload(
        symbol="AMZN",
        start_date="2026-02-25",
        end_date="2026-03-03",
        dataset="XNAS.ITCH",
        schema="mbp-10",
        aggregate=False,
        filter_us_hours=True,
    ),
    ThesisStockDownload(
        symbol="AVGO",
        start_date="2026-02-25",
        end_date="2026-03-03",
        dataset="XNAS.ITCH",
        schema="mbp-10",
        aggregate=False,
        filter_us_hours=True,
    ),
]


def run_command(command: list[str], *, dry_run: bool) -> None:
    logger.debug("run command cmd={}", " ".join(command))
    if dry_run:
        return
    subprocess.run(command, cwd=REPO_ROOT, check=True)  # noqa: S603


def fetch_command(job: ThesisStockDownload, output_dir: Path, force: bool) -> list[str]:
    command = [
        "uv",
        "run",
        "python",
        "scripts/fetch_stocks.py",
        "download-stocks",
        "--symbols",
        job.symbol,
        "--start-date",
        job.start_date,
        "--end-date",
        job.end_date,
        "--dataset",
        job.dataset,
        "--schema",
        job.schema,
        "--output",
        str(output_dir),
        "--sequential",
    ]
    command.append("--aggregate" if job.aggregate else "--raw")
    if force:
        command.append("--force")
    return command


def _row_count(path: Path) -> int:
    """Rows recorded in the parquet footer; 0 if the file is unreadable."""
    try:
        return pq.read_metadata(path).num_rows
    except (OSError, pa.ArrowInvalid) as e:
        logger.warning("summary read failed path={} err={}", path, e)
        return 0


def _print_summary_table(
    jobs: list[ThesisStockDownload], output_dir: Path, *, raw_only: bool = False
) -> bool:
    """Print the state of each dataset; return whether all are usable."""
    table = Table(title="Thesis Dataset Summary", show_header=True, header_style="bold")
    table.add_column("Symbol", style="cyan")
    table.add_column("File", style="dim")
    table.add_column("Rows", justify="right", style="green")
    table.add_column("Status", justify="center")

    total_rows = 0
    complete = True
    for job in jobs:
        # --no-filter writes neither the filtered nor the daily files.
        data_file = output_dir / (
            job.raw_filename if raw_only else job.filtered_filename
        )
        days = [] if raw_only else job.daily_files(output_dir)
        missing_days = [p for p in days if not p.exists()]
        empty_days = [p for p in days if p.exists() and _row_count(p) == 0]
        if missing_days or empty_days:
            complete = False
            problems = []
            if missing_days:
                problems.append(f"missing {len(missing_days)} daily")
            if empty_days:
                problems.append(f"{len(empty_days)} daily empty or unreadable")
            # The scenarios read the daily files, so a multi-day file alone
            # is not a usable dataset.
            table.add_row(
                job.symbol,
                f"daily/{job.symbol}/",
                "—",
                f"[red]{', '.join(problems)}[/red]",
            )
        elif not data_file.exists():
            complete = False
            table.add_row(job.symbol, data_file.name, "—", "[red]missing[/red]")
        elif n_rows := _row_count(data_file):
            total_rows += n_rows
            table.add_row(
                job.symbol, data_file.name, f"{n_rows:,}", "[green]ok[/green]"
            )
            logger.debug(
                "summary symbol={} n_rows={} path={}", job.symbol, n_rows, data_file
            )
        else:
            complete = False
            table.add_row(
                job.symbol, data_file.name, "—", "[red]empty or unreadable[/red]"
            )

    table.add_section()
    table.add_row("[bold]Total[/bold]", "", f"[bold]{total_rows:,}[/bold]", "")
    console.print(table)
    logger.info("summary total_rows={} n_files={}", total_rows, len(jobs))
    return complete


def split_command(output_dir: Path, symbols: list[str]) -> list[str]:
    return [
        "uv",
        "run",
        "python",
        "scripts/split_parquet_by_day.py",
        "--source-dir",
        str(output_dir),
        "--symbols",
        ",".join(symbols),
    ]


def filter_command(input_file: Path, output_file: Path) -> list[str]:
    return [
        "uv",
        "run",
        "python",
        "scripts/filter_us_hours.py",
        str(input_file),
        str(output_file),
    ]


@app.command(cls=renamed({"--output-dir": "--output", "--skip-filter": "--no-filter"}))
def main(
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help=(
                "Output directory for downloaded files. A relative path is "
                "resolved against the repository root."
            ),
        ),
    ] = DEFAULT_OUTPUT_DIR,
    skip_existing: Annotated[
        bool,
        typer.Option(
            "--skip-existing",
            "-s",
            help="Skip symbols whose filtered *_us_hours.parquet already exists.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-f",
            help="Pass --force to fetch_stocks.py, ignoring the download cache.",
        ),
    ] = False,
    skip_filter: Annotated[
        bool,
        typer.Option(
            "--no-filter",
            help="Only download raw data; do not create *_us_hours.parquet files.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Log commands without executing them."),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable debug-level logging."),
    ] = False,
) -> None:
    """Download Databento MBP-10 data for all thesis symbols and filter to US market hours."""
    if verbose:
        setup_logging(level="DEBUG")

    # The steps run with cwd=REPO_ROOT, so a relative path must be resolved
    # there too, or the existence checks below look in the caller's cwd and
    # --skip-existing never skips (new paid requests).
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir

    if not dry_run and not os.getenv("DATABENTO_API_KEY"):
        logger.error("DATABENTO_API_KEY is not set")
        raise typer.Exit(code=1)

    logger.info(
        "start thesis data download n_symbols={} dry_run={}",
        len(THESIS_DOWNLOADS),
        dry_run,
    )
    logger.debug(
        "output_dir={} skip_existing={} force={} skip_filter={}",
        output_dir,
        skip_existing,
        force,
        skip_filter,
    )

    skipped = 0
    downloaded = 0
    filtered = 0

    for job in THESIS_DOWNLOADS:
        filtered_file = output_dir / job.filtered_filename

        if skip_existing and filtered_file.exists():
            logger.info(
                "skip symbol={} reason=already exists path={}",
                job.symbol,
                filtered_file.name,
            )
            skipped += 1
            continue

        logger.info(
            "download symbol={} schema={} dates={} to {}",
            job.symbol,
            job.schema,
            job.start_date,
            job.end_date,
        )
        run_command(fetch_command(job, output_dir, force), dry_run=dry_run)
        downloaded += 1

        if job.filter_us_hours and not skip_filter:
            raw_file = output_dir / job.raw_filename
            logger.info(
                "filter us hours symbol={} output={}", job.symbol, filtered_file.name
            )
            logger.debug("filter input={} output={}", raw_file, filtered_file)
            run_command(filter_command(raw_file, filtered_file), dry_run=dry_run)
            filtered += 1

    if not skip_filter:
        split_symbols = [j.symbol for j in THESIS_DOWNLOADS if j.filter_us_hours]
        logger.info("split per day symbols={}", ",".join(split_symbols))
        run_command(split_command(output_dir, split_symbols), dry_run=dry_run)

    logger.info(
        "{} downloaded={} filtered={} skipped={}",
        "thesis data dry run, nothing executed, planned"
        if dry_run
        else "thesis data download complete",
        downloaded,
        filtered,
        skipped,
    )
    complete = _print_summary_table(THESIS_DOWNLOADS, output_dir, raw_only=skip_filter)
    if not complete and not dry_run:
        logger.error("thesis datasets are incomplete, see the summary")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
