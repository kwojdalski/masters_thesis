"""validate-data command — run DataValidator checks against a prepared dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import typer
from rich.markup import escape
from rich.table import Table

from logger import print_df_head

from .base_command import BaseCommand

_CHECK_DESCRIPTIONS: dict[str, str] = {
    "empty splits": "Each split (train/val/test) must contain at least two rows: the reset row plus one step.",
    "close column": "A 'close' column must be present — used as the pricing signal by the environment.",
    "positive prices": "Price columns (close, env.price_column, and bid/ask with execution_price=bid_ask) must be positive in every split.",
    "feature columns": "At least one 'feature_*' column must exist in the prepared data.",
    "env feature prefix": "All columns listed in env.feature_columns must start with 'feature_'.",
    "NaN values": "No NaN (missing) values are allowed in any split — they break normalisation and cause silent gradient corruption.",
    "inf values": "No infinite values are allowed — they cause loss NaN and kill training immediately.",
    "duplicate index": "No two rows may share the same timestamp index — duplicates indicate a data pipeline bug.",
    "zero-variance features": "No feature column may be constant across a split — std=0 causes division-by-zero in z-score normalisation.",
    "LOB deltas": "Every row must differ from the previous row in at least one price or size field across the tracked LOB levels — fully unchanged books are stale ticks that filter_unchanged_lob() should have removed.",
    "temporal order": "Rows must be in chronological order inside each split, and splits must be in strict chronological order: train < val < test. Violation means future data leaked into training.",
    "index overlap": "No timestamp may appear in more than one split — shared indices are direct data leakage between train/val/test.",
    "split sizes": "Val and test row counts must match config validation_size / test_size. A mismatch means a stale prepared-data cache is being used.",
}


def per_symbol_eval_frames(config) -> list[tuple[str, object, object]]:
    """(symbol, val_df, test_df) from the per-symbol prepared files, if any.

    Empty unless the scenario sets ``data.val_data_paths`` and the prepared
    directory holds files built with the current settings. Each frame is cut to
    the configured split size, as training and evaluation do.
    """
    import pandas as pd

    from trading_rl.data.cache import prepared_splits_match_config

    data = getattr(config, "data", None)
    val_paths = getattr(data, "val_data_paths", None)
    prepared = getattr(data, "prepared_data_dir", None)
    if not val_paths or not prepared or not Path(prepared).exists():
        return []
    if not prepared_splits_match_config(config, Path(prepared)):
        return []
    sizes = (getattr(data, "validation_size", None), getattr(data, "test_size", None))
    out = []
    for symbol in dict.fromkeys(Path(str(p)).stem.split("_")[0] for p in val_paths):
        files = [
            Path(prepared) / f"{s}_{symbol}_prepared.parquet" for s in ("val", "test")
        ]
        if not all(f.exists() for f in files):
            continue
        val_df, test_df = (pd.read_parquet(f) for f in files)
        out.append((symbol, val_df.iloc[: sizes[0]], test_df.iloc[: sizes[1]]))
    return out


# Checks that compare train with val/test; they need both from one symbol.
_RELATION_CHECKS = frozenset({"temporal order", "index overlap"})

# Checks that look at one frame at a time, so they apply to a lone train shard.
_TRAIN_SHARD_CHECKS = frozenset(
    {
        "positive prices",
        "NaN values",
        "inf values",
        "duplicate index",
        "zero-variance features",
        "LOB deltas",
    }
)


def _memmap_train_view(mp) -> SimpleNamespace:
    """A dataset-like view of one training memmap shard with empty val/test.

    Args:
        mp: :class:`~trading_rl.data_loading.MemmapPaths` of the shard.

    Returns:
        Namespace with ``train_df`` (the shard's first ``mp.n_rows`` rows, as
        the env streams them) and empty ``val_df``/``test_df`` frames.
    """
    import numpy as np
    import pandas as pd

    from trading_rl.data_loading import memmap_window_index

    data = np.load(mp.data_path, mmap_mode="r")[: mp.n_rows]
    index = memmap_window_index(np.load(mp.index_path)[: mp.n_rows])
    train_df = pd.DataFrame(np.asarray(data), index=index, columns=mp.columns)
    return SimpleNamespace(
        train_df=train_df, val_df=pd.DataFrame(), test_df=pd.DataFrame()
    )


def _align_index_tz(train_df, val_df):
    """Give a memmap frame's naive UTC index the val frame's time zone.

    Memmaps store UTC nanoseconds without a zone; a naive index does not
    compare with a tz-aware val index in the temporal-order check (#1509).

    Args:
        train_df: Frame read from a training memmap shard.
        val_df: Validation frame of the same symbol.

    Returns:
        ``train_df`` with its index localized to UTC and converted to the val
        index's zone, or unchanged when either index is naive or not datetime.
    """
    import pandas as pd

    tz = getattr(val_df.index, "tz", None)
    index = train_df.index
    if tz is None or not isinstance(index, pd.DatetimeIndex) or index.tz is not None:
        return train_df
    return train_df.set_axis(index.tz_localize("UTC").tz_convert(tz))


@dataclass
class ValidateDataParams:
    scenario: str | None = None
    config_file: Path | None = None
    config_override: list[str] | None = None
    check_nan: bool = True
    check_inf: bool = True
    check_duplicates: bool = True
    check_zero_variance: bool = True
    check_lob_deltas: bool = True
    check_temporal_order: bool = True
    check_overlap: bool = True
    check_sizes: bool = True
    lob_levels: int = 5
    verbose: bool = False
    transpose: bool = False

    def __post_init__(self) -> None:
        # range(lob_levels) is empty below 1, so the LOB-delta check would
        # inspect no column and pass. Checked here so the MCP tool, which
        # bypasses the CLI's min=1, rejects it too (#1734).
        if self.lob_levels < 1:
            raise ValueError(f"lob_levels must be >= 1, got {self.lob_levels}")


class ValidateDataCommand(BaseCommand):
    """Run DataValidator checks against the prepared dataset for a scenario."""

    def execute(self, params: ValidateDataParams) -> None:
        from logger import get_logger as _get_logger
        from trading_rl.data import build_prepared_dataset
        from trading_rl.data.validation import DataValidator

        _log = _get_logger(__name__)

        if params.scenario and params.config_file:
            raise typer.BadParameter("Give a scenario or a config file, not both.")
        if not params.scenario and not params.config_file:
            raise typer.BadParameter("Give a SCENARIO.")

        source = params.scenario or params.config_file
        config = self._load_experiment_config(source, overrides=params.config_override)

        self.console.print("[cyan]Building prepared dataset…[/cyan]")
        try:
            # Preparation would otherwise run every DataValidator check and
            # abort on the first failure, including checks the user disabled;
            # the flag-configured validator below runs them instead (#1932).
            dataset = build_prepared_dataset(config, _log, validate=False)
        except ValueError as exc:
            # Other preparation errors (bad config, unusable files) are
            # reported as a failed check, not a traceback.
            self.console.print(
                f"[red bold]Data preparation failed:[/red bold] {escape(str(exc))}"
            )
            raise typer.Exit(1) from exc

        validator = DataValidator(
            check_nan=params.check_nan,
            check_inf=params.check_inf,
            check_duplicates=params.check_duplicates,
            check_zero_variance=params.check_zero_variance,
            check_lob_deltas=params.check_lob_deltas,
            check_temporal_order=params.check_temporal_order,
            check_overlap=params.check_overlap,
            check_sizes=params.check_sizes,
            lob_levels=params.lob_levels,
        )

        if params.verbose:
            self._print_data_glimpse(dataset, transpose=params.transpose)

        self._print_checks_table(params)
        self.console.print("[cyan]Running checks…[/cyan]")

        results: list[tuple[str, str, str, str]] = []
        failures: list[tuple[str, str]] = []
        views = self._split_views(dataset, config)
        for suffix, view in views:
            self._run_checks(validator, params, config, view, suffix, results, failures)
        # In streaming mode dataset.train_df is one sample day; the env trains
        # on every memmap shard, so check each of those too (#1820).
        shards = list(getattr(dataset, "memmap_train_paths", None) or [])
        if shards:
            self.console.print(
                f"[cyan]Checking {len(shards)} training memmap shard(s).[/cyan]"
            )
        for i, mp in enumerate(shards):
            label = f"{i}: {mp.symbol}" if mp.symbol else str(i)
            self._run_checks(
                validator,
                params,
                config,
                _memmap_train_view(mp),
                f" [train shard {label}]",
                results,
                failures,
                train_only=True,
            )

        tbl = Table(
            title="Data Validation Results", show_header=True, header_style="bold"
        )
        tbl.add_column("Check")
        tbl.add_column("Result", justify="center")
        tbl.add_column("Detail")
        if params.verbose:
            tbl.add_column("Description", style="dim")
        for label, status, detail, description in results:
            # Labels such as "[train shard 0: AAA]" would otherwise be read
            # as Rich markup tags and vanish from the table.
            row = [escape(label), status, escape(detail)]
            if params.verbose:
                row.append(description)
            tbl.add_row(*row)
        self.console.print(tbl)

        if failures:
            self.console.print(
                f"\n[red bold]{len(failures)} check(s) failed.[/red bold]"
            )
            raise typer.Exit(1)
        else:
            self.console.print("\n[green bold]All checks passed.[/green bold]")

    def _run_checks(
        self,
        validator,
        params,
        config,
        dataset,
        suffix,
        results,
        failures,
        train_only: bool = False,
    ) -> None:
        """Run the enabled checks on one dataset view, appending to the lists.

        With ``train_only`` the view holds a training shard and empty val/test
        frames, so only the per-frame checks in ``_TRAIN_SHARD_CHECKS`` run;
        split-relation checks would compare against empty frames.
        """
        from trading_rl.data.validation import (
            price_columns,
            quote_columns,
            splits_pool_symbols,
        )

        lob_label = f"LOB deltas (L{params.lob_levels})"
        checks: list[tuple[str, str, object]] = [
            (
                "empty splits",
                "empty splits",
                lambda: validator.check_empty_splits(
                    dataset.train_df, dataset.val_df, dataset.test_df
                ),
            ),
            (
                "close column",
                "close column",
                lambda: validator.check_close_column(
                    dataset.train_df, dataset.val_df, dataset.test_df
                ),
            ),
            (
                "positive prices",
                "positive prices",
                lambda: validator.check_positive_prices(
                    dataset.train_df,
                    dataset.val_df,
                    dataset.test_df,
                    price_columns(config),
                ),
            ),
            (
                "quotes not crossed",
                "quotes not crossed",
                lambda: validator.check_quotes(
                    dataset.train_df,
                    dataset.val_df,
                    dataset.test_df,
                    *quote_columns(config),
                ),
            ),
            (
                "feature columns",
                "feature columns",
                lambda: validator.check_feature_columns(
                    dataset.train_df,
                    dataset.val_df,
                    dataset.test_df,
                    getattr(getattr(config, "env", None), "feature_columns", None),
                ),
            ),
            (
                "env feature prefix",
                "env feature prefix",
                lambda: validator.check_env_feature_columns_prefix(config),
            ),
        ]
        if params.check_nan:
            checks.append(
                (
                    "NaN values",
                    "NaN values",
                    lambda: validator.check_nan_values(
                        dataset.train_df, dataset.val_df, dataset.test_df
                    ),
                )
            )
        if params.check_inf:
            checks.append(
                (
                    "inf values",
                    "inf values",
                    lambda: validator.check_inf_values(
                        dataset.train_df, dataset.val_df, dataset.test_df
                    ),
                )
            )
        if params.check_duplicates:
            checks.append(
                (
                    "duplicate index",
                    "duplicate index",
                    lambda: validator.check_duplicate_index(
                        dataset.train_df, dataset.val_df, dataset.test_df
                    ),
                )
            )
        if params.check_zero_variance:
            checks.append(
                (
                    "zero-variance features",
                    "zero-variance features",
                    # Same rule as training's DataValidator.validate: only the
                    # observed env.feature_columns must vary (#1631).
                    lambda: validator.check_zero_variance_features(
                        dataset.train_df,
                        dataset.val_df,
                        dataset.test_df,
                        getattr(getattr(config, "env", None), "feature_columns", None),
                    ),
                )
            )
        if params.check_lob_deltas:
            checks.append(
                (
                    lob_label,
                    "LOB deltas",
                    lambda: validator.check_lob_delta(
                        dataset.train_df,
                        dataset.val_df,
                        dataset.test_df,
                        trades_kept=getattr(
                            config.data, "filter_lob_keep_trades", False
                        ),
                    ),
                )
            )
        if params.check_temporal_order:
            checks.append(
                (
                    "temporal order",
                    "temporal order",
                    lambda: validator.check_temporal_ordering(
                        dataset.train_df,
                        dataset.val_df,
                        dataset.test_df,
                        within_split=not splits_pool_symbols(config),
                    ),
                )
            )
        if params.check_overlap:
            checks.append(
                (
                    "index overlap",
                    "index overlap",
                    lambda: validator.check_no_index_overlap(
                        dataset.train_df, dataset.val_df, dataset.test_df
                    ),
                )
            )
        if params.check_sizes:
            checks.append(
                (
                    "split sizes",
                    "split sizes",
                    lambda: validator.check_split_sizes(
                        dataset.val_df,
                        dataset.test_df,
                        getattr(getattr(config, "data", None), "validation_size", None),
                        getattr(getattr(config, "data", None), "test_size", None),
                    ),
                )
            )

        if train_only:
            checks = [c for c in checks if c[1] in _TRAIN_SHARD_CHECKS]
        elif getattr(dataset, "skip_relation_checks", False):
            checks = [c for c in checks if c[1] not in _RELATION_CHECKS]
        for label, desc_key, fn in checks:
            try:
                fn()
                results.append(
                    (
                        label + suffix,
                        "[green]PASS[/green]",
                        "",
                        _CHECK_DESCRIPTIONS.get(desc_key, ""),
                    )
                )
            except ValueError as exc:
                results.append(
                    (
                        label + suffix,
                        "[red]FAIL[/red]",
                        str(exc),
                        _CHECK_DESCRIPTIONS.get(desc_key, ""),
                    )
                )
                failures.append((label + suffix, str(exc)))

    def _split_views(self, dataset, config) -> list[tuple[str, object]]:
        """Datasets to check: one per evaluation symbol for per-day scenarios.

        The bare val/test parquet holds the first symbol only, so validating
        ``dataset`` alone would pass or fail on one symbol while reading as
        coverage of the scenario.
        """
        frames = per_symbol_eval_frames(config)
        if len(frames) < 2:
            return [("", dataset)]
        shards = list(getattr(dataset, "memmap_train_paths", None) or [])
        views = []
        for symbol, val_df, test_df in frames:
            # dataset.train_df is the eval symbol's sample day. Instruments do
            # not share a calendar, so pairing another symbol's val/test with
            # it reported valid data as leaking (#1892). Use the symbol's own
            # last training shard; without one, skip the split-relation checks.
            own = [mp for mp in shards if mp.symbol == symbol]
            if own:
                train_df = _align_index_tz(_memmap_train_view(own[-1]).train_df, val_df)
                view = SimpleNamespace(
                    train_df=train_df, val_df=val_df, test_df=test_df
                )
            else:
                view = SimpleNamespace(
                    train_df=dataset.train_df,
                    val_df=val_df,
                    test_df=test_df,
                    skip_relation_checks=True,
                )
            views.append((f" [{symbol}]", view))
        self.console.print(
            f"[cyan]Checking val/test of {len(frames)} symbols separately.[/cyan]"
        )
        return views

    def _print_data_glimpse(
        self, dataset, n_rows: int = 5, transpose: bool = False
    ) -> None:
        for split_name, df in [
            ("train", dataset.train_df),
            ("val", dataset.val_df),
            ("test", dataset.test_df),
        ]:
            title = (
                f"Data Glimpse — {split_name} ({len(df):,} rows × {df.shape[1]} cols)"
            )
            print_df_head(
                df,
                n_rows=n_rows,
                title=title,
                paginate=True,
                transpose=transpose,
                # The MCP server captures self.console; a fresh stdout Console
                # would send the glimpse to its stderr log (#1635).
                console=self.console,
            )

    def _print_checks_table(self, params: ValidateDataParams) -> None:
        tbl = Table(title="Enabled Checks", show_header=True, header_style="bold dim")
        tbl.add_column("Check")
        tbl.add_column("Enabled", justify="center")
        if params.verbose:
            tbl.add_column("Description", style="dim")
        rows = [
            ("NaN values", params.check_nan, "NaN values"),
            ("Inf values", params.check_inf, "inf values"),
            ("Duplicate index", params.check_duplicates, "duplicate index"),
            (
                "Zero-variance features",
                params.check_zero_variance,
                "zero-variance features",
            ),
            (
                f"LOB deltas (L{params.lob_levels})",
                params.check_lob_deltas,
                "LOB deltas",
            ),
            ("Temporal order", params.check_temporal_order, "temporal order"),
            ("Index overlap", params.check_overlap, "index overlap"),
            ("Split sizes", params.check_sizes, "split sizes"),
        ]
        for name, enabled, desc_key in rows:
            cells = [name, "[green]yes[/green]" if enabled else "[dim]no[/dim]"]
            if params.verbose:
                cells.append(_CHECK_DESCRIPTIONS.get(desc_key, ""))
            tbl.add_row(*cells)
        self.console.print(tbl)
