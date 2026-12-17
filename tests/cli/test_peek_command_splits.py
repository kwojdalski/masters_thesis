"""Every column of a peek split row must describe the same data (#893)."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rich.console import Console

from cli.commands.peek_command import PeekCommand, PeekParams
from trading_rl.data_loading import save_symbol_memmap


def _frame(start: str, n: int, gap: str) -> pd.DataFrame:
    return pd.DataFrame(
        {"close": np.arange(n, dtype=float)},
        index=pd.date_range(start, periods=n, freq=gap),
    )


@pytest.fixture
def command() -> PeekCommand:
    return PeekCommand(Console(file=io.StringIO()))


def _dataset() -> SimpleNamespace:
    """Staging frames whose one-second gaps must never reach a streamed row."""
    frame = _frame("2026-03-02 14:30", 5, "1s")
    return SimpleNamespace(train_df=frame, val_df=frame, test_df=frame)


def test_streamed_rows_take_gaps_and_span_from_the_streamed_files(
    command: PeekCommand, tmp_path: Path
) -> None:
    memmap_dir, prepared = tmp_path / "memmap", tmp_path / "prepared"
    memmap_dir.mkdir()
    prepared.mkdir()
    # Two days: the overnight break between the files is not an event gap.
    save_symbol_memmap(_frame("2026-02-26 14:30", 11, "10ms"), memmap_dir, "0")
    save_symbol_memmap(_frame("2026-02-27 14:30", 11, "30ms"), memmap_dir, "1")
    for split in ("val", "test"):
        for symbol, start, gap in (
            ("AAPL", "2026-03-02 14:30:01", "2ms"),
            ("MSFT", "2026-03-02 14:30:00", "4ms"),
        ):
            _frame(start, 11, gap).to_parquet(
                prepared / f"{split}_{symbol}_prepared.parquet"
            )
    config = SimpleNamespace(
        data=SimpleNamespace(
            memmap_dir=str(memmap_dir),
            prepared_data_dir=str(prepared),
            data_paths=["day1", "day2"],
            val_data_paths=["AAPL_day3.parquet", "MSFT_day3.parquet"],
        )
    )

    rows = command._print_splits(_dataset(), config).set_index("split")

    assert rows["rows"].to_dict() == {"train": 22, "val": 22, "test": 22}
    assert rows.loc["train", "mean_delta_s"] == pytest.approx(0.020)
    assert rows.loc["val", "mean_delta_s"] == pytest.approx(0.003)
    assert rows.loc["test", "median_delta_s"] == pytest.approx(0.003)
    assert rows.loc["val", "first_timestamp"] == "2026-03-02 14:30:00"
    assert rows.loc["val", "last_timestamp"].startswith("2026-03-02 14:30:01.02")


def test_non_streaming_rows_still_use_the_frames(command: PeekCommand) -> None:
    rows = command._print_splits(_dataset()).set_index("split")

    assert rows.loc["train", "rows"] == 5
    assert rows.loc["train", "mean_delta_s"] == pytest.approx(1.0)


def test_export_name_of_a_scenario_file_is_its_directory(tmp_path: Path) -> None:
    from cli.commands.peek_command import _scenario_export_name

    scenario = tmp_path / "btc" / "td3"
    scenario.mkdir(parents=True)
    train = scenario / "train.yaml"
    train.write_text("")
    other = tmp_path / "custom.yaml"
    other.write_text("")

    assert _scenario_export_name(scenario) == "td3"
    assert _scenario_export_name(train) == "td3"
    assert _scenario_export_name(other) == "custom"


def test_scenario_status_skips_evaluation_runs() -> None:
    from cli.commands.peek_command import _latest_training_run

    def run(name: str, tags: dict) -> SimpleNamespace:
        return SimpleNamespace(name=name, data=SimpleNamespace(tags=tags))

    runs = [
        run("eval", {"run_type": "evaluation"}),
        run("train", {}),
        run("older", {"run_type": "training"}),
    ]

    assert _latest_training_run(runs).name == "train"
    assert _latest_training_run(runs[:1]) is None


def _timed_run(run_id: str, start: int, end: int | None, status: str = "FINISHED"):
    return SimpleNamespace(
        name=run_id,
        info=SimpleNamespace(
            run_id=run_id, start_time=start, end_time=end, status=status
        ),
        data=SimpleNamespace(tags={}),
    )


def test_scenario_status_prefers_the_run_that_trained_last() -> None:
    """#1653: a resumed run keeps its old start_time but trained last."""
    from cli.commands.peek_command import _latest_training_run

    minute = 60_000
    resumed = _timed_run("A", start=0, end=50 * minute)
    newer_start = _timed_run("B", start=10 * minute, end=15 * minute)
    runs = [newer_start, resumed]  # start_time DESC, as search_runs returns

    assert _latest_training_run(runs).name == "A"


def test_scenario_status_uses_the_newest_checkpoint_run() -> None:
    """A resumed run still RUNNING is identified by its fresh checkpoint."""
    from cli.commands.peek_command import _latest_training_run

    minute = 60_000
    resumed = _timed_run("A", start=0, end=5 * minute, status="RUNNING")
    newer_start = _timed_run("B", start=10 * minute, end=15 * minute)
    runs = [newer_start, resumed]

    assert _latest_training_run(runs).name == "B"
    assert _latest_training_run(runs, ("A", 20 * 60)).name == "A"


def test_latest_checkpoint_ranks_final_by_its_stored_step(tmp_path: Path) -> None:
    import os

    import torch

    from cli.commands.peek_command import _latest_checkpoint

    periodic = tmp_path / "exp_checkpoint_step_90000.pt"
    periodic.write_bytes(b"")
    final = tmp_path / "run1_checkpoint.pt"
    torch.save({"total_count": 100000, "mlflow_experiment_name": "exp"}, final)
    os.utime(periodic, (1_000, 1_000))
    os.utime(final, (2_000, 2_000))

    path, step, _ = _latest_checkpoint(tmp_path, "exp")

    assert path == final
    assert step == 100000
    assert _latest_checkpoint(tmp_path / "missing", "exp") is None


def test_streamed_val_test_rows_ignore_other_symbols_and_respect_sizes(
    command: PeekCommand, tmp_path: Path
) -> None:
    memmap_dir, prepared = tmp_path / "memmap", tmp_path / "prepared"
    memmap_dir.mkdir()
    prepared.mkdir()
    save_symbol_memmap(_frame("2026-02-26 14:30", 11, "10ms"), memmap_dir, "0")
    for split in ("val", "test"):
        for symbol in ("AAPL", "AMZN", "OLD1", "OLD2"):
            _frame("2026-03-02 14:30", 12, "1ms").to_parquet(
                prepared / f"{split}_{symbol}_prepared.parquet"
            )
    config = SimpleNamespace(
        data=SimpleNamespace(
            memmap_dir=str(memmap_dir),
            prepared_data_dir=str(prepared),
            data_paths=["day1"],
            val_data_paths=["AAPL_d.parquet", "AMZN_d.parquet"],
            validation_size=5,
            test_size=7,
        )
    )

    stats = command._streamed_split_stats(config)

    assert stats["val"] == 2 * 5
    assert stats["test"] == 2 * 7


def test_train_tables_are_labelled_when_the_scenario_streams(tmp_path: Path) -> None:
    from cli.commands.peek_command import _train_label

    streaming = SimpleNamespace(data=SimpleNamespace(memmap_dir=str(tmp_path)))
    plain = SimpleNamespace(data=SimpleNamespace(memmap_dir=None))

    assert _train_label(plain) == "train"
    assert "first training file" in _train_label(streaming)


def test_explicit_skip_zero_disables_warmup_skipping() -> None:
    from cli.commands.peek_command import resolve_effective_skip

    assert resolve_effective_skip(None, 30) == 30
    assert resolve_effective_skip(0, 30) == 0
    assert resolve_effective_skip(5, 30) == 5


def test_raw_inventory_cuts_at_the_prepared_test_start(tmp_path: Path) -> None:
    """Raw midpoint is not the evaluated val/test boundary (#1179)."""
    from cli.commands.peek_command import _eval_boundary

    raw = pd.date_range("2026-03-02 14:30", periods=100, freq="s")
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    pd.DataFrame({"close": [1.0] * 10}, index=raw[60:70]).to_parquet(
        prepared / "test_AAPL_prepared.parquet"
    )
    config = SimpleNamespace(data=SimpleNamespace(prepared_data_dir=str(prepared)))

    assert _eval_boundary(config, "AAPL", raw) == 60
    assert _eval_boundary(config, "MSFT", raw) == 50  # no prepared file: midpoint


def test_remaining_warmup_excludes_rows_preparation_dropped():
    """#1649: the indicator warm-up was skipped on top of warmup_rows."""
    from cli.commands.peek_command import remaining_warmup

    assert remaining_warmup(200, 300) == 0
    assert remaining_warmup(500, 300) == 200
    assert remaining_warmup(200, 0) == 200
    assert remaining_warmup(200, None) == 200


def test_streamed_train_span_covers_only_the_streamed_rows(
    command: PeekCommand, tmp_path: Path
) -> None:
    """#1651: the span came from the whole raw files, not the rows used."""
    memmap_dir = tmp_path / "memmap"
    memmap_dir.mkdir()
    save_symbol_memmap(_frame("2026-02-26 14:30", 11, "10ms"), memmap_dir, "0")
    config = SimpleNamespace(
        data=SimpleNamespace(
            memmap_dir=str(memmap_dir),
            data_paths=["day1"],
            train_size=5,  # the env streams the first 5 of 11 rows
            warmup_rows=0,
        )
    )

    stats = command._streamed_split_stats(config)

    assert stats["train"] == 5
    assert stats["train_first"] == "2026-02-26 14:30:00"
    assert stats["train_last"] == "2026-02-26 14:30:00.040000"


def test_raw_inventory_counts_only_rows_preparation_reads(
    command: PeekCommand, tmp_path: Path
) -> None:
    """#1651: data.max_rows_per_file was ignored by the raw inventory."""
    index = pd.date_range("2026-03-02 14:30", periods=10, freq="s")
    raw = pd.DataFrame({"action": ["T"] * 10}, index=index)
    train_file, val_file = tmp_path / "AAA_d1.parquet", tmp_path / "AAA_d2.parquet"
    raw.to_parquet(train_file)
    raw.to_parquet(val_file)
    config = SimpleNamespace(
        data=SimpleNamespace(
            data_paths=[str(train_file)],
            val_data_paths=[str(val_file)],
            max_rows_per_file=4,
            prepared_data_dir=None,
        )
    )

    rows = command._print_raw_file_inventory(config).set_index("split")["rows"]

    assert rows.to_dict() == {"train": 4, "val": 2, "test": 2}


@pytest.mark.parametrize(
    "kwargs", [{"n_features": -2}, {"skip_rows": -1}], ids=["n_features", "skip"]
)
def test_negative_counts_are_rejected(kwargs: dict) -> None:
    """#1735: the MCP peek tool passed a negative n_features straight through."""
    with pytest.raises(ValueError, match=">= 0"):
        PeekParams(scenario="x", **kwargs)


def test_latest_checkpoint_skips_other_algorithms(tmp_path: Path) -> None:
    """#1936: a newer LINEAR run must not stand in for the TD3 scenario."""
    import os

    import torch

    from cli.commands.peek_command import _latest_checkpoint

    td3 = tmp_path / "run_td3_checkpoint.pt"
    linear = tmp_path / "run_linear_checkpoint.pt"
    torch.save(
        {"total_count": 10, "mlflow_experiment_name": "exp", "algorithm": "td3"},
        td3,
    )
    torch.save(
        {"total_count": 20, "mlflow_experiment_name": "exp", "algorithm": "LINEAR"},
        linear,
    )
    os.utime(td3, (1_000, 1_000))
    os.utime(linear, (2_000, 2_000))

    assert _latest_checkpoint(tmp_path, "exp")[0] == linear
    assert _latest_checkpoint(tmp_path, "exp", "TD3")[0] == td3


@pytest.mark.parametrize("limit", [0, 2])
def test_feature_stats_export_keeps_every_feature(limit: int) -> None:
    """#1987: the --limit display cap also cut the exported feature_stats.csv."""
    rng = np.random.default_rng(0)
    cols = [f"feature_{i}" for i in range(5)]
    dataset = SimpleNamespace(
        train_df=pd.DataFrame(rng.normal(size=(50, 5)), columns=cols),
        feature_columns=cols,
    )
    config = SimpleNamespace(
        env=SimpleNamespace(feature_columns=None), data=SimpleNamespace()
    )

    command = PeekCommand(Console(file=io.StringIO(), width=300))

    exported = command._print_feature_stats(dataset, config, limit, 0, 0, 0, None)

    assert list(exported["feature"]) == cols
    table = command.console.file.getvalue().split("more features hidden")[0]
    assert ("feature_1" in table) is (limit == 2)
    assert "feature_4" not in table
