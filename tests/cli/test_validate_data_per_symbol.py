from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import typer

import trading_rl.data.cache as cache
from cli.commands.validate_data_command import (
    ValidateDataParams,
    per_symbol_eval_frames,
)


def test_each_symbols_val_and_test_files_are_loaded(tmp_path: Path, monkeypatch):
    """The bare val/test parquet is AAPL only; every symbol must be checked (#1176)."""
    idx = pd.date_range("2024-01-01", periods=6, freq="s")
    for sym in ("AAPL", "MSFT"):
        for split in ("val", "test"):
            pd.DataFrame({"close": range(6)}, index=idx).to_parquet(
                tmp_path / f"{split}_{sym}_prepared.parquet"
            )
    monkeypatch.setattr(cache, "prepared_splits_match_config", lambda *_: True)
    config = SimpleNamespace(
        data=SimpleNamespace(
            val_data_paths=["a/AAPL_2026.parquet", "a/MSFT_2026.parquet"],
            prepared_data_dir=str(tmp_path),
            validation_size=4,
            test_size=3,
        )
    )

    frames = per_symbol_eval_frames(config)

    assert [f[0] for f in frames] == ["AAPL", "MSFT"]
    assert len(frames[0][1]) == 4 and len(frames[0][2]) == 3


def test_no_val_paths_means_no_per_symbol_frames():
    config = SimpleNamespace(data=SimpleNamespace(val_data_paths=None))
    assert per_symbol_eval_frames(config) == []


def test_execute_labels_results_per_symbol(tmp_path: Path, monkeypatch):
    from rich.console import Console

    import cli.commands.validate_data_command as mod
    import trading_rl.data as data_pkg

    idx = pd.date_range("2024-01-01", periods=6, freq="s")
    df = pd.DataFrame(
        {"close": range(1, 7), "feature_a": [1.0, 2, 3, 4, 5, 7]}, index=idx
    )
    config = SimpleNamespace(
        data=SimpleNamespace(validation_size=None, test_size=None),
        env=SimpleNamespace(feature_columns=["feature_a"]),
    )
    dataset = SimpleNamespace(train_df=df, val_df=df, test_df=df)
    monkeypatch.setattr(data_pkg, "build_prepared_dataset", lambda *_a, **_k: dataset)
    monkeypatch.setattr(
        mod,
        "per_symbol_eval_frames",
        lambda _c: [("AAPL", df, df), ("MSFT", df, df)],
    )
    cmd = mod.ValidateDataCommand(Console(record=True, width=200))
    monkeypatch.setattr(cmd, "_load_experiment_config", lambda *a, **k: config)

    try:
        cmd.execute(
            mod.ValidateDataParams(
                scenario="x",
                check_lob_deltas=False,
                check_overlap=False,
                check_temporal_order=False,
                check_duplicates=False,
                check_sizes=False,
            )
        )
    except typer.Exit:  # a failing check is irrelevant here
        pass
    out = cmd.console.export_text()
    assert "[AAPL]" in out and "[MSFT]" in out


def test_zero_variance_check_uses_env_feature_columns(monkeypatch):
    """A constant feature the agent never observes must not fail data check,
    matching training's validator (#1631)."""
    from rich.console import Console

    import cli.commands.validate_data_command as mod
    import trading_rl.data as data_pkg

    idx = pd.date_range("2024-01-01", periods=6, freq="s")
    df = pd.DataFrame(
        {
            "close": range(1, 7),
            "feature_a": [1.0, 2, 3, 4, 5, 7],
            "feature_const": 1.0,
        },
        index=idx,
    )
    config = SimpleNamespace(
        data=SimpleNamespace(validation_size=None, test_size=None),
        env=SimpleNamespace(feature_columns=["feature_a"]),
    )
    dataset = SimpleNamespace(train_df=df, val_df=df, test_df=df)
    monkeypatch.setattr(data_pkg, "build_prepared_dataset", lambda *_a, **_k: dataset)
    monkeypatch.setattr(mod, "per_symbol_eval_frames", lambda _c: [])
    cmd = mod.ValidateDataCommand(Console(record=True, width=200))
    monkeypatch.setattr(cmd, "_load_experiment_config", lambda *a, **k: config)

    cmd.execute(
        mod.ValidateDataParams(
            scenario="x",
            check_nan=False,
            check_inf=False,
            check_lob_deltas=False,
            check_overlap=False,
            check_temporal_order=False,
            check_duplicates=False,
            check_sizes=False,
        )
    )
    out = cmd.console.export_text()
    assert "feature_const" not in out


def test_data_glimpse_goes_to_command_console(capsys):
    """verbose glimpse must land in the command's (captured) console (#1635)."""
    import io

    from rich.console import Console

    import cli.commands.validate_data_command as mod

    idx = pd.date_range("2024-01-01", periods=3, freq="s")
    df = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=idx)
    buf = io.StringIO()
    cmd = mod.ValidateDataCommand(Console(file=buf, width=200))

    cmd._print_data_glimpse(SimpleNamespace(train_df=df, val_df=df, test_df=df))

    assert buf.getvalue().count("Data Glimpse") == 3
    assert "Data Glimpse" not in capsys.readouterr().out


@pytest.mark.parametrize("levels", [0, -1])
def test_lob_levels_below_one_is_rejected(levels: int) -> None:
    """#1734: the MCP tool passed lob_levels=0 and the LOB check passed."""
    with pytest.raises(ValueError, match="lob_levels"):
        ValidateDataParams(scenario="x", lob_levels=levels)


def test_every_training_memmap_shard_is_checked(tmp_path: Path, monkeypatch):
    """#1820: inf in a training shard other than the sample day passed."""
    import numpy as np
    from rich.console import Console

    import cli.commands.validate_data_command as mod
    import trading_rl.data as data_pkg
    from trading_rl.data_loading import load_memmap_paths, save_symbol_memmap

    idx = pd.date_range("2024-01-01", periods=6, freq="s")
    df = pd.DataFrame(
        {"close": range(1, 7), "feature_a": [1.0, 2, 3, 4, 5, 7]}, index=idx
    )
    bad = df.copy()
    bad.iloc[2, 1] = np.inf
    save_symbol_memmap(df, tmp_path, "0", symbol="AAA")
    save_symbol_memmap(bad, tmp_path, "1", symbol="BBB")
    config = SimpleNamespace(
        data=SimpleNamespace(validation_size=None, test_size=None),
        env=SimpleNamespace(feature_columns=["feature_a"]),
    )
    dataset = SimpleNamespace(
        train_df=df,
        val_df=df,
        test_df=df,
        memmap_train_paths=load_memmap_paths(tmp_path),
    )
    monkeypatch.setattr(data_pkg, "build_prepared_dataset", lambda *_a, **_k: dataset)
    monkeypatch.setattr(mod, "per_symbol_eval_frames", lambda _c: [])
    cmd = mod.ValidateDataCommand(Console(record=True, width=400))
    monkeypatch.setattr(cmd, "_load_experiment_config", lambda *a, **k: config)

    with pytest.raises(typer.Exit):
        cmd.execute(
            mod.ValidateDataParams(
                scenario="x",
                check_overlap=False,
                check_temporal_order=False,
                check_duplicates=False,
                check_sizes=False,
            )
        )
    out = cmd.console.export_text()
    assert "1 check(s) failed" in out
    assert "inf values [train shard 1: BBB]" in out
    assert "inf values [train shard 0: AAA]" in out


def _per_symbol_check_output(tmp_path: Path, monkeypatch, aapl_train_day: str) -> str:
    """Run ``data check`` on two symbols whose calendars do not overlap.

    AAPL trains on ``aapl_train_day`` and validates on 2026-03-02; MSFT trains
    on 2026-03-03 and validates on 2026-03-05. The dataset's train sample is
    MSFT's, as for a rotated eval symbol MSFT.
    """
    from rich.console import Console

    import cli.commands.validate_data_command as mod
    import trading_rl.data as data_pkg
    from trading_rl.data_loading import load_memmap_paths, save_symbol_memmap

    def frame(day: str, time: str = "14:30") -> pd.DataFrame:
        idx = pd.date_range(f"{day} {time}", periods=6, freq="s", tz="UTC")
        return pd.DataFrame(
            {"close": range(1, 7), "feature_a": [1.0, 2, 3, 4, 5, 7]}, index=idx
        )

    def naive(df: pd.DataFrame) -> pd.DataFrame:
        # Memmaps store naive UTC nanoseconds.
        return df.set_axis(df.index.tz_localize(None))

    save_symbol_memmap(naive(frame(aapl_train_day)), tmp_path, "0", symbol="AAPL")
    msft_train = frame("2026-03-03")
    save_symbol_memmap(naive(msft_train), tmp_path, "1", symbol="MSFT")
    config = SimpleNamespace(
        data=SimpleNamespace(validation_size=None, test_size=None),
        env=SimpleNamespace(feature_columns=["feature_a"]),
    )
    dataset = SimpleNamespace(
        train_df=msft_train,
        val_df=frame("2026-03-05"),
        test_df=frame("2026-03-06"),
        memmap_train_paths=load_memmap_paths(tmp_path),
    )
    monkeypatch.setattr(data_pkg, "build_prepared_dataset", lambda *_a, **_k: dataset)
    monkeypatch.setattr(
        mod,
        "per_symbol_eval_frames",
        lambda _c: [
            ("AAPL", frame("2026-03-02"), frame("2026-03-02", "15:00")),
            ("MSFT", frame("2026-03-05"), frame("2026-03-05", "15:00")),
        ],
    )
    cmd = mod.ValidateDataCommand(Console(record=True, width=400))
    monkeypatch.setattr(cmd, "_load_experiment_config", lambda *a, **k: config)
    try:
        cmd.execute(mod.ValidateDataParams(scenario="x", check_lob_deltas=False))
    except typer.Exit:
        pass
    return cmd.console.export_text()


def test_per_symbol_temporal_order_uses_the_symbols_own_training_days(
    tmp_path: Path, monkeypatch
):
    """#1892: AAPL's val precedes MSFT's training days; that is not a leak."""
    out = _per_symbol_check_output(tmp_path, monkeypatch, "2026-02-26")
    assert "All checks passed" in out


def test_per_symbol_temporal_order_flags_the_symbols_own_overlap(
    tmp_path: Path, monkeypatch
):
    out = _per_symbol_check_output(tmp_path, monkeypatch, "2026-03-04")
    assert "Temporal ordering violated" in out
    assert "1 check(s) failed" in out
