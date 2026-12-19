"""``data check --no-*-check`` flags must reach dataset preparation (#1932)."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
import typer

from logger import get_logger
from trading_rl import ExperimentConfig
from trading_rl.data import _finalize_splits


def _frame(start: str, n: int) -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq="h")
    return pd.DataFrame(
        {"close": range(1, n + 1), "feature_a": [float(i % 3) for i in range(n)]},
        index=idx,
    )


def test_finalize_splits_skips_validation_when_asked() -> None:
    config = ExperimentConfig()
    config.data.warmup_rows = 0
    train = _frame("2024-01-01", 10)
    train = pd.concat([train.iloc[:5], train.iloc[4:5], train.iloc[5:]])
    val, test = _frame("2024-02-01", 5), _frame("2024-03-01", 5)

    with pytest.raises(ValueError, match="duplicate"):
        _finalize_splits(train, val, test, config, get_logger(__name__))
    kept, _, _ = _finalize_splits(
        train, val, test, config, get_logger(__name__), validate=False
    )
    assert len(kept) == 11


def test_data_check_builds_dataset_without_preparation_validation(
    monkeypatch,
) -> None:
    from rich.console import Console

    import cli.commands.validate_data_command as mod
    import trading_rl.data as data_pkg

    train = _frame("2024-01-01", 6)
    train = pd.concat([train, train.iloc[-1:]])
    dataset = SimpleNamespace(
        train_df=train, val_df=_frame("2024-02-01", 6), test_df=_frame("2024-03-01", 6)
    )
    calls: list[dict] = []

    def build(*_args, **kwargs):
        calls.append(kwargs)
        return dataset

    monkeypatch.setattr(data_pkg, "build_prepared_dataset", build)
    monkeypatch.setattr(mod, "per_symbol_eval_frames", lambda _c: [])
    config = SimpleNamespace(
        data=SimpleNamespace(validation_size=None, test_size=None),
        env=SimpleNamespace(feature_columns=["feature_a"]),
    )
    cmd = mod.ValidateDataCommand(Console(record=True, width=200))
    monkeypatch.setattr(cmd, "_load_experiment_config", lambda *a, **k: config)

    try:
        cmd.execute(
            mod.ValidateDataParams(
                scenario="x",
                check_duplicates=False,
                check_lob_deltas=False,
                check_overlap=False,
                check_sizes=False,
            )
        )
    except typer.Exit as exc:
        assert exc.exit_code == 0
    out = cmd.console.export_text()

    assert calls == [{"validate": False}]
    assert "Data Validation Results" in out
    assert "All checks passed." in out


@pytest.mark.parametrize("validate", [True, False])
def test_unvalidated_build_is_not_cached(tmp_path, monkeypatch, validate) -> None:
    """Cache hits skip validation, so a build that skipped it must not be saved."""
    from trading_rl.data import preparation as prep

    raw = tmp_path / "raw.parquet"
    raw.write_bytes(b"x")
    prepared = tmp_path / "prepared"
    config = ExperimentConfig()
    config.data.data_path = str(raw)
    config.data.data_paths = None
    config.data.val_data_paths = None
    config.data.prepared_data_dir = str(prepared)
    config.data.lazy_load = True
    frame = _frame("2024-01-01", 6)
    seen: list[bool] = []

    def build(cfg, logger, *, validate=True):
        seen.append(validate)
        return frame, frame, frame, None

    monkeypatch.setattr(prep, "_build_single_symbol_splits", build)
    monkeypatch.setattr(prep, "_make_dataset", lambda *a, **k: "dataset")
    log = SimpleNamespace(info=lambda *a, **k: None)

    assert prep.build_prepared_dataset(config, log, validate=validate) == "dataset"
    assert seen == [validate]
    assert (prepared / "train_prepared.parquet").exists() is validate
