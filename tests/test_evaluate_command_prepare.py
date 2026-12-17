"""EvaluateCommand._prepare_arbitrary_df cache and NaN handling."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cli.commands.evaluate_command import EvaluateCommand
from trading_rl.data import loading


class _Pipeline:
    def fit(self, df):
        self.fitted = True

    def transform(self, df):
        return pd.DataFrame({"feat": df["close"] * 2}, index=df.index)


def _command() -> EvaluateCommand:
    cmd = object.__new__(EvaluateCommand)
    cmd.console = SimpleNamespace(print=lambda *a, **k: None)
    cmd.logger = SimpleNamespace(
        warning=lambda *a, **k: cmd.warnings.append(a), info=lambda *a, **k: None
    )
    cmd.warnings = []
    return cmd


def _config(tmp_path, feature_file):
    return SimpleNamespace(
        data=SimpleNamespace(
            filter_lob_levels=None,
            filter_lob_keep_trades=False,
            max_rows_per_file=None,
            feature_groups=None,
            feature_config=str(feature_file),
            feature_cache_dir=str(tmp_path / "cache"),
        ),
        env=SimpleNamespace(mode="mft", backend="gym_trading_env"),
    )


def _setup(monkeypatch, tmp_path, restored):
    data = tmp_path / "AAPL_2024-01-02.parquet"
    pd.DataFrame({"close": [1.0, 2.0, np.nan, 4.0]}).to_parquet(data)
    feature_file = tmp_path / "f.yaml"
    feature_file.write_text("x: 1")
    monkeypatch.setattr(
        "cli.commands.evaluate_command.resolve_feature_pipeline",
        lambda config, logger: _Pipeline(),
    )
    monkeypatch.setattr(
        loading,
        "build_feature_pipeline_with_state",
        lambda pipeline, **kw: SimpleNamespace(
            pipeline=pipeline, restored=restored, source="ckpt", state_size=1
        ),
    )
    monkeypatch.setattr(loading, "load_trading_data", pd.read_parquet)
    return data, _config(tmp_path, feature_file)


def test_eval_fit_frame_is_not_cached_for_callers_that_forbid_fitting(
    monkeypatch, tmp_path
) -> None:
    """#1120: eval-normalised features must not be served to allow_fit=False."""
    data, config = _setup(monkeypatch, tmp_path, restored=False)
    cmd = _command()
    cmd._prepare_arbitrary_df(data, config, allow_fit=True)
    with pytest.raises(RuntimeError, match="refusing to fit"):
        cmd._prepare_arbitrary_df(data, config, allow_fit=False)


def test_restored_frames_are_still_cached(monkeypatch, tmp_path) -> None:
    data, config = _setup(monkeypatch, tmp_path, restored=True)
    _command()._prepare_arbitrary_df(data, config, allow_fit=False)
    assert list((tmp_path / "cache").glob("eval_*.parquet"))


def test_dropped_nan_rows_are_logged(monkeypatch, tmp_path) -> None:
    """#1130: the evaluate path reports rows lost to dropna."""
    data, config = _setup(monkeypatch, tmp_path, restored=True)
    config.data.feature_config = None
    cmd = _command()
    out = cmd._prepare_arbitrary_df(data, config)
    assert len(out) == 3
    assert any("drop rows with NaN" in str(w[0]) for w in cmd.warnings)


def test_eval_cache_key_changes_when_a_formula_version_is_bumped(
    monkeypatch, tmp_path
) -> None:
    """#1385: a corrected feature formula must not be served from the old cache."""
    data, config = _setup(monkeypatch, tmp_path, restored=True)
    cmd = _command()
    cmd._prepare_arbitrary_df(data, config, allow_fit=False)
    cache = tmp_path / "cache"
    before = {p.name for p in cache.glob("eval_*.parquet")}

    monkeypatch.setattr(
        "trading_rl.data.cache.pipeline_formula_signature",
        lambda feature_configs: {"feat": {"formula_version": 3}},
    )
    cmd._prepare_arbitrary_df(data, config, allow_fit=False)
    after = {p.name for p in cache.glob("eval_*.parquet")}
    assert len(before) == 1 and len(after) == 2


def test_input_without_feature_config_uses_default_pipeline_state(
    monkeypatch, tmp_path
) -> None:
    """#1626: --input built no features when the scenario had no feature file."""
    from trading_rl.features import create_default_pipeline

    n_rows = 60
    rng = np.random.default_rng(0)
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.5, n_rows))
    raw = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": rng.uniform(1.0, 2.0, n_rows),
        },
        index=pd.date_range("2024-01-01", periods=n_rows, freq="1h"),
    )
    data = tmp_path / "SYN_2024-01-01.parquet"
    raw.to_parquet(data)
    # Statistics fitted on a different (training) frame stand in for the
    # checkpoint's pipeline state.
    train_pipeline = create_default_pipeline()
    train_pipeline.fit(raw.iloc[:30] * 1.5)
    state = loading.dump_pipeline_state(train_pipeline)
    monkeypatch.setattr(
        loading, "load_feature_pipeline_state_from_checkpoint", lambda path: state
    )
    config = SimpleNamespace(
        data=SimpleNamespace(
            filter_lob_levels=None,
            filter_lob_keep_trades=False,
            max_rows_per_file=None,
            feature_groups=None,
            feature_config=None,
            feature_cache_dir=None,
        ),
        env=SimpleNamespace(mode="mft", backend="gym_trading_env"),
    )

    out = _command()._prepare_arbitrary_df(
        data, config, checkpoint_path=tmp_path / "ckpt.pt", allow_fit=False
    )

    expected = train_pipeline.transform(raw)
    assert list(expected.columns) == [
        c for c in out.columns if c.startswith("feature_")
    ]
    np.testing.assert_allclose(out[expected.columns].to_numpy(), expected.to_numpy())


def test_single_symbol_splits_persist_default_pipeline_state(
    monkeypatch, tmp_path
) -> None:
    """#1626: the default pipeline's train statistics must reach the checkpoint."""
    from trading_rl.data import preparation

    captured: list = []

    def fake_prepare_data(path, cfg, pipeline):
        captured.append(pipeline)
        frame = pd.DataFrame({"close": [1.0, 2.0, 3.0]})
        pipeline.fit(
            pd.DataFrame(
                {
                    "open": [1.0, 2.0, 3.0, 4.0],
                    "high": [1.1, 2.1, 3.1, 4.1],
                    "low": [0.9, 1.9, 2.9, 3.9],
                    "close": [1.0, 2.0, 3.0, 4.0],
                    "volume": [1.0, 2.0, 3.0, 4.0],
                },
                index=pd.date_range("2024-01-01", periods=4, freq="1h"),
            )
        )
        return frame, frame, frame

    monkeypatch.setattr(preparation, "prepare_data", fake_prepare_data)
    monkeypatch.setattr(
        preparation.PrepareDataConfig, "from_config", staticmethod(lambda d: None)
    )
    monkeypatch.setattr(
        preparation,
        "_finalize_splits",
        lambda tr, va, te, config, logger, **_k: (tr, va, te),
    )
    config = SimpleNamespace(
        data=SimpleNamespace(
            data_path="x.parquet", feature_groups=None, feature_config=None
        )
    )

    *_, state = preparation._build_single_symbol_splits(
        config, SimpleNamespace(info=lambda *a, **k: None)
    )

    assert captured[0] is not None
    assert state and "feature_log_return" in state


def test_per_symbol_fallback_anchors_trend_after_the_val_warmup(
    monkeypatch, tmp_path
) -> None:
    """#1879: the val half loses its warm-up rows, so its episode (and trend
    anchor) starts at warmup_rows, as in per-day preparation."""
    seen: dict[str, list[int]] = {}

    class _RecordingPipeline(_Pipeline):
        def transform(self, df):
            seen["episode_starts"] = list(df.attrs.get("episode_starts") or [])
            return super().transform(df)

    data = tmp_path / "AAPL_2024-01-02.parquet"
    pd.DataFrame({"close": np.arange(1.0, 21.0)}).to_parquet(data)
    monkeypatch.setattr(
        "cli.commands.evaluate_command.resolve_feature_pipeline",
        lambda config, logger: _RecordingPipeline(),
    )
    monkeypatch.setattr(
        loading,
        "build_feature_pipeline_with_state",
        lambda pipeline, **kw: SimpleNamespace(
            pipeline=pipeline, restored=True, source="ckpt", state_size=1
        ),
    )
    monkeypatch.setattr(loading, "load_trading_data", pd.read_parquet)
    config = _config(tmp_path, tmp_path / "missing.yaml")
    config.data.feature_cache_dir = None
    config.data.warmup_rows = 3

    _command()._prepare_arbitrary_df(data, config, anchor_test_half=True)

    assert seen["episode_starts"] == [3, 10]
