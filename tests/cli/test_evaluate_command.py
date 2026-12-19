"""Tests for the standalone evaluate command helpers."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rich.console import Console

from cli.commands.evaluate_command import EvaluateCommand, EvaluateParams, _json_default


def test_json_default_serializes_numpy_bool() -> None:
    payload = {"ok": np.bool_(True), "nested": [{"flag": np.bool_(False)}]}

    encoded = json.dumps(payload, default=_json_default)

    assert json.loads(encoded) == {"ok": True, "nested": [{"flag": False}]}


def _command() -> EvaluateCommand:
    return EvaluateCommand(Console(record=True))


def _df(start: float, n_rows: int = 6) -> pd.DataFrame:
    index = pd.date_range("2024-01-01 09:30:00", periods=n_rows, freq="1s")
    close = start + np.arange(n_rows, dtype=float)
    return pd.DataFrame(
        {"close": close, "feature_signal": close / close[0]}, index=index
    )


def test_resolve_per_symbol_splits_keeps_each_symbol_separate(monkeypatch) -> None:
    command = _command()
    frames = {
        "AAPL_2026-03-02_raw.parquet": _df(100.0),
        "MSFT_2026-03-02_raw.parquet": _df(200.0),
    }

    def fake_prepare(path, config, checkpoint_path=None, allow_fit=True, **_kw):
        return frames[path.name]

    monkeypatch.setattr(command, "_prepare_arbitrary_df", fake_prepare)

    splits, split_dfs = command._resolve_per_symbol_splits(
        config=SimpleNamespace(),
        params=EvaluateParams(split="all"),
        val_data_paths=list(frames),
    )

    assert splits == ["val_AAPL", "test_AAPL", "val_MSFT", "test_MSFT"]
    np.testing.assert_allclose(split_dfs["val_AAPL"]["close"], [100.0, 101.0, 102.0])
    np.testing.assert_allclose(split_dfs["test_AAPL"]["close"], [103.0, 104.0, 105.0])
    np.testing.assert_allclose(split_dfs["val_MSFT"]["close"], [200.0, 201.0, 202.0])
    np.testing.assert_allclose(split_dfs["test_MSFT"]["close"], [203.0, 204.0, 205.0])


def test_resolve_per_symbol_splits_can_select_test_only(monkeypatch) -> None:
    command = _command()
    frames = {
        "AAPL_2026-03-02_raw.parquet": _df(100.0),
        "MSFT_2026-03-02_raw.parquet": _df(200.0),
    }

    monkeypatch.setattr(
        command,
        "_prepare_arbitrary_df",
        lambda path, config, checkpoint_path=None, allow_fit=True, **_kw: frames[
            path.name
        ],
    )

    splits, split_dfs = command._resolve_per_symbol_splits(
        config=SimpleNamespace(),
        params=EvaluateParams(split="test"),
        val_data_paths=list(frames),
    )

    assert splits == ["test_AAPL", "test_MSFT"]
    assert set(split_dfs) == {"test_AAPL", "test_MSFT"}


def test_save_rollout_data_aligns_lengths_and_drops_initial_cumulative_value(
    tmp_path,
) -> None:
    command = _command()
    split_df = _df(100.0, n_rows=5)
    result = SimpleNamespace(
        last_positions=[1.0, 0.5, -1.0, 1.0],
        simple_returns=np.array([0.0, 0.01, -0.02]),
        cumulative_returns=np.array(
            [0.0, 0.0, np.log1p(0.01), np.log1p(0.01) + np.log1p(-0.02)]
        ),
    )

    command._save_rollout_data(result, "test_AAPL", split_df, tmp_path)

    saved = pd.read_parquet(tmp_path / "test_AAPL_rollout.parquet")
    assert list(saved.columns) == ["action", "simple_return", "cumulative_log_return"]
    assert len(saved) == 3
    np.testing.assert_allclose(saved["action"], [1.0, 0.5, -1.0])
    np.testing.assert_allclose(saved["simple_return"], [0.0, 0.01, -0.02])
    np.testing.assert_allclose(
        saved["cumulative_log_return"],
        [0.0, np.log1p(0.01), np.log1p(0.01) + np.log1p(-0.02)],
    )


def test_auto_checkpoint_is_latest_run_of_this_experiment(tmp_path) -> None:
    import os

    def make(rel: str, mtime: int) -> None:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        os.utime(path, (mtime, mtime))

    make("seed_0/exp_checkpoint_step_3000.pt", 1_000)  # older run, more steps
    make("seed_1/exp_checkpoint_step_100.pt", 2_000)
    make("seed_1/exp_checkpoint_step_200.pt", 2_001)  # run trained last
    make("other_checkpoint_step_9000.pt", 3_000)  # another experiment
    config = SimpleNamespace(
        experiment_name="exp", logging=SimpleNamespace(log_dir=str(tmp_path))
    )

    chosen = _command()._resolve_checkpoint(
        config, EvaluateParams(config_file=None, checkpoint=None)
    )

    assert chosen == tmp_path / "seed_1" / "exp_checkpoint_step_200.pt"
    # Evaluation must use the trial's seed, like train --from-last-checkpoint.
    assert config.seed == 1
    assert config.logging.log_dir == str(tmp_path / "seed_1")


def test_explicit_trial_checkpoint_adopts_trial_seed(tmp_path) -> None:
    ckpt = tmp_path / "seed_44" / "exp_checkpoint_step_10.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"")
    config = SimpleNamespace(
        seed=42, experiment_name="exp", logging=SimpleNamespace(log_dir=str(tmp_path))
    )

    _command()._resolve_checkpoint(
        config, EvaluateParams(config_file=None, checkpoint=ckpt)
    )

    assert config.seed == 44


def test_only_rejects_unknown_component() -> None:
    import pytest
    import typer

    with pytest.raises(typer.BadParameter, match="metric"):
        _command().execute(EvaluateParams(config_file=None, only=["metric"]))


def test_per_symbol_refuses_to_fit_pipeline_on_eval_data(monkeypatch, tmp_path) -> None:
    import pytest

    import cli.commands.evaluate_command as ec
    import trading_rl.data.loading as loading

    data_path = tmp_path / "AAPL_2026-03-02_raw.parquet"
    data_path.write_bytes(b"")
    fitted: list[bool] = []

    class _Pipeline:
        def fit(self, df):
            fitted.append(True)

    monkeypatch.setattr(loading, "load_trading_data", lambda p: _df(100.0))
    monkeypatch.setattr(ec, "resolve_feature_pipeline", lambda c, log: object())
    monkeypatch.setattr(
        loading,
        "build_feature_pipeline_with_state",
        lambda *a, **k: SimpleNamespace(pipeline=_Pipeline(), restored=False),
    )
    config = SimpleNamespace(
        data=SimpleNamespace(feature_config="features.yaml"),
        env=SimpleNamespace(mode="mft", backend=""),
    )

    with pytest.raises(RuntimeError, match="leak"):
        _command()._prepare_arbitrary_df(data_path, config, None, allow_fit=False)
    assert not fitted


def test_random_benchmark_seed_falls_back_to_config_seed():
    from types import SimpleNamespace

    from cli.commands.evaluate_command import resolve_random_benchmark_seed

    cfg = SimpleNamespace(benchmarks=SimpleNamespace(random_seed=None), seed=7)
    assert resolve_random_benchmark_seed(cfg) == 7
    cfg.benchmarks.random_seed = 3
    assert resolve_random_benchmark_seed(cfg) == 3
    cfg = SimpleNamespace(benchmarks=SimpleNamespace(random_seed=None), seed=None)
    assert resolve_random_benchmark_seed(cfg) == 42


def test_pipeline_random_baseline_is_seeded(monkeypatch):
    """Training-time random baseline must use the same seed resolution as evaluate (#1208)."""
    from types import SimpleNamespace

    from trading_rl.pipeline import evaluation as ev

    seen = {}
    monkeypatch.setattr(
        ev,
        "compute_random_returns_from_prices",
        lambda *a, **k: seen.update(k) or [],
    )
    cfg = SimpleNamespace(
        seed=5,
        benchmarks=SimpleNamespace(random_seed=None, n_random_trials=2),
        env=SimpleNamespace(trading_fees=0.0),
    )
    ctx = SimpleNamespace(df=pd.DataFrame({"close": [1.0, 2.0]}), max_steps=1)
    ev._random_baseline_trials(ctx, cfg, "close")
    assert seen["seed"] == 5


class _StopAfterTrackingUri(Exception):
    pass


def _tracking_uri_seen(monkeypatch, params: EvaluateParams) -> str:
    command = _command()
    config = SimpleNamespace(
        experiment_name="exp",
        tracking=SimpleNamespace(tracking_uri="sqlite:///other.db"),
        training=SimpleNamespace(algorithm="TD3"),
    )
    monkeypatch.setattr(command, "_load_config", lambda p: config)
    seen: list[str] = []

    def fake_resolve_checkpoint(cfg, p):
        seen.append(p.tracking_uri)
        raise _StopAfterTrackingUri

    monkeypatch.setattr(command, "_resolve_checkpoint", fake_resolve_checkpoint)
    # execute turns the stop into typer.Exit; only the recorded URI matters.
    with pytest.raises(Exception):  # noqa: B017
        command.execute(params)
    return seen[0]


def test_evaluate_defaults_to_config_tracking_uri(monkeypatch) -> None:
    """#1253: evaluate logs to the store training used."""
    assert _tracking_uri_seen(monkeypatch, EvaluateParams()) == "sqlite:///other.db"


def test_evaluate_explicit_tracking_uri_wins(monkeypatch) -> None:
    params = EvaluateParams(tracking_uri="sqlite:///cli.db")
    assert _tracking_uri_seen(monkeypatch, params) == "sqlite:///cli.db"


def test_per_symbol_metrics_table_lists_only_that_symbol(monkeypatch, tmp_path) -> None:
    """#1255: 'Metrics (test_AAPL)' listed every val symbol."""
    import cli.commands.evaluate_command as mod
    import trading_rl.evaluation as evaluation_pkg
    import trading_rl.pipeline.evaluation as pipeline_eval

    split_df = _df(100.0)
    monkeypatch.setattr(
        pipeline_eval,
        "build_evaluation_context_for_split",
        lambda split, df, config: SimpleNamespace(df=df, max_steps=5, env=None),
    )
    monkeypatch.setattr(
        mod, "save_observation_sample_artifact", lambda **kw: tmp_path / "s.parquet"
    )

    class _Evaluator:
        def __init__(self, **kwargs):
            pass

        def evaluate_split(self, split, df, env=None):
            return SimpleNamespace(
                simple_returns=[0.0] * 5, final_reward=0.0, metrics={"m": 1.0}
            )

    monkeypatch.setattr(evaluation_pkg, "StrategyEvaluator", _Evaluator)
    command = _command()
    printed: list[list[str]] = []
    monkeypatch.setattr(
        command,
        "_print_metrics_table",
        lambda split, metrics, split_df=None, symbols=None: printed.append(symbols),
    )
    env = SimpleNamespace(
        name="",
        positions=[-1, 0, 1],
        trading_fees=0.0,
        borrow_interest_rate=0.0,
        initial_portfolio_value=10_000.0,
        continuous_action_thresholds=[-0.33, 0.33],
        action_every_n_steps=1,
    )
    config = SimpleNamespace(
        env=env,
        evaluation=SimpleNamespace(),
        benchmarks=None,
    )

    command._evaluate_one_split(
        "test_AAPL",
        split_df,
        config=config,
        params=EvaluateParams(output_dir=tmp_path, per_symbol=True),
        components=frozenset({"metrics"}),
        policy=None,
        is_random=False,
        meta={},
        price_column="close",
        backend="tradingenv",
        reward_type="log_return",
        timeframe_ppy=252.0,
        train_symbols=["AAPL", "MSFT"],
        val_symbols=["AAPL", "MSFT"],
        mlflow_run_id=None,
    )

    assert printed == [["AAPL"]]


def test_evaluate_one_split_skips_split_with_no_steps_after_trimming(
    monkeypatch, tmp_path
) -> None:
    """#1624: a split trimmed to zero steps crashed the benchmark build."""
    import trading_rl.evaluation as evaluation_pkg
    import trading_rl.pipeline.evaluation as pipeline_eval

    closed: list[bool] = []
    fake_env = SimpleNamespace(close=lambda: closed.append(True))
    monkeypatch.setattr(
        pipeline_eval,
        "build_evaluation_context_for_split",
        lambda split, df, config: SimpleNamespace(
            df=df.iloc[-1:], max_steps=0, env=fake_env
        ),
    )

    class _Evaluator:
        def __init__(self, **kwargs):
            raise AssertionError("evaluator must not be built for an empty split")

    monkeypatch.setattr(evaluation_pkg, "StrategyEvaluator", _Evaluator)

    result = _command()._evaluate_one_split(
        "test",
        _df(100.0, n_rows=25),
        config=SimpleNamespace(),
        params=EvaluateParams(output_dir=tmp_path),
        components=frozenset({"metrics", "benchmarks", "stats"}),
        policy=None,
        is_random=True,
        meta={},
        price_column="close",
        backend="gym_anytrading",
        reward_type="log_return",
        timeframe_ppy=8760.0,
        train_symbols=["X"],
        val_symbols=["X"],
        mlflow_run_id=None,
    )

    assert result is None
    assert closed == [True]


class _StopAfterEvaluatorBuilt(Exception):
    pass


@pytest.mark.parametrize(
    ("components", "expected"),
    [
        (frozenset({"benchmarks"}), True),
        (frozenset({"metrics"}), True),
        (frozenset({"plots"}), False),
    ],
)
def test_benchmarks_component_enables_strategy_metrics(
    monkeypatch, tmp_path, components, expected
) -> None:
    """#1625: --only benchmarks wrote a table with no Strategy row."""
    import cli.commands.evaluate_command as mod
    import trading_rl.evaluation as evaluation_pkg
    import trading_rl.pipeline.evaluation as pipeline_eval

    monkeypatch.setattr(
        pipeline_eval,
        "build_evaluation_context_for_split",
        lambda split, df, config: SimpleNamespace(df=df, max_steps=5, env=None),
    )
    monkeypatch.setattr(
        mod, "save_observation_sample_artifact", lambda **kw: tmp_path / "s.parquet"
    )
    seen: list[bool] = []

    class _Evaluator:
        def __init__(self, *, config, **kwargs):
            seen.append(config.enable_metrics)
            raise _StopAfterEvaluatorBuilt

    monkeypatch.setattr(evaluation_pkg, "StrategyEvaluator", _Evaluator)
    env = SimpleNamespace(
        name="",
        positions=[-1, 0, 1],
        trading_fees=0.0,
        borrow_interest_rate=0.0,
        initial_portfolio_value=10_000.0,
        continuous_action_thresholds=[-0.33, 0.33],
        action_every_n_steps=1,
    )
    config = SimpleNamespace(env=env, evaluation=SimpleNamespace(), benchmarks=None)

    with pytest.raises(_StopAfterEvaluatorBuilt):
        _command()._evaluate_one_split(
            "test",
            _df(100.0),
            config=config,
            params=EvaluateParams(output_dir=tmp_path),
            components=components,
            policy=None,
            is_random=False,
            meta={},
            price_column="close",
            backend="tradingenv",
            reward_type="log_return",
            timeframe_ppy=252.0,
            train_symbols=["X"],
            val_symbols=["X"],
            mlflow_run_id=None,
        )

    assert seen == [expected]


def test_periods_per_year_comes_from_the_trimmed_frame(monkeypatch, tmp_path) -> None:
    """#1855: benchmark rows were annualized from the untrimmed split."""
    import cli.commands.evaluate_command as mod
    import trading_rl.evaluation as evaluation_pkg
    import trading_rl.evaluation.report as report_mod
    import trading_rl.pipeline.evaluation as pipeline_eval

    monkeypatch.setattr(
        pipeline_eval,
        "build_evaluation_context_for_split",
        lambda split, df, config: SimpleNamespace(
            df=df.iloc[10:], max_steps=5, env=None
        ),
    )
    monkeypatch.setattr(
        mod, "save_observation_sample_artifact", lambda **kw: tmp_path / "s.parquet"
    )
    # Stand-in that tells the two frames apart by their length.
    monkeypatch.setattr(
        report_mod, "_periods_per_year_from_index", lambda df: float(len(df))
    )
    seen: list[float] = []

    class _Evaluator:
        def __init__(self, *, config, **kwargs):
            seen.append(config.periods_per_year)
            raise _StopAfterEvaluatorBuilt

    monkeypatch.setattr(evaluation_pkg, "StrategyEvaluator", _Evaluator)
    env = SimpleNamespace(
        name="",
        positions=[0, 1],
        trading_fees=0.0,
        borrow_interest_rate=0.0,
        initial_portfolio_value=10_000.0,
        continuous_action_thresholds=[-0.33, 0.33],
        action_every_n_steps=1,
    )
    config = SimpleNamespace(env=env, evaluation=SimpleNamespace(), benchmarks=None)
    df = _df(100.0, n_rows=25)

    with pytest.raises(_StopAfterEvaluatorBuilt):
        _command()._evaluate_one_split(
            "test",
            df,
            config=config,
            params=EvaluateParams(output_dir=tmp_path),
            components=frozenset({"metrics"}),
            policy=None,
            is_random=False,
            meta={},
            price_column="close",
            backend="gym_anytrading.forex",
            reward_type="log_return",
            timeframe_ppy=252.0,
            train_symbols=["X"],
            val_symbols=["X"],
            mlflow_run_id=None,
        )

    assert seen == [float(len(df) - 10)]


def test_resolve_per_symbol_splits_skips_warmup_rows_like_training(
    monkeypatch,
) -> None:
    command = _command()
    frame = _df(100.0, n_rows=20)
    monkeypatch.setattr(
        command,
        "_prepare_arbitrary_df",
        lambda path, config, checkpoint_path=None, allow_fit=True, **_kw: frame,
    )
    config = SimpleNamespace(
        data=SimpleNamespace(
            warmup_rows=3, validation_size=None, test_size=None, prepared_data_dir=None
        )
    )

    _, split_dfs = command._resolve_per_symbol_splits(
        config=config,
        params=EvaluateParams(split="all"),
        val_data_paths=["AAPL_2026-03-02_raw.parquet"],
    )

    # val half is rows 0..9; the first 3 are warm-up. Test half is untouched.
    np.testing.assert_allclose(split_dfs["val_AAPL"]["close"], np.arange(103, 110.0))
    np.testing.assert_allclose(split_dfs["test_AAPL"]["close"], np.arange(110, 120.0))


@pytest.mark.parametrize(("algorithm", "expected"), [("RANDOM", True), ("PPO", False)])
def test_per_symbol_allow_fit_only_for_random(monkeypatch, algorithm, expected) -> None:
    command = _command()
    seen: list[bool] = []

    def fake_prepare(path, config, checkpoint_path=None, allow_fit=True, **_kw):
        seen.append(allow_fit)
        return _df(100.0)

    monkeypatch.setattr(command, "_prepare_arbitrary_df", fake_prepare)
    config = SimpleNamespace(training=SimpleNamespace(algorithm=algorithm))

    command._resolve_per_symbol_splits(
        config=config,
        params=EvaluateParams(split="val"),
        val_data_paths=["AAPL_2026-03-02_raw.parquet"],
    )

    assert seen == [expected]


def test_resolve_splits_streaming_without_val_paths_labels_one_symbol(
    monkeypatch,
) -> None:
    """#1627: every split comes from one representative pooled file."""
    import trading_rl.data_utils as data_utils

    frame = _df(100.0)
    monkeypatch.setattr(
        data_utils,
        "build_prepared_dataset",
        lambda config, logger=None: SimpleNamespace(
            train_df=frame, val_df=frame, test_df=frame, feature_pipeline_state=None
        ),
    )
    config = SimpleNamespace(
        seed=1,
        data=SimpleNamespace(
            data_paths=[f"d/{s}/{s}_x.parquet" for s in ("AAA", "BBB")],
            val_data_paths=None,
            memmap_dir="data/memmap",
            eval_symbol_selection="first",
        ),
    )

    _, _, train_symbols, val_symbols = _command()._resolve_splits(
        config, EvaluateParams(split="all"), None
    )

    assert train_symbols == ["AAA"]
    assert val_symbols == ["AAA"]


def test_per_symbol_recompute_anchors_test_trend_at_midpoint(tmp_path) -> None:
    # Training prepares the val file with the trend anchored at the val/test
    # cut; the recompute path must too, or the test half sees other
    # observations than at training time (#1763).
    from trading_rl.config import ExperimentConfig

    rng = np.random.default_rng(2)
    n = 400
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 1e-3, n)))
    raw = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.0005,
            "low": close * 0.9995,
            "close": close,
            "volume": rng.integers(1, 100, n).astype(float),
        },
        index=pd.date_range("2026-03-02 14:30", periods=n, freq="1s"),
    )
    val_path = tmp_path / "AAPL" / "AAPL_2026-03-02_x.parquet"
    val_path.parent.mkdir()
    raw.to_parquet(val_path)
    feature_file = tmp_path / "trend.yaml"
    feature_file.write_text(
        "features:\n  - name: trend\n    feature_type: trend\n    normalize: false\n"
    )
    config = ExperimentConfig.from_dict(
        {
            "training": {"algorithm": "RANDOM"},
            "data": {
                "data_paths": [str(val_path)],
                "val_data_paths": [str(val_path)],
                "data_path": str(val_path),
                "feature_config": str(feature_file),
                "prepared_data_dir": None,
                "feature_cache_dir": None,
                "warmup_rows": 50,
            },
            "env": {"backend": "tradingenv", "mode": "mft"},
            "logging": {"log_dir": str(tmp_path / "log")},
        }
    )

    _, split_dfs = _command()._resolve_per_symbol_splits(
        config, EvaluateParams(split="all", per_symbol=True), [str(val_path)]
    )

    # The val half starts after the warm-up skip, so its trend is not 1.0.
    assert split_dfs["test_AAPL"]["feature_trend"].iloc[0] == pytest.approx(1.0)


def test_evaluate_adopts_the_seed_stored_in_the_checkpoint(tmp_path) -> None:
    """#1845: a seed=7 run in the scenario's log_dir is evaluated with seed 7."""
    import torch

    ckpt = tmp_path / "exp_checkpoint_step_10.pt"
    torch.save({"algorithm": "TD3", "seed": 7}, ckpt)
    config = SimpleNamespace(
        seed=42, experiment_name="exp", logging=SimpleNamespace(log_dir=str(tmp_path))
    )

    _command()._resolve_checkpoint(
        config, EvaluateParams(config_file=None, checkpoint=None)
    )
    assert config.seed == 7

    config.seed = 5
    _command()._resolve_checkpoint(
        config,
        EvaluateParams(config_file=None, checkpoint=ckpt, config_overrides=["seed=5"]),
    )
    assert config.seed == 5


def test_auto_checkpoint_skips_other_algorithm_of_same_experiment(tmp_path) -> None:
    """#1841: a LINEAR run on a TD3 scenario shares its experiment name."""
    import os

    import torch

    td3 = tmp_path / "opal-matrix-charlie_checkpoint.pt"
    linear = tmp_path / "golden-atlas-mike_checkpoint.pt"
    for path, algo, mtime in ((td3, "td3", 1_000), (linear, "linear", 2_000)):
        torch.save(
            {"mlflow_experiment_name": "exp", "algorithm": algo, "total_count": 300},
            path,
        )
        os.utime(path, (mtime, mtime))
    config = SimpleNamespace(
        experiment_name="exp",
        logging=SimpleNamespace(log_dir=str(tmp_path)),
        training=SimpleNamespace(algorithm="TD3"),
    )

    chosen = _command()._resolve_checkpoint(
        config, EvaluateParams(config_file=None, checkpoint=None)
    )

    assert chosen == td3


def test_evaluate_refuses_checkpoint_of_other_algorithm(monkeypatch, tmp_path) -> None:
    """#1841: an explicit LINEAR checkpoint must not be scored as the TD3 scenario."""
    from trading_rl.evaluation import PolicyLoader

    command = _command()
    config = SimpleNamespace(
        experiment_name="exp",
        tracking=SimpleNamespace(tracking_uri="sqlite:///x.db"),
        training=SimpleNamespace(algorithm="TD3"),
        env=SimpleNamespace(backend="tradingenv"),
    )
    monkeypatch.setattr(command, "_load_config", lambda p: config)
    monkeypatch.setattr(
        command, "_resolve_checkpoint", lambda c, p: tmp_path / "x_checkpoint.pt"
    )
    monkeypatch.setattr(
        PolicyLoader, "from_checkpoint", staticmethod(lambda *a, **k: None)
    )
    monkeypatch.setattr(
        PolicyLoader, "inspect", staticmethod(lambda p: {"algorithm": "linear"})
    )

    with pytest.raises(ValueError, match="trained with algorithm 'linear'"):
        command._run(EvaluateParams(output_dir=tmp_path / "out"))
    assert not (tmp_path / "out" / "results.json").exists()


def test_feature_state_mismatches_report_names_and_statistics() -> None:
    from trading_rl.data.loading import feature_pipeline_state_mismatches

    stored = {
        "feature_log_return": {"mean": 4.05e-4, "var": 4.85e-5, "count": 240},
        "feature_high": {"mean": 6.96e-3, "var": 1.60e-5, "count": 240},
        "__by_symbol__": {"X": {"feature_high": {"mean": 1.0}}},
    }
    assert feature_pipeline_state_mismatches(stored, dict(stored)) == []

    edited = {"feature_log_return": {"mean": 4.05e-4, "var": 9.0e-5, "count": 240}}
    problems = feature_pipeline_state_mismatches(stored, edited)

    assert any("feature_high" in p and "not now" in p for p in problems)
    assert any(p.startswith("feature_log_return.var") for p in problems)


def test_standard_split_refuses_refit_unlike_checkpoint_state(tmp_path) -> None:
    """#1844: evaluate must not silently refit features unlike training."""
    import torch

    from cli.commands.evaluate_command import _check_feature_state_matches_checkpoint

    ckpt = tmp_path / "run_checkpoint.pt"
    state = {"feature_high": {"mean": 6.96e-3, "var": 1.60e-5, "count": 240}}
    torch.save({"feature_pipeline_state": state}, ckpt)

    _check_feature_state_matches_checkpoint(state, ckpt)
    _check_feature_state_matches_checkpoint(None, None)  # RANDOM: no checkpoint
    with pytest.raises(ValueError, match="feature_high"):
        _check_feature_state_matches_checkpoint(None, ckpt)


def test_config_hash_tracks_scenario_settings_not_log_paths() -> None:
    """#1849: a fee edited in train.yaml must block merging earlier splits."""
    from cli.commands.evaluate_command import _evaluation_config_hash
    from trading_rl import ExperimentConfig

    base = ExperimentConfig()
    moved = ExperimentConfig()
    moved.logging.log_dir = "elsewhere/seed_3"
    moved.tracking.tracking_uri = "sqlite:///other.db"
    moved.seed = 3
    fees = ExperimentConfig()
    fees.env.trading_fees = base.env.trading_fees + 0.009

    assert _evaluation_config_hash(base) == _evaluation_config_hash(moved)
    assert _evaluation_config_hash(base) != _evaluation_config_hash(fees)


def test_merge_drops_split_evaluated_under_other_config_hash(tmp_path) -> None:
    from pathlib import Path

    from cli.commands.evaluate_command import _merge_earlier_splits
    from trading_rl.trainers.checkpointing import record_evaluated_checkpoint

    out = tmp_path / "results.json"
    out.write_text(json.dumps({"val": {"metrics": {"total_return": 0.1}}}))
    old = {"experiment_name": "e", "seed": 1, "config_hash": "fees_0.001"}
    record_evaluated_checkpoint(tmp_path, Path("/c.pt"), 10, identity=old)
    new = {"test": {"metrics": {"total_return": 0.2}}}

    kept = _merge_earlier_splits(out, new, Path("/c.pt"), 10, identity=old)
    other = {**old, "config_hash": "fees_0.01"}
    dropped = _merge_earlier_splits(out, new, Path("/c.pt"), 10, identity=other)

    assert set(kept) == {"val", "test"}
    assert set(dropped) == {"test"}


def test_merge_keeps_splits_when_checkpoint_spelled_relative_then_absolute(
    tmp_path, monkeypatch
) -> None:
    """#1842: one file named once relatively and once absolutely is one checkpoint."""
    from pathlib import Path

    from cli.commands.evaluate_command import _merge_earlier_splits
    from trading_rl.trainers.checkpointing import record_evaluated_checkpoint

    monkeypatch.chdir(tmp_path)
    relative = Path("runs/td3/opal_checkpoint.pt")
    relative.parent.mkdir(parents=True)
    relative.write_bytes(b"")
    out_dir = tmp_path / "ev"
    out_dir.mkdir()
    out = out_dir / "results.json"
    out.write_text(json.dumps({"test": {"metrics": {"total_return": 0.1}}}))
    record_evaluated_checkpoint(out_dir, relative, 300)
    new = {"val": {"metrics": {"total_return": 0.2}}}

    merged = _merge_earlier_splits(out, new, tmp_path / relative, 300)
    other = _merge_earlier_splits(out, new, tmp_path / "runs/td3/other.pt", 300)

    assert set(merged) == {"test", "val"}
    assert set(other) == {"val"}


def test_merge_drops_splits_of_an_overwritten_checkpoint(tmp_path) -> None:
    """#1880: a retrain rewrites the same checkpoint path at the same step count."""
    from cli.commands.evaluate_command import _merge_earlier_splits
    from trading_rl.trainers.checkpointing import record_evaluated_checkpoint

    ckpt = tmp_path / "exp_checkpoint_step_400.pt"
    ckpt.write_bytes(b"policy A")
    out_dir = tmp_path / "ev"
    out_dir.mkdir()
    out = out_dir / "results.json"
    out.write_text(json.dumps({"test": {"metrics": {"total_return": 0.1}}}))
    record_evaluated_checkpoint(out_dir, ckpt, 400)
    new = {"val": {"metrics": {"total_return": 0.2}}}

    assert set(_merge_earlier_splits(out, new, ckpt, 400)) == {"test", "val"}
    ckpt.write_bytes(b"policy B")
    assert set(_merge_earlier_splits(out, new, ckpt, 400)) == {"val"}


def test_named_run_is_selected_by_experiment_name_and_flagged_otherwise(
    monkeypatch, tmp_path
) -> None:
    """#1983: a train --name run shares the log_dir but was never auto-selected."""
    import os
    from pathlib import Path

    import torch

    old = tmp_path / "amber-nebula-juliet_checkpoint.pt"
    named = tmp_path / "lunar-beacon-papa_checkpoint.pt"
    for path, exp, mtime in ((old, "exp", 1_000), (named, "p1_named", 2_000)):
        torch.save({"mlflow_experiment_name": exp, "total_count": 400}, path)
        os.utime(path, (mtime, mtime))

    def load(*args, **kwargs):
        return SimpleNamespace(
            experiment_name="exp", logging=SimpleNamespace(log_dir=str(tmp_path))
        )

    command = _command()
    monkeypatch.setattr(command, "_load_experiment_config", load)

    params = EvaluateParams(config_file=Path("x"), checkpoint=None)
    chosen = command._resolve_checkpoint(command._load_config(params), params)
    assert chosen == old
    out = command.console.export_text()
    assert "p1_named" in out and "Warning" in out

    params = EvaluateParams(
        config_file=Path("x"), checkpoint=None, experiment_name="p1_named"
    )
    chosen = command._resolve_checkpoint(command._load_config(params), params)
    assert chosen == named
