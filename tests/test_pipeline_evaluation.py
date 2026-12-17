from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd

import trading_rl.pipeline.evaluation as evaluation_module
from logger import get_logger
from trading_rl.evaluation import EvaluationContext
from trading_rl.features import FeaturePipeline


class _NoRolloutEnv:
    def rollout(self, *, max_steps: int, policy):
        raise AssertionError(
            "statistical tests should reuse precomputed strategy returns"
        )


def test_statistical_tests_reuse_precomputed_strategy_returns(
    monkeypatch,
) -> None:
    captured: dict[str, np.ndarray] = {}
    split_ctx = EvaluationContext(
        split="test",
        df=pd.DataFrame({"close": [100.0, 101.0, 102.0]}),
        env=_NoRolloutEnv(),
        max_steps=2,
    )
    config = SimpleNamespace(
        env=SimpleNamespace(
            price_column="close", reward_type="log_return", backend="gym_anytrading"
        ),
        benchmarks=SimpleNamespace(is_random=False),
        data=SimpleNamespace(timeframe="1d"),
        statistical_testing=SimpleNamespace(
            log_to_research_artifacts=False,
            research_artifact_subdir="statistics",
        ),
    )
    expected_returns = np.array([0.01, -0.02])

    monkeypatch.setattr(
        evaluation_module.BenchmarkEngine,
        "build",
        staticmethod(
            lambda df, benchmarks_config, price_column, backend=None: (
                {"buy_hold": np.array([0.0, 0.0])},
                {},
            )
        ),
    )

    def fake_run_all_statistical_tests(**kwargs):
        captured["strategy_returns"] = kwargs["strategy_returns"]
        return {}

    monkeypatch.setattr(
        evaluation_module,
        "run_all_statistical_tests",
        fake_run_all_statistical_tests,
    )
    monkeypatch.setattr(
        evaluation_module.MLflowTrainingCallback,
        "log_statistical_tests",
        staticmethod(lambda *args, **kwargs: None),
    )

    evaluation_module.run_statistical_tests_for_split(
        trainer=SimpleNamespace(actor=object()),
        split_ctx=split_ctx,
        config=config,
        logger=logging.getLogger(__name__),
        strategy_simple_returns=expected_returns,
    )

    np.testing.assert_array_equal(captured["strategy_returns"], expected_returns)


def _per_symbol_config(val_path, validation_size=None):
    return SimpleNamespace(
        data=SimpleNamespace(
            val_data_paths=[str(val_path)],
            filter_lob_levels=None,
            filter_lob_keep_trades=False,
            max_rows_per_file=None,
            validation_size=validation_size,
        ),
        env=SimpleNamespace(mode="bar", backend="gym_trading_env"),
    )


def _run_per_symbol(
    monkeypatch, tmp_path, validation_size=None, suffix=".parquet"
) -> pd.DataFrame:
    sym_dir = tmp_path / "AAPL"
    sym_dir.mkdir()
    val_path = sym_dir / f"AAPL_2024-01-02{suffix}"
    df = pd.DataFrame({"close": np.arange(10, dtype=float)})
    if suffix == ".parquet":
        df.to_parquet(val_path)
    else:
        df.to_pickle(val_path)

    seen: dict[str, pd.DataFrame] = {}

    def fake_evaluate_split(*, split, split_df, **kwargs):
        seen[split] = split_df
        return None

    monkeypatch.setattr(evaluation_module, "evaluate_split", fake_evaluate_split)
    # A pipeline without features: these tests are about the row selection.
    monkeypatch.setattr(
        evaluation_module,
        "resolve_feature_pipeline",
        lambda config, logger: FeaturePipeline([]),
    )
    evaluation_module.evaluate_per_symbol(
        trainer=object(),
        config=_per_symbol_config(val_path, validation_size),
        feature_pipeline_state=None,
        algorithm="TD3",
        logs={},
        logger=logging.getLogger(__name__),
    )
    return seen["val__AAPL"]


def test_per_symbol_val_reads_pickle_files(monkeypatch, tmp_path) -> None:
    # Data preparation accepts .pkl val files; per-symbol eval must too (#1893).
    df = _run_per_symbol(monkeypatch, tmp_path, suffix=".pkl")
    assert df["close"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_per_symbol_val_scores_only_first_half(monkeypatch, tmp_path) -> None:
    # The second half of each val file is the test split (#961).
    df = _run_per_symbol(monkeypatch, tmp_path)
    assert df["close"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_per_symbol_val_honours_validation_size(monkeypatch, tmp_path) -> None:
    df = _run_per_symbol(monkeypatch, tmp_path, validation_size=3)
    assert df["close"].tolist() == [0.0, 1.0, 2.0]


def test_per_symbol_eval_applies_default_pipeline_without_feature_config(
    monkeypatch, tmp_path
) -> None:
    """#1891: without a feature file, per-day training observes the default
    pipeline's columns, so per-symbol eval must compute them too."""
    from trading_rl.data.loading import dump_pipeline_state, with_symbol_states
    from trading_rl.features import create_default_pipeline

    sym_dir = tmp_path / "AAPL"
    sym_dir.mkdir()
    val_path = sym_dir / "AAPL_2024-01-02.parquet"
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.normal(0, 0.1, 200))
    raw = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.05,
            "low": close - 0.05,
            "close": close,
            "volume": rng.integers(100, 1000, 200).astype(float),
        },
        index=pd.date_range("2024-01-02", periods=200, freq="min"),
    )
    raw.to_parquet(val_path)
    fitted = create_default_pipeline()
    fitted.fit(raw)
    state = with_symbol_states(
        dump_pipeline_state(fitted), {"AAPL": dump_pipeline_state(fitted)}
    )

    seen: dict[str, pd.DataFrame] = {}

    def fake_evaluate_split(*, split, split_df, **kwargs):
        seen[split] = split_df
        return None

    monkeypatch.setattr(evaluation_module, "evaluate_split", fake_evaluate_split)
    monkeypatch.setattr(
        evaluation_module, "resolve_feature_pipeline", lambda config, logger: None
    )
    evaluation_module.evaluate_per_symbol(
        trainer=object(),
        config=_per_symbol_config(val_path),
        feature_pipeline_state=state,
        algorithm="TD3",
        logs={},
        logger=logging.getLogger(__name__),
    )
    cols = {c for c in seen["val__AAPL"].columns if c.startswith("feature_")}
    assert cols == set(fitted.get_feature_names())


def test_enabled_metric_names_follows_default_metrics_config() -> None:
    # Default MetricsConfig leaves out CAGR/Calmar; training-time reports
    # must drop them like the evaluate CLI does (#986).
    from trading_rl.config import ExperimentConfig

    enabled = evaluation_module.enabled_metric_names(ExperimentConfig())
    assert enabled is not None
    assert "sharpe_ratio" in enabled
    assert "annualized_return_cagr" not in enabled
    assert "calmar_ratio" not in enabled
    assert evaluation_module.enabled_metric_names(SimpleNamespace()) is None


def test_statistical_tests_use_the_same_random_baseline_as_the_table(
    monkeypatch,
) -> None:
    """#1150: price-based random trials, no env rollouts."""
    from trading_rl.evaluation.statistical_benchmarks import (
        compute_random_returns_from_prices,
    )

    captured: dict = {}
    df = pd.DataFrame({"close": [100.0, 101.0, 102.0, 101.0]})
    split_ctx = EvaluationContext(split="test", df=df, env=_NoRolloutEnv(), max_steps=3)
    config = SimpleNamespace(
        env=SimpleNamespace(
            price_column="close",
            reward_type="log_return",
            backend="gym_anytrading",
            trading_fees=0.001,
        ),
        benchmarks=SimpleNamespace(is_random=True, n_random_trials=3, random_seed=5),
        data=SimpleNamespace(timeframe="1d"),
        statistical_testing=SimpleNamespace(
            log_to_research_artifacts=False, research_artifact_subdir="s"
        ),
    )
    monkeypatch.setattr(
        evaluation_module.BenchmarkEngine,
        "build",
        staticmethod(lambda *a, **k: ({}, {})),
    )
    monkeypatch.setattr(
        evaluation_module,
        "run_all_statistical_tests",
        lambda **kw: captured.update(kw) or {},
    )
    monkeypatch.setattr(
        evaluation_module.MLflowTrainingCallback,
        "log_statistical_tests",
        staticmethod(lambda *a, **k: None),
    )
    evaluation_module.run_statistical_tests_for_split(
        trainer=SimpleNamespace(actor=object()),
        split_ctx=split_ctx,
        config=config,
        logger=logging.getLogger(__name__),
        strategy_simple_returns=np.array([0.0, 0.0, 0.0]),
    )
    expected = compute_random_returns_from_prices(
        df["close"],
        3,
        n_trials=3,
        seed=5,
        trading_fees=0.001,
        positions=[-1.0, 1.0],  # gym_anytrading: fully short or long (#1485)
    )
    for got, want in zip(captured["random_baseline_trials"], expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_metrics_table_figure_skips_disabled_metrics(monkeypatch) -> None:
    """#1149: the PNG shows only the enabled metrics."""
    from trading_rl.evaluation.metrics import MetricReport
    from trading_rl.evaluation.plots import create_metrics_table_figure

    seen: list[list] = []
    monkeypatch.setattr(
        "trading_rl.evaluation.plots._render_table_on_ax",
        lambda ax, rows, size: seen.append(rows),
    )
    report = MetricReport(total_return=0.1, calmar_ratio=1.0)
    create_metrics_table_figure(report, enabled=frozenset({"total_return"}))
    create_metrics_table_figure(report)
    labels_enabled = {r[1] for r in seen[0]}
    labels_all = {r[1] for r in seen[1]}
    assert len(seen[0]) == 1
    assert len(labels_all) > len(labels_enabled)


def test_evaluate_split_skips_split_trimmed_to_no_steps_1345(monkeypatch) -> None:
    ctx = EvaluationContext(
        split="val",
        df=pd.DataFrame({"close": [100.0]}),
        env=None,
        max_steps=0,
    )
    monkeypatch.setattr(
        evaluation_module, "build_evaluation_context_for_split", lambda **_: ctx
    )
    result = evaluation_module.evaluate_split(
        split="val",
        split_df=pd.DataFrame({"close": np.arange(25.0)}),
        trainer=None,
        config=SimpleNamespace(),
        algorithm="PPO",
        logs={},
        logger=get_logger("t"),
    )
    assert result is None


def test_random_baseline_failure_keeps_other_statistical_tests(monkeypatch) -> None:
    """#1676: a failing random baseline must not drop the whole split's tests."""
    captured: dict = {}
    split_ctx = EvaluationContext(
        split="test",
        df=pd.DataFrame({"close": [100.0, 101.0, 102.0]}),
        env=_NoRolloutEnv(),
        max_steps=2,
    )
    config = SimpleNamespace(
        env=SimpleNamespace(
            price_column="close", reward_type="log_return", backend="gym_anytrading"
        ),
        benchmarks=SimpleNamespace(is_random=True, n_random_trials=3),
        data=SimpleNamespace(timeframe="1d"),
        statistical_testing=SimpleNamespace(
            log_to_research_artifacts=False, research_artifact_subdir="s"
        ),
    )
    monkeypatch.setattr(
        evaluation_module.BenchmarkEngine,
        "build",
        staticmethod(lambda *a, **k: ({"buy_hold": np.array([0.0, 0.0])}, {})),
    )

    def _fail(*args, **kwargs):
        raise ValueError("expected non-negative integer")

    monkeypatch.setattr(evaluation_module, "_random_baseline_trials", _fail)
    monkeypatch.setattr(
        evaluation_module,
        "run_all_statistical_tests",
        lambda **kw: captured.update(kw) or {},
    )
    monkeypatch.setattr(
        evaluation_module.MLflowTrainingCallback,
        "log_statistical_tests",
        staticmethod(lambda *a, **k: None),
    )
    evaluation_module.run_statistical_tests_for_split(
        trainer=SimpleNamespace(actor=object()),
        split_ctx=split_ctx,
        config=config,
        logger=get_logger(__name__),
        strategy_simple_returns=np.array([0.0, 0.0]),
    )
    assert "buy_hold" in captured["benchmarks"]
    assert captured["random_baseline_trials"] is None


def test_eval_window_follows_the_scored_steps_of_an_early_ended_rollout() -> None:
    # #1859: a bankrupt 2-step rollout was reported as covering all 100 bars.
    index = pd.date_range("2024-01-30 04:00", periods=150, freq="1h")
    split_ctx = EvaluationContext(
        split="val",
        df=pd.DataFrame({"close": np.linspace(100.0, 110.0, 150)}, index=index),
        env=None,
        max_steps=100,
    )
    scored = evaluation_module._scored_steps(split_ctx, np.array([-0.5]))
    assert scored == 1
    assert evaluation_module._eval_window(split_ctx, scored) == (
        index[0],
        pd.Timestamp("2024-01-30 05:00"),
    )
    # Never past the planned horizon.
    assert evaluation_module._scored_steps(split_ctx, np.zeros(500)) == 100
    assert evaluation_module._scored_steps(split_ctx, None) == 100


def test_statistical_tests_failed_flag_reset_on_success(tmp_path, monkeypatch) -> None:
    """#1942: a later successful segment must clear the failed flag."""
    import mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/m.db")
    mlflow.set_experiment("failed_flag")
    split_ctx = EvaluationContext(
        split="test",
        df=pd.DataFrame({"close": [100.0, 101.0, 102.0]}),
        env=_NoRolloutEnv(),
        max_steps=2,
    )
    config = SimpleNamespace(
        env=SimpleNamespace(
            price_column="close", reward_type="log_return", backend="gym_anytrading"
        ),
        benchmarks=SimpleNamespace(is_random=False),
        data=SimpleNamespace(timeframe="1d"),
        statistical_testing=SimpleNamespace(
            log_to_research_artifacts=False, research_artifact_subdir="s"
        ),
    )
    monkeypatch.setattr(
        evaluation_module.BenchmarkEngine,
        "build",
        staticmethod(lambda *a, **k: ({"buy_hold": np.array([0.0, 0.0])}, {})),
    )
    monkeypatch.setattr(
        evaluation_module.MLflowTrainingCallback,
        "log_statistical_tests",
        staticmethod(lambda *a, **k: None),
    )

    def _run() -> None:
        evaluation_module.run_statistical_tests_for_split(
            trainer=SimpleNamespace(actor=object()),
            split_ctx=split_ctx,
            config=config,
            logger=get_logger(__name__),
            strategy_simple_returns=np.array([0.0, 0.0]),
        )

    def _fail(**kwargs):
        raise ValueError("boom")

    with mlflow.start_run() as run:
        monkeypatch.setattr(evaluation_module, "run_all_statistical_tests", _fail)
        _run()
    with mlflow.start_run(run_id=run.info.run_id):
        monkeypatch.setattr(
            evaluation_module, "run_all_statistical_tests", lambda **kw: {}
        )
        _run()

    metrics = mlflow.MlflowClient().get_run(run.info.run_id).data.metrics
    assert metrics["test_statistical_tests_failed"] == 0
