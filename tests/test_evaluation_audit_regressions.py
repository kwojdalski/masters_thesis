"""Regressions found by the December 2026 audit of the evaluation code."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from tensordict import TensorDict

from cli.commands.evaluate_command import EvaluateCommand
from trading_rl.config import ExperimentConfig, StatisticalTestingConfig
from trading_rl.constants import BenchmarkName
from trading_rl.data.cache import (
    _config_cache_signature,
    prepared_splits_match_config,
)
from trading_rl.envs.builder import AlgorithmicEnvironmentBuilder, EnvBuildParams
from trading_rl.evaluation.benchmark_table import build_bench_out
from trading_rl.evaluation.benchmarks import BenchmarkEngine
from trading_rl.evaluation.metrics import build_metric_report
from trading_rl.evaluation.plots import build_rollout_plot_data
from trading_rl.evaluation.returns import extract_tradingenv_return_series
from trading_rl.evaluation.statistical_test_registry import run_statistical_tests


def test_allocation_mean_covers_steps_not_plotted_points() -> None:
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1, 1, 2_000).astype(np.float32)
    rollout = TensorDict(
        {
            "action": torch.from_numpy(actions)[:, None],
            "next": {"reward": torch.zeros(2_000, 1)},
        },
        batch_size=[2_000],
    )

    data = build_rollout_plot_data(
        [rollout],
        2_000,
        is_portfolio=True,
        max_plot_points=100,
        allocation_ma_window=50,
    )

    ma = data["actions_ma"]
    expected = pd.Series(actions).rolling(50, min_periods=1).mean()
    assert data["stride"] == 20
    np.testing.assert_allclose(ma["MA"], expected.iloc[ma["Steps"]], atol=1e-6)


def test_evaluate_picks_the_most_trained_checkpoint(tmp_path: Path) -> None:
    final = tmp_path / "amber-fox_checkpoint.pt"
    # Final checkpoints are named after the run; the experiment is inside.
    torch.save({"total_count": 3_000_000, "mlflow_experiment_name": "run"}, final)
    early = tmp_path / "run_checkpoint_step_100000.pt"
    torch.save({"total_count": 100_000}, early)
    os.utime(final, (1_000, 1_000))  # the early file is the newest one
    command = EvaluateCommand(SimpleNamespace(print=lambda *a, **k: None))
    config = SimpleNamespace(
        logging=SimpleNamespace(log_dir=str(tmp_path)), experiment_name="run"
    )

    chosen = command._resolve_checkpoint(
        config, SimpleNamespace(checkpoint=None, config_overrides=None)
    )

    assert chosen == final


def test_prepared_splits_of_another_filter_are_not_reused(tmp_path: Path) -> None:
    config = ExperimentConfig()
    metadata = {
        "config_signature": json.loads(json.dumps(_config_cache_signature(config)))
    }
    (tmp_path / "_prepared_cache_metadata.json").write_text(json.dumps(metadata))

    assert prepared_splits_match_config(config, tmp_path)
    config.data.validation_size = 123  # sizes are sliced by the caller
    assert prepared_splits_match_config(config, tmp_path)
    config.data.filter_lob_keep_trades = True
    assert not prepared_splits_match_config(config, tmp_path)


def test_random_row_averages_metrics_not_return_paths() -> None:
    rng = np.random.default_rng(0)
    trials = [rng.normal(0, 0.01, 500) for _ in range(20)]

    out = build_bench_out(np.zeros(500), [], 500, 252, random_trials=trials)

    row = out[BenchmarkName.RANDOM_ACTIONS]["benchmark_metrics"]
    assert row["annualized_volatility"] == pytest.approx(0.01 * np.sqrt(252), rel=0.05)


def test_always_long_agent_has_unit_beta_against_buy_and_hold() -> None:
    config = ExperimentConfig()
    config.training.algorithm = "TD3"
    config.env.backend = "tradingenv"
    config.env.price_column = "close"
    config.env.feature_columns = ["feature_x"]
    rng = np.random.default_rng(1)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    df = pd.DataFrame(
        {"close": prices, "feature_x": 0.0},
        index=pd.date_range("2020-01-01", periods=300, freq="D"),
    )
    env = AlgorithmicEnvironmentBuilder().create(
        df, EnvBuildParams.from_config(config), use_memmap=False
    )
    n = 250
    env.rollout(n, lambda td: td.set("action", torch.ones(1)))
    returns = extract_tradingenv_return_series(env, n).to_simple().values

    out = build_bench_out(
        returns,
        [BenchmarkEngine.buy_and_hold(df["close"])],
        n,
        252,
        broker_returns=True,
    )

    relative = out["buy_and_hold"]["relative_metrics"]
    assert relative["beta"] == pytest.approx(1.0, abs=1e-3)
    assert relative["tracking_error"] == pytest.approx(0.0, abs=1e-3)


def test_always_long_broker_agent_matches_buy_and_hold_rows() -> None:
    """An agent identical to buy-and-hold must not trail its row (#1646)."""
    from trading_rl.evaluation.statistical_tests import run_all_statistical_tests

    rng = np.random.default_rng(4)
    prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 80))))
    spec = BenchmarkEngine.buy_and_hold(prices)
    n = 60
    b = spec.compute_returns(n)
    # Broker timing: return 0 is the (fee-free) entry, return t holds move t-1.
    agent = np.r_[0.0, np.asarray(b[: n - 1], dtype=float)]

    bench = build_bench_out(agent, [spec], n, 252, broker_returns=True)
    own = bench["buy_and_hold"]["benchmark_metrics"]
    agent_report = build_metric_report(agent, None, np.ones(n), periods_per_year=252)
    assert own["total_return"] == pytest.approx(agent_report.total_return)
    assert own["max_drawdown"] == pytest.approx(agent_report.max_drawdown)
    assert own["sharpe_ratio"] == pytest.approx(agent_report.sharpe_ratio)
    assert own["pct_long"] == 1.0

    out = run_all_statistical_tests(
        agent,
        [spec],
        n,
        StatisticalTestingConfig(
            enabled=True, tests=["t_test"], n_bootstrap_samples=50, n_permutations=50
        ),
        broker_returns=True,
    )
    agent_row, bh_row = out["benchmark_comparison_table"]
    for key in ("total_return", "sharpe_ratio", "sortino_ratio", "max_drawdown"):
        assert bh_row[key] == pytest.approx(agent_row[key])


def test_always_long_flat_start_agent_matches_buy_and_hold_rows() -> None:
    """gym_anytrading starts flat: its benchmarks skip move 0 too (#1646)."""
    from trading_rl.evaluation.statistical_tests import run_all_statistical_tests

    rng = np.random.default_rng(5)
    prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 80))))
    spec = BenchmarkEngine.buy_and_hold(prices)
    n = 60
    b = np.asarray(spec.compute_returns(n)[:n], dtype=float)
    # AnyTradingLogReturnWrapper: step 0 is flat, return t holds move t after it.
    agent = np.r_[0.0, b[1:]]

    bench = build_bench_out(agent, [spec], n, 252, flat_start=True)
    own = bench["buy_and_hold"]["benchmark_metrics"]
    agent_report = build_metric_report(agent, None, np.ones(n), periods_per_year=252)
    assert own["total_return"] == pytest.approx(agent_report.total_return)
    assert own["max_drawdown"] == pytest.approx(agent_report.max_drawdown)
    assert own["sharpe_ratio"] == pytest.approx(agent_report.sharpe_ratio)

    out = run_all_statistical_tests(
        agent,
        [spec],
        n,
        StatisticalTestingConfig(
            enabled=True, tests=["t_test"], n_bootstrap_samples=50, n_permutations=50
        ),
        flat_start=True,
    )
    agent_row, bh_row = out["benchmark_comparison_table"]
    for key in ("total_return", "sharpe_ratio", "sortino_ratio", "max_drawdown"):
        assert bh_row[key] == pytest.approx(agent_row[key])


def test_resampling_tests_reproduce() -> None:
    rng = np.random.default_rng(0)
    strategy, baseline = rng.normal(0.01, 1, 200), rng.normal(0, 1, 200)
    config = StatisticalTestingConfig(
        tests=["sharpe_bootstrap", "permutation_test"],
        n_bootstrap_samples=200,
        n_permutations=200,
    )

    first, second = (
        run_statistical_tests(strategy, baseline, "b", config) for _ in range(2)
    )

    assert repr(first) == repr(second)


def test_round_off_only_losses_leave_sortino_and_calmar_undefined() -> None:
    returns = np.full(300, 0.001)
    returns[::7] = -2e-16

    report = build_metric_report(returns, None, None, periods_per_year=252)

    assert report.max_drawdown == 0.0
    assert report.downside_bars == 0
    assert np.isnan(report.sortino_ratio)


@pytest.mark.parametrize(
    "bad",
    [
        {"env": {"trading_fees": -0.01}},
        {"training": {"algorithm": "TD3", "tau": 7.0}},
        {"training": {"actor_lr": -1.0}},
        {"benchmarks": {"n_random_trails": 99}},
        {"metrcs": {"enabled": []}},
    ],
)
def test_invalid_values_and_misspelt_keys_are_rejected_on_load(bad: dict) -> None:
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict(bad)


def test_every_shipped_scenario_passes_validation() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "configs" / "scenarios"
    for path in sorted(root.rglob("train.yaml")):
        for command in ("train", "evaluate"):
            ExperimentConfig.load(path.parent, command=command)


def test_portfolio_weight_rows_plot_net_exposure_not_argmax() -> None:
    """Issue #906."""
    weights = torch.tensor(
        [[0.1, 0.7, 0.2], [0.5, 0.2, 0.3], [0.0, 0.0, 1.0], [0.3, -0.3, 0.4]]
    )
    rollout = TensorDict(
        {"action": weights, "next": {"reward": torch.zeros(4, 1)}}, batch_size=[4]
    )
    data = build_rollout_plot_data([rollout], 4, is_portfolio=True)
    np.testing.assert_allclose(
        data["actions"]["Actions"], [1.0, 1.0, 1.0, 0.4], atol=1e-6
    )


def test_plot_stride_never_exceeds_the_point_cap() -> None:
    """Issue #934: 75k points with a 50k cap must not plot 75k."""
    rollout = TensorDict(
        {"action": torch.zeros(75_000, 1), "next": {"reward": torch.zeros(75_000, 1)}},
        batch_size=[75_000],
    )
    data = build_rollout_plot_data([rollout], 75_000, max_plot_points=50_000)
    assert data["stride"] == 2
    assert len(data["rewards"]) <= 50_000


def test_progression_total_return_is_simple_not_log() -> None:
    """Issue #949: +10% must plot as 0.10, not ln(1.1)."""
    from trading_rl.evaluation.plots import create_train_val_progression_plot
    from trading_rl.evaluation.returns import ReturnKind, ReturnSeries

    r = ReturnSeries(np.array([0.05, 0.1 / 1.05 - 0.05 / 1.05]), ReturnKind.SIMPLE)
    plot = create_train_val_progression_plot([(1, r), (2, r)], [], 1.0)
    np.testing.assert_allclose(plot.data["Value"], [0.1, 0.1], atol=1e-9)


def test_stat_test_table_uses_the_broker_aligned_benchmark() -> None:
    """The table row covers the agent's price moves, not one more (#1210, #1646)."""
    from trading_rl.evaluation.statistical_tests import run_all_statistical_tests

    rng = np.random.default_rng(3)
    prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 60))))
    spec = BenchmarkEngine.buy_and_hold(prices)
    n = 50
    own = spec.compute_returns(n)
    out = run_all_statistical_tests(
        rng.normal(0, 0.01, n),
        [spec],
        n,
        StatisticalTestingConfig(
            enabled=True,
            tests=["t_test"],
            n_bootstrap_samples=50,
            n_permutations=50,
        ),
        broker_returns=True,
    )
    row = next(r for r in out["benchmark_comparison_table"] if r["strategy"] != "agent")
    # The broker books move t at step t + 1, so n steps hold moves 0..n-2.
    assert row["total_return"] == pytest.approx(float(np.prod(1 + own[: n - 1]) - 1))
