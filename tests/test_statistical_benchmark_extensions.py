"""Tests for extended benchmark baselines in statistical testing."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from trading_rl.config import StatisticalTestingConfig
from trading_rl.constants import BenchmarkName
from trading_rl.evaluation import statistical_tests as statistical_tests_module
from trading_rl.evaluation.benchmark_table import build_bench_out
from trading_rl.evaluation.benchmarks import BenchmarkEngine, BenchmarkSpec
from trading_rl.evaluation.metrics import build_metric_report
from trading_rl.evaluation.statistical_benchmarks import (
    build_benchmark_comparison_table,
    compute_buy_and_hold_returns,
    compute_random_returns_from_prices,
    compute_short_and_hold_returns,
    compute_twap_positions,
    compute_twap_returns,
    compute_vwap_returns,
)
from trading_rl.evaluation.statistical_tests import run_all_statistical_tests


def _make_test_config() -> SimpleNamespace:
    return SimpleNamespace(
        # Statistical testing params
        enabled=True,
        tests=["t_test"],
        n_bootstrap_samples=100,
        n_permutations=100,
        confidence_level=0.95,
        # Benchmark params (new field names — no compare_to_ prefix)
        buy_and_hold=True,
        short_and_hold=True,
        twap=True,
        vwap=True,
        random=False,
        n_random_trials=5,
        random_seed=42,
    )


def test_short_and_hold_is_inverse_of_buy_and_hold() -> None:
    prices = pd.Series([100.0, 102.0, 101.0, 103.0])
    bh = compute_buy_and_hold_returns(prices, max_steps=4)
    sh = compute_short_and_hold_returns(prices, max_steps=4)
    assert np.allclose(sh, -bh)


def test_buy_and_hold_uses_max_steps_price_transitions() -> None:
    prices = pd.Series([100.0, 101.0, 102.0, 103.0])

    returns = compute_buy_and_hold_returns(prices, max_steps=3)

    assert len(returns) == 3
    assert np.isclose(np.prod(1.0 + returns), 1.03)


def test_buy_and_hold_on_float32_prices_matches_float64_ratio() -> None:
    """Streaming train splits are float32 frames; the benchmark must not round.

    Regression for #1835: ``pct_change`` on a float32 Series rounded every
    return to float32 (~1e-8 error), so an agent whose float64 return equals
    buy-and-hold's no longer tied with it in the paired tests.
    """
    rng = np.random.default_rng(0)
    prices32 = (300.0 + 0.01 * rng.integers(-3, 4, size=200).cumsum()).astype(
        np.float32
    )
    expected = prices32[1:].astype(np.float64) / prices32[:-1].astype(np.float64) - 1
    for fn in (compute_buy_and_hold_returns, compute_twap_returns):
        got = fn(pd.Series(prices32), max_steps=199)
        assert got.dtype == np.float64
    bh = compute_buy_and_hold_returns(pd.Series(prices32), max_steps=199)
    np.testing.assert_allclose(bh, expected, rtol=0, atol=1e-15)


def test_twap_returns_are_finite() -> None:
    prices = pd.Series(np.linspace(100.0, 110.0, 21))
    twap = compute_twap_returns(prices, max_steps=20)
    assert len(twap) == 20
    assert np.isfinite(twap).all()


def test_twap_regular_time_grid_matches_equal_row_weights() -> None:
    # A regular bar grid must give exactly the row-weighted schedule (#1675).
    rng = np.random.default_rng(0)
    values = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 1e-3, 31))
    idx = pd.date_range("2024-01-02 09:30", periods=31, freq="1s")
    timed = pd.Series(values, index=idx)
    plain = pd.Series(values)

    np.testing.assert_array_equal(
        compute_twap_returns(timed, 30), compute_twap_returns(plain, 30)
    )
    np.testing.assert_array_equal(
        compute_twap_positions(30, idx), compute_twap_positions(30)
    )


def test_twap_irregular_time_index_builds_exposure_with_elapsed_time() -> None:
    # Event-time rows cluster at the open: 30 events in the first second, then
    # 10 events spread over the following 99 seconds (#1675).
    start = pd.Timestamp("2024-01-02 09:30")
    busy = start + pd.to_timedelta(np.arange(30) / 30.0, unit="s")
    quiet = start + pd.to_timedelta(1.0 + np.arange(1, 11) * 9.9, unit="s")
    idx = pd.DatetimeIndex(np.concatenate([busy.values, quiet.values]))
    n = len(idx) - 1

    positions = compute_twap_positions(n, idx)
    elapsed = (idx[:n] - idx[0]) / (idx[-1] - idx[0])
    np.testing.assert_allclose(positions, np.asarray(elapsed, dtype=float))
    # Row weighting would already hold ~3/4 after the busy first second.
    assert positions[29] < 0.02

    # Flat during the busy second, +1% per step afterwards.
    prices = pd.Series(
        np.concatenate([np.full(30, 100.0), 100.0 * 1.01 ** np.arange(1, 11)]),
        index=idx,
    )
    twap = compute_twap_returns(prices, n)
    asset = prices.pct_change().iloc[1:].to_numpy()
    np.testing.assert_allclose(twap, positions * asset)

    spec = BenchmarkEngine.twap(prices)
    np.testing.assert_allclose(spec.compute_positions(n), positions)


def test_twap_closed_market_gaps_keep_equal_row_weights() -> None:
    # Session-hour and business-day bars are regular in trading time; an
    # overnight or weekend gap must not count as open-market time (#1761).
    session = []
    for day in pd.bdate_range("2024-03-04", periods=5):
        start = day + pd.Timedelta(hours=9, minutes=30)
        session += [start + pd.Timedelta(hours=h) for h in range(7)]
    session_idx = pd.DatetimeIndex(session)
    n = len(session_idx) - 1
    np.testing.assert_array_equal(
        compute_twap_positions(n, session_idx), compute_twap_positions(n)
    )

    daily_idx = pd.bdate_range("2024-01-01", periods=11)
    np.testing.assert_array_equal(
        compute_twap_positions(10, daily_idx), compute_twap_positions(10)
    )


def test_twap_event_time_gaps_still_weight_intraday_time_across_days() -> None:
    # Two event-time sessions: intra-day gaps still drive the schedule, and
    # the overnight gap counts as one typical intra-day gap.
    day1 = pd.DatetimeIndex(["2024-01-02 09:30:00", "2024-01-02 09:30:01"])
    day2 = pd.DatetimeIndex(
        ["2024-01-03 09:30:00", "2024-01-03 09:30:01", "2024-01-03 09:30:04"]
    )
    idx = day1.append(day2)

    positions = compute_twap_positions(4, idx)

    # Gaps 1 s, overnight -> median(1, 1, 3) = 1 s, 1 s, 3 s; total 6 s.
    np.testing.assert_allclose(positions, [0.0, 1 / 6, 2 / 6, 3 / 6])


def test_vwap_returns_use_volume_schedule() -> None:
    prices = pd.Series(np.linspace(100.0, 110.0, 11))
    volumes = pd.Series([1000, 900, 800, 700, 600, 500, 400, 300, 200, 100])
    vwap = compute_vwap_returns(prices, volumes, max_steps=10)
    twap = compute_twap_returns(prices, max_steps=10)
    assert len(vwap) == 10
    assert np.isfinite(vwap).all()
    assert not np.allclose(vwap, twap)


def test_vwap_returns_warns_and_degrades_to_twap_on_zero_volume() -> None:
    prices = pd.Series(np.linspace(100.0, 110.0, 11))
    volumes = pd.Series(np.zeros(10))

    from loguru import logger as loguru_logger

    messages: list[str] = []
    sink_id = loguru_logger.add(
        lambda msg: messages.append(msg.record["message"]), level="WARNING"
    )
    try:
        vwap = compute_vwap_returns(prices, volumes, max_steps=10)
    finally:
        loguru_logger.remove(sink_id)
    twap = compute_twap_returns(prices, max_steps=10)

    assert np.allclose(vwap, twap)
    assert any("zero" in m.lower() for m in messages)


def test_benchmark_metric_report_fills_direction_percentages() -> None:
    prices = pd.Series(np.linspace(100.0, 105.0, 8))
    volumes = pd.Series(np.arange(1.0, 9.0))
    config = SimpleNamespace(
        buy_and_hold=True,
        short_and_hold=False,
        twap=True,
        vwap=True,
    )

    benchmarks, _ = BenchmarkEngine.build(
        pd.DataFrame({"close": prices, "volume": volumes}),
        config,
        price_column="close",
    )
    metrics_by_name = {
        spec.name: build_metric_report(
            strategy_simple_returns=spec.compute_returns(7),
            benchmark_simple_returns=None,
            actions=spec.positions_for(spec.compute_returns(7)),
            periods_per_year=252,
        )
        for spec in benchmarks
    }

    assert metrics_by_name["buy_and_hold"]["pct_long"] == 1.0
    assert metrics_by_name["buy_and_hold"]["pct_short"] == 0.0
    # The schedules start flat: the first fill only earns from the next step.
    assert metrics_by_name["twap"]["pct_long"] == pytest.approx(6 / 7)
    assert metrics_by_name["twap"]["pct_short"] == 0.0
    assert metrics_by_name["vwap"]["pct_long"] == pytest.approx(6 / 7)
    assert metrics_by_name["vwap"]["pct_short"] == 0.0


def test_execution_benchmarks_report_their_own_schedule() -> None:
    """TWAP and VWAP build a position; they are not buy-and-hold (#846)."""
    prices = pd.Series(100.0 + np.sin(np.arange(12.0)))
    volumes = pd.Series([0.0, 9.0, 0.0, 1.0, *[0.0] * 8])
    data = pd.DataFrame({"close": prices, "volume": volumes})
    specs, _ = BenchmarkEngine.build(
        data,
        SimpleNamespace(buy_and_hold=True, short_and_hold=False, twap=True, vwap=True),
    )
    out = build_bench_out(np.full(11, 1e-4), specs, 11, periods_per_year=252)
    own = {name: entry["benchmark_metrics"] for name, entry in out.items()}

    # One entry from flat, |1 - 0| spread over 11 steps (#1460); it is still
    # a single trade, unlike the schedules that build up over time.
    assert own["buy_and_hold"]["turnover"] == pytest.approx(1 / 11)
    assert own["buy_and_hold"]["n_trades"] == 1
    # Positions climb 0 -> 10/11; the mean is now over all 11 steps, since the
    # step-0 entry from flat (a zero position here) is part of the path (#1460).
    assert own["twap"]["turnover"] == pytest.approx(10 / 121)
    assert own["vwap"]["n_trades"] == 2

    asset_returns = prices.pct_change().iloc[1:].to_numpy()
    for spec in specs:
        returns = spec.compute_returns(11)
        positions = spec.positions_for(returns)
        if positions is not None:
            np.testing.assert_allclose(positions * asset_returns, returns)


def test_constant_benchmark_holding_period_is_in_steps() -> None:
    prices = pd.Series(100.0 + np.sin(np.arange(50_001.0)))
    spec = BenchmarkEngine.buy_and_hold(prices)

    out = build_bench_out(
        np.zeros(50_000), [spec], 50_000, periods_per_year=252 * 23_400 * 40
    )
    own = out["buy_and_hold"]["benchmark_metrics"]

    assert own["n_bars"] < own["n_periods"]
    assert own["average_holding_period"] == own["n_periods"]


def test_benchmark_table_captures_initial_drawdown() -> None:
    table = build_benchmark_comparison_table(
        strategy_returns=np.array([-0.05, 0.10]),
        benchmark_returns={},
        periods_per_year=252,
    )

    assert np.isclose(table[0]["max_drawdown"], -0.05)


def test_run_all_statistical_tests_includes_extended_benchmark_table() -> None:
    prices = pd.Series(np.linspace(100.0, 105.0, 30))
    strategy_returns = np.full(30, 0.0002)
    market_data = pd.DataFrame(
        {
            "close": prices,
            "bid_sz_00": np.linspace(200.0, 400.0, 30),
            "ask_sz_00": np.linspace(250.0, 450.0, 30),
        }
    )
    config = _make_test_config()

    benchmarks, _ = BenchmarkEngine.build(market_data, config, price_column="close")
    results = run_all_statistical_tests(
        strategy_returns=strategy_returns,
        benchmarks=benchmarks,
        max_steps=30,
        config=config,
        periods_per_year=252,
    )

    baselines = {entry.get("baseline") for entry in results["baselines"]}
    assert "buy_and_hold" in baselines
    assert "twap" in baselines
    assert "vwap" in baselines

    table = results.get("benchmark_comparison_table", [])
    table_names = {row["strategy"] for row in table}
    assert "agent" in table_names
    assert "buy_and_hold" in table_names
    assert "twap" in table_names
    assert "vwap" in table_names


def test_statistical_tests_run_with_real_config_without_random_seed() -> None:
    prices = pd.Series(np.linspace(100.0, 105.0, 30))
    strategy_returns = np.full(29, 0.0002)
    market_data = pd.DataFrame({"close": prices})
    config = StatisticalTestingConfig(
        enabled=True,
        tests=["t_test"],
    )
    benchmarks, _ = BenchmarkEngine.build(
        market_data,
        SimpleNamespace(
            buy_and_hold=True, short_and_hold=False, twap=False, vwap=False
        ),
        price_column="close",
    )

    results = run_all_statistical_tests(
        strategy_returns=strategy_returns,
        benchmarks=benchmarks,
        max_steps=29,
        config=config,
        periods_per_year=252,
    )

    baseline = results["baselines"][0]
    assert "error" not in baseline["t_test"]
    assert "t_statistic" in baseline["t_test"]


def test_run_all_statistical_tests_returns_disabled_payload_without_status() -> None:
    status_messages: list[str] = []

    results = run_all_statistical_tests(
        strategy_returns=np.array([0.01, -0.02]),
        benchmarks=[],
        max_steps=2,
        config=SimpleNamespace(enabled=False),
        status_fn=status_messages.append,
    )

    assert results == {"enabled": False}
    assert status_messages == []


def test_run_all_statistical_tests_records_benchmark_compute_errors() -> None:
    def failing_returns(_max_steps: int) -> np.ndarray:
        raise RuntimeError("benchmark failed")

    results = run_all_statistical_tests(
        strategy_returns=np.array([0.01, 0.02]),
        benchmarks=[BenchmarkSpec("broken", failing_returns)],
        max_steps=2,
        config=_make_test_config(),
    )

    assert results["baselines"] == [{"baseline": "broken", "error": "benchmark failed"}]
    assert [row["strategy"] for row in results["benchmark_comparison_table"]] == [
        "agent"
    ]


def test_run_all_statistical_tests_truncates_uneven_random_baseline_trials(
    monkeypatch,
) -> None:
    captured: dict[str, np.ndarray] = {}

    def fake_run_statistical_tests(
        strategy_returns, baseline_returns, baseline_name, config
    ):
        captured["strategy"] = strategy_returns
        captured["baseline"] = baseline_returns
        return {"baseline": baseline_name}

    monkeypatch.setattr(
        statistical_tests_module,
        "run_statistical_tests",
        fake_run_statistical_tests,
    )
    trials = [
        np.array([0.01, 0.03, 0.99]),
        np.array([0.05, 0.07]),
    ]

    results = run_all_statistical_tests(
        strategy_returns=np.array([0.02, 0.04, 0.06]),
        benchmarks=[],
        max_steps=3,
        config=_make_test_config(),
        random_baseline_trials=trials,
    )

    assert results["baselines"][0]["baseline"] == BenchmarkName.RANDOM_ACTIONS
    # The significance test sees the flat concatenation of all (truncated)
    # trials, not a pointwise mean across trials -- averaging first would
    # collapse the baseline's true variance (issue #474).
    assert captured["baseline"] == pytest.approx(np.array([0.01, 0.03, 0.05, 0.07]))
    assert captured["strategy"] == pytest.approx(np.array([0.02, 0.04]))
    table = {row["strategy"]: row for row in results["benchmark_comparison_table"]}
    assert set(table) == {"agent", BenchmarkName.RANDOM_ACTIONS}


def test_random_baseline_trials_cut_to_early_terminated_agent_horizon(
    monkeypatch,
) -> None:
    """Trials are cut to the agent's horizon, not just the shortest trial (#1483)."""
    captured: dict[str, np.ndarray] = {}

    def fake_run_statistical_tests(
        strategy_returns, baseline_returns, baseline_name, config
    ):
        captured["strategy"] = strategy_returns
        captured["baseline"] = baseline_returns
        return {"baseline": baseline_name}

    monkeypatch.setattr(
        statistical_tests_module, "run_statistical_tests", fake_run_statistical_tests
    )
    trials = [np.arange(5, dtype=float), np.arange(5, dtype=float) + 10]
    run_all_statistical_tests(
        strategy_returns=np.array([0.1, 0.2]),
        benchmarks=[],
        max_steps=5,
        config=_make_test_config(),
        random_baseline_trials=trials,
    )
    assert captured["strategy"] == pytest.approx(np.array([0.1, 0.2]))
    assert captured["baseline"] == pytest.approx(np.array([0.0, 1.0, 10.0, 11.0]))


def test_random_baseline_uses_executable_positions() -> None:
    """Random row draws from the env's position set, not U[-1, 1] (#1485)."""
    from types import SimpleNamespace

    from trading_rl.evaluation.statistical_benchmarks import random_policy_positions

    prices = pd.Series(100.0 + np.arange(201, dtype=float))
    trials = compute_random_returns_from_prices(
        prices, 200, n_trials=2, seed=0, positions=[-1.0, 1.0]
    )
    rets = (prices.values[1:] - prices.values[:-1]) / prices.values[:-1]
    for t in trials:
        assert np.allclose(np.abs(t), np.abs(rets), rtol=1e-4)

    assert random_policy_positions(
        SimpleNamespace(backend="gym_anytrading.stocks")
    ) == (
        [-1.0, 1.0],
        None,
    )
    assert random_policy_positions(SimpleNamespace(backend="tradingenv")) == (
        None,
        None,
    )
    pos, probs = random_policy_positions(
        SimpleNamespace(
            backend="gym_trading_env.continuous",
            positions=[-1, 1],
            continuous_action_thresholds=[0.0],
        )
    )
    assert pos == [-1, 1] and probs == pytest.approx([0.5, 0.5])


def test_random_price_baseline_charges_trading_fees() -> None:
    """The table's random row must pay the fees the agent pays (issue #988)."""
    prices = pd.Series(np.linspace(100.0, 110.0, 51))
    free = compute_random_returns_from_prices(prices, 50, n_trials=3, seed=0)
    paid = compute_random_returns_from_prices(
        prices, 50, n_trials=3, seed=0, trading_fees=0.001
    )
    for f, p in zip(free, paid, strict=True):
        assert np.all(p <= f + 1e-9)
        assert (f - p).sum() > 0.001  # turnover of a uniform policy is ~0.67/step


def test_random_price_baseline_holds_positions_under_action_throttle() -> None:
    """Under action_every_n_steps the random row may only re-draw every n steps (#1643)."""
    prices = pd.Series(np.linspace(100.0, 110.0, 41))
    every_n = 10
    free = compute_random_returns_from_prices(prices, 40, n_trials=2, seed=0)
    held = compute_random_returns_from_prices(
        prices, 40, n_trials=2, seed=0, every_n=every_n
    )
    price_arr = prices.to_numpy()
    price_returns = np.diff(price_arr) / price_arr[:-1]
    for trial in held:
        pos = trial / price_returns
        for start in range(0, len(pos), every_n):
            block = pos[start : start + every_n]
            np.testing.assert_allclose(block, block[0], rtol=1e-5)
    # Fees on held steps vanish, so the throttled row pays far less turnover.
    paid_free = compute_random_returns_from_prices(
        prices, 40, n_trials=2, seed=0, trading_fees=0.01
    )
    paid_held = compute_random_returns_from_prices(
        prices, 40, n_trials=2, seed=0, trading_fees=0.01, every_n=every_n
    )
    cost_free = sum((f - p).sum() for f, p in zip(free, paid_free, strict=True))
    cost_held = sum((f - p).sum() for f, p in zip(held, paid_held, strict=True))
    assert cost_held < cost_free / 3


def test_random_price_baseline_uses_broker_timing_on_request() -> None:
    """Broker trials hold the agent's n - 1 moves; fees stay on their step (#1646)."""
    prices = pd.Series(np.linspace(100.0, 110.0, 31))
    plain = compute_random_returns_from_prices(
        prices, 30, n_trials=2, seed=1, trading_fees=0.001
    )
    broker = compute_random_returns_from_prices(
        prices, 30, n_trials=2, seed=1, trading_fees=0.001, broker_returns=True
    )
    free = compute_random_returns_from_prices(prices, 30, n_trials=2, seed=1)
    for p, b, f in zip(plain, broker, free, strict=True):
        fees = f - p
        gross = f.astype(float)
        np.testing.assert_allclose(b, np.r_[0.0, gross[:-1]] - fees, atol=1e-6)


def test_random_price_baseline_starts_flat_on_request() -> None:
    """Flat-start trials earn no move at step 0 but keep the entry fee (#1646)."""
    prices = pd.Series(np.linspace(100.0, 110.0, 31))
    plain = compute_random_returns_from_prices(
        prices, 30, n_trials=2, seed=1, trading_fees=0.001
    )
    flat = compute_random_returns_from_prices(
        prices, 30, n_trials=2, seed=1, trading_fees=0.001, flat_start=True
    )
    free = compute_random_returns_from_prices(prices, 30, n_trials=2, seed=1)
    for p, f, g in zip(plain, flat, free, strict=True):
        fees = g.astype(float) - p
        np.testing.assert_allclose(f[0], -fees[0], atol=1e-6)
        np.testing.assert_allclose(f[1:], p[1:], atol=1e-6)


def test_vwap_volume_prefers_per_bar_trade_volume_over_last_trade_size() -> None:
    """Downsampled bars keep the last trade's size; weight by trade_volume (#1486)."""
    from trading_rl.evaluation.statistical_benchmarks import (
        resolve_vwap_volume_series,
    )

    bars = pd.DataFrame(
        {"action": ["T", "T"], "size": [300.0, 5.0], "trade_volume": [600.0, 5.0]}
    )
    vol, source = resolve_vwap_volume_series(bars)
    assert source == "trade_volume"
    assert vol.tolist() == [600.0, 5.0]

    raw = bars.drop(columns="trade_volume")
    vol, source = resolve_vwap_volume_series(raw)
    assert vol.tolist() == [300.0, 5.0]


def test_vwap_volume_skips_per_event_volume_of_mbp10_rows() -> None:
    """MBP-10 'volume' counts add/cancel events; never use it as traded (#1375)."""
    from trading_rl.evaluation.statistical_benchmarks import (
        resolve_vwap_volume_series,
    )

    rows = pd.DataFrame(
        {
            "bid_px_00": [99.0, 99.0],
            "size": [500.0, 7.0],
            "volume": [500.0, 7.0],
            "bid_sz_00": [10.0, 20.0],
            "ask_sz_00": [5.0, 5.0],
        }
    )
    vol, source = resolve_vwap_volume_series(rows)
    assert source is not None and "proxy" in source
    assert vol.tolist() == [15.0, 25.0]

    vol, source = resolve_vwap_volume_series(
        rows.drop(columns=["bid_sz_00", "ask_sz_00"])
    )
    assert vol is None and source is None

    # Bar data without book columns still uses its aggregated volume.
    vol, source = resolve_vwap_volume_series(pd.DataFrame({"volume": [1.0, 2.0]}))
    assert source == "volume"


def test_twap_overnight_gap_found_in_exchange_time_not_utc_date() -> None:
    # Extended-hours bars (04:00-20:00 ET) stored in UTC: in winter the last
    # bar of each session is stamped 00:00 UTC of the next date, so the UTC
    # date put the overnight gap inside one day (#1824).
    for days in (
        ["2024-01-09", "2024-01-10", "2024-01-11"],
        ["2024-07-09", "2024-07-10", "2024-07-11"],
    ):
        bars = []
        for d in days:
            start = pd.Timestamp(f"{d} 04:00", tz="America/New_York")
            bars += list(pd.date_range(start, periods=16, freq="1h"))
        idx = pd.DatetimeIndex(bars).tz_convert("UTC")
        n = len(idx) - 1
        np.testing.assert_array_equal(
            compute_twap_positions(n, idx), compute_twap_positions(n)
        )
        np.testing.assert_array_equal(
            compute_twap_positions(n, idx.tz_localize(None)),
            compute_twap_positions(n),
        )


def test_random_trials_stop_at_ruin_with_large_fees():
    # #1856: fees >= 0.5 gave steps below -100% and equity compounding past zero.
    prices = pd.Series(50000 * (1 + 0.001 * np.sin(np.arange(101) / 5)))
    trials = compute_random_returns_from_prices(
        prices, 100, n_trials=3, seed=0, trading_fees=0.9, broker_returns=True
    )
    for trial in trials:
        assert trial.min() >= -1.0
        equity = np.cumprod(1.0 + trial.astype(float))
        assert equity.min() >= 0.0
        ruined = np.flatnonzero(trial <= -1.0)
        if ruined.size:
            assert np.all(trial[ruined[0] + 1 :] == 0.0)
