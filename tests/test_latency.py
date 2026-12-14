"""Unit tests for trading_rl.envs.latency.

No test file previously referenced LatencyModel, FixedLatency,
LogNormalTimedLatency, or _us_to_ticks anywhere in the suite, despite
this module directly controlling execution-realism timing in every
streaming-env experiment with latency configured. A regression here
(an off-by-one in the searchsorted bound, a wrong clamp, a broken
priority order in make_latency_model) would silently change fill
timing with nothing to catch it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_rl.envs.latency import (
    ActionThrottle,
    FixedLatency,
    FixedTimedLatency,
    LogNormalLatency,
    LogNormalTimedLatency,
    PoissonLatency,
    UniformLatency,
    ZeroLatency,
    _us_to_ticks,
    make_latency_model,
    resolve_total_latency_ticks,
    split_for_latency,
)


class _FakeRng:
    """Deterministic stand-in for np.random.Generator, returning a fixed
    value regardless of the distribution parameters passed in -- isolates
    the floor/clamp logic in each model from actual sampling variance."""

    def __init__(self, value: float) -> None:
        self.value = value
        self.calls: list[tuple] = []

    def lognormal(self, mean, sigma):
        self.calls.append(("lognormal", mean, sigma))
        return self.value

    def poisson(self, lam):
        self.calls.append(("poisson", lam))
        return self.value

    def integers(self, low, high):
        self.calls.append(("integers", low, high))
        return self.value


def _timestamps_from_offsets_us(offsets_us: list[float]) -> pd.DatetimeIndex:
    base = pd.Timestamp("2024-01-01 09:30:00")
    return pd.DatetimeIndex([base + pd.Timedelta(microseconds=o) for o in offsets_us])


# ---------------------------------------------------------------------------
# ZeroLatency / FixedLatency
# ---------------------------------------------------------------------------


def test_zero_latency_always_returns_zero() -> None:
    rng = np.random.default_rng(0)
    model = ZeroLatency()
    assert all(model.sample(rng) == 0 for _ in range(5))


def test_fixed_latency_returns_constant_ticks() -> None:
    rng = np.random.default_rng(0)
    model = FixedLatency(7)
    assert all(model.sample(rng) == 7 for _ in range(5))


def test_fixed_latency_rejects_negative_ticks() -> None:
    with pytest.raises(ValueError, match="ticks must be >= 0"):
        FixedLatency(-1)


def test_fixed_latency_allows_zero_ticks() -> None:
    assert FixedLatency(0).ticks == 0


# ---------------------------------------------------------------------------
# LatencyModel.resolve() default delegates to sample() and ignores timestamps
# ---------------------------------------------------------------------------


def test_resolve_default_delegates_to_sample_and_ignores_timestamps() -> None:
    rng = np.random.default_rng(0)
    model = FixedLatency(3)
    timestamps = _timestamps_from_offsets_us([0, 10, 20])

    assert model.resolve(rng, timestamps) == 3
    # tick-based resolve must not depend on the timestamps content at all
    other_timestamps = _timestamps_from_offsets_us([0, 100_000])
    assert model.resolve(rng, other_timestamps) == 3


def test_base_sample_raises_not_implemented() -> None:
    from trading_rl.envs.latency import LatencyModel

    with pytest.raises(NotImplementedError):
        LatencyModel().sample(np.random.default_rng(0))


# ---------------------------------------------------------------------------
# LogNormalLatency
# ---------------------------------------------------------------------------


def test_lognormal_latency_floors_to_min_ticks_when_sample_is_low() -> None:
    fake_rng = _FakeRng(value=0.2)  # rounds to 0, below min_ticks
    model = LogNormalLatency(mu=0.0, sigma=1.0, min_ticks=3)

    assert model.sample(fake_rng) == 3
    assert fake_rng.calls == [("lognormal", 0.0, 1.0)]


def test_lognormal_latency_uses_rounded_sample_when_above_floor() -> None:
    fake_rng = _FakeRng(value=8.6)
    model = LogNormalLatency(mu=0.0, sigma=1.0, min_ticks=1)

    assert model.sample(fake_rng) == 9  # round(8.6) == 9


def test_lognormal_latency_real_rng_never_below_min_ticks() -> None:
    rng = np.random.default_rng(0)
    model = LogNormalLatency(mu=0.0, sigma=2.0, min_ticks=5)

    samples = [model.sample(rng) for _ in range(200)]
    assert all(s >= 5 for s in samples)
    assert all(isinstance(s, int) for s in samples)


# ---------------------------------------------------------------------------
# PoissonLatency
# ---------------------------------------------------------------------------


def test_poisson_latency_floors_to_min_ticks_when_sample_is_low() -> None:
    fake_rng = _FakeRng(value=1)
    model = PoissonLatency(lam=3.0, min_ticks=4)

    assert model.sample(fake_rng) == 4
    assert fake_rng.calls == [("poisson", 3.0)]


def test_poisson_latency_uses_sample_when_above_floor() -> None:
    fake_rng = _FakeRng(value=10)
    model = PoissonLatency(lam=3.0, min_ticks=0)

    assert model.sample(fake_rng) == 10


def test_poisson_latency_real_rng_never_below_min_ticks() -> None:
    rng = np.random.default_rng(0)
    model = PoissonLatency(lam=1.0, min_ticks=2)

    samples = [model.sample(rng) for _ in range(200)]
    assert all(s >= 2 for s in samples)


# ---------------------------------------------------------------------------
# UniformLatency
# ---------------------------------------------------------------------------


def test_uniform_latency_rejects_low_greater_than_high() -> None:
    with pytest.raises(ValueError, match=r"low .* must be <= high"):
        UniformLatency(low=5, high=2)


def test_uniform_latency_allows_low_equal_high() -> None:
    assert UniformLatency(low=3, high=3).high == 3


def test_uniform_latency_real_rng_stays_within_inclusive_bounds() -> None:
    rng = np.random.default_rng(0)
    model = UniformLatency(low=2, high=5)

    samples = [model.sample(rng) for _ in range(500)]
    assert all(2 <= s <= 5 for s in samples)
    # both endpoints should be reachable over enough draws (np.integers'
    # upper bound is exclusive -- a common off-by-one is to forget the +1)
    assert min(samples) == 2
    assert max(samples) == 5


def test_uniform_latency_high_endpoint_is_inclusive_not_exclusive() -> None:
    """Regression guard for the classic off-by-one: rng.integers(low, high)
    excludes `high`, so the implementation must pass high + 1."""
    fake_rng = _FakeRng(value=99)  # stand-in return value, irrelevant here
    model = UniformLatency(low=1, high=10)

    model.sample(fake_rng)

    assert fake_rng.calls == [("integers", 1, 11)]


# ---------------------------------------------------------------------------
# _us_to_ticks
# ---------------------------------------------------------------------------


def test_us_to_ticks_requires_datetime_index() -> None:
    with pytest.raises(TypeError, match="requires a DatetimeIndex"):
        _us_to_ticks(100.0, pd.RangeIndex(5))


def test_us_to_ticks_rejects_non_monotonic_index() -> None:
    """A concatenated multi-symbol frame must raise, not silently mis-resolve.

    np.searchsorted assumes sorted input and returns a meaningless index
    otherwise. Concatenating two symbols restarts the clock at the boundary,
    which resolved a 1000 us delay to a 2020-row shift instead of 20.
    """
    session = pd.date_range("2026-03-02 14:30:00", periods=2000, freq="50us")
    concatenated = pd.DatetimeIndex(session.append(session))

    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        _us_to_ticks(1000.0, concatenated)


def test_us_to_ticks_allows_duplicate_timestamps_and_session_gaps() -> None:
    """The guard rejects inversions only; ties and forward jumps stay legal.

    Repeated timestamps (diff == 0) are ordinary in LOB data, and an overnight
    gap is a large forward jump. Neither breaks searchsorted, so neither may
    trip the monotonicity check.
    """
    session = pd.date_range("2026-03-02 14:30:00", periods=100, freq="50us")

    # Duplicated timestamps make the probe offsets split evenly between 40 and
    # 41 -- landing on the first or second of a pair differs by one row -- so
    # the median is exactly 40.5 and the rounding rule decides. 41 is the
    # rounded value; truncation would report 40.
    with_ties = pd.DatetimeIndex(session.repeat(2))
    assert _us_to_ticks(1000.0, with_ties) == 41

    across_sessions = pd.DatetimeIndex(session.append(session + pd.Timedelta("18h")))
    assert _us_to_ticks(1000.0, across_sessions) == 20


def test_us_to_ticks_rounds_a_half_integer_probe_median_up() -> None:
    """A tied probe median must round, not truncate.

    With an even probe count np.median averages the two middle offsets, so a
    disagreement there yields a half-integer. int() floored it, shortening the
    applied delay by one event on roughly a fifth of episode windows and always
    in the same direction.

    64 rows puts the 16 probes over [0, 31]; switching the inter-event gap at
    row 16 splits them 8/8 between offsets 1 and 2, giving a median of exactly
    1.5. Truncation returns 1; rounding returns 2.
    """
    base = pd.Timestamp("2026-03-02 14:30:00")
    gaps_us = [60] * 16 + [40] * 48
    timestamps = pd.DatetimeIndex(
        base + pd.to_timedelta(np.cumsum([0, *gaps_us[:-1]]), "us")
    )

    assert _us_to_ticks(100.0, timestamps) == 2


def test_us_to_ticks_zero_latency_returns_first_row() -> None:
    timestamps = _timestamps_from_offsets_us([0, 10, 20, 30])
    assert _us_to_ticks(0.0, timestamps) == 0


def test_us_to_ticks_exact_match() -> None:
    """A delay landing exactly on an event fills at that event."""
    timestamps = _timestamps_from_offsets_us(list(range(0, 200, 10)))
    assert _us_to_ticks(30.0, timestamps) == 3


def test_us_to_ticks_settles_on_the_last_event_before_arrival() -> None:
    """15us falls between row 1 (10us) and row 2 (25us).

    The book standing at 15us is row 1's: row 2 has not happened yet. The
    earlier convention rounded up to row 2, charging a delay the market had
    not yet produced.
    """
    timestamps = _timestamps_from_offsets_us([0, 10, 25, 100, 500])
    assert _us_to_ticks(15.0, timestamps) == 1


def test_us_to_ticks_clamps_when_latency_exceeds_window_span() -> None:
    """A delay longer than the window resolves to its last row.

    Three rows leave a single probe (row 0); longer windows take the median
    over probes, each clamped to its own remaining rows.
    """
    timestamps = _timestamps_from_offsets_us([0, 10, 25])
    assert _us_to_ticks(10_000.0, timestamps) == len(timestamps) - 1


def test_us_to_ticks_short_window_is_not_zeroed_by_an_opening_gap() -> None:
    """#1677: below 64 rows only row 0 was probed, so a long first gap made
    every delay resolve to zero, while 64 rows with the same spacing did not.
    """

    def _ticks(n: int, latency_us: float) -> int:
        gaps_us = [301_000] + [50] * (n - 2)
        offsets = np.cumsum([0, *gaps_us]).tolist()
        return _us_to_ticks(latency_us, _timestamps_from_offsets_us(offsets))

    for n in (20, 60, 63, 64, 200):
        assert _ticks(n, 100.0) == 2
    for n in (60, 63, 64, 200):
        assert _ticks(n, 1_000.0) == 20
    # No jump at the former 64-row cutoff (it was 0 vs 46 rows).
    assert abs(_ticks(64, 5_000.0) - _ticks(63, 5_000.0)) <= 1


def test_us_to_ticks_single_row_window() -> None:
    timestamps = _timestamps_from_offsets_us([0])
    assert _us_to_ticks(50.0, timestamps) == 0


# ---------------------------------------------------------------------------
# FixedTimedLatency
# ---------------------------------------------------------------------------


def test_fixed_timed_latency_resolves_using_actual_timestamp_spacing() -> None:
    timestamps = _timestamps_from_offsets_us(list(range(0, 200, 10)))
    model = FixedTimedLatency(latency_us=25.0)

    assert model.resolve(np.random.default_rng(0), timestamps) == 2


def test_fixed_timed_latency_rejects_negative_latency_us() -> None:
    with pytest.raises(ValueError, match="latency_us must be >= 0"):
        FixedTimedLatency(latency_us=-1.0)


def test_fixed_timed_latency_zero_latency_matches_zero_ticks() -> None:
    timestamps = _timestamps_from_offsets_us([0, 10, 20])
    model = FixedTimedLatency(latency_us=0.0)

    assert model.resolve(np.random.default_rng(0), timestamps) == 0


# ---------------------------------------------------------------------------
# LogNormalTimedLatency
# ---------------------------------------------------------------------------


def test_lognormal_timed_latency_floors_to_min_us_before_tick_conversion() -> None:
    timestamps = _timestamps_from_offsets_us(list(range(0, 200, 10)))
    fake_rng = _FakeRng(value=5.0)  # below min_us=30.0
    model = LogNormalTimedLatency(mu_us=0.0, sigma_us=1.0, min_us=30.0)

    # floored to 30.0us -> exact match three 10us rows ahead
    assert model.resolve(fake_rng, timestamps) == 3


def test_lognormal_timed_latency_uses_sample_when_above_floor() -> None:
    timestamps = _timestamps_from_offsets_us(list(range(0, 200, 10)))
    fake_rng = _FakeRng(value=50.0)
    model = LogNormalTimedLatency(mu_us=0.0, sigma_us=1.0, min_us=0.0)

    assert model.resolve(fake_rng, timestamps) == 5


def test_lognormal_timed_latency_real_rng_produces_valid_tick_range() -> None:
    timestamps = _timestamps_from_offsets_us([0, 10, 25, 100, 500])
    rng = np.random.default_rng(0)
    model = LogNormalTimedLatency(mu_us=3.0, sigma_us=2.0, min_us=0.0)

    ticks = [model.resolve(rng, timestamps) for _ in range(100)]
    assert all(0 <= t <= len(timestamps) - 1 for t in ticks)


# ---------------------------------------------------------------------------
# make_latency_model
# ---------------------------------------------------------------------------


def test_make_latency_model_returns_none_when_both_disabled() -> None:
    assert make_latency_model(ticks=0, us=0.0) is None


def test_make_latency_model_uses_ticks_when_only_ticks_set() -> None:
    model = make_latency_model(ticks=5, us=0.0)
    assert isinstance(model, FixedLatency)
    assert model.ticks == 5


def test_make_latency_model_falls_back_to_us_when_ticks_disabled() -> None:
    model = make_latency_model(ticks=0, us=150.0)
    assert isinstance(model, FixedTimedLatency)
    assert model.latency_us == 150.0


@pytest.mark.parametrize("ticks, us", [(-1, 0.0), (0, -5.0), (-3, 150.0)])
def test_make_latency_model_rejects_negative_1503(ticks: int, us: float) -> None:
    with pytest.raises(ValueError, match=">= 0"):
        make_latency_model(ticks=ticks, us=us)


def test_make_latency_model_rejects_ticks_and_us_together_1503() -> None:
    with pytest.raises(ValueError, match="not both"):
        make_latency_model(ticks=5, us=100.0)


# ---------------------------------------------------------------------------
# split_for_latency / resolve_total_latency_ticks
# ---------------------------------------------------------------------------


def _frame(n: int = 10) -> pd.DataFrame:
    ts = pd.DatetimeIndex(
        pd.Timestamp("2026-03-02T14:30:00Z") + pd.to_timedelta(np.arange(n) * 30, "us")
    )
    return pd.DataFrame({"close": np.arange(n, dtype=float)}, index=ts)


def test_split_for_latency_is_a_no_op_when_disabled() -> None:
    df = _frame()
    feat, price = split_for_latency(df, 0)
    assert feat is df and price is df


def test_split_for_latency_offsets_prices_ahead_of_features() -> None:
    """The agent observes row t and is filled at row t+k."""
    df = _frame(10)
    feat, price = split_for_latency(df, 3)

    assert len(feat) == len(price) == 7
    assert feat["close"].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert price["close"].tolist() == [3, 4, 5, 6, 7, 8, 9]
    assert price.index.equals(feat.index)


def test_split_for_latency_never_leaks_future_features() -> None:
    """Guard against the sign flip that would turn latency into look-ahead."""
    df = _frame(10)
    feat, price = split_for_latency(df, 2)
    assert (price["close"].to_numpy() > feat["close"].to_numpy()).all()


def test_split_for_latency_rejects_a_window_shorter_than_the_delay() -> None:
    with pytest.raises(ValueError, match="window size"):
        split_for_latency(_frame(5), 5)


def test_split_for_latency_rejects_a_single_remaining_row_1504() -> None:
    # k = n - 1 leaves one observation row; the env would end in reset().
    with pytest.raises(ValueError, match="at least two rows"):
        split_for_latency(_frame(5), 4)
    feat, _ = split_for_latency(_frame(5), 3)
    assert len(feat) == 2


class _EnvCfg:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def test_resolve_total_latency_ticks_returns_zero_when_unset() -> None:
    cfg = _EnvCfg(
        obs_latency_ticks=0,
        exec_latency_ticks=0,
        obs_latency_us=0.0,
        exec_latency_us=0.0,
    )
    assert resolve_total_latency_ticks(cfg, _frame().index) == 0


def test_resolve_total_latency_ticks_sums_observation_and_execution() -> None:
    """Both delays widen the same information-to-fill gap, so they add."""
    cfg = _EnvCfg(
        obs_latency_ticks=2,
        exec_latency_ticks=3,
        obs_latency_us=0.0,
        exec_latency_us=0.0,
    )
    assert resolve_total_latency_ticks(cfg, _frame(100).index) == 5


def test_resolve_total_latency_ticks_resolves_microseconds_against_timestamps() -> None:
    cfg = _EnvCfg(
        obs_latency_ticks=0,
        exec_latency_ticks=0,
        obs_latency_us=0.0,
        exec_latency_us=90.0,
    )
    assert resolve_total_latency_ticks(cfg, _frame(100).index) == 3  # 30 us spacing


def test_resolve_total_latency_ticks_adds_microseconds_before_flooring() -> None:
    """20us + 20us on a 30us grid is one row, not 0 + 0."""
    cfg = _EnvCfg(
        obs_latency_ticks=0,
        exec_latency_ticks=0,
        obs_latency_us=20.0,
        exec_latency_us=20.0,
    )
    assert resolve_total_latency_ticks(cfg, _frame(100).index) == 1


def test_streaming_models_resolve_same_total_as_evaluation() -> None:
    """The streaming env sums its two models; that must equal the evaluation k (#1209)."""
    from trading_rl.envs.latency import make_combined_latency_models

    idx = _frame(100).index
    obs, exe = make_combined_latency_models(0, 20.0, 0, 20.0)
    rng = np.random.default_rng(0)
    k = sum(m.resolve(rng, idx) for m in (obs, exe) if m is not None)
    cfg = _EnvCfg(
        obs_latency_ticks=0,
        exec_latency_ticks=0,
        obs_latency_us=20.0,
        exec_latency_us=20.0,
    )
    assert k == resolve_total_latency_ticks(cfg, idx) == 1


# ---------------------------------------------------------------------------
# ActionThrottle
# ---------------------------------------------------------------------------


def test_action_throttle_disabled_passes_every_action_through() -> None:
    t = ActionThrottle(1)
    assert not t.enabled
    assert [t.filter(a) for a in [0.1, 0.2, 0.3]] == [0.1, 0.2, 0.3]


def test_action_throttle_rejects_zero_or_negative() -> None:
    with pytest.raises(ValueError, match="every_n must be >= 1"):
        ActionThrottle(0)


def test_action_throttle_holds_position_between_decisions() -> None:
    """With every_n=3 the agent decides on steps 0, 3, 6 and holds in between."""
    t = ActionThrottle(3)
    got = [t.filter(a) for a in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]]
    assert got == [1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 7.0]


def test_action_throttle_reset_makes_the_next_step_a_decision() -> None:
    t = ActionThrottle(3)
    t.filter(1.0)
    t.filter(2.0)
    t.reset()
    assert t.filter(9.0) == 9.0


def test_action_throttle_reduces_the_number_of_distinct_positions() -> None:
    """The economic point: throttling cuts how often exposure can change."""
    actions = list(np.linspace(-1, 1, 60))
    t = ActionThrottle(10)
    slow = [t.filter(a) for a in actions]
    assert len(set(actions)) == 60
    assert len(set(slow)) == 6


# ---------------------------------------------------------------------------
# _us_to_ticks: the book persists between updates
# ---------------------------------------------------------------------------


def _uniform(n: int = 200, gap_us: int = 30) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(
        pd.Timestamp("2026-03-02T14:30:00Z")
        + pd.to_timedelta(np.arange(n) * gap_us, "us")
    )


def test_latency_shorter_than_one_gap_costs_nothing() -> None:
    """An order landing before the next update fills at the price it saw.

    The book persists between updates, so a delay the market does not outrun
    must not be charged a full event of drift.
    """
    ts = _uniform(gap_us=30)
    assert _us_to_ticks(10.0, ts) == 0
    assert _us_to_ticks(29.0, ts) == 0


def test_latency_of_exactly_one_gap_advances_one_row() -> None:
    ts = _uniform(gap_us=30)
    assert _us_to_ticks(30.0, ts) == 1
    assert _us_to_ticks(31.0, ts) == 1


def test_latency_resolves_to_the_last_event_at_or_before_arrival() -> None:
    """90 us on a 30 us feed lands exactly on row 3, not row 4."""
    assert _us_to_ticks(90.0, _uniform(gap_us=30)) == 3
    # 100 us falls between rows 3 (90 us) and 4 (120 us); the standing book is row 3.
    assert _us_to_ticks(100.0, _uniform(gap_us=30)) == 3


def test_a_long_gap_at_the_window_start_does_not_absorb_the_delay() -> None:
    """Regression: one AVGO window opens with a 301 ms gap.

    Measuring every delay from timestamps[0] let that gap swallow the whole
    requested latency, collapsing the 10 us, 1 ms and 5 ms arms onto the same
    offset -- three nominally different experiments behaving identically.
    """
    ns = np.concatenate([[0, 301_009_000], (np.arange(198) + 2) * 30_000 + 301_009_000])
    ts = pd.DatetimeIndex(
        pd.Timestamp("2026-03-02T14:30:00Z") + pd.to_timedelta(ns, "ns")
    )

    k_10us, k_1ms, k_5ms = (_us_to_ticks(u, ts) for u in (10.0, 1_000.0, 5_000.0))

    assert k_10us == 0  # below one gap: free
    assert k_1ms > k_10us  # and the ladder is ordered again
    assert k_5ms > k_1ms


def test_event_offset_is_exact_and_ignores_timestamps() -> None:
    """exec_latency_ticks is a mechanical offset: k is k on every instrument."""
    rng = np.random.default_rng(0)
    fast, slow = _uniform(gap_us=5), _uniform(gap_us=5_000)
    for k in (1, 2, 4, 8):
        assert FixedLatency(k).resolve(rng, fast) == k
        assert FixedLatency(k).resolve(rng, slow) == k


def test_us_to_ticks_is_monotone_in_latency() -> None:
    """More delay can never mean a smaller offset.

    Regression: the probe range once shrank as the requested delay grew, so
    each latency took its median over a different sample. Individually every
    probe is monotone; medians over differing samples are not, and one AAPL
    window returned k=4 at 200us against k=3 at 300us.
    """
    rng = np.random.default_rng(7)
    gaps = rng.integers(1, 400, size=4000)  # irregular, heavy-tailed-ish
    ts = pd.DatetimeIndex(
        pd.Timestamp("2026-03-02T14:30:00Z")
        + pd.to_timedelta(np.concatenate([[0], np.cumsum(gaps)]), "us")
    )
    ks = [_us_to_ticks(us, ts) for us in (10, 20, 50, 100, 200, 300, 500, 1000, 5000)]
    assert ks == sorted(ks), f"offsets not monotone in latency: {ks}"


def test_memmap_counter_index_is_not_read_as_nanosecond_timestamps(tmp_path):
    """Issue #1070: a 0..N-1 counter became 1 ns apart and latency exploded."""
    import numpy as np
    import pandas as pd

    from trading_rl.data_loading import memmap_window_index

    counter = memmap_window_index(np.arange(1000, dtype=np.int64))
    assert isinstance(counter, pd.RangeIndex)

    real = pd.date_range("2026-03-02 14:30", periods=3, freq="s").as_unit("ns")
    parsed = memmap_window_index(real.asi8)
    assert isinstance(parsed, pd.DatetimeIndex)
    assert list(parsed) == list(real)
