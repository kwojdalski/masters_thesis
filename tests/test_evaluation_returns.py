from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from trading_rl.constants import RewardType
from trading_rl.evaluation.returns import (
    ReturnKind,
    ReturnSeries,
    RewardSeries,
    cross_validate_nlv,
    extract_tradingenv_return_series,
    extract_tradingenv_returns,
)


def test_return_series_converts_simple_returns_to_equity() -> None:
    series = ReturnSeries(np.array([0.10, -0.05]), ReturnKind.SIMPLE)

    equity = series.to_equity(initial_value=100.0)

    assert equity.kind == ReturnKind.EQUITY
    assert equity.includes_initial is True
    np.testing.assert_allclose(equity.values, np.array([100.0, 110.0, 104.5]))


def test_return_series_converts_equity_to_simple_returns() -> None:
    series = ReturnSeries(
        np.array([100.0, 110.0, 104.5]),
        ReturnKind.EQUITY,
        includes_initial=True,
    )

    simple = series.to_simple()

    assert simple.kind == ReturnKind.SIMPLE
    np.testing.assert_allclose(simple.values, np.array([0.10, -0.05]))


@pytest.mark.parametrize("includes_initial", [True, False])
def test_cumulative_log_conversion_preserves_large_negative_steps(includes_initial):
    cumulative = [0.0, -50.0, -49.0] if includes_initial else [-50.0, -49.0]
    series = ReturnSeries(
        cumulative, ReturnKind.CUMULATIVE_LOG, "agent", includes_initial
    )

    result = series.to_log()

    assert result.kind == ReturnKind.LOG
    assert result.name == "agent"
    np.testing.assert_array_equal(result.values, [-50.0, 1.0])


def test_return_series_rejects_equity_returns_without_initial_value() -> None:
    series = ReturnSeries(
        np.array([110.0, 104.5]),
        ReturnKind.EQUITY,
        includes_initial=False,
    )

    with pytest.raises(ValueError, match="initial value"):
        series.to_simple()


def test_return_series_converts_cumulative_log_with_initial_to_simple_returns() -> None:
    cumulative = np.array(
        [
            0.0,
            np.log1p(0.10),
            np.log1p(0.10) + np.log1p(-0.05),
        ]
    )
    series = ReturnSeries(
        cumulative,
        ReturnKind.CUMULATIVE_LOG,
        includes_initial=True,
    )

    simple = series.to_simple()

    np.testing.assert_allclose(simple.values, np.array([0.10, -0.05]))


def test_return_series_converts_cumulative_log_without_initial_to_simple_returns() -> (
    None
):
    cumulative = np.array(
        [
            np.log1p(0.10),
            np.log1p(0.10) + np.log1p(-0.05),
        ]
    )
    series = ReturnSeries(
        cumulative,
        ReturnKind.CUMULATIVE_LOG,
        includes_initial=False,
    )

    simple = series.to_simple()

    np.testing.assert_allclose(simple.values, np.array([0.10, -0.05]))


def test_return_series_simple_to_cumulative_log_can_include_initial_zero() -> None:
    series = ReturnSeries(np.array([0.10, -0.05]), ReturnKind.SIMPLE)

    cumulative = series.to_cumulative_log(include_initial=True)

    assert cumulative.includes_initial is True
    expected = np.array(
        [
            0.0,
            np.log1p(0.10),
            np.log1p(0.10) + np.log1p(-0.05),
        ]
    )
    np.testing.assert_allclose(cumulative.values, expected)


@pytest.mark.parametrize("initial", [0.0, float("nan"), float("inf")])
def test_return_series_rejects_invalid_initial_equity(initial) -> None:
    series = ReturnSeries(np.array([0.10]), ReturnKind.SIMPLE)

    with pytest.raises(ValueError, match="initial_value"):
        series.to_equity(initial_value=initial)


def test_reward_series_converts_log_rewards_to_simple_returns() -> None:
    rewards = RewardSeries(
        np.array([np.log1p(0.10), np.log1p(-0.05)]),
        RewardType.LOG_RETURN,
    )

    simple = rewards.to_return_series().to_simple()

    np.testing.assert_allclose(simple.values, np.array([0.10, -0.05]))


def test_reward_series_counts_ruin_penalty_as_total_loss_1346() -> None:
    rewards = RewardSeries(
        np.array([0.0, np.log(0.5), -1.0]),
        RewardType.LOG_RETURN,
        ruined=np.array([False, False, True]),
    )

    simple = rewards.to_return_series().to_simple()

    np.testing.assert_allclose(simple.values, np.array([0.0, -0.5, -1.0]))


def test_reward_series_rejects_shaped_rewards_as_returns() -> None:
    rewards = RewardSeries(
        np.array([0.1, 0.2]),
        RewardType.DIFFERENTIAL_SHARPE,
    )

    with pytest.raises(ValueError, match="shaped reward"):
        rewards.to_return_series()


def test_extract_tradingenv_returns_includes_initial_pre_step_nlv() -> None:
    broker = SimpleNamespace(
        track_record=[
            SimpleNamespace(
                context_pre=SimpleNamespace(nlv=100.0),
                context_post=SimpleNamespace(nlv=101.0),
            ),
            SimpleNamespace(
                context_pre=SimpleNamespace(nlv=101.0),
                context_post=SimpleNamespace(nlv=102.0),
            ),
        ]
    )
    env = SimpleNamespace(broker=broker)

    series = extract_tradingenv_return_series(env, n_steps=2)
    cumulative = extract_tradingenv_returns(env, n_steps=2)

    assert series is not None
    assert series.kind == ReturnKind.EQUITY
    assert series.includes_initial is True
    np.testing.assert_allclose(series.values, np.array([100.0, 101.0, 102.0]))

    expected = np.cumsum([0.0, np.log(101.0 / 100.0), np.log(102.0 / 101.0)])
    np.testing.assert_allclose(cumulative, expected)


def test_extract_tradingenv_return_series_caps_to_requested_steps() -> None:
    broker = SimpleNamespace(
        track_record=[
            SimpleNamespace(
                context_pre=SimpleNamespace(nlv=100.0),
                context_post=SimpleNamespace(nlv=101.0),
            ),
            SimpleNamespace(
                context_pre=SimpleNamespace(nlv=101.0),
                context_post=SimpleNamespace(nlv=102.0),
            ),
            SimpleNamespace(
                context_pre=SimpleNamespace(nlv=102.0),
                context_post=SimpleNamespace(nlv=103.0),
            ),
        ]
    )
    env = SimpleNamespace(broker=broker)

    series = extract_tradingenv_return_series(env, n_steps=2)

    assert series is not None
    np.testing.assert_allclose(series.values, np.array([100.0, 101.0, 102.0]))


def test_extract_tradingenv_return_series_finds_nested_broker() -> None:
    broker = SimpleNamespace(
        track_record=[
            SimpleNamespace(
                context_pre=SimpleNamespace(nlv=100.0),
                context_post=SimpleNamespace(nlv=105.0),
            )
        ]
    )
    env = SimpleNamespace(_env=SimpleNamespace(env=SimpleNamespace(broker=broker)))

    series = extract_tradingenv_return_series(env, n_steps=1)

    assert series is not None
    np.testing.assert_allclose(series.values, np.array([100.0, 105.0]))


def test_extract_tradingenv_return_series_rejects_missing_post_nlv() -> None:
    broker = SimpleNamespace(
        track_record=[
            SimpleNamespace(context_pre=SimpleNamespace(nlv=100.0)),
        ]
    )
    env = SimpleNamespace(broker=broker)

    assert extract_tradingenv_return_series(env, n_steps=1) is None


def test_extract_tradingenv_return_series_rejects_non_positive_nlv() -> None:
    broker = SimpleNamespace(
        track_record=[
            SimpleNamespace(
                context_pre=SimpleNamespace(nlv=100.0),
                context_post=SimpleNamespace(nlv=0.0),
            ),
        ]
    )
    env = SimpleNamespace(broker=broker)

    assert extract_tradingenv_return_series(env, n_steps=1) is None


def _two_step_track_record() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            context_pre=SimpleNamespace(nlv=100.0),
            context_post=SimpleNamespace(nlv=100.0),
        ),
        SimpleNamespace(
            context_pre=SimpleNamespace(nlv=100.0),
            context_post=SimpleNamespace(nlv=98.0),
        ),
    ]


def test_extract_tradingenv_return_series_books_ruin_step_as_total_loss() -> None:
    """The ruinous step is never recorded by tradingenv; it must still count (#1851)."""
    broker = SimpleNamespace(track_record=_two_step_track_record())
    env = SimpleNamespace(bankrupt=True, _env=SimpleNamespace(broker=broker))

    series = extract_tradingenv_return_series(env, n_steps=10)

    assert series is not None
    np.testing.assert_allclose(series.values, [100.0, 100.0, 98.0, 0.0])
    np.testing.assert_allclose(series.to_simple().values, [0.0, -0.02, -1.0])


def test_extract_tradingenv_return_series_ruin_on_last_step_respects_cap() -> None:
    broker = SimpleNamespace(track_record=_two_step_track_record())
    env = SimpleNamespace(bankrupt=True, _env=SimpleNamespace(broker=broker))

    series = extract_tradingenv_return_series(env, n_steps=2)

    assert series is not None
    np.testing.assert_allclose(series.values, [100.0, 100.0, 0.0])


def test_extract_tradingenv_return_series_solvent_path_unchanged() -> None:
    broker = SimpleNamespace(track_record=_two_step_track_record())
    env = SimpleNamespace(bankrupt=False, _env=SimpleNamespace(broker=broker))

    series = extract_tradingenv_return_series(env, n_steps=10)

    assert series is not None
    np.testing.assert_allclose(series.values, [100.0, 100.0, 98.0])


def test_cross_validate_nlv_recomputes_weighted_price_path() -> None:
    class Rollout:
        def get(self, key, default=None):
            if key == "action":
                return torch.tensor([1.0, -0.5, 0.0])
            return default

    prices = np.array([100.0, 110.0, 99.0, 120.0])
    # Broker path is [pre_0, post_0, post_1, post_2]; the move after action t
    # is booked at post_{t+1}, so entry 1 equals the initial cash.
    #   post_0: 100 (entry only)
    #   post_1: 100 * (1 + 1.0 * 0.10) = 110.0
    #   post_2: 110 * (1 + -0.5 * -0.10) = 115.5
    broker_nlv = np.array([100.0, 100.0, 110.0, 115.5])

    max_err, recomputed = cross_validate_nlv(Rollout(), broker_nlv, prices)

    assert max_err == pytest.approx(0.0)
    np.testing.assert_allclose(recomputed, broker_nlv)


@pytest.mark.parametrize("ruined", [None, np.array([False, False])])
def test_genuine_log_return_of_minus_one_is_not_ruin_1989(ruined) -> None:
    rewards = RewardSeries(np.array([-1.0, 0.1]), RewardType.LOG_RETURN, ruined=ruined)

    simple = rewards.to_return_series().to_simple()

    np.testing.assert_allclose(simple.values, np.expm1([-1.0, 0.1]))


def test_reward_series_books_nonlegacy_ruin_reward_as_total_loss_1469() -> None:
    from trading_rl.rewards import ruin_reward

    ruin = ruin_reward(RewardType.LOG_RETURN, 1.0)
    assert ruin < np.log(0.1)  # worse than surviving a 90% loss
    rewards = RewardSeries(
        np.array([0.0, np.log(0.5), ruin]),
        RewardType.LOG_RETURN,
        ruined=np.array([False, False, True]),
    )

    simple = rewards.to_return_series().to_simple()

    np.testing.assert_allclose(simple.values, np.array([0.0, -0.5, -1.0]))


def test_cumulative_log_is_rebased_to_its_baseline_2062() -> None:
    series = ReturnSeries(
        np.array([2.0, 2.1]), ReturnKind.CUMULATIVE_LOG, includes_initial=True
    )

    np.testing.assert_allclose(series.to_cumulative_log().values, [0.1])
    np.testing.assert_allclose(
        series.to_cumulative_log(include_initial=True).values, [0.0, 0.1]
    )
    np.testing.assert_allclose(
        series.to_equity(100.0).values, [100.0, 100.0 * np.exp(0.1)]
    )


def test_fractional_action_indices_are_not_mapped_2089() -> None:
    from trading_rl.evaluation.returns import discrete_indices_to_positions

    assert discrete_indices_to_positions([1.000001], [-1, 0, 1]) is None
    np.testing.assert_array_equal(
        discrete_indices_to_positions([2.0, 0.0], [-1, 0, 1]), [1.0, -1.0]
    )


def test_first_traded_row_reads_a_property_2090() -> None:
    from trading_rl.evaluation.returns import first_traded_row

    class Inner:
        @property
        def _start_tick(self) -> int:
            return 7

    assert first_traded_row(SimpleNamespace(_env=Inner())) == 7
    assert first_traded_row(SimpleNamespace(_env=SimpleNamespace())) == 0


def test_cross_validate_nlv_rejects_a_short_broker_path_2152() -> None:
    rollout = {"action": torch.zeros(3)}
    with pytest.raises(ValueError, match="1 values, expected 4"):
        cross_validate_nlv(rollout, np.array([100.0]), np.full(4, 100.0))
