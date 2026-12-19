"""Regression tests for the round-3 RL fixes."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch

from trading_rl.envs.tradingenvxy_wrapper import TradingEnvXYFactory


def test_throttled_rollout_records_the_executed_action() -> None:
    n = 12
    close = 100 * np.exp(np.cumsum(np.full(n, 0.01)))
    df = pd.DataFrame(
        {"close": close, "feature_a": np.arange(n, dtype=float)},
        index=pd.date_range("2024", periods=n, freq="min"),
    )
    env = TradingEnvXYFactory().make(
        df=df,
        feature_columns=["feature_a"],
        price_column="close",
        obs_clip=None,
        action_every_n_steps=3,
    )
    it = iter(torch.tensor([1.0, -1.0, -1.0, -1.0, 1.0, 1.0]).reshape(-1, 1))

    def policy(td):
        td["action"] = next(it)
        return td

    rollout = env.rollout(6, policy)

    # Held steps must be stored as the action that actually ran, otherwise the
    # replay buffer pairs a short action with a long position's reward.
    assert rollout["action"].flatten().tolist() == [1, 1, 1, -1, -1, -1]
    assert np.sign(rollout["next", "reward"].flatten().numpy()).tolist() == [
        1,
        1,
        1,
        -1,
        -1,
        -1,
    ]


def test_ddpg_has_a_separate_target_actor(monkeypatch) -> None:
    from types import SimpleNamespace

    from tests.test_offpolicy_trainer_wiring import (
        _action_spec,
        _ddpg_config,
        _network_cfg,
        _patch_base_init,
    )
    from trading_rl.trainers.ddpg import DDPGTrainer

    torch.manual_seed(1)
    _patch_base_init(monkeypatch)
    env = SimpleNamespace(action_spec=_action_spec(1))
    actor, value_net = DDPGTrainer.build_models(3, 1, _network_cfg(), env)
    trainer = DDPGTrainer(
        actor,
        value_net,
        env,
        _ddpg_config(),
        n_obs=3,
        n_act=1,
        actor_hidden_dims=[8],
        value_hidden_dims=[8],
    )
    loss = trainer.ddpg_loss
    assert loss.delay_actor
    before = [p.clone() for p in loss.target_actor_network_params.values(True, True)]
    for p in loss.actor_network_params.values(True, True):
        p.data.add_(1.0)
    after = list(loss.target_actor_network_params.values(True, True))
    # The target must not follow the online actor until the soft update runs.
    assert all(torch.equal(b, a) for b, a in zip(before, after, strict=True))


def test_streaming_reset_finds_the_only_long_symbol() -> None:
    from types import SimpleNamespace

    from trading_rl.envs.streaming_env import StreamingTradingEnv
    from trading_rl.envs.tradingenvxy_wrapper import StreamingTradingEnvXY

    for cls in (StreamingTradingEnv, StreamingTradingEnvXY):
        env = object.__new__(cls)
        env._memmap_paths = [
            SimpleNamespace(n_rows=50),
            SimpleNamespace(n_rows=500),
            SimpleNamespace(n_rows=50),
        ]
        env._episode_length = 100
        for seed in range(50):
            env._symbol_rng = np.random.default_rng(seed)
            env._symbol_queue = []
            # Several resets per seed cross queue refills, which is where short
            # files used to be drawn back to back and trip the error.
            assert [env._next_symbol_idx() for _ in range(6)] == [1] * 6


def test_anytrading_warns_that_feature_columns_are_ignored() -> None:
    from tests.test_env_builder import _params
    from trading_rl.envs.builder import AlgorithmicEnvironmentBuilder

    n = 60
    close = 100 + np.arange(n, dtype=float)
    df = pd.DataFrame(
        {
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.ones(n),
            "feature_a": np.arange(n, dtype=float),
        },
        index=pd.date_range("2024", periods=n, freq="min"),
    )
    messages: list[str] = []

    class _Logger:
        def warning(self, msg, *args):
            messages.append(msg.format(*args))

        def __getattr__(self, _name):
            return lambda *a, **k: None

    builder = AlgorithmicEnvironmentBuilder()
    builder.logger = _Logger()
    params = _params("PPO")
    # The legacy (pinned) window is the only path that ignores the features.
    params = dataclasses.replace(
        params,
        trading_env=dataclasses.replace(
            params.trading_env, anytrading_use_features=False
        ),
    )
    builder._create_anytrading_env(df, params, "gym_anytrading.forex")

    assert any("feature_a" in m and "ignores" in m for m in messages)


def test_anytrading_dsr_counts_the_first_step_return() -> None:
    from trading_rl.rewards.dsr_wrapper import DifferentialSharpeRatioAnyTrading

    dsr = DifferentialSharpeRatioAnyTrading(eta=0.1, clip_reward=None)
    # Value path as AnyTradingLogReturnWrapper publishes it: reset value first.
    dsr({"portfolio_valuation": [1.0, 0.98687]})

    assert dsr._prev_nlv == 0.98687
    assert dsr.A_t == pytest.approx(0.1 * np.log(0.98687))
    assert dsr.B_t == pytest.approx(0.1 * np.log(0.98687) ** 2)


@pytest.mark.parametrize(
    "key", ["observation", ("next", "observation"), "action", ("next", "reward")]
)
def test_offpolicy_step_skips_batches_with_non_finite_inputs(key) -> None:
    from tests.test_ddpg_skipped_batches import _ddpg_sample, _optimization_trainer

    sample = _ddpg_sample()
    if key == ("next", "observation"):
        sample[key] = torch.ones(4, 3)
    sample[key][0, 0] = float("nan")
    trainer = _optimization_trainer(sample)

    trainer._optimization_step(batch_idx=0, max_length=4, buffer_len=4)

    assert trainer.ddpg_loss.call_count == 0
    assert trainer.skipped_batches == 2
    assert trainer.successful_batches == 0


def _price_df(n: int) -> pd.DataFrame:
    close = 100 * np.exp(np.cumsum(np.full(n, 0.01)))
    return pd.DataFrame(
        {"close": close, "feature_a": np.arange(n, dtype=float)},
        index=pd.date_range("2024", periods=n, freq="min"),
    )


def _gym_wrapper(env):
    from trading_rl.envs.tradingenvxy_wrapper import GymnasiumTradingEnvWrapper

    node = env
    while not isinstance(node, GymnasiumTradingEnvWrapper):
        node = getattr(node, "base_env", None) or node._env
    return node


def test_in_memory_env_snapshots_final_nlv_before_reset() -> None:
    env = TradingEnvXYFactory().make(
        df=_price_df(20),
        feature_columns=["feature_a"],
        price_column="close",
        obs_clip=None,
    )
    wrapper = _gym_wrapper(env)
    assert wrapper._episode_final_nlv_queue == []  # no steps yet
    env.rollout(5)
    ended = wrapper._env.broker.net_liquidation_value(raise_if_broke=False)
    steps = len(wrapper._env.broker.track_record)
    env.reset()

    # The live broker now belongs to the new episode; the queue must keep the
    # finished one's value.
    assert wrapper._episode_final_nlv_queue == [(pytest.approx(ended), steps)]


def test_in_memory_env_queues_zero_final_nlv_after_bankruptcy_1872() -> None:
    # Short into a price jump: the ruin step leaves the broker NLV negative,
    # which training logged as a loss beyond -100% of the capital.
    idx = pd.date_range("2024-01-01", periods=8, freq="h")
    df = pd.DataFrame(
        {
            "close": [100, 101, 102, 260, 270, 280, 290, 300.0],
            "feature_a": np.arange(8.0),
        },
        index=idx,
    )
    env = TradingEnvXYFactory().make(df, price_column="close", obs_clip=None)
    wrapper = _gym_wrapper(env)
    wrapper.reset()
    for _ in range(6):
        _, _, terminated, truncated, _ = wrapper.step(
            np.array([-1.0], dtype=np.float32)
        )
        if terminated or truncated:
            break
    assert wrapper.bankrupt
    steps = len(wrapper._env.broker.track_record)
    wrapper.reset()

    assert wrapper._episode_final_nlv_queue == [(0.0, steps)]


def test_log_return_episode_logs_env_nlv_not_penalised_reward_sum() -> None:
    from collections import defaultdict

    from tests.test_base_trainer_episode_stats import _Callback
    from trading_rl.trainers.episode_stats import EpisodeStatsTracker

    tracker = EpisodeStatsTracker(
        env=object(),
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        # A flat price with a 1.0 penalty total: the account is untouched.
        get_last_episode_final_nlv=lambda: (1_000_000.0, 3),
        get_current_episode_context=lambda: (None, None, None),
    )
    callback = _Callback()
    tracker._log_completed_episode(
        episode_rewards=[-0.2, -0.3, -0.5],
        actions=[1.0, 1.0, 1.0],
        callback=callback,
    )

    assert callback.calls[0]["portfolio_valuation"] == 1_000_000.0


def test_action_penalty_is_multiplied_by_reward_scale() -> None:
    from trading_rl.envs.tradingenvxy_wrapper import GymnasiumTradingEnvWrapper

    env = TradingEnvXYFactory().make(
        df=_price_df(20),
        feature_columns=["feature_a"],
        price_column="close",
        obs_clip=None,
        action_penalty_lambda=0.5,
        reward_scale=100.0,
    )
    node = env
    while not isinstance(node, GymnasiumTradingEnvWrapper):
        node = getattr(node, "base_env", None) or node._env

    assert node._compute_action_penalty(1.0) == pytest.approx(50.0)


def test_streaming_action_penalty_is_multiplied_by_reward_scale() -> None:
    from trading_rl.constants import ActionPenaltyType
    from trading_rl.envs.tradingenvxy_wrapper import StreamingTradingEnvXY

    env = object.__new__(StreamingTradingEnvXY)
    env._action_penalty_lambda = 0.5
    env._action_penalty_type = ActionPenaltyType.QUADRATIC
    env._reward_scale = 100.0

    assert env._compute_action_penalty(1.0) == pytest.approx(50.0)


class _RecordingMonitor:
    def __init__(self) -> None:
        self.calls: list[tuple[list, float | None]] = []

    def record_episode(self, actions, pct_extreme=None, **_kwargs) -> None:
        self.calls.append((list(actions), pct_extreme))


def _tracker_with_monitor(env=None):
    from collections import defaultdict

    from trading_rl.trainers.episode_stats import EpisodeStatsTracker

    monitor = _RecordingMonitor()
    tracker = EpisodeStatsTracker(
        env=env if env is not None else object(),
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
        health_monitor=monitor,
    )
    return tracker, monitor


def test_continuous_backend_stats_use_the_executed_position() -> None:
    from tests.test_base_trainer_episode_stats import _Callback

    tracker, monitor = _tracker_with_monitor()
    callback = _Callback()
    callback.action_backend = "gym_trading_env.continuous"
    callback.action_positions = [-1, 0, 1]
    callback.action_thresholds = [-0.33, 0.33]
    # All inside the dead zone: the env held HOLD every step.
    tracker._log_completed_episode(
        episode_rewards=[0.0] * 4, actions=[0.1, 0.2, 0.3, 0.05], callback=callback
    )

    assert callback.calls[0]["actions"] == [0.0, 0.0, 0.0, 0.0]
    assert monitor.calls[0][0] == [0.0, 0.0, 0.0, 0.0]


def test_anytrading_short_is_not_counted_as_neutral() -> None:
    from tests.test_base_trainer_episode_stats import _Callback

    tracker, monitor = _tracker_with_monitor()
    callback = _Callback()
    callback.action_backend = "gym_anytrading.forex"
    tracker._log_completed_episode(
        episode_rewards=[0.0] * 3, actions=[0, 0, 0], callback=callback
    )

    assert monitor.calls[0] == ([-1, -1, -1], 1.0)


def test_stale_policy_is_measured_on_the_noise_free_policy_output() -> None:
    from collections import defaultdict

    from tensordict import TensorDict

    from tests.test_base_trainer_episode_stats import _Callback
    from trading_rl.trainers.episode_stats import EpisodeStatsTracker
    from trading_rl.trainers.health_monitor import TrainingHealthMonitor

    n = 40
    rng = np.random.default_rng(0)
    noisy = np.clip(0.3 + rng.normal(0, 0.2, n), -1, 1)
    monitor = TrainingHealthMonitor(stale_policy_min_ratio=0.05, stale_policy_window=1)
    tracker = EpisodeStatsTracker(
        env=object(),
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
        health_monitor=monitor,
        # A frozen actor: constant output whatever the state.
        policy_actions=lambda obs: torch.full((obs.shape[0], 1), 0.3),
    )
    done = torch.zeros(n, 1, dtype=torch.bool)
    done[-1] = True
    data = TensorDict(
        {
            "observation": torch.randn(n, 3),
            "action": torch.tensor(noisy, dtype=torch.float32).reshape(n, 1),
            ("next", "reward"): torch.zeros(n, 1),
            ("next", "done"): done,
            ("next", "terminated"): torch.zeros_like(done),
        },
        batch_size=[n],
    )
    tracker.process_batch(data, _Callback())

    # Collected actions alone would give a ratio near 1 and hide the freeze.
    assert monitor._change_ratios[-1] == 0.0
    assert monitor.check() is not None
