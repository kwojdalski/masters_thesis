from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from torchrl.data import Bounded

from trading_rl.config import DEFAULT_INITIAL_PORTFOLIO_VALUE
from trading_rl.constants import RewardType
from trading_rl.rewards.registry import RewardRegistry
from trading_rl.trainers.base import BaseTrainer
from trading_rl.trainers.episode_stats import EpisodeStatsTracker


class _DummyTrainer(BaseTrainer):
    @staticmethod
    def build_models(n_obs: int, n_act: int, config, env):
        raise NotImplementedError

    def _optimization_step(
        self, batch_idx: int, max_length: int, buffer_len: int
    ) -> None:
        raise NotImplementedError

    def _evaluate(self) -> None:
        raise NotImplementedError

    @property
    def _algo_label(self) -> str:
        return "test"

    def _get_checkpoint_network_state(self) -> dict:
        return {}

    def _load_checkpoint_network_state(self, checkpoint: dict) -> None:
        pass


class _Callback:
    initial_portfolio_value = DEFAULT_INITIAL_PORTFOLIO_VALUE
    reward_type = RewardType.LOG_RETURN

    def __init__(self, reward_scale: float = 1.0) -> None:
        self.reward_scale = reward_scale
        self.calls: list[dict] = []

    def log_episode_stats(
        self,
        *,
        episode_reward: float,
        portfolio_valuation: float,
        actions: list,
        exploration_ratio: float,
    ) -> None:
        self.calls.append(
            {
                "episode_reward": episode_reward,
                "portfolio_valuation": portfolio_valuation,
                "actions": actions,
                "exploration_ratio": exploration_ratio,
            }
        )


def _trainer() -> _DummyTrainer:
    trainer = object.__new__(_DummyTrainer)
    trainer.logs = defaultdict(list)
    trainer.env = object()
    trainer.episode_stats = EpisodeStatsTracker(
        env=trainer.env,
        logs=trainer.logs,
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
    )
    return trainer


def _batch(rewards: list[float], done: list[bool], actions: list[float]) -> TensorDict:
    n = len(rewards)
    return TensorDict(
        {
            "action": torch.tensor(actions, dtype=torch.float32).reshape(n, 1),
            "next": TensorDict(
                {
                    "reward": torch.tensor(rewards, dtype=torch.float32).reshape(n, 1),
                    "done": torch.tensor(done, dtype=torch.bool).reshape(n, 1),
                    "terminated": torch.zeros(n, 1, dtype=torch.bool),
                },
                batch_size=[n],
            ),
        },
        batch_size=[n],
    )


def _vector_batch(
    rewards: list[float], done: list[bool], actions: list[list[float]]
) -> TensorDict:
    n = len(rewards)
    return TensorDict(
        {
            "action": torch.tensor(actions, dtype=torch.float32),
            "next": TensorDict(
                {
                    "reward": torch.tensor(rewards, dtype=torch.float32).reshape(n, 1),
                    "done": torch.tensor(done, dtype=torch.bool).reshape(n, 1),
                    "terminated": torch.zeros(n, 1, dtype=torch.bool),
                },
                batch_size=[n],
            ),
        },
        batch_size=[n],
    )


def test_episode_stats_keeps_vector_actions_grouped_by_transition() -> None:
    trainer = _trainer()
    trainer.episode_stats._env = type(
        "Env",
        (),
        {"action_spec": Bounded(low=-1.0, high=1.0, shape=(3,), dtype=torch.float32)},
    )()
    callback = _Callback()

    trainer._log_episode_stats(
        _vector_batch(
            rewards=[1.0, 2.0, 3.0],
            done=[False, True, False],
            actions=[[0.8, -0.1, 0.3], [-0.5, 0.2, 0.9], [0.1, 0.2, 0.3]],
        ),
        callback,
    )

    np.testing.assert_allclose(
        callback.calls[0]["actions"], [[0.8, -0.1, 0.3], [-0.5, 0.2, 0.9]]
    )
    np.testing.assert_allclose(trainer._pending_episode_actions, [[0.1, 0.2, 0.3]])


class _SpyHealthMonitor:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def record_episode(self, actions, pct_extreme=None, **_kwargs) -> None:
        self.calls.append({"actions": actions, "pct_extreme": pct_extreme})


def test_pct_extreme_uses_bound_proximity_not_exact_nonzero_for_continuous_actions() -> (
    None
):
    """For a Bounded (continuous) action spec, pct_extreme must be based on
    proximity to the actual action bound, not "any nonzero value" -- issue
    #476. Small real exposure (0.05 on a [-1, 1] spec) must not count as
    extreme; only actions actually near the bound should."""
    health_monitor = _SpyHealthMonitor()
    env = type(
        "Env",
        (),
        {"action_spec": Bounded(low=-1.0, high=1.0, shape=(1,), dtype=torch.float32)},
    )()
    tracker = EpisodeStatsTracker(
        env=env,
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
        health_monitor=health_monitor,
    )
    callback = _Callback()

    tracker._log_completed_episode(
        episode_rewards=[1.0, 1.0, 1.0, 1.0],
        actions=[0.05, -0.03, 0.02, 0.04],
        callback=callback,
    )

    assert health_monitor.calls[0]["pct_extreme"] == pytest.approx(0.0)


def test_pct_extreme_flags_actions_actually_near_the_bound() -> None:
    health_monitor = _SpyHealthMonitor()
    env = type(
        "Env",
        (),
        {"action_spec": Bounded(low=-1.0, high=1.0, shape=(1,), dtype=torch.float32)},
    )()
    tracker = EpisodeStatsTracker(
        env=env,
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
        health_monitor=health_monitor,
    )
    callback = _Callback()

    tracker._log_completed_episode(
        episode_rewards=[1.0, 1.0, 1.0, 1.0],
        actions=[0.99, -0.98, 0.02, 0.97],
        callback=callback,
    )

    assert health_monitor.calls[0]["pct_extreme"] == pytest.approx(0.75)


def test_pct_extreme_uses_exact_nonzero_for_discrete_action_spec() -> None:
    """Discrete action specs keep the original any-nonzero definition."""
    health_monitor = _SpyHealthMonitor()
    env = type("Env", (), {"action_spec": None})()
    tracker = EpisodeStatsTracker(
        env=env,
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
        health_monitor=health_monitor,
    )
    callback = _Callback()

    tracker._log_completed_episode(
        episode_rewards=[1.0, 1.0, 1.0, 1.0],
        actions=[1, -1, 0, 1],
        callback=callback,
    )

    assert health_monitor.calls[0]["pct_extreme"] == pytest.approx(0.75)


def test_episode_stats_split_multiple_completed_episodes_and_buffer_trailing() -> None:
    trainer = _trainer()
    callback = _Callback()
    data = _batch(
        rewards=[1.0, 2.0, 10.0, 20.0, 100.0],
        done=[False, True, False, True, False],
        actions=[0.0, 1.0, 0.0, 1.0, -1.0],
    )

    trainer._log_episode_stats(data, callback)

    assert [call["episode_reward"] for call in callback.calls] == pytest.approx(
        [3.0, 30.0]
    )
    assert [call["actions"] for call in callback.calls] == [[0.0, 1.0], [0.0, 1.0]]
    assert trainer._pending_episode_rewards == [100.0]
    assert trainer._pending_episode_actions == [-1.0]
    assert trainer.logs["episode_log_count"] == [1, 2]


def test_episode_stats_carry_incomplete_episode_across_batches() -> None:
    trainer = _trainer()
    callback = _Callback()

    trainer._log_episode_stats(
        _batch(
            rewards=[1.0, 2.0],
            done=[False, False],
            actions=[0.0, 0.0],
        ),
        callback,
    )
    assert callback.calls == []

    trainer._log_episode_stats(
        _batch(
            rewards=[3.0, 4.0, 5.0],
            done=[True, False, True],
            actions=[1.0, 1.0, 0.0],
        ),
        callback,
    )

    assert [call["episode_reward"] for call in callback.calls] == pytest.approx(
        [6.0, 9.0]
    )
    assert [call["actions"] for call in callback.calls] == [
        [0.0, 0.0, 1.0],
        [1.0, 0.0],
    ]
    assert trainer._pending_episode_rewards == []
    assert trainer._pending_episode_actions == []
    assert trainer.logs["episode_log_count"] == [1, 2]


def test_log_return_portfolio_valuation_undoes_reward_scale() -> None:
    """env.reward_scale multiplies the reward, so the collected episode_reward
    must be divided by it before exponentiating to recover the true cumulative
    log return. The reward comes from the registry the envs use, so the two
    cannot disagree about the direction of the scaling again."""
    trainer = _trainer()
    reward_scale = 4.0
    callback = _Callback(reward_scale=reward_scale)
    raw_cumulative_log_return = 0.02
    reward = RewardRegistry.create("log_return", scale=reward_scale)
    scaled_episode_reward = raw_cumulative_log_return / reward.scale

    data = _batch(
        rewards=[scaled_episode_reward],
        done=[True],
        actions=[0.0],
    )
    trainer._log_episode_stats(data, callback)

    expected = DEFAULT_INITIAL_PORTFOLIO_VALUE * np.exp(raw_cumulative_log_return)
    assert callback.calls[0]["portfolio_valuation"] == pytest.approx(expected)


def test_log_return_bankrupt_episode_is_logged_at_zero_1870() -> None:
    """gym_trading_env pays -1.0 on a ruined step; read as a log return that is
    only -63%, but the account was wiped out, so the episode ends at 0."""
    trainer = _trainer()
    callback = _Callback()
    trainer.episode_stats._log_completed_episode(
        episode_rewards=[-0.01005, -0.01015, -1.58924, -1.0],
        ruined=[False, False, False, True],
        actions=[0, 0, 0, 0],
        callback=callback,
    )

    assert callback.calls[0]["portfolio_valuation"] == 0.0


def test_ruin_flag_is_carried_across_batches_1989() -> None:
    """Only the terminated step is ruin; a -1 log return before it is not."""
    trainer = _trainer()
    callback = _Callback()
    trainer._log_episode_stats(_batch([-1.0], [False], [0.0]), callback)
    last = _batch([-1.0], [True], [0.0])
    trainer._log_episode_stats(last, callback)
    assert callback.calls[0]["portfolio_valuation"] == pytest.approx(
        DEFAULT_INITIAL_PORTFOLIO_VALUE * np.exp(-2.0)
    )

    trainer._log_episode_stats(_batch([0.0], [False], [0.0]), callback)
    last["next", "terminated"] = torch.ones(1, 1, dtype=torch.bool)
    trainer._log_episode_stats(last, callback)
    assert callback.calls[1]["portfolio_valuation"] == 0.0


class _FakeEnvWithContextQueue:
    def __init__(self, queue: list) -> None:
        self._episode_context_queue = queue


def test_get_current_episode_context_pops_fifo_in_completion_order() -> None:
    """Each call must consume one queued (symbol, start_ts, end_ts) entry, in
    the order episodes completed -- not read the live in-progress episode's
    attributes, which by log time already describe the NEXT episode
    (issue #439)."""
    trainer = object.__new__(_DummyTrainer)
    trainer.env = _FakeEnvWithContextQueue(
        [
            ("AAPL", "2024-01-01T00:00:00", "2024-01-01T00:00:04"),
            ("MSFT", "2024-01-02T00:00:00", "2024-01-02T00:00:04"),
        ]
    )

    first = trainer._get_current_episode_context()
    second = trainer._get_current_episode_context()
    third = trainer._get_current_episode_context()

    assert first == ("AAPL", "2024-01-01T00:00:00", "2024-01-01T00:00:04")
    assert second == ("MSFT", "2024-01-02T00:00:00", "2024-01-02T00:00:04")
    assert third == (None, None, None)


class _PolicyHealthSpy:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def record_episode(
        self, actions, pct_extreme=None, policy_actions=None, **_kwargs
    ) -> None:
        self.calls.append({"actions": actions, "policy_actions": policy_actions})


def _tracker(env, health_monitor=None, policy_actions=None) -> EpisodeStatsTracker:
    return EpisodeStatsTracker(
        env=env,
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
        health_monitor=health_monitor,
        policy_actions=policy_actions,
    )


def test_policy_actions_are_mapped_to_executed_positions_for_health_monitor() -> None:
    """#1109: a raw output wiggling inside the dead zone is a flat position."""
    from trading_rl.constants import EnvBackend

    cb = _Callback()
    cb.action_backend = EnvBackend.GYM_TRADING_CONTINUOUS
    cb.action_positions = [-1, 0, 1]
    cb.action_thresholds = [-0.33, 0.33]
    spy = _PolicyHealthSpy()
    env = type(
        "Env",
        (),
        {"action_spec": Bounded(low=-1.0, high=1.0, shape=(1,), dtype=torch.float32)},
    )()
    _tracker(env, spy)._log_completed_episode(
        episode_rewards=[0.0] * 4,
        actions=[0.0, 0.0, 0.0, 0.0],
        callback=cb,
        policy_actions=[0.0, 0.004, 0.008, 0.01],
    )
    assert len(set(spy.calls[0]["policy_actions"])) == 1


def test_anytrading_long_is_not_logged_as_short_with_shipped_positions() -> None:
    """#1124: positions [-1, 0, 1] must not relabel index 1 (Long) as flat."""
    from trading_rl.constants import EnvBackend

    cb = _Callback()
    cb.action_backend = EnvBackend.GYM_ANYTRADING_FOREX
    cb.action_positions = [-1, 0, 1]
    env = type("Env", (), {"action_spec": None})()
    t = _tracker(env)
    onehot = torch.tensor([[1.0, 0], [0, 1.0], [0, 1.0]])
    logged = t.extract_logged_actions(onehot, cb)
    assert t.executed_actions(logged, cb) == [-1, 1, 1]


def test_policy_actions_keep_window_dims_for_multidim_observations() -> None:
    """#1110: [T, window, features] observations must reach the actor intact."""
    seen = {}

    def policy(obs):
        seen["shape"] = tuple(obs.shape)
        return torch.zeros(obs.shape[0], 1)

    class _Spec:
        def __getitem__(self, key):
            return type("S", (), {"shape": torch.Size([5, 3])})()

    env = type(
        "Env",
        (),
        {
            "action_spec": Bounded(low=-1.0, high=1.0, shape=(1,)),
            "observation_spec": _Spec(),
        },
    )()
    tracker = _tracker(env, policy_actions=policy)
    data = TensorDict({"observation": torch.zeros(4, 5, 3)}, batch_size=[4])
    out = tracker._batch_policy_actions(data, _Callback(), 4)
    assert seen["shape"] == (4, 5, 3)
    assert out == [0.0] * 4


class _KwargsHealthSpy:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def record_episode(self, actions, **kwargs) -> None:
        self.calls.append(kwargs)


def test_warmup_episode_is_kept_out_of_both_guardrail_windows() -> None:
    """#1659: the random warm-up policy is not the agent, so saturation must
    not score its episodes either (the stale window already skipped them)."""
    spy = _KwargsHealthSpy()
    warmup = {"active": True}
    env = type(
        "Env",
        (),
        {"action_spec": Bounded(low=-1.0, high=1.0, shape=(1,), dtype=torch.float32)},
    )()
    tracker = EpisodeStatsTracker(
        env=env,
        logs=defaultdict(list),
        compute_exploration_ratio=lambda: 0.0,
        get_last_episode_final_nlv=lambda: (None, None),
        get_current_episode_context=lambda: (None, None, None),
        health_monitor=spy,
        is_warmup=lambda: warmup["active"],
    )
    for _ in range(2):
        tracker._log_completed_episode(
            episode_rewards=[0.0] * 4,
            actions=[1.0, -1.0, 1.0, -1.0],
            callback=_Callback(),
        )
        warmup["active"] = False

    assert spy.calls[0]["record_saturation"] is False
    assert spy.calls[0]["record_stale"] is False
    assert spy.calls[1]["record_saturation"] is True
    assert spy.calls[1]["record_stale"] is True


def test_anytrading_episodes_are_kept_out_of_the_saturation_window() -> None:
    """#1660: gym_anytrading has no flat position, so every policy scores a
    saturation rate of 1.0 and the guardrail would always fire."""
    from trading_rl.constants import EnvBackend
    from trading_rl.trainers.health_monitor import TrainingHealthMonitor

    monitor = TrainingHealthMonitor(saturation_max_rate=0.9, saturation_window=1)
    cb = _Callback()
    cb.action_backend = EnvBackend.GYM_ANYTRADING_STOCKS
    env = type("Env", (), {"action_spec": None})()
    tracker = _tracker(env, monitor)
    tracker._log_completed_episode(
        episode_rewards=[0.0] * 4, actions=[1, -1, 1, 1], callback=cb
    )

    assert monitor.state_dict()["saturation_rates"] == []
    assert monitor.check() is None


def test_saturation_uses_noise_free_policy_output() -> None:
    """#1743: a policy pinned at +1 is fully saturated even when exploration
    noise pulls many collected actions below the extreme threshold."""
    spy = _KwargsHealthSpy()
    env = type(
        "Env",
        (),
        {"action_spec": Bounded(low=-1.0, high=1.0, shape=(1,), dtype=torch.float32)},
    )()
    tracker = _tracker(env, spy)
    tracker._log_completed_episode(
        episode_rewards=[0.0] * 4,
        actions=[0.7, 1.0, 0.8, 1.0],
        callback=_Callback(),
        policy_actions=[1.0, 1.0, 1.0, 1.0],
    )
    assert spy.calls[0]["pct_extreme"] == 1.0


def test_saturation_falls_back_to_collected_actions() -> None:
    spy = _KwargsHealthSpy()
    env = type(
        "Env",
        (),
        {"action_spec": Bounded(low=-1.0, high=1.0, shape=(1,), dtype=torch.float32)},
    )()
    tracker = _tracker(env, spy)
    tracker._log_completed_episode(
        episode_rewards=[0.0] * 4, actions=[0.7, 1.0, 0.8, 1.0], callback=_Callback()
    )
    assert spy.calls[0]["pct_extreme"] == 0.5


def test_gym_trading_env_without_flat_position_skips_saturation() -> None:
    """#1745: positions [-1, 1] put every executed step at full exposure."""
    from trading_rl.constants import EnvBackend
    from trading_rl.trainers.health_monitor import TrainingHealthMonitor

    def run(positions: list[int]) -> list[float]:
        monitor = TrainingHealthMonitor(saturation_max_rate=0.9, saturation_window=1)
        cb = _Callback()
        cb.action_backend = EnvBackend.GYM_TRADING_CONTINUOUS
        cb.action_positions = positions
        cb.action_thresholds = [0.0] if len(positions) == 2 else [-0.33, 0.33]
        env = type(
            "Env",
            (),
            {
                "action_spec": Bounded(
                    low=-1.0, high=1.0, shape=(1,), dtype=torch.float32
                )
            },
        )()
        _tracker(env, monitor)._log_completed_episode(
            episode_rewards=[0.0] * 4, actions=[0.1, -0.2, 0.5, -0.1], callback=cb
        )
        return monitor.state_dict()["saturation_rates"]

    assert run([-1, 1]) == []
    assert run([-1, 0, 1]) == [0.25]  # only 0.5 leaves the dead zone
