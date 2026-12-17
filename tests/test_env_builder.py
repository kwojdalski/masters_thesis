"""Tests for AlgorithmicEnvironmentBuilder backend resolution."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest

from trading_rl.constants import EnvBackend, RewardType
from trading_rl.envs import builder as builder_module
from trading_rl.envs.builder import (
    AlgorithmicEnvironmentBuilder,
    BackendResolutionPolicy,
    CommonEnvParams,
    EnvBuildParams,
    GymTradingEnvParams,
    StreamingEnvParams,
    TradingEnvParams,
)
from trading_rl.envs.tradingenvxy_wrapper import GymnasiumTradingEnvWrapper
from trading_rl.rewards import reward_function


class _FakeTradingEnv:
    observation_space = SimpleNamespace(shape=(1,))
    action_space = SimpleNamespace()
    broker = None

    def reset(self):
        return np.array([0.0], dtype=np.float32)

    def step(self, action):
        return np.array([1.0], dtype=np.float32), 2.0, False, {}


def test_non_streaming_wrapper_applies_change_action_penalty() -> None:
    env = GymnasiumTradingEnvWrapper(
        _FakeTradingEnv(),
        action_penalty_lambda=0.5,
        action_penalty_type="change_quadratic",
    )
    env.reset()

    assert env.step(np.array([0.4]))[1] == pytest.approx(2.0 - 0.5 * 0.4**2)
    assert env.step(np.array([0.6]))[1] == pytest.approx(2.0 - 0.5 * 0.2**2)


def _params(algorithm: str = "PPO", backend: str | None = None) -> EnvBuildParams:
    """Minimal EnvBuildParams for tests."""
    return EnvBuildParams(
        common=CommonEnvParams(
            env_name="test-env",
            positions=[-1, 0, 1],
            trading_fees=0.0,
            borrow_interest_rate=0.0,
            reward_type="log_return",
            reward_eta=0.01,
            reward_scale=1.0,
            backend=backend,
            seed=123,
        ),
        algorithm=algorithm,
        trading_env=TradingEnvParams(
            feature_columns=None,
            price_column="close",
            initial_portfolio_value=100_000.0,
            include_position_feature=False,
            obs_clip=5.0,
            action_penalty_lambda=0.0,
            action_penalty_type="quadratic",
        ),
        gym_trading=GymTradingEnvParams(
            continuous_action_thresholds=[-0.25, 0.25],
            device="cpu",
        ),
        streaming=StreamingEnvParams(
            memmap_dir=None,
            streaming_episode_length=12,
        ),
    )


def _df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "volume": [1_000.0, 1_100.0, 1_200.0],
        }
    )


@pytest.mark.parametrize(
    "backend", ["gym_trading_env.discrete", "gym_trading_env.continuous"]
)
def test_gym_trading_env_honours_feature_columns_1407(backend: str) -> None:
    n = 20
    rng = np.random.default_rng(0)
    close = 100.0 + np.cumsum(rng.normal(size=n))
    df = pd.DataFrame(
        {
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.full(n, 1_000.0),
            "feature_a": rng.normal(size=n),
            "feature_b": rng.normal(size=n),
            "feature_c": rng.normal(size=n),
        },
        index=pd.date_range("2024-01-01", periods=n, freq="1min"),
    )
    params = _params("PPO", backend)
    params = dataclasses.replace(
        params,
        trading_env=dataclasses.replace(
            params.trading_env, feature_columns=["feature_a"]
        ),
    )
    env = AlgorithmicEnvironmentBuilder().create(df, params, use_memmap=False)
    obs = env.reset()["observation"]
    # one configured feature + the two env-dynamic ones
    assert obs.shape[-1] == 3


@pytest.mark.parametrize(
    "backend", ["gym_trading_env.discrete", "gym_trading_env.continuous"]
)
def test_gym_trading_env_honours_obs_clip_1464(backend: str) -> None:
    n = 20
    close = 100.0 + np.arange(n, dtype=float)
    df = pd.DataFrame(
        {
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.full(n, 1_000.0),
            "feature_a": np.full(n, 50.0),
        },
        index=pd.date_range("2024-01-01", periods=n, freq="1min"),
    )
    env = AlgorithmicEnvironmentBuilder().create(
        df, _params("PPO", backend), use_memmap=False
    )
    obs = env.reset()["observation"]
    # feature_a is clipped to obs_clip=5.0; the dynamic position features are <= 1
    assert float(obs.abs().max()) == 5.0


def test_gym_trading_env_rejects_unknown_feature_columns_1466() -> None:
    n = 20
    close = 100.0 + np.arange(n, dtype=float)
    df = pd.DataFrame(
        {
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.full(n, 1_000.0),
            "feature_a": np.zeros(n),
        },
        index=pd.date_range("2024-01-01", periods=n, freq="1min"),
    )
    params = _params("PPO", "gym_trading_env.discrete")
    params = dataclasses.replace(
        params,
        trading_env=dataclasses.replace(
            params.trading_env, feature_columns=["feature_a", "feature_typo"]
        ),
    )
    with pytest.raises(ValueError, match="feature_typo"):
        AlgorithmicEnvironmentBuilder().create(df, params, use_memmap=False)


def test_gym_trading_env_rejects_runtime_feature_position_1730() -> None:
    # gym_trading_env has no runtime position column; accepting the name
    # dropped it silently and broke explainability's name count.
    n = 20
    close = 100.0 + np.arange(n, dtype=float)
    df = pd.DataFrame(
        {
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.full(n, 1_000.0),
            "feature_a": np.zeros(n),
        },
        index=pd.date_range("2024-01-01", periods=n, freq="1min"),
    )
    params = _params("PPO", "gym_trading_env.discrete")
    params = dataclasses.replace(
        params,
        trading_env=dataclasses.replace(
            params.trading_env, feature_columns=["feature_a", "feature_position"]
        ),
    )
    with pytest.raises(ValueError, match="feature_position"):
        AlgorithmicEnvironmentBuilder().create(df, params, use_memmap=False)


class TestResolveBackend:
    def test_ppo_defaults_to_discrete(self):
        backend = AlgorithmicEnvironmentBuilder()._resolve_backend(_params("PPO"))
        assert backend == "gym_trading_env.discrete"

    def test_td3_defaults_to_continuous(self):
        backend = AlgorithmicEnvironmentBuilder()._resolve_backend(_params("TD3"))
        assert backend == "gym_trading_env.continuous"

    def test_ddpg_defaults_to_continuous(self):
        backend = AlgorithmicEnvironmentBuilder()._resolve_backend(_params("DDPG"))
        assert backend == "gym_trading_env.continuous"

    def test_td3_with_discrete_backend_raises(self):
        with pytest.raises(ValueError, match="TD3"):
            AlgorithmicEnvironmentBuilder()._resolve_backend(
                _params("TD3", "gym_trading_env.discrete")
            )

    def test_ddpg_with_discrete_backend_raises(self):
        with pytest.raises(ValueError, match="DDPG"):
            AlgorithmicEnvironmentBuilder()._resolve_backend(
                _params("DDPG", "gym_trading_env.discrete")
            )

    def test_td3_with_continuous_backend_accepted(self):
        backend = AlgorithmicEnvironmentBuilder()._resolve_backend(
            _params("TD3", "gym_trading_env.continuous")
        )
        assert backend == "gym_trading_env.continuous"

    def test_td3_with_tradingenv_backend_accepted(self):
        backend = AlgorithmicEnvironmentBuilder()._resolve_backend(
            _params("TD3", "tradingenv")
        )
        assert backend == "tradingenv"

    def test_ppo_explicit_backend_overrides_default(self):
        backend = AlgorithmicEnvironmentBuilder()._resolve_backend(
            _params("PPO", "tradingenv")
        )
        assert backend == "tradingenv"

    def test_lowercase_td3_enforced(self):
        """Algorithm matching must be case-insensitive."""
        backend = AlgorithmicEnvironmentBuilder()._resolve_backend(_params("td3"))
        assert backend == "gym_trading_env.continuous"

    def test_lowercase_ddpg_raises_for_discrete(self):
        with pytest.raises(ValueError, match="ddpg"):
            AlgorithmicEnvironmentBuilder()._resolve_backend(
                _params("ddpg", "gym_trading_env.discrete")
            )

    def test_no_explicit_backend_ppo_uses_default_builder_backend(self):
        builder = AlgorithmicEnvironmentBuilder(default_backend="tradingenv")
        backend = builder._resolve_backend(_params("PPO"))
        assert backend == "tradingenv"

    def test_custom_policy_can_add_algorithm_default_without_builder_change(self):
        policy = BackendResolutionPolicy(
            algorithm_defaults={"MODEL_BASED": EnvBackend.TRADINGENV},
        )
        builder = AlgorithmicEnvironmentBuilder(backend_policy=policy)

        backend = builder._resolve_backend(_params("MODEL_BASED"))

        assert backend == "tradingenv"

    def test_custom_policy_can_constrain_algorithm_backends(self):
        policy = BackendResolutionPolicy(
            allowed_backends={"MODEL_BASED": frozenset({EnvBackend.TRADINGENV})},
        )
        builder = AlgorithmicEnvironmentBuilder(backend_policy=policy)

        with pytest.raises(ValueError, match="MODEL_BASED"):
            builder._resolve_backend(
                _params("MODEL_BASED", EnvBackend.GYM_TRADING_CONTINUOUS)
            )


class TestCreate:
    def test_create_uses_backend_environment_when_memmap_disabled(self, monkeypatch):
        builder = AlgorithmicEnvironmentBuilder()
        params = _params("PPO", "tradingenv")
        df = _df()
        calls = []

        def fail_resolve_memmap_paths(_params):
            raise AssertionError("use_memmap=False should not inspect memmap paths")

        def fake_create_non_streaming_env(d, p, backend):
            calls.append({"df": d, "params": p, "backend": backend})
            return "batch-env"

        monkeypatch.setattr(builder, "_resolve_memmap_paths", fail_resolve_memmap_paths)
        monkeypatch.setattr(
            builder, "_create_non_streaming_env", fake_create_non_streaming_env
        )

        env = builder.create(df, params, use_memmap=False)

        assert env == "batch-env"
        assert calls == [{"df": df, "params": params, "backend": "tradingenv"}]

    def test_create_uses_streaming_environment_when_memmaps_exist(self, monkeypatch):
        builder = AlgorithmicEnvironmentBuilder()
        params = _params("TD3", "gym_trading_env.continuous")
        df = _df()
        memmap_paths = [object()]
        streaming_calls = []

        def fake_create_non_streaming_env(d, p, backend):
            raise AssertionError("memmap paths should route to streaming env")

        def fake_create_streaming_env(paths, p):
            streaming_calls.append((paths, p))
            return "streaming-env"

        monkeypatch.setattr(
            builder, "_resolve_memmap_paths", lambda _params: memmap_paths
        )
        monkeypatch.setattr(builder, "_create_streaming_env", fake_create_streaming_env)
        monkeypatch.setattr(
            builder, "_create_non_streaming_env", fake_create_non_streaming_env
        )

        env = builder.create(df, params)

        assert env == "streaming-env"
        assert streaming_calls == [(memmap_paths, params)]


class TestCreateStreamingEnv:
    def test_create_streaming_env_builds_gym_streaming_env(self, monkeypatch):
        import trading_rl.envs.streaming_env as streaming_module

        calls = {"streaming": [], "gym": [], "transformed": [], "step_counter": 0}

        class FakeStreamingTradingEnv(gym.Env):
            def __init__(self, **kwargs):
                calls["streaming"].append(kwargs)

        class FakeStepCounter:
            def __init__(self):
                calls["step_counter"] += 1

        def fake_gym_wrapper(env):
            calls["gym"].append(env)
            return ("gym", env)

        def fake_transformed_env(env, transform):
            calls["transformed"].append((env, transform))
            return ("transformed", env, transform)

        monkeypatch.setattr(
            streaming_module, "StreamingTradingEnv", FakeStreamingTradingEnv
        )
        monkeypatch.setattr(builder_module, "StepCounter", FakeStepCounter)
        monkeypatch.setattr(builder_module, "GymWrapper", fake_gym_wrapper)
        monkeypatch.setattr(builder_module, "TransformedEnv", fake_transformed_env)

        params = _params("PPO", EnvBackend.GYM_TRADING_DISCRETE)
        result = AlgorithmicEnvironmentBuilder()._create_streaming_env(
            ["memmap"], params
        )

        assert result[0] == "transformed"
        assert calls["streaming"] == [
            {
                "memmap_paths": ["memmap"],
                "episode_length": 12,
                "seed": 123,
                "obs_clip": 5.0,
                "name": "test-env",
                "positions": [-1, 0, 1],
                "initial_position": 0,
                "trading_fees": 0.0,
                "borrow_interest_rate": 0.0,
                "reward_function": reward_function,
            }
        ]
        assert len(calls["gym"]) == 1
        assert calls["step_counter"] == 1
        assert len(calls["transformed"]) == 1

    def test_create_streaming_env_adds_continuous_action_mapping(self, monkeypatch):
        import trading_rl.continuous_action_wrapper as continuous_module
        import trading_rl.envs.streaming_env as streaming_module

        transforms = []
        action_maps = []

        class FakeStreamingTradingEnv(gym.Env):
            def __init__(self, **_kwargs):
                pass

        class FakeStepCounter:
            pass

        class FakeContinuousToDiscreteAction:
            def __init__(self, **kwargs):
                action_maps.append(kwargs)

        def fake_transformed_env(env, transform):
            transforms.append(transform)
            return ("transformed", env, transform)

        monkeypatch.setattr(
            streaming_module, "StreamingTradingEnv", FakeStreamingTradingEnv
        )
        monkeypatch.setattr(builder_module, "StepCounter", FakeStepCounter)
        monkeypatch.setattr(
            continuous_module,
            "ContinuousToDiscreteAction",
            FakeContinuousToDiscreteAction,
        )
        monkeypatch.setattr(builder_module, "GymWrapper", lambda env: ("gym", env))
        monkeypatch.setattr(builder_module, "TransformedEnv", fake_transformed_env)

        params = _params("TD3", EnvBackend.GYM_TRADING_CONTINUOUS)
        AlgorithmicEnvironmentBuilder()._create_streaming_env(["memmap"], params)

        assert action_maps == [
            {
                "discrete_actions": [-1, 0, 1],
                "thresholds": [-0.25, 0.25],
                "device": "cpu",
            }
        ]
        assert isinstance(transforms[0], FakeContinuousToDiscreteAction)
        assert isinstance(transforms[1], FakeStepCounter)

    def test_create_streaming_env_delegates_tradingenv_backend(self, monkeypatch):
        builder = AlgorithmicEnvironmentBuilder()
        params = _params("TD3", EnvBackend.TRADINGENV)
        calls = []

        def fake_create_streaming_tradingenv(paths, episode_length, p):
            calls.append((paths, episode_length, p))
            return "streaming-tradingenv"

        monkeypatch.setattr(
            builder,
            "_create_streaming_tradingenv",
            fake_create_streaming_tradingenv,
        )

        result = builder._create_streaming_env(["memmap"], params)

        assert result == "streaming-tradingenv"
        assert calls == [(["memmap"], 12, params)]

    def test_every_backend_is_registered_with_existing_builders(self):
        """A new EnvBackend must come with its construction methods (#496)."""
        from trading_rl.constants import EnvBackend

        builders = AlgorithmicEnvironmentBuilder._BACKENDS
        assert set(builders) == set(EnvBackend)
        for entry in builders.values():
            for name in filter(None, (entry.in_memory, entry.streaming)):
                assert callable(getattr(AlgorithmicEnvironmentBuilder, name))

    def test_create_streaming_env_rejects_unsupported_backend(self):
        params = _params("PPO", EnvBackend.GYM_ANYTRADING_FOREX)

        with pytest.raises(ValueError, match="memmap streaming is not supported"):
            AlgorithmicEnvironmentBuilder()._create_streaming_env(["memmap"], params)

    def test_create_streaming_tradingenv_forwards_runtime_and_reward_config(
        self, monkeypatch
    ):
        import trading_rl.envs.tradingenvxy_wrapper as xy_module

        calls = {"xy": [], "gym": [], "transformed": []}

        class FakeStreamingTradingEnvXY:
            def __init__(self, **kwargs):
                calls["xy"].append(kwargs)

        class FakeStepCounter:
            pass

        def fake_gym_wrapper(env):
            calls["gym"].append(env)
            return ("gym", env)

        def fake_transformed_env(env, transform):
            calls["transformed"].append((env, transform))
            return ("transformed", env, transform)

        monkeypatch.setattr(
            xy_module,
            "StreamingTradingEnvXY",
            FakeStreamingTradingEnvXY,
        )
        monkeypatch.setattr(builder_module, "StepCounter", FakeStepCounter)
        monkeypatch.setattr(builder_module, "GymWrapper", fake_gym_wrapper)
        monkeypatch.setattr(builder_module, "TransformedEnv", fake_transformed_env)

        memmap = SimpleNamespace(
            columns=["close", "feature_signal", "feature_position"]
        )
        params = EnvBuildParams(
            common=CommonEnvParams(
                env_name="test-env",
                positions=[-1, 0, 1],
                trading_fees=0.0002,
                borrow_interest_rate=0.0,
                reward_type=RewardType.DIFFERENTIAL_SHARPE,
                reward_eta=0.07,
                reward_scale=2.5,
                backend=EnvBackend.TRADINGENV,
                seed=123,
            ),
            algorithm="TD3",
            trading_env=TradingEnvParams(
                feature_columns=["feature_signal", "feature_position"],
                price_column="mid_price",
                initial_portfolio_value=25_000.0,
                include_position_feature=True,
                obs_clip=3.0,
                action_penalty_lambda=0.0,
                action_penalty_type="quadratic",
            ),
            gym_trading=GymTradingEnvParams(
                continuous_action_thresholds=[-0.25, 0.25],
                device="cpu",
            ),
            streaming=StreamingEnvParams(
                memmap_dir=None,
                streaming_episode_length=12,
            ),
        )

        result = AlgorithmicEnvironmentBuilder()._create_streaming_tradingenv(
            [memmap],
            episode_length=12,
            params=params,
        )

        assert result[0] == "transformed"
        assert calls["xy"] == [
            {
                "memmap_paths": [memmap],
                "episode_length": 12,
                "feature_columns": ["feature_signal"],
                "price_column": "mid_price",
                "initial_cash": 25_000.0,
                "fee": 0.0002,
                "reward_type": RewardType.DIFFERENTIAL_SHARPE,
                "reward_eta": 0.07,
                "reward_scale": 2.5,
                "runtime_feature_columns": ["feature_position"],
                "obs_clip": 3.0,
                "seed": 123,
                "action_penalty_lambda": 0.0,
                "action_penalty_type": "quadratic",
                "legacy_bankruptcy_reward": False,
                "execution_price": "mid",
                "bid_column": "bid_px_00",
                "ask_column": "ask_px_00",
                "obs_latency": None,
                "exec_latency": None,
                "action_every_n_steps": 1,
            }
        ]
        assert isinstance(calls["gym"][0], FakeStreamingTradingEnvXY)
        assert isinstance(calls["transformed"][0][1], FakeStepCounter)


class TestResolveHistoryRewardFunction:
    """Regression coverage for the shared gym_trading_env reward dispatch.

    Previously, _create_non_streaming_env and _create_streaming_env each
    hardcoded `reward_function=reward_function` independently, silently
    ignoring reward_type for any value other than log_return. Both now
    route through _resolve_history_reward_function.
    """

    def _dsr_params(self, backend: str) -> EnvBuildParams:
        import dataclasses

        params = _params("TD3", backend)
        return dataclasses.replace(
            params,
            common=dataclasses.replace(
                params.common, reward_type=RewardType.DIFFERENTIAL_SHARPE
            ),
        )

    def test_returns_log_return_function_for_log_return_reward_type(self):
        builder = AlgorithmicEnvironmentBuilder()
        params = _params("PPO", EnvBackend.GYM_TRADING_DISCRETE)

        resolved = builder._resolve_history_reward_function(params)

        assert resolved is reward_function

    def test_non_streaming_env_raises_clear_error_for_unsupported_reward_type(
        self, monkeypatch
    ):
        builder = AlgorithmicEnvironmentBuilder()
        params = self._dsr_params(EnvBackend.GYM_TRADING_DISCRETE)
        df = _df()

        with pytest.raises(ValueError, match="differential_sharpe"):
            builder._create_non_streaming_env(
                df, params, EnvBackend.GYM_TRADING_DISCRETE
            )

    def test_streaming_env_raises_clear_error_for_unsupported_reward_type(
        self, monkeypatch
    ):
        import trading_rl.envs.streaming_env as streaming_module

        monkeypatch.setattr(
            streaming_module, "StreamingTradingEnv", lambda **_kwargs: None
        )
        builder = AlgorithmicEnvironmentBuilder()
        params = self._dsr_params(EnvBackend.GYM_TRADING_CONTINUOUS)

        with pytest.raises(ValueError, match="differential_sharpe"):
            builder._create_streaming_env(["memmap"], params)


class TestNeutralInitialPosition:
    """Regression tests for #437: episodes must start flat/neutral (HOLD=0)."""

    def test_neutral_position_picks_hold_from_default_positions(self):
        from trading_rl.envs.builder import _neutral_position

        assert _neutral_position([-1, 0, 1]) == 0
        assert _neutral_position([0, 1]) == 0

    def test_neutral_position_falls_back_to_first_entry_when_no_hold(self):
        from trading_rl.envs.builder import _neutral_position

        # Degenerate config without a HOLD entry: gym_trading_env requires
        # initial_position to be a member of `positions`, so a bare 0
        # fallback would be invalid here — fall back to positions[0].
        assert _neutral_position([-1, 1]) == -1
        assert _neutral_position([1, -1]) == 1


def test_backends_without_latency_support_reject_latency_and_throttling():
    """Issue #913: only tradingenv honours these; others silently ignored them."""
    from trading_rl.envs.builder import _reject_unsupported_execution_params

    def _params(trading_env=None, **streaming):
        trading_env = trading_env or {}
        base = {
            "obs_latency_ticks": 0,
            "exec_latency_ticks": 0,
            "obs_latency_us": 0.0,
            "exec_latency_us": 0.0,
            "action_every_n_steps": 1,
        }
        return SimpleNamespace(
            streaming=SimpleNamespace(**{**base, **streaming}),
            trading_env=TradingEnvParams(**trading_env),
        )

    _reject_unsupported_execution_params(_params(), "gym_trading")
    with pytest.raises(ValueError, match="exec_latency_ticks"):
        _reject_unsupported_execution_params(
            _params(exec_latency_ticks=5), "gym_trading"
        )
    with pytest.raises(ValueError, match="action_every_n_steps"):
        _reject_unsupported_execution_params(
            _params(action_every_n_steps=10), "gym_anytrading"
        )
    for ignored in (
        {"action_penalty_lambda": 5.0},
        {"execution_price": "bid_ask"},
        {"include_position_feature": True},
    ):
        with pytest.raises(ValueError, match=next(iter(ignored))):
            _reject_unsupported_execution_params(
                _params(trading_env=ignored), "gym_trading"
            )


def test_neutral_position_keeps_fractional_entries_1065():
    from trading_rl.envs.builder import _neutral_position

    assert _neutral_position([-0.5, 0.5, 1]) == -0.5
    assert _neutral_position([-0.5, 0, 0.5]) == 0


def test_streaming_tradingenv_treats_listed_feature_position_as_runtime_1067(
    monkeypatch,
):
    import trading_rl.envs.tradingenvxy_wrapper as xy_module

    captured = {}

    class FakeXY:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(xy_module, "StreamingTradingEnvXY", FakeXY)
    monkeypatch.setattr(builder_module, "GymWrapper", lambda env: env)
    monkeypatch.setattr(builder_module, "TransformedEnv", lambda env, t: env)
    monkeypatch.setattr(builder_module, "StepCounter", lambda: None)

    params = _params("TD3", EnvBackend.TRADINGENV)
    params = dataclasses.replace(
        params,
        trading_env=dataclasses.replace(
            params.trading_env, feature_columns=["feature_a", "feature_position"]
        ),
    )
    assert params.trading_env.include_position_feature is False

    AlgorithmicEnvironmentBuilder()._create_streaming_tradingenv(
        [SimpleNamespace(columns=["close", "feature_a"])], 12, params
    )

    assert captured["feature_columns"] == ["feature_a"]
    assert captured["runtime_feature_columns"] == ["feature_position"]


@pytest.mark.parametrize("streaming", [False, True])
def test_tradingenv_rejects_nonzero_borrow_interest_1068(streaming):
    params = _params("TD3", EnvBackend.TRADINGENV)
    params = dataclasses.replace(
        params, common=dataclasses.replace(params.common, borrow_interest_rate=1e-4)
    )
    builder = AlgorithmicEnvironmentBuilder()
    with pytest.raises(ValueError, match="borrow_interest_rate"):
        if streaming:
            builder._create_streaming_tradingenv(
                [SimpleNamespace(columns=["feature_a"])], 12, params
            )
        else:
            builder._create_tradingenv(_df(), params, EnvBackend.TRADINGENV)


def _empty_feature_selection_setup(tmp_path, include_position: bool):
    from trading_rl.config import ExperimentConfig
    from trading_rl.data_loading import save_symbol_memmap

    n = 50
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "close": 100 + np.arange(n) * 0.1,
            "feature_a": rng.normal(size=n),
            "feature_b": rng.normal(size=n),
        },
        index=pd.date_range("2024-01-01", periods=n, freq="s"),
    )
    save_symbol_memmap(df, str(tmp_path), "0", symbol="AAA")
    cfg = ExperimentConfig()
    cfg.training.algorithm = "TD3"
    cfg.env.backend = "tradingenv"
    cfg.env.feature_columns = []
    cfg.env.include_position_feature = include_position
    cfg.env.streaming_episode_length = n
    cfg.data.memmap_dir = str(tmp_path)
    return df, EnvBuildParams.from_config(cfg)


def test_empty_feature_columns_agree_between_train_and_eval_1502(tmp_path) -> None:
    df, params = _empty_feature_selection_setup(tmp_path, include_position=True)
    builder = AlgorithmicEnvironmentBuilder()
    train = builder.create(df, params, use_memmap=True)
    evaluation = builder.create(df, params, use_memmap=False)
    # [] means "no static features": only the position feature is observed.
    assert train.observation_spec["observation"].shape[-1] == 1
    assert evaluation.observation_spec["observation"].shape[-1] == 1


def test_empty_feature_columns_without_runtime_feature_rejected_1502(tmp_path) -> None:
    df, params = _empty_feature_selection_setup(tmp_path, include_position=False)
    builder = AlgorithmicEnvironmentBuilder()
    with pytest.raises(ValueError, match="No observation feature columns"):
        builder.create(df, params, use_memmap=True)
    with pytest.raises(ValueError, match="No observation feature columns"):
        builder.create(df, params, use_memmap=False)
