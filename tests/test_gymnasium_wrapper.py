"""Unit tests for GymnasiumTradingEnvWrapper, focusing on the bankrupt handler."""

from __future__ import annotations

from unittest.mock import MagicMock

import gymnasium as gym
import numpy as np
import pytest
from tradingenv.broker.broker import EndOfEpisodeError

from trading_rl.envs.tradingenvxy_wrapper import GymnasiumTradingEnvWrapper


def _wrapper_dict_obs() -> GymnasiumTradingEnvWrapper:
    """Wrapper whose observation_space is a Dict (shape is None) — like TradingEnv."""
    inner = MagicMock()
    inner.observation_space = gym.spaces.Dict(
        {"feat": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32)}
    )
    inner.action_space = gym.spaces.Box(
        low=-1.0, high=1.0, shape=(1,), dtype=np.float32
    )
    return GymnasiumTradingEnvWrapper(inner)


def _wrapper_box_obs() -> GymnasiumTradingEnvWrapper:
    """Wrapper whose observation_space is a Box (shape is not None)."""
    inner = MagicMock()
    inner.observation_space = gym.spaces.Box(
        low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
    )
    inner.action_space = gym.spaces.Box(
        low=-1.0, high=1.0, shape=(1,), dtype=np.float32
    )
    return GymnasiumTradingEnvWrapper(inner)


class TestBankruptHandler:
    def test_dict_obs_returns_zero_dict(self):
        """Regression: Dict space (shape=None) must not call np.zeros(None)."""
        wrapper = _wrapper_dict_obs()
        wrapper._env.step.side_effect = EndOfEpisodeError("bankrupt")
        obs, reward, terminated, truncated, info = wrapper.step(np.array([0.0]))

        assert isinstance(obs, dict), "observation must be a dict for Dict space"
        assert "feat" in obs
        np.testing.assert_allclose(obs["feat"], np.zeros(3, dtype=np.float32))
        # Non-legacy ruin is the log-return floor, below any surviving loss (#1469).
        assert reward == pytest.approx(np.log(1e-12))
        assert terminated is True
        assert truncated is False
        assert info.get("bankrupt") is True

    def test_box_obs_returns_zero_array(self):
        wrapper = _wrapper_box_obs()
        wrapper._env.step.side_effect = EndOfEpisodeError("bankrupt")
        obs, reward, terminated, truncated, info = wrapper.step(np.array([0.0]))

        assert isinstance(obs, np.ndarray)
        assert obs.shape == (4,)
        np.testing.assert_allclose(obs, np.zeros(4, dtype=np.float32))
        # Non-legacy ruin is the log-return floor, below any surviving loss (#1469).
        assert reward == pytest.approx(np.log(1e-12))
        assert terminated is True
        assert truncated is False
        assert info.get("bankrupt") is True

    def test_normal_step_passes_through(self):
        wrapper = _wrapper_box_obs()
        fake_obs = np.ones(4, dtype=np.float32) * 0.5
        wrapper._env.step.return_value = (fake_obs, 0.3, False, {"info_key": 1})
        obs, reward, terminated, truncated, _info = wrapper.step(np.array([0.5]))

        np.testing.assert_allclose(obs, fake_obs)
        assert reward == pytest.approx(0.3)
        assert terminated is False
        assert truncated is False

    def test_reset_returns_obs_and_info(self):
        wrapper = _wrapper_box_obs()
        wrapper._env.reset.return_value = np.ones(4, dtype=np.float32)
        obs, info = wrapper.reset()

        assert isinstance(obs, np.ndarray)
        assert isinstance(info, dict)


def test_step_after_episode_end_is_not_reported_as_bankruptcy():
    """Issue #942: EndOfEpisodeError with a solvent broker means stepping a
    finished episode, which must raise instead of returning reward -1."""
    from types import SimpleNamespace

    import pytest
    from tradingenv.broker.broker import EndOfEpisodeError

    from trading_rl.envs.tradingenvxy_wrapper import _raise_unless_bankrupt

    solvent = SimpleNamespace(
        broker=SimpleNamespace(net_liquidation_value=lambda raise_if_broke=True: 1e6)
    )
    broke = SimpleNamespace(
        broker=SimpleNamespace(net_liquidation_value=lambda raise_if_broke=True: -5.0)
    )
    with pytest.raises(RuntimeError, match="after the episode ended"):
        try:
            raise EndOfEpisodeError("done")
        except EndOfEpisodeError:
            _raise_unless_bankrupt(solvent)
    _raise_unless_bankrupt(broke)


class TestBankruptcyRewardUnits:
    """#1100: ruin reward lives in the same units as the scaled reward."""

    def _wrapper(self, **kw) -> GymnasiumTradingEnvWrapper:
        inner = MagicMock()
        inner.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32
        )
        inner.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
        inner.step.side_effect = EndOfEpisodeError("bankrupt")
        return GymnasiumTradingEnvWrapper(inner, reward_scale=1e4, **kw)

    def test_scaled_by_default(self):
        reward = self._wrapper().step(np.array([0.0]))[1]
        assert reward == pytest.approx(1e4 * np.log(1e-12))

    def test_legacy_flag_keeps_fixed_minus_one(self):
        reward = self._wrapper(legacy_bankruptcy_reward=True).step(np.array([0.0]))[1]
        assert reward == pytest.approx(-1.0)

    def test_flag_reaches_env_build_params(self):
        from trading_rl.config import ExperimentConfig
        from trading_rl.envs import EnvBuildParams

        cfg = ExperimentConfig()
        assert not EnvBuildParams.from_config(cfg).trading_env.legacy_bankruptcy_reward
        cfg.env.legacy_bankruptcy_reward = True
        assert EnvBuildParams.from_config(cfg).trading_env.legacy_bankruptcy_reward
