"""Regression tests for the round-3 RL fixes."""

from __future__ import annotations

import numpy as np
import pandas as pd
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
