"""Unit tests for trading_rl.evaluation.explainability.

Prior test references to "explainability" elsewhere in the suite only
stub or disable RLInterpretabilityAnalyzer for pipeline smoke tests --
none exercise the actual permutation/integrated-gradients computation.
These tests use synthetic actors with a known dominant input feature
(all other feature weights zeroed) so a broken attribution pipeline
(wrong feature shuffled, wrong observation shape fed to Captum) fails
loudly instead of silently mis-ranking features that could land in the
thesis.
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict
from tensordict.nn import TensorDictModule

from trading_rl.evaluation.explainability import (
    ActorCaptumProxy,
    RLInterpretabilityAnalyzer,
)

FEATURE_NAMES = ["f0", "f1", "f2", "f3"]


class _LinearNet(nn.Module):
    """Deterministic linear map with a known per-feature weight vector, so
    the "correct" most-important feature is known ahead of time."""

    def __init__(self, weight: list[float]) -> None:
        super().__init__()
        self.linear = nn.Linear(len(weight), 1, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([weight]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def _dominant_feature_actor(
    dominant_idx: int, n_features: int = 4, weight_val: float = 5.0
):
    """A TensorDictModule actor whose output depends only on feature `dominant_idx`."""
    weight = [0.0] * n_features
    weight[dominant_idx] = weight_val
    net = _LinearNet(weight)
    return TensorDictModule(net, in_keys=["observation"], out_keys=["loc"])


def _analyzer_for(dominant_idx: int, n_features: int = 4) -> RLInterpretabilityAnalyzer:
    actor = _dominant_feature_actor(dominant_idx, n_features=n_features)
    trainer = SimpleNamespace(actor=actor)
    names = [f"f{i}" for i in range(n_features)]
    return RLInterpretabilityAnalyzer(trainer, feature_names=names)


# ---------------------------------------------------------------------------
# ActorCaptumProxy
# ---------------------------------------------------------------------------


def test_proxy_extracts_loc_when_present() -> None:
    net = _LinearNet([1.0, 2.0])
    actor = TensorDictModule(net, in_keys=["observation"], out_keys=["loc"])
    proxy = ActorCaptumProxy(actor)

    out = proxy(torch.tensor([[1.0, 1.0]]))

    assert torch.allclose(out, torch.tensor([[3.0]]))


def test_proxy_extracts_action_when_loc_absent() -> None:
    net = _LinearNet([1.0, 2.0])
    actor = TensorDictModule(net, in_keys=["observation"], out_keys=["action"])
    proxy = ActorCaptumProxy(actor)

    out = proxy(torch.tensor([[1.0, 1.0]]))

    assert torch.allclose(out, torch.tensor([[3.0]]))


def test_proxy_raises_when_neither_loc_nor_action_present() -> None:
    class _NoOutputActor(nn.Module):
        def forward(self, td: TensorDict) -> TensorDict:
            return td  # echoes input, contributes neither "loc" nor "action"

    proxy = ActorCaptumProxy(_NoOutputActor())

    with pytest.raises(ValueError, match=r"loc.*action"):
        proxy(torch.randn(3, 4))


# ---------------------------------------------------------------------------
# compute_global_importance (FeaturePermutation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dominant_idx", [0, 1, 2, 3])
def test_compute_global_importance_ranks_dominant_feature_first(
    dominant_idx: int,
) -> None:
    torch.manual_seed(0)
    analyzer = _analyzer_for(dominant_idx)
    obs_batch = torch.randn(64, 4)

    df = analyzer.compute_global_importance(obs_batch)

    assert df.iloc[0]["feature"] == f"f{dominant_idx}"
    # every non-dominant feature has zero effect on a linear model with
    # zero weight on it, so it should be far below the dominant feature
    other_importance = df[df["feature"] != f"f{dominant_idx}"]["importance"]
    assert (other_importance < df.iloc[0]["importance"]).all()
    assert other_importance.abs().max() < 1e-6


def test_compute_global_importance_returns_sorted_descending() -> None:
    torch.manual_seed(0)
    analyzer = _analyzer_for(dominant_idx=2)
    obs_batch = torch.randn(32, 4)

    df = analyzer.compute_global_importance(obs_batch)

    assert list(df["importance"]) == sorted(df["importance"], reverse=True)
    assert set(df["feature"]) == set(FEATURE_NAMES)


# ---------------------------------------------------------------------------
# compute_global_ig (IntegratedGradients)
# ---------------------------------------------------------------------------


def test_compute_global_ig_ranks_dominant_feature_first() -> None:
    torch.manual_seed(0)
    analyzer = _analyzer_for(dominant_idx=1)
    # offset from zero baseline so IG has a non-trivial path integral
    obs_batch = torch.randn(64, 4) + 2.0

    df = analyzer.compute_global_ig(obs_batch)

    assert df.iloc[0]["feature"] == "f1"
    other_importance = df[df["feature"] != "f1"]["importance"]
    assert other_importance.abs().max() < 1e-6


# ---------------------------------------------------------------------------
# compute_local_attribution
# ---------------------------------------------------------------------------


def test_compute_local_attribution_matches_feature_names_and_dominant_feature() -> None:
    torch.manual_seed(0)
    analyzer = _analyzer_for(dominant_idx=3)
    obs_sample = torch.randn(1, 4) + 2.0

    df = analyzer.compute_local_attribution(obs_sample)

    assert list(df["feature"]) == FEATURE_NAMES
    dominant_row = df[df["feature"] == "f3"]
    other_rows = df[df["feature"] != "f3"]
    assert abs(dominant_row["attribution"].iloc[0]) > 0
    assert other_rows["attribution"].abs().max() < 1e-6


# ---------------------------------------------------------------------------
# quantify_interpretability
# ---------------------------------------------------------------------------


def test_quantify_interpretability_all_importance_in_one_feature() -> None:
    analyzer = _analyzer_for(dominant_idx=0)
    df = pd.DataFrame({"feature": FEATURE_NAMES, "importance": [100.0, 0.0, 0.0, 0.0]})

    metrics = analyzer.quantify_interpretability(df)

    assert metrics["interpretability_top_feature_count"] == 1.0
    assert metrics["interpretability_top_80_feature_ratio"] == pytest.approx(0.25)
    assert metrics["interpretability_sparsity"] == pytest.approx(0.75)


def test_quantify_interpretability_uniform_importance() -> None:
    analyzer = _analyzer_for(dominant_idx=0)
    df = pd.DataFrame(
        {"feature": FEATURE_NAMES, "importance": [25.0, 25.0, 25.0, 25.0]}
    )

    metrics = analyzer.quantify_interpretability(df)

    # uniform importance needs all 4 features to reach 80% cumulative share
    assert metrics["interpretability_top_feature_count"] == 4.0
    assert metrics["interpretability_top_80_feature_ratio"] == pytest.approx(1.0)
    assert metrics["interpretability_sparsity"] == pytest.approx(0.0)


def test_quantify_interpretability_concentrated_ranks_lower_top_feature_count_than_uniform() -> (
    None
):
    """A regression here (e.g. wrong cumulative-sum axis) would flip this
    monotonic relationship between concentration and top-feature count."""
    analyzer = _analyzer_for(dominant_idx=0)
    concentrated = pd.DataFrame(
        {"feature": FEATURE_NAMES, "importance": [100.0, 0.0, 0.0, 0.0]}
    )
    uniform = pd.DataFrame(
        {"feature": FEATURE_NAMES, "importance": [25.0, 25.0, 25.0, 25.0]}
    )

    concentrated_metrics = analyzer.quantify_interpretability(concentrated)
    uniform_metrics = analyzer.quantify_interpretability(uniform)

    assert (
        concentrated_metrics["interpretability_top_feature_count"]
        < uniform_metrics["interpretability_top_feature_count"]
    )


# ---------------------------------------------------------------------------
# plot_importance / plot_importance_merged (smoke tests)
# ---------------------------------------------------------------------------


def test_plot_importance_returns_ggplot_for_importance_and_attribution_columns() -> (
    None
):
    analyzer = _analyzer_for(dominant_idx=0)
    from plotnine import ggplot

    importance_df = pd.DataFrame(
        {"feature": FEATURE_NAMES, "importance": [4.0, 3.0, 2.0, 1.0]}
    )
    attribution_df = pd.DataFrame(
        {"feature": FEATURE_NAMES, "attribution": [4.0, 3.0, 2.0, 1.0]}
    )

    assert isinstance(analyzer.plot_importance(importance_df), ggplot)
    assert isinstance(analyzer.plot_importance(attribution_df), ggplot)


def test_plot_importance_merged_stacks_two_plots() -> None:
    analyzer = _analyzer_for(dominant_idx=0)
    df_permutation = pd.DataFrame(
        {"feature": FEATURE_NAMES, "importance": [4.0, 3.0, 2.0, 1.0]}
    )
    df_ig = pd.DataFrame({"feature": FEATURE_NAMES, "importance": [1.0, 2.0, 3.0, 4.0]})

    merged = analyzer.plot_importance_merged(df_permutation, df_ig)

    # plotnine's "/" (patchworklib-style) composition returns a stacked object,
    # not a plain ggplot -- just verify it builds without raising.
    assert merged is not None


def test_proxy_discrete_ppo_actor_is_deterministic_and_feature_sensitive() -> None:
    """A sampled one-hot action gave every feature the same permutation
    importance and broke IntegratedGradients (issue #977)."""
    from trading_rl.models import create_ppo_actor

    torch.manual_seed(0)
    actor = create_ppo_actor(n_obs=5, n_act=3, hidden_dims=[8])
    proxy = ActorCaptumProxy(actor)
    obs = torch.randn(16, 5)

    # MODE: repeated calls agree despite the actor's RANDOM default.
    assert torch.equal(proxy(obs), proxy(obs))

    analyzer = RLInterpretabilityAnalyzer(
        SimpleNamespace(actor=actor), [f"f{i}" for i in range(5)]
    )
    # IG used to raise "Target not provided" on the multi-element output.
    df = analyzer.compute_global_ig(obs)
    assert len(df) == 5
    assert (df["importance"] > 0).any()


def test_proxy_handles_tanh_normal_actor_without_mode():
    """#1265: TanhNormal has no analytical mode; the proxy must fall back to loc."""
    from tensordict.nn import NormalParamExtractor
    from torchrl.modules import ProbabilisticActor, TanhNormal

    net = nn.Sequential(nn.Linear(3, 2), NormalParamExtractor())
    module = TensorDictModule(net, in_keys=["observation"], out_keys=["loc", "scale"])
    actor = ProbabilisticActor(
        module,
        in_keys=["loc", "scale"],
        distribution_class=TanhNormal,
        return_log_prob=False,
    )
    proxy = ActorCaptumProxy(actor, "observation")
    out = proxy(torch.randn(5, 3))
    assert out.shape[0] == 5 and torch.isfinite(out).all()


def test_proxy_windowed_observation_uses_leading_axis_as_batch() -> None:
    """gym_anytrading obs [T, window, n_features] must not make window a batch dim (#1484)."""
    from trading_rl.models import create_ppo_actor

    torch.manual_seed(0)
    actor = create_ppo_actor(n_obs=24, n_act=2, hidden_dims=[8], obs_ndim=2)
    proxy = ActorCaptumProxy(actor)
    obs = torch.randn(5, 24, 1)
    assert proxy(obs).shape == (5, 1)

    analyzer = RLInterpretabilityAnalyzer(SimpleNamespace(actor=actor), ["f0"])
    assert len(analyzer.compute_global_importance(obs)) == 1
    assert len(analyzer.compute_global_ig(obs)) == 1


def _stepped_recurrent_episode(n_steps: int = 20, n_obs: int = 3):
    """GRU actor stepped like env.rollout, recording state, is_init and loc."""
    from torchrl.data import Bounded

    from trading_rl.models import RECURRENT_STATE_KEY, create_recurrent_ppo_actor

    torch.manual_seed(0)
    spec = Bounded(low=-1.0, high=1.0, shape=(1,))
    actor = create_recurrent_ppo_actor(n_obs, 1, [16], spec=spec)
    backbone = actor.module[0]
    # A trained-scale head, so a wrong memory visibly changes the output.
    nn.init.normal_(backbone.head.weight, std=1.0)

    obs = torch.randn(n_steps, n_obs)
    state = torch.randn(1, 16)  # leftover memory, discarded at is_init
    states, is_init, locs = [], [], []
    for t in range(n_steps):
        td = TensorDict(
            {
                "observation": obs[t],
                RECURRENT_STATE_KEY: state,
                "is_init": torch.tensor([t == 0]),
            },
            [],
        )
        out = backbone(td)
        states.append(state.clone())
        is_init.append(torch.tensor([t == 0]))
        locs.append(out["loc"].detach().clone())
        state = out["next", RECURRENT_STATE_KEY]
    rollout = TensorDict(
        {
            "observation": obs,
            RECURRENT_STATE_KEY: torch.stack(states),
            "is_init": torch.stack(is_init),
        },
        [n_steps],
    )
    return actor, rollout, torch.stack(locs)


def test_recurrent_actor_is_attributed_with_recorded_state() -> None:
    """#1686: rows must be scored with the memory the agent acted with."""
    from trading_rl.evaluation.explainability import recorded_recurrent_state

    actor, rollout, acted_locs = _stepped_recurrent_episode()
    state = recorded_recurrent_state(rollout)
    proxy = ActorCaptumProxy(actor)
    with torch.no_grad():
        attributed = proxy(rollout["observation"], state)
    torch.testing.assert_close(attributed, acted_locs, atol=1e-5, rtol=1e-5)

    analyzer = RLInterpretabilityAnalyzer(
        SimpleNamespace(actor=actor), ["f0", "f1", "f2"]
    )
    assert analyzer.requires_recurrent_state
    obs = rollout["observation"]
    assert len(analyzer.compute_global_importance(obs, state)) == 3
    assert len(analyzer.compute_global_ig(obs, state)) == 3


def test_recurrent_actor_without_state_is_refused() -> None:
    """#1686: a zero-memory policy the agent never runs must not be scored."""
    actor, rollout, _ = _stepped_recurrent_episode()
    analyzer = RLInterpretabilityAnalyzer(
        SimpleNamespace(actor=actor), ["f0", "f1", "f2"]
    )
    with pytest.raises(ValueError, match="recurrent"):
        analyzer.compute_global_importance(rollout["observation"])


def test_permutation_importance_refuses_single_row() -> None:
    """#1687: permuting one row is the identity and gave all-zero importance."""
    analyzer = _analyzer_for(dominant_idx=0)
    with pytest.raises(ValueError, match="at least 2 observations"):
        analyzer.compute_global_importance(torch.randn(1, 4))


@pytest.mark.parametrize("n_steps", [0, 1])
def test_config_rejects_explainability_n_steps_below_two(n_steps: int) -> None:
    """#1687: explainability.n_steps must leave rows to permute across."""
    from trading_rl.config import ExperimentConfig, _validate_experiment_config

    cfg = ExperimentConfig()
    cfg.explainability.enabled = True
    cfg.explainability.n_steps = n_steps
    with pytest.raises(ValueError, match=r"explainability\.n_steps"):
        _validate_experiment_config(cfg, check_run_length=False)
