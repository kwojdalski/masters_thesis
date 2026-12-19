"""Explainability and interpretability for trading RL using Captum."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from captum.attr import FeaturePermutation, IntegratedGradients
from plotnine import (
    aes,
    coord_flip,
    geom_col,
    ggplot,
    labs,
)
from tensordict import TensorDict
from tensordict.nn import InteractionType, set_interaction_type

from logger import get_logger
from trading_rl.evaluation.thesis_theme import thesis_theme
from trading_rl.models import RECURRENT_STATE_KEY

logger = get_logger(__name__)


def recorded_recurrent_state(rollout: Any) -> torch.Tensor | None:
    """Hidden state each rollout row was acted on with, or None if not recorded.

    Rows flagged ``is_init`` started an episode from a zero state, so their
    recorded state is zeroed to match what the policy actually used.

    Args:
        rollout: Rollout TensorDict (or mapping) from ``env.rollout``.

    Returns:
        Tensor ``[T, layers, width]`` or None for non-recurrent rollouts.
    """
    keys = rollout.keys()
    if RECURRENT_STATE_KEY not in keys:
        return None
    state = rollout[RECURRENT_STATE_KEY]
    if "is_init" in keys:
        is_init = rollout["is_init"].reshape(-1).bool()
        state = state.masked_fill(is_init.view(-1, *([1] * (state.ndim - 1))), 0.0)
    return state


class ActorCaptumProxy(nn.Module):
    """
    A proxy wrapper that converts TensorDict-based TorchRL actors
    to standard tensor-in/tensor-out modules for Captum.
    """

    def __init__(self, actor: Any, observation_key: str = "observation"):
        super().__init__()
        self.actor = actor
        self.observation_key = observation_key

    def forward(
        self, obs_tensor: torch.Tensor, recurrent_state: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Captum calls this with a raw tensor.
        We wrap it in a TensorDict, call the actor, and return the action/mean.

        Args:
            obs_tensor: Observations, ``[batch, *obs_shape]``.
            recurrent_state: Per-row hidden state the agent acted with, for
                recurrent actors. Passed by Captum as an additional forward
                argument, so it is held fixed and not attributed.
        """
        # Captum always passes [batch, *obs_shape]; only the leading axis is the
        # batch. Using shape[:-1] would treat a gym_anytrading observation window
        # [T, window, n_features] as batch dims and break the actor output (#1484).
        td = TensorDict(
            {self.observation_key: obs_tensor}, batch_size=obs_tensor.shape[:1]
        )
        if recurrent_state is not None:
            td.set(RECURRENT_STATE_KEY, recurrent_state)

        # MODE so a stochastic actor returns its deterministic output instead of
        # a random draw, which would give every feature the same importance.
        try:
            with set_interaction_type(InteractionType.MODE):
                result_td = self.actor(td)
        except RuntimeError:
            # TanhNormal has no analytical mode and raises. Its ``loc`` is
            # written regardless of how the action is drawn and does not depend
            # on the draw, so attribute that (#1265).
            with set_interaction_type(InteractionType.RANDOM):
                result_td = self.actor(td)

        # We want to attribute the distribution 'loc' (mean) for continuous actors.
        if "loc" in result_td.keys():
            return result_td["loc"]
        if "probs" in result_td.keys():
            # Discrete actors: a sampled one-hot action is non-differentiable and
            # random. Use the expected action index, which is smooth in the
            # observation and a single output per sample (Captum needs that when
            # no target is given).
            probs = result_td["probs"]
            idx = torch.arange(probs.shape[-1], dtype=probs.dtype, device=probs.device)
            return (probs * idx).sum(dim=-1, keepdim=True)
        if "action" in result_td.keys():
            return result_td["action"].float()

        raise ValueError(
            "Actor output TensorDict must contain 'loc', 'probs' or 'action' for attribution."
        )


class RLInterpretabilityAnalyzer:
    """
    Main class for post-mortem feature importance analysis.
    """

    def __init__(
        self,
        trainer: Any,
        feature_names: list[str],
        observation_key: str = "observation",
    ):
        self.trainer = trainer
        self.feature_names = feature_names
        self.proxy = ActorCaptumProxy(trainer.actor, observation_key)
        self.proxy.eval()
        actor = trainer.actor
        modules = actor.modules() if isinstance(actor, nn.Module) else []
        self.requires_recurrent_state = any(
            getattr(m, "requires_recurrent_state", False) for m in modules
        )

    def _forward_args(
        self, recurrent_state: torch.Tensor | None
    ) -> tuple[torch.Tensor] | None:
        """Captum additional forward args carrying the recorded hidden state.

        A recurrent actor scored without its state would be attributed from a
        zero memory, a policy the agent never runs (#1686), so refuse that.
        """
        if recurrent_state is None:
            if self.requires_recurrent_state:
                raise ValueError(
                    "explainability: the actor is recurrent; pass the rollout's "
                    "recorded recurrent_state so each row is scored with the "
                    "memory the agent acted with"
                )
            return None
        return (recurrent_state,)

    def compute_global_importance(
        self,
        obs_batch: torch.Tensor,
        recurrent_state: torch.Tensor | None = None,
    ) -> pd.DataFrame:
        """
        Use Feature Permutation to calculate global importance over a batch of data.
        This is the 'Lucarelli-style' analysis.

        Args:
            obs_batch: Observations, ``[batch, *obs_shape]``.
            recurrent_state: Per-row hidden state the agent acted with; required
                for recurrent actors.
        """
        # Permuting a single row is the identity, so Captum would report zero
        # importance for every feature instead of failing (#1687).
        if obs_batch.shape[0] < 2:
            raise ValueError(
                "permutation importance needs at least 2 observations, got "
                f"{obs_batch.shape[0]}"
            )
        logger.info("compute feature permutation importance")
        fp = FeaturePermutation(self.proxy)

        # Attribution shape will match obs_batch shape
        attributions = fp.attribute(
            obs_batch,
            target=None,
            additional_forward_args=self._forward_args(recurrent_state),
        )

        # Take the absolute mean across the batch (and time steps if present)
        # Assuming obs_batch is [batch, features] or [batch, time, features]
        importance = torch.abs(attributions).mean(
            dim=tuple(range(attributions.ndim - 1))
        )

        df = pd.DataFrame(
            {
                "feature": self.feature_names,
                "importance": importance.detach().cpu().numpy(),
            }
        )
        return df.sort_values("importance", ascending=False)

    def compute_global_ig(
        self,
        obs_batch: torch.Tensor,
        recurrent_state: torch.Tensor | None = None,
    ) -> pd.DataFrame:
        """
        Use Integrated Gradients to calculate global importance over a batch of data.

        Args:
            obs_batch: Observations, ``[batch, *obs_shape]``.
            recurrent_state: Per-row hidden state the agent acted with; required
                for recurrent actors.
        """
        logger.info("compute global integrated gradients importance")
        ig = IntegratedGradients(self.proxy)

        # Baselines are typically zero
        baseline = torch.zeros_like(obs_batch)

        attributions = ig.attribute(
            obs_batch,
            baselines=baseline,
            target=None,
            additional_forward_args=self._forward_args(recurrent_state),
        )

        # Average absolute attributions
        importance = torch.abs(attributions).mean(
            dim=tuple(range(attributions.ndim - 1))
        )

        df = pd.DataFrame(
            {
                "feature": self.feature_names,
                "importance": importance.detach().cpu().numpy(),
            }
        )
        return df.sort_values("importance", ascending=False)

    def compute_local_attribution(
        self,
        obs_sample: torch.Tensor,
        recurrent_state: torch.Tensor | None = None,
    ) -> pd.DataFrame:
        """
        Use Integrated Gradients to see why a specific trade was made.

        Args:
            obs_sample: One observation row, ``[1, *obs_shape]``.
            recurrent_state: Hidden state the agent acted with at that row;
                required for recurrent actors.
        """
        logger.info("compute integrated gradients attribution for sample")
        ig = IntegratedGradients(self.proxy)

        # Baselines are typically zero (no information)
        baseline = torch.zeros_like(obs_sample)

        attributions, _delta = ig.attribute(
            obs_sample,
            baselines=baseline,
            target=None,
            additional_forward_args=self._forward_args(recurrent_state),
            return_convergence_delta=True,
        )

        df = pd.DataFrame(
            {
                "feature": self.feature_names,
                "attribution": attributions.detach().cpu().numpy().flatten(),
            }
        )
        return df

    def plot_importance(
        self,
        df: pd.DataFrame,
        title: str = "Feature Importance",
        color: str = "steelblue",
    ):
        """Visualize the importance using plotnine."""
        # Clean up column names for plotting
        if "importance" in df.columns:
            val_col = "importance"
        else:
            val_col = "attribution"

        plot = (
            ggplot(df, aes(x=f"reorder(feature, {val_col})", y=val_col))
            + geom_col(fill=color)
            + coord_flip()
            + labs(title=title, x="Feature", y="Importance Score")
            + thesis_theme(figure_size=(24, 20), base_size=13)
        )
        return plot

    def plot_importance_merged(
        self,
        df_permutation: pd.DataFrame,
        df_ig: pd.DataFrame,
    ):
        """Create a merged plot with both permutation and integrated gradients importance stacked vertically."""
        p1 = self.plot_importance(
            df_permutation,
            title="Global Feature Importance (Permutation)",
            color="steelblue",
        )

        p2 = self.plot_importance(
            df_ig,
            title="Global Feature Importance (Integrated Gradients)",
            color="coral",
        )

        # Stack vertically using / operator
        merged_plot = p1 / p2
        return merged_plot

    def quantify_interpretability(
        self, importance_df: pd.DataFrame
    ) -> dict[str, float]:
        """Quantify interpretability metrics from importance data."""
        importance = importance_df["importance"].values
        normalized = importance / (importance.sum() + 1e-9)

        # Sparsity: Percentage of features with very low importance (< 1% of mean)
        threshold = normalized.mean() * 0.01
        sparsity = (normalized < threshold).mean()

        # Concentration (Gini coefficient-like): Lorenz curve top features
        # How many features account for 80% of the information?
        sorted_norm = np.sort(normalized)[::-1]
        cumulative = np.cumsum(sorted_norm)
        top_80_count = (
            np.where(cumulative >= 0.8)[0][0] + 1
            if any(cumulative >= 0.8)
            else len(normalized)
        )
        concentration = top_80_count / len(normalized)

        return {
            "interpretability_sparsity": float(sparsity),
            "interpretability_top_80_feature_ratio": float(concentration),
            "interpretability_top_feature_count": float(top_80_count),
        }


def analyze_trained_agent(
    trainer: Any, env: Any, feature_names: list[str], n_steps: int = 100
):
    """
    Helper function to run a rollout and analyze feature importance.
    """
    # 1. Collect data from the trained agent's actual state-visitation
    # distribution, not a random policy (env.rollout's default when no
    # policy is passed).
    rollout = env.rollout(max_steps=n_steps, policy=trainer.actor)
    obs_batch = rollout["observation"]  # [T, D]

    # 2. Analyze
    analyzer = RLInterpretabilityAnalyzer(trainer, feature_names)
    importance_df = analyzer.compute_global_importance(
        obs_batch, recorded_recurrent_state(rollout)
    )

    # 3. Plot
    plot = analyzer.plot_importance(
        importance_df, title=f"Global Importance (n={n_steps} steps)"
    )

    return importance_df, plot
