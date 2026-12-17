"""Load a trained policy from a checkpoint for standalone evaluation.

Usage::

    from trading_rl.evaluation.policy_loader import PolicyLoader

    policy = PolicyLoader.from_checkpoint("path/to/checkpoint.pt")
    # policy is a ready-to-use actor (no trainer needed)

    from trading_rl.evaluation import StrategyEvaluatorConfig, StrategyEvaluator

    evaluator = StrategyEvaluator(
        env_factory=my_env_factory,
        policy=policy,
        config=StrategyEvaluatorConfig(
            reward_type=RewardType.LOG_RETURN, max_steps=500
        ),
    )
    result = evaluator.evaluate_split("test", test_df)
"""

from __future__ import annotations

from typing import Any


class PolicyLoader:
    """Reconstruct a trained actor from a checkpoint file.

    Supports PPO, recurrent PPO, TD3, DDPG, and SAC checkpoints produced by the trainers in
    ``trading_rl.trainers``.  The checkpoint must contain the architecture
    metadata saved since the decoupling refactor (``algorithm``, ``n_obs``,
    ``n_act``, ``actor_hidden_dims``).
    """

    @staticmethod
    def from_checkpoint(
        path: str, device: str = "cpu", obs_ndim: int | None = None
    ) -> Any:
        """Load and return an actor network ready for inference.

        Args:
            path: Path to a ``.pt`` checkpoint file.
            device: Torch device string (``"cpu"``, ``"cuda"``, etc.).
            obs_ndim: Dimensions of one observation, for checkpoints that do not
                record it (2 for gym_anytrading's [window, feature]).

        Returns:
            Actor module with weights loaded, set to ``eval()`` mode.

        Raises:
            ValueError: If the checkpoint is missing required architecture keys
                or specifies an unsupported algorithm.
        """
        import torch

        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if checkpoint.get("obs_ndim") is None:
            checkpoint["obs_ndim"] = obs_ndim or 1
        return PolicyLoader._build_actor(checkpoint, device)

    @staticmethod
    def _build_actor(checkpoint: dict, device: str) -> Any:
        import torch
        from torchrl.data import Bounded

        for key in ("algorithm", "n_obs", "n_act"):
            if checkpoint.get(key) is None:
                raise ValueError(
                    f"Checkpoint is missing '{key}'. Re-train with the current codebase "
                    "to generate portable checkpoints."
                )

        algorithm: str = checkpoint["algorithm"].lower()
        n_obs: int = int(checkpoint["n_obs"])
        n_act: int = int(checkpoint["n_act"])
        hidden_dims: list[int] | None = checkpoint.get("actor_hidden_dims")
        state_dict: dict = checkpoint["actor_state_dict"]

        action_low = checkpoint.get("action_low")
        action_high = checkpoint.get("action_high")
        spec = None
        if action_low is not None and action_high is not None:
            spec = Bounded(
                low=torch.tensor(action_low, dtype=torch.float32),
                high=torch.tensor(action_high, dtype=torch.float32),
            )

        if algorithm == "ppo":
            actor = PolicyLoader._build_ppo_actor(
                n_obs,
                n_act,
                hidden_dims,
                state_dict,
                spec,
                obs_ndim=checkpoint.get("obs_ndim") or 1,
            )
        elif algorithm == "sac":
            from trading_rl.models import create_sac_actor

            actor = create_sac_actor(n_obs, n_act, hidden_dims=hidden_dims, spec=spec)
        elif algorithm == "recurrent_ppo":
            from trading_rl.models import create_recurrent_ppo_actor

            actor = create_recurrent_ppo_actor(
                n_obs,
                n_act,
                hidden_dims=hidden_dims,
                spec=spec,
                gru_num_layers=sum("gru.weight_ih_l" in key for key in state_dict),
            )
        elif algorithm == "linear":
            from trading_rl.trainers.linear_trainer import build_linear_actor

            actor = build_linear_actor(int(checkpoint["n_features"]), n_obs, n_act)
        elif algorithm in ("td3", "ddpg"):
            actor = PolicyLoader._build_continuous_actor(
                n_obs, n_act, hidden_dims, spec
            )
        else:
            from trading_rl.trainers.registry import TrainerRegistry

            available = [a.lower() for a in TrainerRegistry.list_algorithms()]
            raise ValueError(
                f"Unsupported algorithm '{algorithm}'. Expected one of: {available}."
            )

        actor.load_state_dict(state_dict)
        actor.to(device)
        actor.eval()
        return actor

    @staticmethod
    def _is_continuous_ppo(state_dict: dict) -> bool:
        """Detect continuous PPO from state dict key structure.

        Continuous PPO wraps a TorchRL MLP (index-based keys) inside
        nn.Sequential, giving keys like ``module.0.module.0.{N}.weight``.
        Discrete PPO uses DiscreteNet with a named ``self.network`` attribute,
        giving keys like ``module.0.module.network.{N}.weight``.
        """
        return any(k.startswith("module.0.module.0.") for k in state_dict)

    @staticmethod
    def _build_ppo_actor(
        n_obs: int,
        n_act: int,
        hidden_dims: list[int] | None,
        state_dict: dict,
        spec: Any | None = None,
        obs_ndim: int = 1,
    ) -> Any:
        if PolicyLoader._is_continuous_ppo(state_dict):
            from trading_rl.models import create_continuous_ppo_actor

            return create_continuous_ppo_actor(
                n_obs, n_act, hidden_dims=hidden_dims, spec=spec
            )
        from trading_rl.models import create_ppo_actor

        return create_ppo_actor(
            n_obs, n_act, hidden_dims=hidden_dims, spec=None, obs_ndim=obs_ndim
        )

    @staticmethod
    def _build_continuous_actor(
        n_obs: int,
        n_act: int,
        hidden_dims: list[int] | None,
        spec: Any | None,
    ) -> Any:
        from trading_rl.models import create_ddpg_actor

        return create_ddpg_actor(n_obs, n_act, hidden_dims=hidden_dims, spec=spec)

    @staticmethod
    def inspect(path: str) -> dict:
        """Return the architecture metadata stored in a checkpoint.

        Useful for verifying what was saved without loading the full weights.

        Args:
            path: Path to a ``.pt`` checkpoint file.

        Returns:
            Dict with keys: ``algorithm``, ``n_obs``, ``n_act``,
            ``actor_hidden_dims``, ``value_hidden_dims``, ``action_low``,
            ``action_high``, ``total_count``, ``total_episodes``,
            ``mlflow_run_id``, ``mlflow_experiment_name``, ``feature_columns``,
            ``feature_columns_order``, ``action_mapping``.
        """
        import torch

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        keys = (
            "algorithm",
            "n_obs",
            "n_act",
            "actor_hidden_dims",
            "value_hidden_dims",
            "action_low",
            "action_high",
            "total_count",
            "total_episodes",
            "mlflow_run_id",
            "mlflow_experiment_name",
            "feature_columns",
            "feature_columns_order",
            "action_mapping",
        )
        return {k: checkpoint.get(k) for k in keys}
