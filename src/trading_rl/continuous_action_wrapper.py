"""Wrapper to convert continuous actions to discrete trading actions."""

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.data import Bounded
from torchrl.envs.transforms import Transform

from logger import get_logger
from trading_rl.constants import TradePosition

logger = get_logger(__name__)


def executed_positions(
    actions: np.ndarray, positions: list[int], thresholds: list[float]
) -> np.ndarray:
    """Positions the gym_trading_env.continuous backend takes for raw actions.

    Rollouts record the policy's continuous action, not what was executed.
    """
    transform = ContinuousToDiscreteAction(positions, thresholds)
    raw = torch.as_tensor(np.asarray(actions, dtype=np.float32).reshape(-1, 1))
    index = transform._continuous_to_discrete(raw).numpy()
    return np.asarray(positions, dtype=float)[index]


class ContinuousToDiscreteAction(Transform):
    """Transform that converts continuous actions [-1, 1] to discrete trading actions.

    This allows TD3/DDPG (continuous action algorithms) to work with discrete trading
    environments by mapping continuous action values to discrete position choices.

    Action Mapping:
    - action < -0.33  → discrete action 0 (Short position)
    - -0.33 ≤ action ≤ 0.33 → discrete action 1 (Hold/neutral)
    - action > 0.33   → discrete action 2 (Long position)
    """

    def __init__(self, discrete_actions=None, thresholds=None, device="cpu"):
        """Initialize the continuous to discrete action transform.

        Args:
            discrete_actions: List of discrete actions (default: [-1, 0, 1])
            thresholds: Thresholds for mapping continuous to discrete
                       (default: [-0.33, 0.33])
            device: Device for tensors
        """
        super().__init__()

        if discrete_actions is None:
            discrete_actions = list(TradePosition)
        if thresholds is None:
            thresholds = [-0.33, 0.33]
        if len(thresholds) != len(discrete_actions) - 1:
            raise ValueError(
                f"{len(discrete_actions)} positions need "
                f"{len(discrete_actions) - 1} continuous_action_thresholds, got "
                f"{list(thresholds)}. For [-1, 1] use a single threshold, e.g. [0.0]."
            )

        self.discrete_actions = discrete_actions
        self.thresholds = thresholds
        self.n_actions = len(discrete_actions)
        self.device = device

        # Create continuous action spec for TD3/DDPG
        self.action_spec = Bounded(
            low=-1.0, high=1.0, shape=(1,), dtype=torch.float32, device=device
        )

        logger.info(
            "init continuous_to_discrete actions={} thresholds={} action_spec={}",
            discrete_actions,
            thresholds,
            self.action_spec,
        )

    def _apply_transform(self, obs: TensorDict) -> TensorDict:
        """Apply transform to observations (no-op for this transform)."""
        return obs

    def _step(self, tensordict: TensorDict, next_tensordict: TensorDict) -> TensorDict:
        """Convert continuous action to discrete before stepping environment."""
        return next_tensordict

    def _call(self, next_tensordict: TensorDict) -> TensorDict:
        """Leave environment outputs unchanged."""
        return next_tensordict

    def _inv_call(self, tensordict: TensorDict) -> TensorDict:
        """Map the policy's continuous action on its way into the environment.

        This is the hook TorchRL runs before the wrapped env steps. ``_call``
        only sees env outputs, so mapping there never reached the env and every
        action was executed as ``discrete_actions[0]``. GymWrapper decodes
        discrete actions from one-hot, not from an index.
        """
        action = tensordict.get("action", None)
        if action is None:
            return tensordict
        index = self._continuous_to_discrete(action)
        return tensordict.set(
            "action", torch.nn.functional.one_hot(index, self.n_actions)
        )

    def _continuous_to_discrete(self, continuous_action: torch.Tensor) -> torch.Tensor:
        """Convert continuous action [-1, 1] to discrete action indices.

        Args:
            continuous_action: Tensor with continuous action values in [-1, 1]

        Returns:
            Tensor with discrete action indices, shape = continuous_action.shape[:-1]
        """
        if not isinstance(continuous_action, torch.Tensor):
            continuous_action = torch.tensor(continuous_action, device=self.device)

        values = continuous_action.reshape(-1).float()
        # Every comparison with NaN is False, which would read as a valid position.
        if not torch.isfinite(values).all():
            raise ValueError("continuous action contains NaN or infinite values")

        if len(self.thresholds) == 2 and len(self.discrete_actions) == 3:
            indices = torch.ones(values.shape, dtype=torch.long, device=self.device)
            indices[values < self.thresholds[0]] = 0
            indices[values > self.thresholds[1]] = 2
        else:
            indices = torch.zeros(values.shape, dtype=torch.long, device=self.device)
            for i, threshold in enumerate(self.thresholds):
                indices[values > threshold] = i + 1
            indices.clamp_(max=len(self.discrete_actions) - 1)

        return indices.reshape(continuous_action.shape[:-1])

    def transform_action_spec(self, action_spec):
        """Transform action spec to continuous space for TD3/DDPG.

        Args:
            action_spec: The parent environment's action spec (typically CompositeSpec)

        Returns:
            Updated CompositeSpec with continuous action entry
        """
        # Clone to avoid modifying original in place if that's a concern
        # typically action_spec is a CompositeSpec containing "action"
        if isinstance(action_spec, TensorDict) or hasattr(action_spec, "set"):
            # It's a CompositeSpec (which behaves like TensorDict for setting)
            full_spec = action_spec.clone()
            # Replace the "action" key with our continuous spec
            # We assume the key is "action" as is standard in TorchRL
            # If strictness is required, we could check for other keys
            full_spec["action"] = self.action_spec
            return full_spec
        else:
            # Fallback if it's not a CompositeSpec (unlikely for EnvBase)
            return self.action_spec

    def transform_reward_spec(self, reward_spec):
        """Pass through reward spec unchanged."""
        return reward_spec

    def transform_observation_spec(self, observation_spec):
        """Pass through observation spec unchanged."""
        return observation_spec
