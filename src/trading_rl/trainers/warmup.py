"""Off-policy random warmup controller."""

from __future__ import annotations

from typing import Any

from tensordict import TensorDictBase
from tensordict.nn import TensorDictModuleBase

from logger import get_logger

logger = get_logger(__name__)


class SwitchablePolicy(TensorDictModuleBase):
    """Collection policy whose target can be swapped after the collector exists.

    TorchRL's SyncDataCollector wraps the policy it is constructed with into
    ``_wrapped_policy`` and runs that on every step; assigning
    ``collector.policy`` later changes an attribute the rollout never reads.
    Swapping that way left TD3/DDPG collecting with the bare deterministic
    actor for the whole run (no random warmup, no exploration noise) and SAC
    without its warmup. The collector is therefore built with this module
    once, and the warmup controller changes what it delegates to.

    The initial policy stays registered as a submodule so the collector still
    sees the actor's parameters (device placement, weight sync). The active
    target is kept out of the module tree: RandomPolicy is not an nn.Module.
    """

    def __init__(self, policy: Any) -> None:
        super().__init__()
        self.in_keys = list(policy.in_keys)
        self.out_keys = list(policy.out_keys)
        self.base_policy = policy
        self.__dict__["_active"] = policy

    @property
    def active(self) -> Any:
        return self.__dict__["_active"]

    def set_active(self, policy: Any) -> None:
        self.__dict__["_active"] = policy

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        return self.active(tensordict)


class WarmupController:
    """Manages the random-policy warmup phase for off-policy algorithms.

    Off-policy trainers (TD3, DDPG, SAC) fill the replay buffer with random
    actions before switching to the exploration policy.  This class owns that
    state transition so BaseTrainer does not.
    """

    def __init__(
        self,
        *,
        policy_switch: SwitchablePolicy,
        init_rand_steps: int,
        frames_per_batch: int = 0,
        replay_buffer: Any | None = None,
        use_replay_buffer: bool = True,
    ) -> None:
        self._policy_switch = policy_switch
        self._init_rand_steps = self._quantize_to_batch(
            init_rand_steps, frames_per_batch
        )
        self._replay_buffer = replay_buffer
        self._use_replay_buffer = use_replay_buffer
        self._exploration_policy: Any = None
        self.random_exploration_done: bool = False

    @staticmethod
    def _quantize_to_batch(init_rand_steps: int, frames_per_batch: int) -> int:
        """Round init_rand_steps up to the nearest multiple of frames_per_batch.

        The switch from random to exploration policy can only happen at a
        collector batch boundary -- a whole batch of frames_per_batch steps
        is always collected atomically under whichever policy was active
        when collection started, so a mid-batch crossing of init_rand_steps
        cannot be split. Rounding the target up to a batch boundary makes
        the random phase length an exact multiple of frames_per_batch
        instead of overshooting the configured value by up to
        frames_per_batch - 1 steps on every run.
        """
        if frames_per_batch <= 0 or init_rand_steps <= 0:
            return init_rand_steps
        remainder = init_rand_steps % frames_per_batch
        if remainder == 0:
            return init_rand_steps
        quantized = init_rand_steps + (frames_per_batch - remainder)
        logger.info(
            "warmup init_rand_steps={} is not a multiple of frames_per_batch={}; "
            "quantized up to {} so the random phase ends exactly on a batch boundary",
            init_rand_steps,
            frames_per_batch,
            quantized,
        )
        return quantized

    def initialize(
        self,
        exploration_policy: Any,
        action_spec: Any,
        *,
        total_count: int,
        algorithm_label: str = "Off-policy",
    ) -> None:
        """Configure the collector for warmup. Call once before training starts."""
        self._exploration_policy = exploration_policy

        if total_count >= self._init_rand_steps:
            self._policy_switch.set_active(exploration_policy)
            self.random_exploration_done = True
            logger.info(
                "{} random warmup already complete at {} steps; starting with exploration policy.",
                algorithm_label,
                total_count,
            )
            return

        from torchrl.envs.utils import RandomPolicy

        self._policy_switch.set_active(RandomPolicy(action_spec))
        self.random_exploration_done = False
        logger.info(
            "{} using random policy for first {} steps",
            algorithm_label,
            self._init_rand_steps,
        )

    def maybe_switch(
        self, total_count: int, *, algorithm_label: str = "Off-policy"
    ) -> None:
        """Switch from random to exploration policy once warmup steps are complete."""
        if self.random_exploration_done:
            return
        if total_count < self._init_rand_steps:
            return
        if self._exploration_policy is None:
            logger.warning(
                "{} warmup threshold reached but no exploration policy configured.",
                algorithm_label,
            )
            return

        buffer_len = (
            len(self._replay_buffer)
            if (self._use_replay_buffer and self._replay_buffer is not None)
            else 0
        )
        logger.info(
            "{} random exploration finished at {} steps. Switching to exploration policy.",
            algorithm_label,
            total_count,
        )
        logger.trace("  Buffer now contains {} transitions", buffer_len)
        self._policy_switch.set_active(self._exploration_policy)
        self.random_exploration_done = True
