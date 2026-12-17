"""Reward registry: maps RewardType strings to reward objects / wrappers.

Each entry is a callable that accepts ``(eta, scale)`` kwargs and returns
a reward object compatible with the environment it is registered for.
The registry is keyed by the ``RewardType`` string value so YAML configs
work without conversion.

``scale`` has uniform multiplicative semantics across every registered
reward type: the final per-step reward is always ``raw_reward * scale``.
tradingenv's ``LogReturn`` natively *divides* by its own ``scale``
parameter, so ``_make_log_return`` inverts the configured value before
passing it through, keeping the registry's ``scale`` contract consistent
for every reward type a caller can select via ``env.reward_scale``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

RewardFactory = Callable[..., object]

_REGISTRY: dict[str, RewardFactory] = {}


class RewardRegistry:
    """Central registry for reward factories."""

    @classmethod
    def register(cls, reward_type: str):
        """Decorator to register a factory under *reward_type*.

        The factory signature must be ``(*, eta: float, scale: float) -> reward``.

        Example::

            @RewardRegistry.register("log_return")
            def _make_log_return(*, eta: float, scale: float):
                from tradingenv.rewards import LogReturn

                # tradingenv divides by ``scale`` while the registry contract
                # is multiplicative, so invert it and disable the +-2 clip.
                return LogReturn(scale=1.0 / scale, clip=float("inf"))
        """

        def decorator(fn: RewardFactory) -> RewardFactory:
            _REGISTRY[reward_type] = fn
            return fn

        return decorator

    @classmethod
    def create(
        cls, reward_type: str, *, eta: float = 0.01, scale: float = 1.0
    ) -> object:
        """Instantiate a reward object for *reward_type*.

        Args:
            reward_type: One of the registered type strings (e.g. ``"log_return"``).
            eta: Adaptation rate used by DSR-style rewards (ignored for log_return).
            scale: Reward scaling factor.

        Raises:
            ValueError: If *reward_type* is not registered.
        """
        factory = _REGISTRY.get(reward_type)
        if factory is None:
            raise ValueError(
                f"Unknown reward type: {reward_type!r}. Registered: {list(_REGISTRY)}"
            )
        return factory(eta=eta, scale=scale)

    @classmethod
    def list_reward_types(cls) -> list[str]:
        """Return all registered reward type strings."""
        return list(_REGISTRY)

    @classmethod
    def is_registered(cls, reward_type: str) -> bool:
        return reward_type in _REGISTRY


def register_reward(reward_type: str):
    """Module-level shorthand for :meth:`RewardRegistry.register`."""
    return RewardRegistry.register(reward_type)


# ---------------------------------------------------------------------------
# Built-in registrations
# ---------------------------------------------------------------------------


@register_reward("log_return")
def _make_log_return(*, eta: float, scale: float) -> object:
    from tradingenv.rewards import LogReturn

    # tradingenv.LogReturn divides its raw reward by `scale`; invert here so
    # the registry's own `scale` kwarg is multiplicative like every other
    # registered reward type (final reward = raw_reward * scale).
    if not (math.isfinite(scale) and scale > 0):
        # 0 divides by zero below; inf inverts to 0, and tradingenv then divides
        # every raw reward by 0, which turns them all into NaN (#1869).
        raise ValueError(
            "env.reward_scale must be a finite number > 0 for "
            f"reward_type='log_return', got {scale}"
        )
    # tradingenv clips at +-2 AFTER dividing by its scale, i.e. in scaled
    # units: at reward_scale=1e4 that caps the raw log return at 2 bp, which
    # is less than the fee of one position flip. Leave the reward unclipped.
    return LogReturn(scale=1.0 / scale, clip=float("inf"))


@register_reward("differential_sharpe")
def _make_differential_sharpe(*, eta: float, scale: float) -> object:
    from trading_rl.rewards.differential_sharpe import DifferentialSharpeRatio

    return DifferentialSharpeRatio(eta=eta, scale=scale)
