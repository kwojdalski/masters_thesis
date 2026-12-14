"""Reward functions for trading environments."""

import numpy as np

from logger import get_logger
from trading_rl.rewards.differential_sharpe import DifferentialSharpeRatio
from trading_rl.rewards.registry import RewardRegistry, register_reward

logger = get_logger(__name__)

_INVALID_VALUATION_PENALTY = -1.0

# Growth floor used by the log-return ruin reward: a step that wipes out the
# account is as bad as a log return of log(1e-12), the most negative value a
# surviving step could approach.
_RUIN_GROWTH_FLOOR = 1e-12
# Default DSR output clip (DifferentialSharpeRatio.clip_reward).
_DSR_CLIP_REWARD = 10.0


def ruin_reward(
    reward_type: str,
    reward_scale: float = 1.0,
    legacy: bool = False,
    clip_reward: float | None = _DSR_CLIP_REWARD,
) -> float:
    """Terminal reward for a bankrupt step, at least as bad as any surviving step.

    ``-reward_scale`` (the old non-legacy value) paid more than surviving a 90%
    loss (log return -2.3, DSR clip -10), so ruin was the mildest large loss
    (#1469). The non-legacy value is now the floor of the reward's own range:
    ``scale * log(1e-12)`` for log return and ``-clip_reward * scale`` for DSR.
    ``legacy=True`` keeps the fixed -1.0 that shipped scenarios pin.
    """
    if legacy:
        return -1.0
    scale = float(reward_scale)
    if reward_type == "differential_sharpe" and clip_reward is not None:
        return -float(clip_reward) * scale
    return scale * float(np.log(_RUIN_GROWTH_FLOOR))


def reward_function(history: dict) -> float:
    """Log return of portfolio valuation between the last two steps.

    The penalty is latched to the first invalid step of a streak: it fires
    only on the valid-to-invalid transition, not on every step of the
    streak. Without latching, a run of N invalid steps (e.g. a data
    glitch) would accumulate N * _INVALID_VALUATION_PENALTY, dwarfing
    normal step rewards (~1e-4 in magnitude) and dominating the training
    signal. Once `prev` itself is invalid we are already inside (or
    recovering from) a streak that already emitted the one-time penalty,
    so subsequent steps return 0.0 -- mirroring the skip-and-rebase
    treatment used for invalid values in the DSR rewards.
    """
    prev = float(history["portfolio_valuation", -2])
    curr = float(history["portfolio_valuation", -1])
    prev_valid = np.isfinite(prev) and prev > 0
    curr_valid = np.isfinite(curr) and curr > 0

    if prev_valid and curr_valid:
        return float(np.log(curr / prev))

    if not prev_valid:
        return 0.0

    logger.warning(
        "reward_function: invalid current portfolio valuation {}; "
        "returning penalty {} (latched to first invalid step of streak)",
        curr,
        _INVALID_VALUATION_PENALTY,
    )
    return _INVALID_VALUATION_PENALTY


__all__ = [
    "DifferentialSharpeRatio",
    "RewardRegistry",
    "register_reward",
    "reward_function",
    "ruin_reward",
]
