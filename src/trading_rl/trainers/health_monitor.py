"""Runtime training health monitor — behavioral early stopping."""

from __future__ import annotations

from collections import deque

import numpy as np

from logger import get_logger
from trading_rl.config_guardrails import Finding, Severity

logger = get_logger(__name__)

# Fraction of the action bound a step must move to count as a position change.
STALE_CHANGE_FRACTION = 0.01


class TrainingHealthMonitor:
    """Monitor per-episode behavioral signals and signal early stopping.

    Feed one completed episode at a time via record_episode(), then call
    check() each batch to get a stop reason (or None if training should
    continue).

    Controlled by TrainingConfig fields (all default to disabled):
      es_stale_policy_min_ratio  — minimum acceptable mean position-change
                                   ratio; 0 = disabled.
      es_stale_policy_window     — rolling window in episodes.
      es_saturation_max_rate     — maximum acceptable fraction of steps at
                                   extreme positions (|pos| > 0); 0 = disabled.
      es_saturation_window       — rolling window in episodes.
    """

    def __init__(
        self,
        *,
        stale_policy_min_ratio: float = 0.0,
        stale_policy_window: int = 20,
        saturation_max_rate: float = 0.0,
        saturation_window: int = 20,
    ) -> None:
        self._stale_ratio = stale_policy_min_ratio
        self._stale_window = max(1, stale_policy_window)
        self._saturation_max = saturation_max_rate
        self._saturation_window = max(1, saturation_window)
        self._change_ratios: deque[float] = deque(maxlen=self._stale_window)
        self._saturation_rates: deque[float] = deque(maxlen=self._saturation_window)

    def state_dict(self) -> dict[str, list[float]]:
        """Rolling windows as plain lists, for checkpointing."""
        return {
            "change_ratios": [float(v) for v in self._change_ratios],
            "saturation_rates": [float(v) for v in self._saturation_rates],
        }

    def load_state_dict(self, state: dict | None) -> None:
        """Refill the windows (truncated to the current window sizes)."""
        if not state:
            return
        self._change_ratios.extend(state.get("change_ratios", []))
        self._saturation_rates.extend(state.get("saturation_rates", []))

    @property
    def enabled(self) -> bool:
        return self._stale_ratio > 0.0 or self._saturation_max > 0.0

    @property
    def saturation_enabled(self) -> bool:
        return self._saturation_max > 0.0

    def record_episode(
        self,
        actions: list,
        pct_extreme: float | None = None,
        policy_actions: list | None = None,
        action_bound: float = 1.0,
        record_stale: bool = True,
        record_saturation: bool = True,
    ) -> None:
        """Compute and store per-episode behavioral signals.

        Args:
            actions: List of per-step scalar actions or action vectors.
            pct_extreme: Fraction of steps at full exposure (|pos| > 0),
                pre-computed by EpisodeStatsTracker. Computed from actions
                when not provided.
            policy_actions: The policy's deterministic output on the visited
                states. Staleness is measured on this when given: collected
                actions carry exploration noise (TD3/DDPG Gaussian, SAC/PPO
                sampling, random warm-up), which differs step to step even for a
                frozen actor and kept the change ratio near 1.
            action_bound: Largest absolute action the env allows. A step counts
                as a position change when it moves by more than
                ``STALE_CHANGE_FRACTION`` of this bound.
            record_stale: False during the random warm-up, when the untrained
                actor's output is near constant; the stale window is then left
                untouched.
            record_saturation: False for episodes that say nothing about the
                learned policy's exposure, e.g. those collected by the random
                warm-up policy, whose uniform actions are near full exposure
                on many backends; the saturation window is then left untouched.
        """
        if not actions:
            return
        arr = np.asarray(actions, dtype=float)
        stale_arr = (
            np.asarray(policy_actions, dtype=float)
            if policy_actions is not None and len(policy_actions) == len(actions)
            else arr
        )

        if self._stale_ratio > 0.0 and record_stale:
            if len(stale_arr) > 1:
                # Relative to the action bound, not the episode's own spread:
                # a policy pinned at one position with numerical jitter has a
                # tiny spread, and a spread-relative tolerance counted every
                # jitter as a change, so the guardrail could never fire.
                eps = max(1e-6, STALE_CHANGE_FRACTION * abs(float(action_bound)))
                diffs = np.diff(stale_arr, axis=0)
                changed_steps = (
                    np.any(np.abs(diffs) > eps, axis=tuple(range(1, diffs.ndim)))
                    if diffs.ndim > 1
                    else np.abs(diffs) > eps
                )
                ratio = float(np.mean(changed_steps))
            else:
                ratio = 0.0
            self._change_ratios.append(ratio)
            logger.trace(
                "health_monitor episode_change_ratio={:.4f} window={}/{}",
                ratio,
                len(self._change_ratios),
                self._stale_window,
            )

        if self._saturation_max > 0.0 and record_saturation:
            if pct_extreme is None:
                pct_extreme = float(np.mean(arr != 0)) if arr.size > 0 else 0.0
            self._saturation_rates.append(pct_extreme)
            logger.trace(
                "health_monitor episode_saturation={:.4f} window={}/{}",
                pct_extreme,
                len(self._saturation_rates),
                self._saturation_window,
            )

    def check(self) -> Finding | None:
        """Return a Finding if a guardrail fires, else None."""
        return self._check_stale_policy() or self._check_saturation()

    def _check_stale_policy(self) -> Finding | None:
        if self._stale_ratio <= 0.0:
            return None
        if len(self._change_ratios) < self._stale_window:
            return None
        mean_ratio = float(np.mean(list(self._change_ratios)))
        if mean_ratio < self._stale_ratio:
            return Finding(
                severity=Severity.WARN,
                parameter="training.es_stale_policy_min_ratio",
                message=(
                    f"mean position-change ratio {mean_ratio:.4f} < threshold "
                    f"{self._stale_ratio} over last {self._stale_window} episodes — "
                    "agent is not changing positions; no learning signal."
                ),
                suggestion=(
                    "Increase exploration (exploration_noise_std or entropy_bonus), "
                    "lower actor_lr, or disable with es_stale_policy_min_ratio=0."
                ),
            )
        return None

    def _check_saturation(self) -> Finding | None:
        if self._saturation_max <= 0.0:
            return None
        if len(self._saturation_rates) < self._saturation_window:
            return None
        mean_sat = float(np.mean(list(self._saturation_rates)))
        if mean_sat > self._saturation_max:
            return Finding(
                severity=Severity.WARN,
                parameter="training.es_saturation_max_rate",
                message=(
                    f"mean extreme-position rate {mean_sat:.4f} > threshold "
                    f"{self._saturation_max} over last {self._saturation_window} episodes — "
                    "agent is stuck at full long/short exposure, never going flat."
                ),
                suggestion=(
                    "Increase entropy_bonus (PPO) or exploration_noise_std (TD3/DDPG) "
                    "to encourage neutrality, or disable with es_saturation_max_rate=0."
                ),
            )
        return None
