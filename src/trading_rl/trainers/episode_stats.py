"""Episode statistics tracking for RL trainers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torchrl.data import Bounded

from logger import get_logger
from trading_rl.config import DEFAULT_INITIAL_PORTFOLIO_VALUE
from trading_rl.constants import (
    EXTREME_ACTION_FRACTION,
    EnvBackend,
    RewardType,
    TradePosition,
)
from trading_rl.continuous_action_wrapper import executed_positions

logger = get_logger(__name__)

_ANYTRADING_BACKENDS = (
    EnvBackend.GYM_ANYTRADING_FOREX,
    EnvBackend.GYM_ANYTRADING_STOCKS,
)
_GYM_TRADING_BACKENDS = (
    EnvBackend.GYM_TRADING_CONTINUOUS,
    EnvBackend.GYM_TRADING_DISCRETE,
)


class NullEpisodeStatsCallback:
    """Per-run stand-in so episode accounting runs without a logging callback.

    Episode completion also feeds the health monitor and drains the env's
    per-episode queues, so it must not depend on a callback being attached.
    """

    def log_episode_stats(self, **_kwargs: Any) -> None:
        return None


def _action_bound(action_spec: Any) -> float:
    """Largest absolute action allowed by ``action_spec``; 1.0 without bounds."""
    space = getattr(action_spec, "space", None)
    low = (
        getattr(space, "low", None)
        if space is not None
        else getattr(action_spec, "low", None)
    )
    high = (
        getattr(space, "high", None)
        if space is not None
        else getattr(action_spec, "high", None)
    )
    if low is None or high is None:
        return 1.0
    low_arr = np.asarray(low, dtype=float)
    high_arr = np.asarray(high, dtype=float)
    return float(max(np.max(np.abs(low_arr)), np.max(np.abs(high_arr))))


def _extreme_action_threshold(action_spec: Any) -> float:
    """Magnitude threshold counted as "extreme" (pinned near the action bound).

    Continuous action values essentially never land on an exact bound, let
    alone exact zero, so "extreme" must be a fraction of the actual bound,
    not a bit-exact comparison. Falls back to a nominal unit-range default
    when the spec doesn't expose bounds.
    """
    return EXTREME_ACTION_FRACTION * _action_bound(action_spec)


class EpisodeStatsTracker:
    """Tracks and logs per-episode rewards, actions, and portfolio metrics.

    Extracted from BaseTrainer so episode bookkeeping can be unit-tested
    without constructing a full trainer with a live environment.

    Args:
        env: The training environment (used as fallback for DSR return extraction).
        logs: Shared trainer log dict (written to in-place).
        compute_exploration_ratio: Callable returning the current exploration ratio.
        get_last_episode_final_nlv: Callable returning (final_nlv, n_steps) for the
            last completed episode.
        get_current_episode_context: Callable returning (symbol, start_ts, end_ts)
            for the next unconsumed completed episode, in completion order.
        get_episode_latency_ticks: Optional callable returning the resolved
            latency row offset of the next unconsumed completed episode, or
            None when the env does not record it.
    """

    def __init__(
        self,
        *,
        env: Any,
        logs: dict,
        compute_exploration_ratio: Callable[[], float],
        get_last_episode_final_nlv: Callable[[], tuple[float | None, int | None]],
        get_current_episode_context: Callable[
            [], tuple[str | None, str | None, str | None]
        ],
        get_episode_latency_ticks: Callable[[], int | None] | None = None,
        health_monitor: Any = None,
        policy_actions: Callable[[Any], Any] | None = None,
        is_warmup: Callable[[], bool] | None = None,
    ) -> None:
        self._env = env
        # True while the actor has not been optimised yet (random warm-up): its
        # near-constant output says nothing about staleness (#1347).
        self._is_warmup = is_warmup
        self._logs = logs
        self._compute_exploration_ratio = compute_exploration_ratio
        self._get_last_episode_final_nlv = get_last_episode_final_nlv
        self._get_current_episode_context = get_current_episode_context
        self._get_episode_latency_ticks = get_episode_latency_ticks
        self._health_monitor = health_monitor
        # Maps a batch of observations to the policy's noise-free actions; None
        # when the trainer cannot (recurrent policies, failures).
        self._policy_actions = policy_actions
        self._pending_policy_actions: list[Any] = []
        self._warned_policy_fallback = False
        self._warned_no_flat_position = False
        self._pending_rewards: list[float] = []
        self._pending_ruined: list[bool] = []
        self._pending_actions: list[Any] = []

    def process_batch(self, data: Any, callback: Any) -> None:
        """Accumulate episode stats from a collector batch, flushing completed episodes."""
        rewards = (
            data["next", "reward"].detach().cpu().reshape(-1).to(torch.float64).tolist()
        )
        done_flags = (
            data["next", "done"].detach().cpu().reshape(-1).to(torch.bool).tolist()
        )
        ruined_flags = (
            data["next", "terminated"]
            .detach()
            .cpu()
            .reshape(-1)
            .to(torch.bool)
            .tolist()
        )
        actions = self.extract_logged_actions(data.get("action"), callback)
        policy_actions = self._batch_policy_actions(data, callback, len(actions))

        pending_rewards = self._pending_rewards
        pending_ruined = self._pending_ruined
        pending_actions = self._pending_actions
        pending_policy = self._pending_policy_actions
        segment_start = 0

        for idx, is_done in enumerate(done_flags):
            if not is_done:
                continue

            episode_rewards = [*pending_rewards, *rewards[segment_start : idx + 1]]
            episode_actions = [*pending_actions, *actions[segment_start : idx + 1]]
            episode_policy = [*pending_policy, *policy_actions[segment_start : idx + 1]]
            self._log_completed_episode(
                episode_rewards=episode_rewards,
                ruined=[*pending_ruined, *ruined_flags[segment_start : idx + 1]],
                actions=episode_actions,
                callback=callback,
                policy_actions=(
                    None if any(a is None for a in episode_policy) else episode_policy
                ),
            )
            pending_rewards = []
            pending_ruined = []
            pending_actions = []
            pending_policy = []
            segment_start = idx + 1

        self._pending_rewards = [*pending_rewards, *rewards[segment_start:]]
        self._pending_ruined = [*pending_ruined, *ruined_flags[segment_start:]]
        self._pending_actions = [*pending_actions, *actions[segment_start:]]
        self._pending_policy_actions = [
            *pending_policy,
            *policy_actions[segment_start:],
        ]

    def _batch_policy_actions(self, data: Any, callback: Any, n: int) -> list[Any]:
        """Deterministic policy actions per step, or None placeholders."""
        none_batch: list[Any] = [None] * n
        if self._policy_actions is None:
            return none_batch
        try:
            obs = data.get("observation")
            if obs is None:
                return none_batch
            out = self._policy_actions(obs.reshape(-1, *self._obs_shape(obs)))
            if out is None:
                return none_batch
            logged = self.extract_logged_actions(out, callback)
            return logged if len(logged) == n else none_batch
        except Exception as exc:
            if not self._warned_policy_fallback:
                self._warned_policy_fallback = True
                logger.warning(
                    "deterministic policy actions unavailable, stale-policy "
                    "monitor falls back to noisy collected actions: {}",
                    exc,
                )
            return none_batch

    def _obs_shape(self, obs: torch.Tensor) -> tuple[int, ...]:
        """Per-observation shape, so window observations stay [window, features]."""
        try:
            shape = tuple(self._env.observation_spec["observation"].shape)
        except Exception:
            shape = ()
        if shape and tuple(obs.shape[-len(shape) :]) == shape:
            return shape
        return (obs.shape[-1],)

    def _is_discrete_action_spec(self) -> bool:
        return not isinstance(getattr(self._env, "action_spec", None), Bounded)

    def extract_logged_actions(
        self, actions_tensor: Any, callback: Any | None = None
    ) -> list[Any]:
        """Flatten action tensors into one logged action per transition."""
        if not isinstance(actions_tensor, torch.Tensor):
            return []
        # A multi-dim last axis is only a one-hot discrete encoding when the
        # env's action spec is genuinely discrete. A continuous portfolio
        # weight vector (tradingenv's BoxPortfolio -> a Bounded action_spec)
        # also has shape[-1] > 1 once the book has multiple assets; gating on
        # shape alone would silently argmax that into a single "position"
        # value. Mirrors the is_portfolio guard already used in
        # evaluator.py/report.py/plots.py, but checks the action spec type
        # directly rather than the env backend string, since this tracker
        # doesn't have access to config.env.backend.
        is_discrete = self._is_discrete_action_spec()
        if is_discrete and actions_tensor.ndim > 1 and actions_tensor.shape[-1] > 1:
            indices = actions_tensor.argmax(dim=-1).reshape(-1).tolist()
            backend = getattr(callback, "action_backend", None)
            if backend in _ANYTRADING_BACKENDS:
                # gym_anytrading fixes Short=0, Long=1 irrespective of
                # env.positions; running the index through that list would
                # turn Long into 0 and executed_actions would relabel it short.
                return [1 if i == 1 else -1 for i in indices]
            positions = getattr(callback, "action_positions", None)
            if positions is None and actions_tensor.shape[-1] == len(TradePosition):
                positions = list(TradePosition)
            if positions and all(0 <= int(i) < len(positions) for i in indices):
                # Keep fractional sizes (e.g. 0.5); int() would flatten them to 0.
                return [
                    int(v) if float(v).is_integer() else float(v)
                    for v in (positions[int(i)] for i in indices)
                ]
            return indices
        if actions_tensor.ndim > 1 and actions_tensor.shape[-1] > 1:
            return actions_tensor.reshape(-1, actions_tensor.shape[-1]).tolist()
        return actions_tensor.reshape(-1).tolist()

    @staticmethod
    def executed_actions(actions: list[Any], callback: Any) -> list[Any]:
        """Map logged actions to the position the backend actually held.

        Rollouts record what the policy emitted, which is not the position on
        two backends: gym_trading_env.continuous buckets a continuous output
        around thresholds (a dead zone around 0 is HOLD), and gym_anytrading
        encodes short as 0, which long/short/neutral statistics would read as
        flat.
        """
        if not actions:
            return actions
        backend = getattr(callback, "action_backend", None)
        if backend == EnvBackend.GYM_TRADING_CONTINUOUS:
            arr = np.asarray(actions, dtype=float)
            if arr.ndim != 1:
                return actions
            return executed_positions(
                arr,
                getattr(callback, "action_positions", None) or list(TradePosition),
                getattr(callback, "action_thresholds", None) or [-0.33, 0.33],
            ).tolist()
        if backend in _ANYTRADING_BACKENDS:
            return [-1 if a == 0 else a for a in actions]
        return actions

    def _log_completed_episode(
        self,
        *,
        episode_rewards: list[float],
        actions: list[Any],
        callback: Any,
        ruined: list[bool] | None = None,
        policy_actions: list[Any] | None = None,
    ) -> None:
        """Log one completed episode assembled from one or more collector batches."""
        if not episode_rewards:
            return
        actions = self.executed_actions(actions, callback)
        episode_reward = float(np.sum(episode_rewards))
        initial_val = getattr(
            callback, "initial_portfolio_value", DEFAULT_INITIAL_PORTFOLIO_VALUE
        )
        reward_type = getattr(callback, "reward_type", RewardType.LOG_RETURN)

        episode_steps: int | None = None
        if reward_type == RewardType.LOG_RETURN:
            # env.reward_scale is multiplicative for every reward type (#392), so
            # the sum of collected rewards must be divided by it to recover the
            # true cumulative log return before exponentiating. Note this
            # reconstruction is still approximate whenever LogReturn's
            # internal per-step clipping (default +/-2.0, applied before
            # summation) actually fires.
            reward_scale = getattr(callback, "reward_scale", 1.0)
            # RewardSeries books the ruined step (terminated) as -100%;
            # exp(sum) read it as a -63% log return, so a wiped-out account was
            # logged with capital left (#1870), unlike evaluation (#1346).
            from trading_rl.evaluation.returns import RewardSeries

            # A -100% step is log(0) = -inf on the way to equity 0; expected.
            with np.errstate(divide="ignore"):
                equity = (
                    RewardSeries(
                        np.asarray(episode_rewards, dtype=float) / reward_scale,
                        RewardType.LOG_RETURN,
                        ruined=ruined,
                    )
                    .to_return_series()
                    .to_equity(initial_val)
                )
            portfolio_valuation = float(equity.values[-1])
            # Prefer the broker's own value when the env records it: the
            # collected rewards include the action penalty, which never left the
            # account, so exp(sum(reward)) understates the real NLV. Popped for
            # every episode so the queue stays aligned with logged episodes.
            final_nlv, nlv_steps = self._get_last_episode_final_nlv()
            if final_nlv is not None:
                portfolio_valuation = final_nlv
                episode_steps = nlv_steps
        elif reward_type == RewardType.DIFFERENTIAL_SHARPE:
            final_nlv, episode_steps = self._get_last_episode_final_nlv()
            if final_nlv is not None:
                portfolio_valuation = final_nlv
            else:
                episode_steps = None
                from trading_rl.evaluation.returns import (
                    extract_tradingenv_return_series,
                )

                actual_returns = extract_tradingenv_return_series(
                    self._env,
                    len(episode_rewards),
                )
                if actual_returns is not None and actual_returns.values.size > 0:
                    portfolio_valuation = float(actual_returns.values[-1])
                else:
                    logger.warning(
                        "failed to extract actual returns for dsr; "
                        "portfolio_valuation logged as initial capital (not a return)"
                    )
                    portfolio_valuation = initial_val
        else:
            logger.debug(
                "unrecognized reward_type={}; portfolio_valuation logged as initial capital",
                reward_type,
            )
            portfolio_valuation = initial_val

        callback._portfolio_value = portfolio_valuation
        exploration_ratio = self._compute_exploration_ratio()

        callback.log_episode_stats(
            episode_reward=episode_reward,
            portfolio_valuation=portfolio_valuation,
            actions=actions,
            exploration_ratio=exploration_ratio,
        )

        # Persisted with the trainer logs so a resumed run's new callback can
        # rebuild the whole-run summaries (#1395).
        stats = getattr(callback, "training_stats", None)
        if (
            stats
            and stats.get("episode_rewards")
            and stats.get("position_change_counts")
        ):
            self._logs.setdefault("cb_episode_reward", []).append(
                float(stats["episode_rewards"][-1])
            )
            self._logs.setdefault("cb_position_changes", []).append(
                int(stats["position_change_counts"][-1])
            )
            self._logs.setdefault("cb_n_actions", []).append(len(actions))

        if hasattr(callback, "_episode_count"):
            callback._episode_count += 1
        else:
            callback._episode_count = 1
        self._logs["episode_log_count"].append(int(callback._episode_count))

        portfolio_return = 100 * (portfolio_valuation / initial_val - 1)
        steps_key = "nlv_steps" if episode_steps is not None else "episode_steps"
        steps_val = episode_steps if episode_steps is not None else len(episode_rewards)
        steps_label = f" {steps_key}={steps_val}"
        symbol, start_ts, end_ts = self._get_current_episode_context()
        episode_ctx = (
            f" symbol={symbol} start_ts={start_ts} end_ts={end_ts}" if symbol else ""
        )
        # A microsecond latency resolves per window and can be 0 for a sub-gap
        # delay (#1390), so the applied offset is logged and kept with the
        # trainer logs rather than inferred from the configured value.
        latency_ticks = (
            self._get_episode_latency_ticks()
            if self._get_episode_latency_ticks is not None
            else None
        )
        if latency_ticks is not None:
            episode_ctx += f" latency_ticks={latency_ticks}"
            self._logs.setdefault("episode_latency_ticks", []).append(
                int(latency_ticks)
            )
        pct_extreme: float | None = None
        if actions:
            arr = np.asarray(actions, dtype=float)
            n_values = arr.size
            long_pct = 100.0 * np.sum(arr > 0) / n_values
            short_pct = 100.0 * np.sum(arr < 0) / n_values
            neutral_pct = 100.0 - long_pct - short_pct
            mean_exposure = float(np.mean(np.abs(arr)))
            pct_extreme = self._pct_extreme(arr)
            position_str = (
                f" long_pct={long_pct:.1f}"
                f" short_pct={short_pct:.1f}"
                f" neutral_pct={neutral_pct:.1f}"
                f" mean_exposure={mean_exposure:.3f}"
            )
        else:
            position_str = ""
        logger.info(
            "n_episode={} portfolio_return_pct={:.2f} portfolio_value={:.2f}{}{}{}",
            callback._episode_count,
            portfolio_return,
            portfolio_valuation,
            steps_label,
            position_str,
            episode_ctx,
        )

        if self._health_monitor is not None:
            # Staleness is about the position held, so the policy's raw output
            # must pass through the same mapping as the logged actions (a
            # continuous output wiggling inside the dead zone is still flat).
            extra: dict[str, Any] = {}
            if policy_actions is not None:
                executed_policy = self.executed_actions(policy_actions, callback)
                extra["policy_actions"] = executed_policy
                # Collected actions carry exploration noise (TD3/DDPG) or are
                # samples (SAC/PPO), which pulls a policy pinned at the bound
                # below the extreme threshold on a share of steps; saturation
                # is about the policy itself, like staleness (#1743).
                if executed_policy:
                    pct_extreme = self._pct_extreme(
                        np.asarray(executed_policy, dtype=float)
                    )
            # Warm-up episodes come from the random policy, not the agent, so
            # neither guardrail should score them (#1347, #1659).
            in_warmup = self._is_warmup is not None and self._is_warmup()
            self._health_monitor.record_episode(
                actions,
                pct_extreme=pct_extreme,
                action_bound=_action_bound(getattr(self._env, "action_spec", None)),
                record_stale=not in_warmup,
                record_saturation=not in_warmup
                and self._backend_has_flat_position(callback),
                **extra,
            )

    def _pct_extreme(self, arr: np.ndarray) -> float:
        """Fraction of steps at an extreme (full-exposure) position.

        Args:
            arr: Executed positions or actions of one episode.

        Returns:
            Share of steps counted as extreme, in [0, 1].
        """
        if self._is_discrete_action_spec():
            return float(np.sum(arr != 0) / arr.size)
        # "any nonzero" is not "extreme" for continuous actions -- a float
        # essentially never lands on exact zero, so that definition would flag
        # near-total saturation on almost every actively-trading episode. Use
        # proximity to the action spec's actual bound instead.
        threshold = _extreme_action_threshold(getattr(self._env, "action_spec", None))
        return float(np.mean(np.abs(arr) > threshold))

    def _backend_has_flat_position(self, callback: Any) -> bool:
        """Return False for backends where every step is at full exposure.

        gym_anytrading only offers Short and Long, so every episode of any
        policy has a saturation rate of exactly 1.0 and the guardrail would
        fire deterministically (#1660). gym_trading_env executes one of
        ``env.positions``, so the same holds when that list has no 0 (#1745);
        tradingenv ignores the list, so it is not checked there.
        """
        backend = getattr(callback, "action_backend", None)
        positions = getattr(callback, "action_positions", None)
        no_flat_gym_trading = (
            backend in _GYM_TRADING_BACKENDS
            and bool(positions)
            and not any(float(p) == 0.0 for p in positions)
        )
        if backend not in _ANYTRADING_BACKENDS and not no_flat_gym_trading:
            return True
        if (
            self._health_monitor is not None
            and getattr(self._health_monitor, "saturation_enabled", False)
            and not self._warned_no_flat_position
        ):
            self._warned_no_flat_position = True
            logger.warning(
                "es_saturation_max_rate ignored backend={} reason=no_flat_position",
                getattr(callback, "action_backend", None),
            )
        return False

    def log_sample_transitions(self, data: Any, n: int = 3) -> None:
        """Log n sample (s, a, r, s') tuples from a collected batch at DEBUG level."""
        try:
            size = data.numel()
            indices = np.linspace(0, size - 1, min(n, size), dtype=int)
            for idx in indices:
                td = data[int(idx)]
                obs = td.get("observation")
                next_obs = td.get(("next", "observation"))
                action = td.get("action")
                reward = td.get(("next", "reward"))

                def _fmt(t):
                    if t is None:
                        return "?"
                    arr = t.reshape(-1).cpu().tolist()
                    return "[" + ", ".join(f"{v:.4f}" for v in arr) + "]"

                logger.trace(
                    "transition idx={}  s={}  a={}  r={:.6f}  s'={}",
                    idx,
                    _fmt(obs),
                    _fmt(action),
                    float(reward) if reward is not None else float("nan"),
                    _fmt(next_obs),
                )
        except Exception as exc:
            logger.warning("log_sample_transitions failed: {}", exc)
