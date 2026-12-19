"""Strategy evaluator service - decoupled from training logic.

This module provides a pure evaluation service that can:
- Evaluate policies on data splits
- Extract returns (NLV-based or reward-based)
- Compute financial metrics
- Generate plots

All without coupling to training, MLflow, or specific algorithm details.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch

from logger import get_logger
from trading_rl.constants import (
    BenchmarkName,
    EnvBackend,
    EnvMode,
    RewardType,
    TradePosition,
)
from trading_rl.continuous_action_wrapper import executed_positions
from trading_rl.envs.latency import held_actions, latency_price_frame
from trading_rl.evaluation.metrics import MetricReport, build_metric_report
from trading_rl.evaluation.plots import (
    build_equity_plot_data,
    build_rollout_plot_data,
    plot_actions,
    plot_equity_curve,
    plot_rewards,
)
from trading_rl.evaluation.returns import (
    ReturnKind,
    ReturnSeries,
    RewardSeries,
    align_benchmark_to_broker_returns,
    align_benchmark_to_flat_start,
    discrete_indices_to_positions,
    extract_anytrading_return_series,
    extract_tradingenv_return_series,
    holds_static_shares,
    is_anytrading_backend,
    is_broker_backend,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class EvaluatorEnvConfig:
    """Environment configuration for evaluation."""

    name: str = ""  # Environment name
    positions: list[int] | None = None  # Will use TradePosition default if None
    mode: EnvMode = EnvMode.MFT
    trading_fees: float = 0.0
    borrow_interest_rate: float = 0.0
    initial_portfolio_value: float = 10000.0
    price_column: str = "close"  # Price column for environment
    continuous_action_thresholds: tuple[float, ...] = (-0.33, 0.33)
    action_every_n_steps: int = 1
    # Read by latency_price_frame: without them every latency scenario was
    # benchmarked against unshifted rows while the agent is filled k rows later.
    obs_latency_ticks: int = 0
    exec_latency_ticks: int = 0
    obs_latency_us: float = 0.0
    exec_latency_us: float = 0.0


def latency_fields_from_env(env: Any) -> dict[str, Any]:
    """Latency settings of an ``EnvConfig`` as ``EvaluatorEnvConfig`` kwargs."""
    return {
        "obs_latency_ticks": int(getattr(env, "obs_latency_ticks", 0) or 0),
        "exec_latency_ticks": int(getattr(env, "exec_latency_ticks", 0) or 0),
        "obs_latency_us": float(getattr(env, "obs_latency_us", 0.0) or 0.0),
        "exec_latency_us": float(getattr(env, "exec_latency_us", 0.0) or 0.0),
    }


def policy_plot_identity(algorithm: Any) -> dict[str, str]:
    """Return the plot label and caption mode for an algorithm's policy."""
    if str(algorithm or "").upper() == "RANDOM":
        return {"policy_label": "Random", "policy_mode": "random"}
    return {}


@dataclass(frozen=True)
class StrategyEvaluatorConfig:
    """Configuration for StrategyEvaluator.

    Decoupled from full ExperimentConfig - contains only what's needed
    for evaluating a policy on price data.
    """

    reward_type: str = RewardType.LOG_RETURN
    backend: str = EnvBackend.TRADINGENV
    max_steps: int | None = None  # Resolve from DF if None
    price_column: str = "close"
    enable_plots: bool = True
    enable_metrics: bool = True
    periods_per_year: int = 252
    env: EvaluatorEnvConfig = field(
        default_factory=EvaluatorEnvConfig
    )  # Environment configuration
    max_plot_points: int | None = (
        None  # Cap the number of plotted points per series; None = plot all
    )
    show_allocation_ma: bool = (
        True  # Overlay moving-average line on Portfolio Allocation plot
    )
    allocation_ma_window: int = 500  # Rolling window size for the allocation MA
    eval_plots: tuple[str, ...] = (
        "rewards",
        "positions",
        "portfolio_value",
    )  # Which plots to generate
    training_steps: int | None = (
        None  # Steps the policy was trained for (shown in captions)
    )
    training_episodes: int | None = (
        None  # Episodes the policy was trained for (shown in captions)
    )
    benchmarks: frozenset[BenchmarkName] = frozenset({BenchmarkName.BUY_AND_HOLD})
    show_reward_benchmarks: bool = (
        False  # Show benchmark reward curves on the reward plot
    )
    # Reward units of the agent's curve, so benchmark reward curves share them.
    reward_eta: float = 0.01
    reward_scale: float = 1.0
    # Plot label/caption of the evaluated policy. "Random" for the RANDOM
    # baseline, which would otherwise be captioned as a greedy policy.
    policy_label: str = "Deterministic"
    policy_mode: str = "deterministic"

    @classmethod
    def from_experiment_config(cls, config: Any) -> StrategyEvaluatorConfig:
        """Project an ExperimentConfig to the narrow evaluation config.

        This factory makes the actual evaluation dependencies explicit and
        allows standalone evaluation without a full ExperimentConfig.
        """
        from trading_rl.evaluation.report import periods_per_year_from_timeframe

        env = getattr(config, "env", None)
        data = getattr(config, "data", None)
        benchmarks_cfg = getattr(config, "benchmarks", None)

        price_column = getattr(env, "price_column", None) or "close"
        timeframe = getattr(data, "timeframe", "1d") or "1d"
        periods_per_year = periods_per_year_from_timeframe(timeframe) or 252

        benchmark_set: frozenset[BenchmarkName]
        if benchmarks_cfg is not None and hasattr(benchmarks_cfg, "enabled_set"):
            benchmark_set = benchmarks_cfg.enabled_set
        else:
            benchmark_set = frozenset({BenchmarkName.BUY_AND_HOLD})

        eval_env = EvaluatorEnvConfig(
            name=getattr(env, "name", ""),
            positions=getattr(env, "positions", None),
            trading_fees=getattr(env, "trading_fees", 0.0),
            borrow_interest_rate=getattr(env, "borrow_interest_rate", 0.0),
            initial_portfolio_value=getattr(env, "initial_portfolio_value", 10_000.0),
            price_column=price_column,
            continuous_action_thresholds=tuple(
                getattr(env, "continuous_action_thresholds", (-0.33, 0.33))
            ),
            action_every_n_steps=getattr(env, "action_every_n_steps", 1),
            **latency_fields_from_env(env),
        )

        return cls(
            reward_type=getattr(env, "reward_type", RewardType.LOG_RETURN),
            backend=getattr(env, "backend", EnvBackend.TRADINGENV),
            price_column=price_column,
            periods_per_year=periods_per_year,
            env=eval_env,
            benchmarks=benchmark_set,
            reward_eta=float(getattr(env, "reward_eta", 0.01)),
            reward_scale=float(getattr(env, "reward_scale", 1.0)),
            **policy_plot_identity(
                getattr(getattr(config, "training", None), "algorithm", None)
            ),
        )


@dataclass(frozen=True)
class SplitEvaluationResult:
    """Results from evaluating a policy on one data split.

    Pure data structures - no MLflow artifacts or plotting side effects.
    """

    final_reward: float
    last_positions: list[Any]
    simple_returns: np.ndarray
    rollout: Any | None = None
    cumulative_returns: np.ndarray | None = None  # For debugging
    return_series: ReturnSeries | None = None
    metrics: MetricReport | None = None
    plots: dict[str, Any] | None = None  # Raw plot objects


# Steps collected at a time. TorchRL holds each one as its own TensorDict until
# a rollout ends; a million-step test window needed more than 10 GB.
_ROLLOUT_BLOCK_STEPS = 10_000


def rollout_in_blocks(env: Any, max_steps: int, policy: Any, callback: Any) -> Any:
    """Return the same episode as ``env.rollout``, stacked block by block."""
    blocks: list[Any] = []
    state = None
    while True:
        block = env.rollout(
            max_steps=min(_ROLLOUT_BLOCK_STEPS, max_steps),
            policy=policy,
            callback=callback,
            auto_reset=state is None,
            tensordict=state,
        )
        blocks.append(block)
        max_steps -= len(block)
        if max_steps <= 0 or bool(block[-1]["next", "done"].any()):
            return torch.cat(blocks)
        state = env.step_mdp(block[-1])
        # env.rollout skips the callback on the last step it was asked for.
        callback(env, state)


class StrategyEvaluator:
    """Pure evaluation service for trading strategies.

    Decoupled from training logic. Can be used:
    - During training for periodic evaluation
    - After training for final evaluation
    - Standalone for inference-only scenarios
    - In unit tests (mocking only env and policy)
    """

    def __init__(
        self,
        env_factory: Callable[[pd.DataFrame, StrategyEvaluatorConfig], Any],
        policy: Any,
        config: StrategyEvaluatorConfig,
    ):
        """Initialize evaluator.

        Args:
            env_factory: Function that creates environments from dataframes.
                Signature: (df: pd.DataFrame, config: StrategyEvaluatorConfig) -> env
            policy: The trained policy to evaluate (actor, Q-network, etc.)
            config: Evaluation configuration
        """
        self.env_factory = env_factory
        self.policy = policy
        self.config = config

    def _build_env(self, df: pd.DataFrame) -> Any:
        """Build evaluation environment from factory.

        Args:
            df: Price data for the environment

        Returns:
            Environment instance
        """
        return self.env_factory(df, self.config)

    def _run_rollout(self, env: Any, max_steps: int) -> Any:
        """Run deterministic rollout with given policy.

        Args:
            env: Environment to run rollout on
            max_steps: Maximum number of steps

        Returns:
            Rollout TensorDict
        """
        import time as _time

        from tensordict.nn import InteractionType
        from torchrl.envs.utils import set_exploration_type

        # Profiling: cumulative totals across full rollout
        _cb_time_total = [0.0]
        _cb_samples: list[float] = []
        _cb_reward_time = [0.0]
        _cb_action_time = [0.0]
        _cb_done_time = [0.0]
        _inter_cb_total = [0.0]  # time outside callback (env step + policy)
        _pol_time_total = [0.0]  # policy forward pass only
        _last_cb_end: list[float | None] = [None]

        # Wrap the policy to measure forward-pass time separately from env step.
        # env_time per step = inter_cb_time - pol_time  (both measured over the same window)
        _original_policy = self.policy

        class _TimedPolicy:
            def __call__(self_inner, td: Any) -> Any:
                t = _time.monotonic()
                result = _original_policy(td)
                elapsed = _time.monotonic() - t
                _pol_time_total[0] += elapsed
                _fine_pol[0] += elapsed
                return result

        timed_policy = _TimedPolicy()

        _fine_interval = max(1, max_steps // 100)  # 1% intervals for compact trace
        _coarse_interval = max(1, max_steps // 10)  # 10% intervals for full stats
        _step_counter = [0]
        _t_last_fine = [_time.monotonic()]
        _t_last_coarse = [_time.monotonic()]
        # Coarse accumulators (reset each 10%)
        _r_sum = [0.0]
        _r_min = [float("inf")]
        _r_max = [float("-inf")]
        _r_n = [0]
        _a_sum = [0.0]
        _a_long = [0]
        _a_short = [0]
        _a_n = [0]
        _a_extract_fail_n = [0]
        _ep_done = [0]
        _cum_reward = [0.0]
        # Fine accumulators (reset each 1%)
        _fine_cb = [0.0]
        _fine_inter = [0.0]
        _fine_pol = [0.0]
        _fine_reward = [0.0]
        _fine_action = [0.0]
        _fine_done = [0.0]

        def _progress_cb(env: Any, td: Any) -> None:
            cb_start = _time.monotonic()
            # Inter-callback time = env step + policy forward pass
            if _last_cb_end[0] is not None:
                inter_elapsed = cb_start - _last_cb_end[0]
                _inter_cb_total[0] += inter_elapsed
                _fine_inter[0] += inter_elapsed
            _step_counter[0] += 1

            # 1. Reward extraction
            # TorchRL passes td AFTER step_mdp in break_when_any_done=True mode,
            # which strips the "next" sub-key. Try "next/reward" first (nonstop
            # mode), silently skip if missing (stop-early mode drops reward).
            t_reward = _time.monotonic()
            _r_td = td.get(("next", "reward"), None)
            if _r_td is not None:
                r = float(_r_td.mean().item())
                _cum_reward[0] += r
                _r_sum[0] += r
                _r_n[0] += 1
                if r < _r_min[0]:
                    _r_min[0] = r
                if r > _r_max[0]:
                    _r_max[0] = r
            reward_elapsed = _time.monotonic() - t_reward
            _cb_reward_time[0] += reward_elapsed
            _fine_reward[0] += reward_elapsed

            # 2. Action extraction
            t_action = _time.monotonic()
            try:
                a = float(td["action"].float().mean().item())
                _a_sum[0] += a
                _a_n[0] += 1
                if a > 0:
                    _a_long[0] += 1
                elif a < 0:
                    _a_short[0] += 1
            except (KeyError, RuntimeError, AttributeError) as exc:
                _a_extract_fail_n[0] += 1
                # Every occurrence drops this step from a_mean/long_pct/short_pct
                # (used as denominators below), so the first failure is loud;
                # later ones are logged at debug to avoid spamming a bad rollout.
                log_fn = logger.warning if _a_extract_fail_n[0] == 1 else logger.debug
                log_fn(
                    "_progress_cb action extraction failed step={} err={}",
                    _step_counter[0],
                    exc,
                )
            action_elapsed = _time.monotonic() - t_action
            _cb_action_time[0] += action_elapsed
            _fine_action[0] += action_elapsed

            # 3. Done check — "next/done" in nonstop mode, root "done" in stop-early mode
            t_done = _time.monotonic()
            _done_td = td.get(("next", "done"), None) or td.get("done", None)
            if _done_td is not None and bool(_done_td.any().item()):
                _ep_done[0] += 1
            done_elapsed = _time.monotonic() - t_done
            _cb_done_time[0] += done_elapsed
            _fine_done[0] += done_elapsed

            cb_elapsed = _time.monotonic() - cb_start
            _cb_time_total[0] += cb_elapsed
            _fine_cb[0] += cb_elapsed
            if len(_cb_samples) < 1000:
                _cb_samples.append(cb_elapsed)
            _last_cb_end[0] = _time.monotonic()

            # Fine-grain: every 1% — compact per-step timing breakdown
            step = _step_counter[0]
            if step % _fine_interval == 0 and step % _coarse_interval != 0:
                now = _last_cb_end[0]
                pct = 100.0 * step / max_steps
                interval_s = now - _t_last_fine[0]
                steps_s = _fine_interval / max(interval_s, 1e-9)
                n = _fine_interval
                inter_us = _fine_inter[0] / n * 1e6
                pol_us = _fine_pol[0] / n * 1e6
                env_us = max(0.0, inter_us - pol_us)
                cb_us = _fine_cb[0] / n * 1e6
                r_us = _fine_reward[0] / n * 1e6
                a_us = _fine_action[0] / n * 1e6
                d_us = _fine_done[0] / n * 1e6
                total_us = inter_us + cb_us
                env_pct = 100.0 * env_us / total_us if total_us > 0 else 0.0
                pol_pct = 100.0 * pol_us / total_us if total_us > 0 else 0.0
                logger.trace(
                    "rollout: pct={} spd={}/s | step_us={:.0f} env_us={:.0f} env_pct={:.1f} pol_us={:.0f} pol_pct={:.1f} cb_us={:.0f} r_us={:.0f} a_us={:.0f} d_us={:.0f}",
                    int(pct),
                    int(steps_s),
                    total_us,
                    env_us,
                    env_pct,
                    pol_us,
                    pol_pct,
                    cb_us,
                    r_us,
                    a_us,
                    d_us,
                )
                _t_last_fine[0] = now
                _fine_cb[0] = 0.0
                _fine_inter[0] = 0.0
                _fine_pol[0] = 0.0
                _fine_reward[0] = 0.0
                _fine_action[0] = 0.0
                _fine_done[0] = 0.0

            # Coarse: every 10% — full reward/action stats
            if step % _coarse_interval == 0:
                now = _last_cb_end[0]
                pct = 100.0 * step / max_steps
                elapsed = now - _t
                eta = (elapsed / step) * (max_steps - step)
                interval_s = now - _t_last_coarse[0]
                steps_s = _coarse_interval / max(interval_s, 1e-9)

                r_min = _r_min[0] if _r_n[0] else float("nan")
                r_max = _r_max[0] if _r_n[0] else float("nan")
                a_mean = _a_sum[0] / _a_n[0] if _a_n[0] else float("nan")
                long_pct = 100.0 * _a_long[0] / _a_n[0] if _a_n[0] else float("nan")
                short_pct = 100.0 * _a_short[0] / _a_n[0] if _a_n[0] else float("nan")

                # Memory tracking
                gc.collect()
                torch_mb = (
                    torch.cuda.memory_allocated() / 1024 / 1024
                    if torch.cuda.is_available()
                    else 0
                )

                # Detailed timing breakdown (first 10% interval only)
                if step == _coarse_interval:
                    pol_us = _pol_time_total[0] / step * 1e6
                    inter_us = _inter_cb_total[0] / step * 1e6
                    env_us = max(0.0, inter_us - pol_us)
                    cb_us = _cb_time_total[0] / step * 1e6
                    total_us = elapsed / step * 1e6
                    env_pct = 100.0 * env_us / total_us if total_us > 0 else 0.0
                    pol_pct = 100.0 * pol_us / total_us if total_us > 0 else 0.0
                    cb_pct_v = 100.0 * cb_us / total_us if total_us > 0 else 0.0
                    logger.debug(
                        "rollout profiling: steps={} spd={}/s | "
                        "step_us={:.0f} env_us={:.0f} env_pct={:.1f} pol_us={:.0f} pol_pct={:.1f} cb_us={:.0f} cb_pct={:.1f} | "
                        "cb: r_us={:.0f} a_us={:.0f} d_us={:.0f} | mem_mb={:.0f}",
                        step,
                        int(steps_s),
                        total_us,
                        env_us,
                        env_pct,
                        pol_us,
                        pol_pct,
                        cb_us,
                        cb_pct_v,
                        _cb_reward_time[0] / step * 1e6,
                        _cb_action_time[0] / step * 1e6,
                        _cb_done_time[0] / step * 1e6,
                        torch_mb,
                    )

                logger.trace(
                    "rollout: step={}/{} pct={} elapsed_s={:.1f} eta_s={:.1f} spd={}/s | "
                    "r={:.4f} r_min={:.5f} r_max={:.5f} | a={:.2f} long_pct={:.0f} short_pct={:.0f}",
                    step,
                    max_steps,
                    int(pct),
                    elapsed,
                    eta,
                    int(steps_s),
                    _cum_reward[0],
                    r_min,
                    r_max,
                    a_mean,
                    long_pct,
                    short_pct,
                )
                _t_last_coarse[0] = now
                _t_last_fine[0] = now
                # Reset coarse accumulators
                _r_sum[0] = 0.0
                _r_min[0] = float("inf")
                _r_max[0] = float("-inf")
                _r_n[0] = 0
                _a_sum[0] = 0.0
                _a_long[0] = 0
                _a_short[0] = 0
                _a_n[0] = 0
                _ep_done[0] = 0
                # Reset fine accumulators (coarse boundary doubles as fine)
                _fine_cb[0] = 0.0
                _fine_inter[0] = 0.0
                _fine_pol[0] = 0.0
                _fine_reward[0] = 0.0
                _fine_action[0] = 0.0
                _fine_done[0] = 0.0

        # gym_trading_env's History uses dtype='O' (Python object array), accumulating
        # ~82 Python object references per step. Python's gen-2 GC scans all live objects
        # every ~300 steps; at step k that scan is O(k), producing O(k) overhead per step.
        # Disabling auto-GC eliminates this. Manual gc.collect() calls in the callback
        # at 10% intervals still run (gc.collect() ignores the disabled flag) and bound
        # memory growth to one episode's worth of objects between collections.
        gc.collect()
        gc.disable()
        logger.debug("rollout start max_steps={}", max_steps)
        _t = _time.monotonic()
        try:
            with torch.no_grad():
                try:
                    with set_exploration_type(InteractionType.MODE):
                        rollout = rollout_in_blocks(
                            env, max_steps, timed_policy, _progress_cb
                        )
                except (NotImplementedError, RuntimeError) as exc:
                    if not (
                        isinstance(exc, NotImplementedError)
                        or "does not have a mode" in str(exc)
                        or "analytical mode" in str(exc).lower()
                    ):
                        raise
                    # Fallback for distributions without analytical mode
                    with set_exploration_type(InteractionType.DETERMINISTIC):
                        rollout = rollout_in_blocks(
                            env, max_steps, timed_policy, _progress_cb
                        )
        finally:
            gc.enable()
            gc.collect()
        actual_steps = rollout.shape[0] if rollout.ndim > 0 else 1
        if _a_extract_fail_n[0] > 0:
            logger.warning(
                "action extraction failed on {}/{} steps this rollout -- "
                "a_mean/long_pct/short_pct exclude those steps",
                _a_extract_fail_n[0],
                actual_steps,
            )
        elapsed_total = _time.monotonic() - _t
        n = actual_steps if actual_steps > 0 else 1
        pol_avg_us = _pol_time_total[0] / n * 1e6
        inter_avg_us = _inter_cb_total[0] / n * 1e6
        env_avg_us = max(0.0, inter_avg_us - pol_avg_us)
        cb_avg_us = _cb_time_total[0] / n * 1e6
        env_pct = (
            100.0 * env_avg_us / elapsed_total * n / 1e6 if elapsed_total > 0 else 0
        )
        pol_pct = (
            100.0 * pol_avg_us / elapsed_total * n / 1e6 if elapsed_total > 0 else 0
        )
        cb_pct = 100.0 * cb_avg_us / elapsed_total * n / 1e6 if elapsed_total > 0 else 0
        logger.info(
            "rollout done: steps={}/{} elapsed_s={:.1f} spd={}/s | "
            "env_us={:.0f} env_pct={:.1f} pol_us={:.0f} pol_pct={:.1f} cb_us={:.0f} cb_pct={:.1f}",
            actual_steps,
            max_steps,
            elapsed_total,
            int(actual_steps / elapsed_total),
            env_avg_us,
            env_pct,
            pol_avg_us,
            pol_pct,
            cb_avg_us,
            cb_pct,
        )
        return rollout

    def _equity_value_source(self) -> str:
        """Name the origin of the plotted equity path, mirroring _extract_return_series."""
        if self.config.backend.lower() == EnvBackend.TRADINGENV:
            return "broker NLV"
        if is_anytrading_backend(self.config.backend):
            return "the environment's own portfolio value"
        if self.config.reward_type == RewardType.LOG_RETURN:
            return "compounded log-return rewards"
        return "environment returns"

    def _extract_return_series(
        self, env: Any, rollout: Any, max_steps: int
    ) -> ReturnSeries | None:
        """Extract strategy returns based on reward type and backend.

        Args:
            env: Environment (for NLV extraction)
            rollout: Rollout TensorDict (for reward extraction)
            max_steps: Number of steps

        Returns:
            ReturnSeries when a true return path is available.
        """
        # Extract NLV-based returns for TradingEnv backend
        if self.config.backend.lower() == EnvBackend.TRADINGENV:
            series = extract_tradingenv_return_series(env, max_steps)
            if series is not None:
                return series

        # A shaped reward (DSR) is not a return; the wrapper keeps the value path.
        if is_anytrading_backend(self.config.backend):
            series = extract_anytrading_return_series(env, max_steps)
            if series is not None:
                return series

        # Extract reward-stream returns for log_return. Not on tradingenv: its
        # reward carries env.reward_scale and clipping, so when the NLV path is
        # unusable (bankruptcy) the metrics must be NaN, not a scaled reward.
        if self.config.reward_type == RewardType.LOG_RETURN and not is_broker_backend(
            self.config.backend
        ):
            rewards = rollout["next", "reward"].detach().cpu().numpy()[:max_steps]
            ruined = rollout["next", "terminated"].cpu().numpy()[:max_steps]
            return RewardSeries(
                rewards, self.config.reward_type, ruined=ruined
            ).to_return_series()

        return None

    def _compute_metrics(
        self,
        simple_returns: np.ndarray,
        df: pd.DataFrame,
        positions: list[Any] | None = None,
    ) -> MetricReport:
        """Compute financial metrics from strategy returns.

        Args:
            simple_returns: Strategy simple returns
            df: DataFrame with price column for benchmark
            positions: Per-step position values (portfolio weights or discrete
                actions) used to compute pct_long / pct_short.

        Returns:
            MetricReport with all computed metrics.
        """
        # Benchmarks must sit on the rows the agent was filled at (latency shift).
        df = latency_price_frame(df, getattr(self.config, "env", None))
        # Get price column for benchmark comparison
        price_column = self.config.price_column
        if price_column not in df.columns:
            raise ValueError(
                f"Price column '{price_column}' not found in the evaluation frame; "
                "refusing to benchmark against a different series."
            )

        price_series = df[price_column]

        # Compute benchmark returns
        if len(price_series) > 1:
            benchmark_simple_returns = (
                price_series.pct_change().iloc[1:].to_numpy(dtype=float)
            )
        else:
            benchmark_simple_returns = np.array([])

        if is_broker_backend(self.config.backend):
            benchmark_simple_returns = align_benchmark_to_broker_returns(
                benchmark_simple_returns
            )
        elif is_anytrading_backend(self.config.backend):
            # Same pairing as the benchmark table (#1646): otherwise an agent
            # identical to buy-and-hold reports alpha and an IR against it (#1762).
            benchmark_simple_returns = align_benchmark_to_flat_start(
                benchmark_simple_returns
            )

        actions_array = np.asarray(positions, dtype=float) if positions else None

        # Prefer index-derived annualization (mirrors report.py:242-245): the
        # config's timeframe-derived periods_per_year silently defaults to 252
        # for intraday data when data.timeframe is absent or unrecognized,
        # understating annualized vol/Sharpe by orders of magnitude.
        from trading_rl.evaluation.report import _periods_per_year_from_index

        index_ppy = _periods_per_year_from_index(df)
        periods_per_year = index_ppy or self.config.periods_per_year
        if index_ppy is not None and index_ppy != self.config.periods_per_year:
            logger.debug(
                "periods_per_year={} (index-derived) overrides config={} ",
                index_ppy,
                self.config.periods_per_year,
            )

        # Build full metric report
        return build_metric_report(
            strategy_simple_returns=simple_returns,
            benchmark_simple_returns=benchmark_simple_returns,
            actions=actions_array,
            periods_per_year=periods_per_year,
            risk_free_rate_annual=0.0,
        )

    def _extract_last_positions(self, actions: Any, max_steps: int) -> list[Any]:
        """Extract final positions from rollout actions.

        Handles both discrete (-1, 0, 1) and continuous (portfolio weights 0-1).

        Args:
            actions: Action tensor or similar
            max_steps: Maximum number of steps

        Returns:
            List of positions (one per step)
        """
        if actions is None:
            return []

        action_tensor = (
            actions.detach().cpu() if hasattr(actions, "detach") else actions
        )
        is_portfolio = str(self.config.backend).lower() == EnvBackend.TRADINGENV

        # Handle continuous portfolio actions
        if is_portfolio:
            # Preserve exactly one action item per transition: a flat reshape(-1)
            # here would flatten the asset axis together with the timestep axis
            # for multi-asset weight vectors, pairing individual asset components
            # with unrelated timesteps downstream (metrics, rollout artifact).
            actions_array = held_actions(
                np.asarray(action_tensor, dtype=float),
                self.config.env.action_every_n_steps,
            )
            if actions_array.ndim > 1 and actions_array.shape[-1] > 1:
                return actions_array[:max_steps].tolist()
            return actions_array.reshape(-1)[:max_steps].tolist()

        if self.config.backend == EnvBackend.GYM_TRADING_CONTINUOUS:
            return executed_positions(
                np.asarray(action_tensor)[:max_steps],
                self.config.env.positions or list(TradePosition),
                list(self.config.env.continuous_action_thresholds),
            ).tolist()

        if action_tensor.ndim > 1 and action_tensor.shape[-1] > 1:
            action_tensor = action_tensor.argmax(dim=-1)

        flat_actions = np.asarray(action_tensor, dtype=float).reshape(-1)[:max_steps]
        mapped = discrete_indices_to_positions(
            flat_actions, self.config.env.positions, self.config.backend
        )
        return flat_actions.tolist() if mapped is None else mapped.tolist()

    def evaluate_split(
        self,
        split: str,
        df: pd.DataFrame,
        env: Any | None = None,
    ) -> SplitEvaluationResult:
        """Evaluate strategy on one data split.

        Args:
            split: Split name ("train", "val", or "test")
            df: DataFrame with OHLCV data for this split
            env: Optional pre-built environment. Supplying this avoids rebuilding
                a different backend or observation shape from a reduced config.

        Returns:
            SplitEvaluationResult with returns, metrics, and plots
        """
        if len(df) < 2:
            # Skip tiny splits (need at least 2 for pct_change)
            return SplitEvaluationResult(
                final_reward=float("nan"),
                last_positions=[],
                simple_returns=np.array([]),
                metrics=MetricReport.all_nan(),
                plots=None,
            )

        max_steps = self.config.max_steps or len(df) - 1
        logger.debug(
            "evaluate_split split={} max_steps={} df_rows={}", split, max_steps, len(df)
        )

        # Use the caller-provided environment when available. Training code
        # already builds split-specific envs from the full ExperimentConfig.
        env = env if env is not None else self._build_env(df)

        # Run deterministic rollout
        _t = time.monotonic()
        rollout = self._run_rollout(env, max_steps)
        logger.trace(
            "evaluate_split: rollout elapsed_s={:.2f} steps={}",
            time.monotonic() - _t,
            max_steps,
        )

        # Extract returns
        _t = time.monotonic()
        return_series = self._extract_return_series(env, rollout, max_steps)
        logger.trace(
            "evaluate_split: extract_returns elapsed_s={:.2f}", time.monotonic() - _t
        )
        if return_series is None:
            simple_returns = np.array([], dtype=float)
            cumulative_returns = None
        else:
            simple_returns = return_series.to_simple().values
            cumulative_returns = return_series.to_cumulative_log(
                include_initial=True
            ).values

        # Extract last positions before metrics so we can pass them in
        actions = rollout.get("action", None)
        last_positions = (
            self._extract_last_positions(actions, max_steps)
            if actions is not None
            else []
        )

        # Compute metrics (pass positions for pct_long / pct_short)
        _t = time.monotonic()
        metrics = (
            self._compute_metrics(simple_returns, df, last_positions)
            if self.config.enable_metrics
            else None
        )
        logger.trace(
            "evaluate_split: compute_metrics elapsed_s={:.2f}", time.monotonic() - _t
        )

        # Generate plots
        plots = None
        if self.config.enable_plots:
            enabled = set(self.config.eval_plots)
            plots = {}
            bench_df = latency_price_frame(df, getattr(self.config, "env", None))

            if "rewards" in enabled or "positions" in enabled:
                _t = time.monotonic()
                is_portfolio = self.config.backend.lower() == EnvBackend.TRADINGENV
                rollout_data = build_rollout_plot_data(
                    [rollout],
                    max_steps,
                    is_portfolio=is_portfolio,
                    df=bench_df,
                    reward_type=self.config.reward_type,
                    max_plot_points=self.config.max_plot_points,
                    show_allocation_ma=self.config.show_allocation_ma,
                    allocation_ma_window=self.config.allocation_ma_window,
                    training_steps=self.config.training_steps,
                    training_episodes=self.config.training_episodes,
                    show_benchmarks=self.config.show_reward_benchmarks,
                    benchmark_price_column=self.config.price_column,
                    reward_eta=self.config.reward_eta,
                    reward_scale=self.config.reward_scale,
                    positions=self.config.env.positions,
                    backend=str(self.config.backend),
                    continuous_action_thresholds=list(
                        self.config.env.continuous_action_thresholds
                    ),
                    policy_name=self.config.policy_label,
                )
                logger.trace(
                    "evaluate_split: build_rollout_plot_data elapsed_s={:.2f}",
                    time.monotonic() - _t,
                )
                plots["_rollout_plot_data"] = rollout_data
                if "rewards" in enabled:
                    plots["reward_plot"] = plot_rewards(
                        rollout_data["rewards"],
                        training_steps=rollout_data["training_steps"],
                        training_episodes=rollout_data["training_episodes"],
                        reward_type=rollout_data["reward_type"],
                        stride=rollout_data["stride"],
                        n_obs=rollout_data["n_obs"],
                        date_str=rollout_data["date_str"],
                    )
                if "positions" in enabled:
                    plots["action_plot"] = plot_actions(
                        rollout_data["actions"],
                        df_ma=rollout_data.get("actions_ma"),
                        is_portfolio=rollout_data["is_portfolio"],
                        training_steps=rollout_data["training_steps"],
                        training_episodes=rollout_data["training_episodes"],
                        stride=rollout_data["stride"],
                        n_obs=rollout_data["n_obs"],
                        date_str=rollout_data["date_str"],
                        allocation_ma_window=rollout_data.get("allocation_ma_window")
                        or self.config.allocation_ma_window,
                        actions_are_positions=rollout_data.get(
                            "actions_are_positions", False
                        ),
                    )

            if "portfolio_value" in enabled:
                plot_series = return_series or (
                    ReturnSeries(simple_returns, ReturnKind.SIMPLE)
                    if simple_returns.size
                    else None
                )
                if plot_series is not None:
                    try:
                        _t = time.monotonic()
                        equity_data = build_equity_plot_data(
                            None,
                            max_steps,
                            df_prices=bench_df,
                            broker_returns=is_broker_backend(self.config.backend),
                            flat_start=is_anytrading_backend(self.config.backend),
                            static_short=holds_static_shares(self.config.backend),
                            actual_returns_list=[plot_series],
                            initial_portfolio_value=self.config.env.initial_portfolio_value,
                            benchmark_price_column=self.config.price_column,
                            reward_type=self.config.reward_type,
                            max_plot_points=self.config.max_plot_points,
                            training_steps=self.config.training_steps,
                            training_episodes=self.config.training_episodes,
                            benchmarks=self.config.benchmarks,
                            value_source=self._equity_value_source(),
                            policy_mode=self.config.policy_mode,
                            policy_name=self.config.policy_label,
                        )
                        plots["_equity_plot_data"] = equity_data
                        plots["portfolio_value_plot"] = plot_equity_curve(
                            equity_data["returns"],
                            initial_portfolio_value=equity_data[
                                "initial_portfolio_value"
                            ],
                            policy_mode=equity_data["policy_mode"],
                            training_steps=equity_data["training_steps"],
                            training_episodes=equity_data["training_episodes"],
                            date_str=equity_data["date_str"],
                            n_obs=equity_data["n_obs"],
                            stride=equity_data["stride"],
                            symbols=equity_data["symbols"],
                            n_total_symbols=equity_data["n_total_symbols"],
                            value_source=equity_data["value_source"],
                        )
                        logger.trace(
                            "evaluate_split: portfolio_value_plot elapsed_s={:.2f}",
                            time.monotonic() - _t,
                        )
                    except Exception:
                        logger.opt(exception=True).warning(
                            "evaluate_split: portfolio value plot failed"
                        )

        return SplitEvaluationResult(
            final_reward=float(rollout["next", "reward"].sum().item()),
            last_positions=last_positions,
            simple_returns=simple_returns,
            rollout=rollout,
            cumulative_returns=cumulative_returns,
            return_series=return_series,
            metrics=metrics,
            plots=plots,
        )

    def evaluate_all_splits(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> dict[str, SplitEvaluationResult]:
        """Evaluate strategy on all data splits.

        Args:
            train_df: Training data
            val_df: Validation data
            test_df: Test data

        Returns:
            Dict mapping split names to SplitEvaluationResult
        """
        results = {}

        for split, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
            results[split] = self.evaluate_split(split, df)

        return results
