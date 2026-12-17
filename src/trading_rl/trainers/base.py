"""Base trainer and utilities."""

import contextlib
import time
import warnings
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
import torch.multiprocessing as mp
import torchrl.collectors.collectors as torchrl_collectors
from tensordict.nn import InteractionType, set_composite_lp_aggregate
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, ReplayBuffer
from torchrl.envs.utils import set_exploration_type

from logger import get_logger, is_level_enabled
from trading_rl.config import EvaluationConfig, TrainingConfig, absolute_tracking_uri
from trading_rl.constants import BenchmarkName
from trading_rl.evaluation.returns import ReturnKind, ReturnSeries
from trading_rl.profiler import get_profiler
from trading_rl.trainers.checkpointing import (
    FEATURE_COLUMNS_ORDER,
    CheckpointManager,
    TrainingCheckpoint,
)
from trading_rl.trainers.episode_stats import EpisodeStatsTracker
from trading_rl.trainers.health_monitor import TrainingHealthMonitor
from trading_rl.trainers.runtime_hooks import TrainerRuntimeHooks
from trading_rl.trainers.training_loop import TrainingLoop
from trading_rl.trainers.warmup import WarmupController

_MIN_BATCH_SUCCESS_RATE = (
    70.0  # Warn if fewer than this % of optimization batches succeed
)
_MAX_CONSECUTIVE_SKIPPED_BATCHES = 10


@runtime_checkable
class TrainerCallback(Protocol):
    """Structural contract for a trainer's optional per-step callback.

    ``MLflowTrainingCallback`` satisfies this duck-typed; nothing needs to
    subclass it. ``_NullTrainerCallback`` below is the no-op default so trainers
    can call ``self.callback.log_training_step(...)`` unconditionally.
    """

    def log_training_step(
        self,
        step: int,
        actor_loss: float | None,
        value_loss: float,
        *,
        extra_metrics: dict | None = None,
    ) -> None: ...


class _NullTrainerCallback:
    """No-op TrainerCallback used when no real callback is supplied.

    Deliberately does NOT implement ``log_episode_stats`` — the training loop
    gates that call on ``hasattr(callback, "log_episode_stats")``, so a null
    callback keeps episode-stat accumulation switched off exactly as ``None``
    did.
    """

    def log_training_step(self, *args: Any, **kwargs: Any) -> None:
        return None


_NULL_CALLBACK = _NullTrainerCallback()


@dataclass(frozen=True)
class EvaluationOutput:
    """Evaluation return value with tuple-compatible plot/metric payload."""

    reward_plot: Any
    action_plot: Any
    action_probs_plot: Any
    final_reward: float
    last_positions: Any
    equity_curve_plot: Any
    merged_plot: Any
    result: Any

    def __iter__(self):
        yield self.reward_plot
        yield self.action_plot
        yield self.action_probs_plot
        yield self.final_reward
        yield self.last_positions
        yield self.equity_curve_plot
        yield self.merged_plot


def _install_first_critic(qvalue_params: Any, module: torch.nn.Module) -> None:
    """Point ``module`` at the first of a loss's stacked twin-critic parameters.

    ``qvalue_params[0].to_module(module)`` installed the slices as ordinary
    attributes, so ``module.parameters()`` and ``state_dict()`` came back empty
    and every critic diagnostic read 0 (#1641). Each slice is then registered
    as a parameter. It shares storage with the stacked tensor, so it tracks
    the optimizer's in-place updates; gradients stay on the loss's parameters.

    Args:
        qvalue_params: Stacked critic parameters of a TorchRL loss, leading
            dimension the critic index.
        module: The critic module to expose critic 0 through.
    """
    critic0 = qvalue_params[0]
    critic0.to_module(module)
    for key, tensor in critic0.items(True, True):
        owner = module.get_submodule(".".join(key[:-1]))
        name = key[-1]
        # to_module (and the loss's functional calls) leave a plain attribute
        # in the slot, which would shadow the registered parameter.
        owner.__dict__.pop(name, None)
        owner._buffers.pop(name, None)
        owner._parameters[name] = torch.nn.Parameter(
            tensor.detach(), requires_grad=False
        )


def _log_network_stats(
    log, algo: str, actor: torch.nn.Module, critic: torch.nn.Module
) -> None:
    """Emit a TRACE line with parameter and gradient statistics for actor and critic."""

    def _stats(net: torch.nn.Module) -> tuple[float, float, float, int]:
        params = list(net.parameters())
        abs_sum = sum(p.detach().abs().sum().item() for p in params)
        norm = sum(p.detach().pow(2).sum().item() for p in params) ** 0.5
        grad_norm = (
            sum(
                p.grad.detach().pow(2).sum().item()
                for p in params
                if p.grad is not None
            )
            ** 0.5
        )
        n = sum(p.numel() for p in params)
        return abs_sum, norm, grad_norm, n

    a_abs, a_norm, a_gnorm, a_n = _stats(actor)
    c_abs, c_norm, c_gnorm, c_n = _stats(critic)
    log.trace(
        "{} network_stats "
        "actor_abs_sum={:.4f} actor_norm={:.4f} actor_grad_norm={:.4f} actor_n_params={} "
        "critic_abs_sum={:.4f} critic_norm={:.4f} critic_grad_norm={:.4f} critic_n_params={}",
        algo,
        a_abs,
        a_norm,
        a_gnorm,
        a_n,
        c_abs,
        c_norm,
        c_gnorm,
        c_n,
    )


class _LocalTrajectoryPool:
    """Minimal trajectory pool that avoids shared memory requirements."""

    def __init__(self, ctx=None, lock: bool = False):
        self.ctx = ctx
        self._traj_id = torch.zeros((), device="cpu", dtype=torch.int)
        if lock:
            self.lock = (ctx or mp).RLock()
        else:
            self.lock = contextlib.nullcontext()

    def get_traj_and_increment(self, n: int = 1, device=None):
        with self.lock:
            start = int(self._traj_id.item())
            out = torch.arange(start, start + n, device=device)
            self._traj_id.copy_(torch.tensor(out[-1].item() + 1))
        return out


logger = get_logger(__name__)


def _observation_ndim(env: Any) -> int | None:
    """Dimensions of a single observation, or None without an environment spec."""
    try:
        return len(env.observation_spec["observation"].shape)
    except (AttributeError, KeyError, TypeError):
        return None


def _collect_mlflow_meta() -> dict:
    """Collect MLflow metadata; always includes tracking_uri when mlflow is available."""
    try:
        import mlflow

        # Store an absolute URI: a relative sqlite path would be resolved
        # against whatever cwd a later resume runs in (#1947).
        meta: dict = {"tracking_uri": absolute_tracking_uri(mlflow.get_tracking_uri())}
        run = mlflow.active_run()
        if run is None:
            return meta
        experiment = mlflow.get_experiment(run.info.experiment_id)
        meta.update(
            {
                "run_id": run.info.run_id,
                "run_name": run.data.tags.get("mlflow.runName"),
                "experiment_id": run.info.experiment_id,
                "experiment_name": experiment.name if experiment else None,
            }
        )
        return meta
    except Exception:
        logger.opt(exception=True).warning(
            "_collect_mlflow_meta failed; checkpoint will have no mlflow metadata"
        )
        return {}


def _patch_torchrl_trajectory_pool() -> None:
    """Replace TorchRL's _TrajectoryPool with a shared-memory-free implementation.

    Called lazily from BaseTrainer.__init__ so importing this module does not
    mutate TorchRL's global state.  The patch is idempotent — applying it
    twice is safe.

    TorchRL ≤0.11 exposed _TrajectoryPool on torchrl.collectors.collectors;
    0.12 moved it to torchrl.collectors.utils, and 0.15 imports it by name into
    the collector implementation modules, so patching utils alone no longer
    reaches the single-process Collector. Patch every module holding the name.
    """
    import importlib

    modules = [torchrl_collectors]
    for name in ("utils", "_single", "_runner", "_multi_base"):
        try:
            modules.append(importlib.import_module(f"torchrl.collectors.{name}"))
        except ImportError:
            continue

    patched = False
    for _mod in modules:
        if (
            hasattr(_mod, "_TrajectoryPool")
            and _mod._TrajectoryPool is not _LocalTrajectoryPool
        ):
            _mod._TrajectoryPool = _LocalTrajectoryPool
            patched = True
    if patched:
        logger.debug("patched torchrl _TrajectoryPool -> _LocalTrajectoryPool")


def _run_evaluation(
    trainer: Any,
    df: Any,
    max_steps: int,
    config: Any = None,
    algorithm: str | None = None,
    eval_env: Any | None = None,
) -> EvaluationOutput:
    """Run a policy evaluation rollout and build result plots.

    Extracted from BaseTrainer.evaluate() so the logic is testable without
    subclassing and so subclass overrides remain thin.

    Returns:
        (reward_plot, action_plot, None, final_reward, last_positions,
         equity_curve_plot, merged_plot)
    """
    from trading_rl.config import DEFAULT_INITIAL_PORTFOLIO_VALUE, EvaluationRunParams
    from trading_rl.envs.latency import latency_price_frame
    from trading_rl.evaluation.evaluator import (
        StrategyEvaluator,
        StrategyEvaluatorConfig,
    )
    from trading_rl.evaluation.returns import (
        holds_static_shares,
        is_anytrading_backend,
        is_broker_backend,
    )
    from trading_rl.utils import create_equity_curve_plot, create_merged_comparison_plot

    env_to_use = eval_env or trainer.env
    params = EvaluationRunParams.from_config(config) if config else None
    eval_config_kwargs: dict[str, Any] = {}

    if params:
        from trading_rl.evaluation.evaluator import (
            EvaluatorEnvConfig,
            latency_fields_from_env,
        )

        eval_config_kwargs = {
            "reward_type": params.reward_type,
            "backend": params.backend,
            "price_column": params.price_column,
            "max_steps": max_steps,
            "enable_plots": True,
            "enable_metrics": False,
            "max_plot_points": params.max_plot_points,
            "show_allocation_ma": params.show_allocation_ma,
            "allocation_ma_window": params.allocation_ma_window,
            "eval_plots": params.eval_plots,
            "training_steps": int(trainer.total_count) if trainer is not None else None,
            "training_episodes": int(trainer.total_episodes)
            if trainer is not None
            else None,
            "benchmarks": params.benchmarks,
            "env": EvaluatorEnvConfig(
                name=params.env_name,
                positions=params.positions,
                mode=params.mode,
                trading_fees=params.trading_fees,
                borrow_interest_rate=params.borrow_interest_rate,
                initial_portfolio_value=params.initial_portfolio_value,
                price_column=params.price_column,
                continuous_action_thresholds=params.continuous_action_thresholds,
                action_every_n_steps=params.action_every_n_steps,
                **latency_fields_from_env(params),
            ),
        }

    from trading_rl.evaluation.evaluator import policy_plot_identity

    eval_config = StrategyEvaluatorConfig(
        **eval_config_kwargs, **policy_plot_identity(algorithm)
    )
    profiler = get_profiler()

    evaluator = StrategyEvaluator(
        env_factory=lambda _df, _cfg: env_to_use,
        policy=trainer.actor,
        config=eval_config,
    )

    _t = time.monotonic()
    with profiler.stage("agent_rollout", 2):
        result = evaluator.evaluate_split("eval", df, env=env_to_use)
    logger.trace("evaluate.rollout_and_metrics elapsed_s={:.2f}", time.monotonic() - _t)

    _enabled_plots = set(eval_config.eval_plots)
    reward_plot = result.plots.get("reward_plot") if result.plots else None
    action_plot = result.plots.get("action_plot") if result.plots else None

    equity_curve_plot = None
    # No strategy path (e.g. a non-positive broker NLV): an equity figure would
    # show only the benchmarks under a broker-NLV caption, so skip it as the
    # evaluator does (#1618).
    has_strategy_series = (
        result.return_series is not None or np.asarray(result.simple_returns).size > 0
    )
    if "portfolio_value" in _enabled_plots and not has_strategy_series:
        logger.warning(
            "No strategy return series available; skipping equity curve plot"
        )
    elif "portfolio_value" in _enabled_plots:
        with profiler.stage("plot_equity_curve", 2):
            _t = time.monotonic()
            logger.trace("create_equity_curve_plot start n_steps={}", max_steps)
            plot_series = result.return_series or ReturnSeries(
                result.simple_returns, ReturnKind.SIMPLE
            )
            equity_curve_plot = create_equity_curve_plot(
                None,
                max_steps,
                # Benchmarks on the agent's fill rows, lagged like broker NLV,
                # so the curves compare the same price moves as the metrics.
                df_prices=latency_price_frame(df, params) if params else df,
                broker_returns=bool(params) and is_broker_backend(params.backend),
                flat_start=bool(params) and is_anytrading_backend(params.backend),
                # Same Short-and-Hold as the benchmark table and the evaluator
                # plot: a fixed share count on gym_trading_env (#1850, #1878).
                static_short=bool(params) and holds_static_shares(params.backend),
                env=env_to_use,
                actual_returns_list=[plot_series],
                initial_portfolio_value=(
                    float(params.initial_portfolio_value)
                    if params
                    else DEFAULT_INITIAL_PORTFOLIO_VALUE
                ),
                benchmark_price_column=params.price_column if params else "close",
                benchmarks=params.benchmarks
                if params
                else frozenset({BenchmarkName.BUY_AND_HOLD}),
                training_steps=trainer.total_count,
                training_episodes=trainer.total_episodes,
                n_total_symbols=params.n_total_symbols if params else None,
                max_plot_points=params.max_plot_points if params else None,
                reward_type=str(params.reward_type) if params else None,
                value_source=(
                    evaluator._equity_value_source()
                    if hasattr(evaluator, "_equity_value_source")
                    else None
                ),
            )
            logger.trace(
                "evaluate.plot_equity_curve elapsed_s={:.2f}", time.monotonic() - _t
            )

    merged_plot = None
    if reward_plot is not None and action_plot is not None:
        with profiler.stage("plot_merged", 2):
            _t = time.monotonic()
            merged_plot = create_merged_comparison_plot(
                reward_plot, action_plot, equity_curve_plot
            )
            logger.trace("evaluate.plot_merged elapsed_s={:.2f}", time.monotonic() - _t)

    return EvaluationOutput(
        reward_plot=reward_plot,
        action_plot=action_plot,
        action_probs_plot=None,
        final_reward=float(result.final_reward),
        last_positions=result.last_positions,
        equity_curve_plot=equity_curve_plot,
        merged_plot=merged_plot,
        result=result,
    )


def _build_sync_data_collector(
    *,
    env: Any,
    actor: Any,
    config: TrainingConfig,
) -> Collector:
    """Construct TorchRL's single-process collector."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="SyncDataCollector has been deprecated.*",
            category=DeprecationWarning,
        )
        return Collector(
            create_env_fn=lambda: env,
            policy=actor,
            frames_per_batch=config.frames_per_batch,
            # Unbounded: the training loop stops on config.max_steps, which a
            # resume with --additional-steps raises after this is built.
            total_frames=-1,
            # Add the transforms the policy needs (InitTracker marks episode
            # starts, which stateful exploration noise resets on). torchrl
            # 0.16 makes this the default; opting in now keeps behaviour the
            # same across that upgrade.
            auto_register_policy_transforms=True,
        )


def _cumulative_log_returns_for_plot(
    simple_returns: np.ndarray,
    cumulative_returns: np.ndarray | None,
) -> np.ndarray:
    """Return one cumulative log-return value per plotted step."""
    series = (
        ReturnSeries(
            cumulative_returns,
            ReturnKind.CUMULATIVE_LOG,
            includes_initial=True,
        )
        if cumulative_returns is not None
        else ReturnSeries(simple_returns, ReturnKind.SIMPLE)
    )
    return series.to_cumulative_log(include_initial=False).values


class BaseTrainer(ABC):
    """Common utilities shared by RL trainers."""

    # True when value_net holds only a view of critic params that network_state
    # already stores (twin-critic trainers), so its own state_dict is not reloaded.
    _value_net_state_is_redundant = False

    def __init__(
        self,
        actor: Any,
        value_net: Any,
        env: Any,
        config: TrainingConfig,
        *,
        n_obs: int,
        n_act: int,
        actor_hidden_dims: list[int],
        value_hidden_dims: list[int],
        eval_config: EvaluationConfig | None = None,
        eval_env: Any | None = None,
        eval_data_len: int | None = None,
        enable_composite_lp: bool = False,
        checkpoint_dir: str | None = None,
        checkpoint_prefix: str | None = None,
        use_replay_buffer: bool = True,
    ):
        _patch_torchrl_trajectory_pool()
        self.actor = actor
        self.value_net = value_net
        self.env = env
        self.config = config
        self.eval_config = eval_config or EvaluationConfig()
        self.callback = None  # coerced to _NULL_CALLBACK by the setter
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_prefix = checkpoint_prefix
        # Scaler state of the training features. Set before training so periodic
        # and interrupt checkpoints can be evaluated like the final one.
        self.feature_pipeline_state: dict[str, dict[str, float]] | None = None
        # Experiment seed stored in checkpoints; it picks the rotated eval
        # symbol and benchmark seeds when the checkpoint is evaluated (#1845).
        self.seed: int | None = None
        # Observed columns stored in checkpoints so evaluate/resume can refuse
        # a reordered or swapped column list (#1882).
        self.feature_columns: list[str] | None = None
        # Action-to-position mapping stored so evaluate/resume can refuse an
        # edited env.positions of the same length (#1972).
        self.action_mapping: dict[str, list[float]] | None = None
        # Feature definition fingerprints, checked where evaluation restores the
        # scaler state by name instead of refitting it (#1974).
        self.feature_definitions: dict[str, str] | None = None

        self.n_obs = n_obs
        self.n_act = n_act
        self.actor_hidden_dims = actor_hidden_dims
        self.value_hidden_dims = value_hidden_dims
        self._eval_env = eval_env
        self._eval_data_len = eval_data_len

        self._use_replay_buffer = use_replay_buffer
        self.replay_buffer = (
            ReplayBuffer(storage=LazyTensorStorage(config.buffer_size))
            if use_replay_buffer
            else None
        )
        self.collector = _build_sync_data_collector(
            env=env,
            actor=actor,
            config=config,
        )

        # Training state
        self.total_count = 0
        self.total_episodes = 0
        self._replay_buffer_max_step_count = 0
        self._last_optimization_step: int | None = None
        self.logs = defaultdict(list)
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=checkpoint_dir,
            checkpoint_prefix=checkpoint_prefix,
            interval=getattr(config, "checkpoint_interval", 0),
            save_buffer=getattr(config, "save_buffer", False),
        )
        self.runtime_hooks = TrainerRuntimeHooks(self)
        self.health_monitor = TrainingHealthMonitor(
            stale_policy_min_ratio=getattr(config, "es_stale_policy_min_ratio", 0.0),
            stale_policy_window=getattr(config, "es_stale_policy_window", 20),
            saturation_max_rate=getattr(config, "es_saturation_max_rate", 0.0),
            saturation_window=getattr(config, "es_saturation_window", 20),
        )
        self.episode_stats = EpisodeStatsTracker(
            env=env,
            logs=self.logs,
            compute_exploration_ratio=self._compute_exploration_ratio,
            get_last_episode_final_nlv=self._get_last_episode_final_nlv,
            get_current_episode_context=self._get_current_episode_context,
            get_episode_latency_ticks=self._get_episode_latency_ticks,
            health_monitor=self.health_monitor,
            policy_actions=self._deterministic_policy_actions,
            is_warmup=self._in_warmup,
        )
        self.warmup_controller = WarmupController(
            collector=self.collector,
            init_rand_steps=int(getattr(config, "init_rand_steps", 0)),
            frames_per_batch=int(getattr(config, "frames_per_batch", 0)),
            replay_buffer=self.replay_buffer,
            use_replay_buffer=use_replay_buffer,
        )
        self._current_batch = None

        if enable_composite_lp:
            set_composite_lp_aggregate(True).set()

        # Counters used by off-policy trainers; harmless for on-policy ones.
        self.successful_batches = 0
        self.skipped_batches = 0
        # Completed critic updates. TD3's policy_delay phase is keyed to this,
        # not to the global optimisation step, which also counts the batches
        # collected during random warm-up and the skipped (non-finite) ones.
        self._critic_updates = 0
        self._consecutive_skips = 0

    def _schedule_state(self) -> dict:
        """Last fire steps of checkpoint/eval/explainability, for exact resumption."""
        state: dict = {}
        manager = self.__dict__.get("checkpoint_manager")
        # Only while periodic saving is on: a run that never saves records 0,
        # which would make a resume that enables it save after one batch and
        # anchor the cadence there; without the key resume anchors it at the
        # resume step (#1966).
        if (
            manager is not None
            and hasattr(manager, "_last_checkpoint_step")
            and getattr(manager, "_interval", 1) > 0
        ):
            state["checkpoint"] = int(manager._last_checkpoint_step)
        hooks = getattr(self, "runtime_hooks", None)
        if hooks is not None and hasattr(hooks, "schedule_state"):
            state.update(hooks.schedule_state())
        return state

    def _find_env_attr(self, name: str) -> Any:
        """Walk the TorchRL wrapper chain to the first env exposing *name*."""
        obj = getattr(self, "env", None)
        for _ in range(10):
            if obj is None:
                return None
            attr = getattr(obj, name, None)
            if attr is not None:
                return attr
            obj = (
                getattr(obj, "base_env", None)
                or getattr(obj, "_env", None)
                or getattr(obj, "env", None)
            )
        return None

    def _env_reward_state(self) -> dict | None:
        """Cross-episode reward moments of the env, or None when it keeps none."""
        getter = self._find_env_attr("dsr_state_dict")
        return getter() if callable(getter) else None

    def _in_warmup(self) -> bool:
        """Off-policy trainer whose collector still runs the random policy.

        Keyed to the warm-up controller rather than "no loss logged yet": the
        controller switches policy at init_rand_steps rounded up to a batch
        multiple, so episodes of the last random batch could otherwise be
        scored after the first gradient update (#1744). Episode stats are
        logged before ``on_batch_end`` switches the policy, so this reflects
        the policy that collected the batch being logged.
        """
        if not getattr(self, "_use_replay_buffer", False):
            return False
        controller = getattr(self, "warmup_controller", None)
        if controller is not None:
            return controller.in_random_phase
        return not self.logs.get("loss_value")

    @property
    def callback(self) -> TrainerCallback:
        """The per-step callback. Never ``None`` — a null no-op stands in."""
        return self._callback

    @callback.setter
    def callback(self, value: TrainerCallback | None) -> None:
        # The training loop assigns trainer.callback = <arg to train()>, which
        # may be None; coerce so call sites never have to guard.
        self._callback = value if value is not None else _NULL_CALLBACK

    def _global_optimization_step(
        self, batch_idx: int, inner_idx: int, steps_per_batch: int
    ) -> int:
        """Compute stable global optimization step index."""
        offset = getattr(self, "_log_step_offset", 0)
        step = offset + (batch_idx * steps_per_batch + inner_idx)
        self._last_optimization_step = step
        return step

    def _log_periodic_eval_metrics(self, mean_reward: float, sum_reward: float) -> None:
        """Send a periodic eval result to the tracking callback.

        Without this the ``eval_interval`` rollouts reached only the console and
        ``self.logs``, so no learning curve was recorded (#1924). The step is the
        optimization step the evaluation ran at, the axis ``eval_interval``
        counts in.

        Parameters
        ----------
        mean_reward : float
            Mean per-step reward of the eval rollout.
        sum_reward : float
            Summed reward of the eval rollout.
        """
        step = getattr(self, "_last_optimization_step", None)
        if step is None:
            return
        # Callbacks are duck-typed; one without log_metric (e.g. the null
        # callback or a test double) simply does not track these.
        log_metric = getattr(self.callback, "log_metric", None)
        if log_metric is None:
            return
        log_metric("eval_reward_mean", mean_reward, step=step)
        log_metric("eval_reward_sum", sum_reward, step=step)

    def _should_log_step(self, step: int) -> bool:
        """Return True when progress logging should run at this optimization step."""
        return step % max(1, self.config.log_interval) == 0

    def _should_eval_step(self, step: int) -> bool:
        """Return True when policy evaluation should run at this optimization step."""
        interval = getattr(self.config, "eval_interval", 0)
        return interval > 0 and step % interval == 0

    # ------------------------------------------------------------------
    # Shared off-policy optimization skeleton (Template Method)
    # ------------------------------------------------------------------
    # TD3/DDPG/SAC each ran the same outer loop — sample, NaN/inf and
    # done/terminated guards, critic update, delayed actor update, callback
    # log, periodic progress/eval — with only the critic/actor update calls
    # differing. That skeleton lives here now; subclasses supply three hooks.

    def _normalize_batch_shapes(self, sample: Any) -> None:
        """Optional per-sample shape fix-up before the loss is computed.

        No-op by default; TD3 overrides to force reward/done/terminated to 2-D
        for ``TD3Loss``.
        """
        return None

    def _should_update_actor(self, current_step: int) -> bool:
        """Whether to run the actor/target update this step.

        ``current_step`` is the 0-based index of the critic update just made
        (not the global optimisation step).

        Default: every step (DDPG, SAC). TD3 overrides for ``policy_delay``.
        """
        return True

    def _update_critics(
        self, sample: Any
    ) -> tuple[Any, float] | None:  # pragma: no cover - hook
        """Run one critic gradient step. Return ``(loss_vals, value_loss)`` or
        ``None`` to skip this batch. Off-policy subclasses implement this."""
        raise NotImplementedError

    def _update_actor_and_targets(
        self, sample: Any
    ) -> tuple[float, dict | None]:  # pragma: no cover - hook
        """Run the actor gradient step and target-network update. Return
        ``(actor_loss, extra_metrics)``. Off-policy subclasses implement this."""
        raise NotImplementedError

    def _run_offpolicy_optimization_step(
        self, batch_idx: int, max_length: int, buffer_len: int
    ) -> None:
        """The shared off-policy inner loop. Subclasses call this from
        ``_optimization_step`` and provide the three hooks above."""
        for j in range(self.config.optim_steps_per_batch):
            sample = self.replay_buffer.sample(self.config.sample_size)
            current_step = self._global_optimization_step(
                batch_idx, j, self.config.optim_steps_per_batch
            )

            self._normalize_batch_shapes(sample)

            if is_level_enabled("TRACE"):
                actions = sample["action"]
                rewards = sample["next", "reward"]
                logger.trace(
                    "{} batch sample stats batch={} step={} "
                    "action_mean={} action_std={} action_min={} action_max={} "
                    "reward_mean={} reward_std={} reward_min={} reward_max={}",
                    self._algo_label,
                    batch_idx,
                    j,
                    actions.mean(),
                    actions.std(),
                    actions.min(),
                    actions.max(),
                    rewards.mean(),
                    rewards.std(),
                    rewards.min(),
                    rewards.max(),
                )

            # One non-finite entry gives a NaN loss, clip_grad_norm_ then scales
            # every gradient by NaN and Adam writes NaN into all parameters for
            # good, so every tensor the losses read must be finite. Observations
            # are not guaranteed finite: np.clip passes NaN through.
            bad_key = next(
                (
                    name
                    for name, key in (
                        ("observation", "observation"),
                        ("next observation", ("next", "observation")),
                        ("action", "action"),
                        ("reward", ("next", "reward")),
                    )
                    if (tensor := sample.get(key, None)) is not None
                    and not torch.isfinite(tensor).all()
                ),
                None,
            )
            if bad_key is not None:
                self._record_skipped_batch(f"nan/inf in {bad_key}")
                continue

            done = sample["next", "done"]
            terminated = sample["next", "terminated"]
            if done.shape != terminated.shape:
                self._record_skipped_batch(
                    "done/terminated shape mismatch "
                    f"done={done.shape} terminated={terminated.shape}"
                )
                continue

            result = self._update_critics(sample)
            if result is None:
                continue
            loss_vals, value_loss = result
            # Delayed actor updates (TD3 policy_delay) and skipped batches make
            # list positions differ from optimisation steps, so plots need the
            # step each loss was computed at.
            self.logs["loss_value_step"].append(current_step)

            critic_update_idx = getattr(self, "_critic_updates", 0)
            self._critic_updates = critic_update_idx + 1

            actor_updated = False
            actor_loss = None
            if self._should_update_actor(critic_update_idx):
                actor_loss, extra_metrics = self._update_actor_and_targets(sample)
                self.logs["loss_actor"].append(actor_loss)
                self.logs["loss_actor_step"].append(current_step)
                actor_updated = True
            else:
                extra_metrics = None
            # Critic loss exists on every successful step; only the actor loss
            # is conditional on the delayed update.
            self.callback.log_training_step(
                current_step,
                actor_loss,
                value_loss,
                extra_metrics=extra_metrics,
            )

            if self._should_log_step(current_step):
                self._log_progress(
                    max_length,
                    buffer_len,
                    loss_vals,
                    log_actor=actor_updated,
                    actor_loss=actor_loss,
                    value_loss=value_loss,
                )

            if self._should_eval_step(current_step):
                self._evaluate()

    @staticmethod
    @abstractmethod
    def build_models(n_obs: int, n_act: int, config: Any, env: Any):
        """Factory method that returns the actor and value/Q networks for the trainer."""

    @abstractmethod
    def _optimization_step(
        self, batch_idx: int, max_length: int, buffer_len: int
    ) -> None:
        """Run optimization for a batch."""

    @property
    @abstractmethod
    def _algo_label(self) -> str:
        """Short algorithm identifier used in log messages and checkpoints."""

    @property
    def _value_loss_key(self) -> str:
        """Key for the value/critic loss in the loss_vals dict. DDPG overrides to 'loss_value'."""
        return "loss_qvalue"

    @abstractmethod
    def _get_checkpoint_network_state(self) -> dict:
        """Return algorithm-specific entries to merge into the checkpoint dict.

        Must include at minimum ``actor_params_state``, ``value_params_state``,
        and all optimizer state dicts.  Algorithm-specific extras (e.g. SAC's
        ``log_alpha``, DDPG's target params) go here too.
        """

    @abstractmethod
    def _load_checkpoint_network_state(self, checkpoint: dict) -> None:
        """Restore the algorithm-specific network and optimizer states from *checkpoint*."""

    # ------------------------------------------------------------------
    # Shared off-policy utilities (harmless stubs for on-policy trainers)
    # ------------------------------------------------------------------

    def _record_skipped_batch(
        self, reason: str, exc: RuntimeError | None = None
    ) -> None:
        """Track skipped optimization batches and raise after too many consecutive failures."""
        self.skipped_batches += 1
        self._consecutive_skips += 1
        if exc is None:
            logger.warning("{} skipping batch reason={}", self._algo_label, reason)
        else:
            logger.warning(
                "{} skipping batch reason={} err={}", self._algo_label, reason, exc
            )
        # Abort on N *consecutive* skips regardless of earlier successes —
        # successful_batches == 0 here would let a post-success NaN streak
        # (e.g. env emitting NaN rewards) train silently to max_steps with
        # zero gradient updates.
        if self._consecutive_skips >= _MAX_CONSECUTIVE_SKIPPED_BATCHES:
            error = RuntimeError(
                f"{self._algo_label.upper()}: {self._consecutive_skips} consecutive optimization "
                "batches skipped. Training cannot proceed — "
                "check environment or replay buffer tensor shapes."
            )
            if exc is not None:
                raise error from exc
            raise error

    def _log_batch_summary(self) -> None:
        """Log successful vs skipped optimization batch counts at training end."""
        total = self.successful_batches + self.skipped_batches
        if total > 0:
            rate = (self.successful_batches / total) * 100
            _log = logger.warning if rate < _MIN_BATCH_SUCCESS_RATE else logger.info
            _log(
                "{} batch summary successful={}/{} success_rate={:.1f}% skipped={}",
                self._algo_label,
                self.successful_batches,
                total,
                rate,
                self.skipped_batches,
            )
        else:
            logger.warning("{} no optimization batches attempted", self._algo_label)

    def _evaluate(self) -> None:
        """Periodic policy evaluation shared by DDPG, TD3, and SAC.

        Runs a deterministic rollout on the dedicated eval env, logs scalar
        metrics, and calls ``_post_eval_trace_hook`` for algorithm-specific
        TRACE logging (e.g. TD3 action-distribution stats).
        """
        with set_exploration_type(InteractionType.DETERMINISTIC), torch.no_grad():
            # Fixed budget, not resolve_eval_steps(): eval_fraction belongs to
            # the final evaluation only (see EvaluationConfig.periodic_eval_steps).
            n_eval = self.eval_config.periodic_eval_steps
            if self._eval_env is None:
                logger.warning(
                    "{} _evaluate: no dedicated eval env set; skipping periodic eval "
                    "to avoid corrupting the collector state",
                    self._algo_label,
                )
                return
            eval_rollout = self._eval_env.rollout(n_eval, self.actor)

            mean_reward = eval_rollout["next", "reward"].mean().item()
            sum_reward = eval_rollout["next", "reward"].sum().item()
            max_steps = eval_rollout["next", "step_count"].max().item()

            self.logs["eval_reward_mean"].append(mean_reward)
            self.logs["eval_reward_sum"].append(sum_reward)
            self.logs["eval_step_count"].append(max_steps)
            self._log_periodic_eval_metrics(mean_reward, sum_reward)

            self._post_eval_trace_hook(eval_rollout)

            eval_data_len = (
                self._eval_data_len if self._eval_data_len is not None else "?"
            )
            logger.info(
                "{} eval mean_reward={:.4f} sum_reward={:.4f} eval_steps={} eval_data_len={}",
                self._algo_label,
                mean_reward,
                sum_reward,
                max_steps,
                eval_data_len,
            )
            del eval_rollout

    def _post_eval_trace_hook(self, eval_rollout: Any) -> None:  # noqa: B027 -- intentionally optional, not required for every trainer
        """Optional TRACE-level hook called after each periodic eval rollout."""

    def _log_progress(
        self,
        max_length: int,
        buffer_len: int,
        loss_vals: dict,
        log_actor: bool = True,
        actor_loss: float | None = None,
        value_loss: float | None = None,
    ) -> None:
        """Log one optimization step; used by DDPG and TD3. SAC overrides with extra fields.

        ``actor_loss``/``value_loss``, when given, override the corresponding
        ``loss_vals`` entry — TD3/DDPG each run two forward passes (critic update,
        then actor update against the now-updated critic), so a single ``loss_vals``
        dict never holds the fresh value for both losses at once.
        """
        curr_loss_value = (
            value_loss
            if value_loss is not None
            else loss_vals[self._value_loss_key].item()
        )
        if log_actor:
            curr_loss_actor = (
                actor_loss if actor_loss is not None else loss_vals["loss_actor"].item()
            )
            logger.info(
                "{} step max_steps={} buffer_size={} loss_value={:.4f} loss_actor={:.4f}",
                self._algo_label,
                max_length,
                buffer_len,
                curr_loss_value,
                curr_loss_actor,
            )
        else:
            logger.info(
                "{} step max_steps={} buffer_size={} loss_value={:.4f}",
                self._algo_label,
                max_length,
                buffer_len,
                curr_loss_value,
            )
        if is_level_enabled("TRACE"):
            _log_network_stats(logger, self._algo_label, self.actor, self.value_net)

    # ------------------------------------------------------------------
    # Shared checkpoint save / load
    # ------------------------------------------------------------------

    def _snapshot(
        self,
        feature_pipeline_state: dict[str, dict[str, float]] | None = None,
        mlflow_meta: dict | None = None,
    ) -> TrainingCheckpoint:
        """Assemble current training state into a portable snapshot."""
        from trading_rl.models import _extract_action_bounds_from_spec

        if mlflow_meta is None:
            mlflow_meta = _collect_mlflow_meta()
        _env = getattr(self, "env", None)
        _bounds = _extract_action_bounds_from_spec(getattr(_env, "action_spec", None))
        return TrainingCheckpoint(
            algorithm=self._algo_label,
            n_obs=self.n_obs,
            n_act=self.n_act,
            obs_ndim=_observation_ndim(_env),
            actor_hidden_dims=self.actor_hidden_dims,
            value_hidden_dims=self.value_hidden_dims,
            action_low=_bounds[0].tolist() if _bounds is not None else None,
            action_high=_bounds[1].tolist() if _bounds is not None else None,
            actor_state_dict=self.actor.state_dict(),
            value_net_state_dict=self.value_net.state_dict(),
            total_count=self.total_count,
            total_episodes=self.total_episodes,
            replay_buffer_max_step_count=int(self._replay_buffer_max_step_count),
            last_optimization_step=getattr(self, "_last_optimization_step", None),
            critic_updates=int(getattr(self, "_critic_updates", 0)),
            schedule_state=self._schedule_state(),
            env_reward_state=self._env_reward_state(),
            health_monitor_state=(
                monitor.state_dict()
                if (monitor := getattr(self, "health_monitor", None)) is not None
                and hasattr(monitor, "state_dict")
                else None
            ),
            episode_log_count=(
                int(self.logs.get("episode_log_count", [0])[-1])
                if self.logs.get("episode_log_count")
                else 0
            ),
            logs=dict(self.logs),
            mlflow_run_id=mlflow_meta.get("run_id"),
            mlflow_run_name=mlflow_meta.get("run_name"),
            mlflow_tracking_uri=mlflow_meta.get("tracking_uri"),
            mlflow_experiment_id=mlflow_meta.get("experiment_id"),
            mlflow_experiment_name=mlflow_meta.get("experiment_name"),
            feature_pipeline_state=feature_pipeline_state,
            seed=getattr(self, "seed", None),
            feature_columns=getattr(self, "feature_columns", None),
            feature_columns_order=FEATURE_COLUMNS_ORDER
            if getattr(self, "feature_columns", None) is not None
            else None,
            action_mapping=getattr(self, "action_mapping", None),
            feature_definitions=getattr(self, "feature_definitions", None),
            network_state=self._get_checkpoint_network_state(),
        )

    @property
    def checkpoint_prefix(self) -> str | None:
        manager = self.__dict__.get("checkpoint_manager")
        if manager is not None:
            return manager.prefix
        return self.__dict__.get("_checkpoint_prefix")

    @checkpoint_prefix.setter
    def checkpoint_prefix(self, value: str | None) -> None:
        # Forwarded so periodic/interrupt files follow a resume-time rename.
        self.__dict__["_checkpoint_prefix"] = value
        manager = self.__dict__.get("checkpoint_manager")
        if manager is not None:
            manager.prefix = value

    def _restore(self, checkpoint: TrainingCheckpoint) -> None:
        """Restore training state from a snapshot."""
        self._load_checkpoint_network_state(checkpoint.network_state)

        # Backward-compat: restore visible module weights when present.
        if checkpoint.actor_state_dict:
            self.actor.load_state_dict(checkpoint.actor_state_dict)
        # Twin-critic trainers keep the critic params in network_state; the
        # visible value_net dict is redundant there and may be shape-incompatible
        # (stacked twin critics vs. a pre-first-update snapshot).
        if checkpoint.value_net_state_dict and not (
            self._value_net_state_is_redundant and checkpoint.network_state
        ):
            self.value_net.load_state_dict(checkpoint.value_net_state_dict)

        self.total_count = checkpoint.total_count
        self.total_episodes = checkpoint.total_episodes
        self._replay_buffer_max_step_count = checkpoint.replay_buffer_max_step_count
        self._last_optimization_step = checkpoint.last_optimization_step
        self._critic_updates = int(getattr(checkpoint, "critic_updates", 0) or 0)
        monitor = getattr(self, "health_monitor", None)
        state = getattr(checkpoint, "health_monitor_state", None)
        if monitor is not None and state and hasattr(monitor, "load_state_dict"):
            monitor.load_state_dict(state)
        env_state = getattr(checkpoint, "env_reward_state", None)
        loader = self._find_env_attr("load_dsr_state_dict") if env_state else None
        if callable(loader):
            loader(env_state)
        schedule = getattr(checkpoint, "schedule_state", None) or {}
        self.checkpoint_manager._last_checkpoint_step = int(
            schedule.get("checkpoint", checkpoint.total_count)
        )
        hooks = getattr(self, "runtime_hooks", None)
        if hooks is not None:
            hooks.resume_at(checkpoint.total_count, schedule)
        # In place: the episode tracker holds a reference to this dict.
        self.logs.clear()
        self.logs.update(checkpoint.logs)
        self._backfill_loss_steps(checkpoint.last_optimization_step)
        # Why the previous segment stopped is not why this one will.
        self.logs.pop("early_stop_reason", None)
        self.mlflow_run_id = checkpoint.mlflow_run_id
        self.mlflow_run_name = checkpoint.mlflow_run_name
        self.mlflow_tracking_uri = checkpoint.mlflow_tracking_uri
        self.mlflow_experiment_id = checkpoint.mlflow_experiment_id
        self.mlflow_experiment_name = checkpoint.mlflow_experiment_name

    def _backfill_loss_steps(self, last_optimization_step: int | None) -> None:
        """Reconstruct the loss step lists of a checkpoint written before #1104.

        The resumed run appends steps only for its own updates, so the lists
        stay shorter than the losses and the plot fell back to list positions
        for the whole series (#1970). Critic updates are consecutive
        optimization steps ending at ``last_optimization_step``; the actor
        updated after every ``policy_delay``-th of them. Skipped batches are
        not recoverable, so this is the best available reconstruction.
        """
        if not getattr(self, "_use_replay_buffer", False):
            return  # only the off-policy loop records loss steps
        values = self.logs.get("loss_value") or []
        if not values or self.logs.get("loss_value_step"):
            return
        n = len(values)
        end = last_optimization_step if last_optimization_step is not None else n - 1
        start = max(end + 1 - n, 0)
        critic_steps = list(range(start, start + n))
        self.logs["loss_value_step"] = critic_steps
        actor = self.logs.get("loss_actor") or []
        if actor and not self.logs.get("loss_actor_step"):
            delay = max(int(getattr(self, "policy_delay", 1) or 1), 1)
            actor_steps = [
                step for i, step in enumerate(critic_steps) if (i + 1) % delay == 0
            ]
            if len(actor_steps) == len(actor):
                self.logs["loss_actor_step"] = actor_steps
            else:
                logger.debug(
                    "actor loss steps not reconstructed losses={} steps={}",
                    len(actor),
                    len(actor_steps),
                )
        logger.info(
            "reconstructed loss steps of an older checkpoint n_value={} n_actor={}",
            n,
            len(actor),
        )

    def save_checkpoint(
        self,
        path: str,
        feature_pipeline_state: dict[str, dict[str, float]] | None = None,
        mlflow_meta: dict | None = None,
    ) -> None:
        """Save a training checkpoint."""
        if feature_pipeline_state is None:
            feature_pipeline_state = self.feature_pipeline_state
        snapshot = self._snapshot(feature_pipeline_state, mlflow_meta)

        if (
            getattr(self, "replay_buffer", None) is not None
            and self.checkpoint_manager.save_buffer
        ):
            buffer_dir = self.checkpoint_manager.buffer_dir(path)
            try:
                self.replay_buffer.dumps(buffer_dir)
            except Exception:
                logger.exception(
                    "failed to save replay buffer; checkpoint will not include buffer"
                )
                # A half-written buffer directory would make maybe_save treat
                # this save as complete and drop the last good buffer (#1741).
                import shutil

                shutil.rmtree(buffer_dir, ignore_errors=True)
            else:
                snapshot.replay_buffer_path = str(buffer_dir.resolve())
                snapshot.buffer_metadata = {
                    "buffer_size": len(self.replay_buffer),
                    "max_size": self.replay_buffer._storage.max_size,
                }
                logger.info(
                    "save replay buffer path={} n_experiences={}",
                    buffer_dir,
                    len(self.replay_buffer),
                )

        self.checkpoint_manager.save(path, snapshot)

    def load_checkpoint(self, path: str) -> None:
        """Load a training checkpoint."""
        from pathlib import Path

        checkpoint = self.checkpoint_manager.load(path)
        # Periodic files of the resumed run carry the checkpoint's experiment
        # name, which may differ from the current config's.
        if self.checkpoint_prefix is not None and checkpoint.mlflow_experiment_name:
            self.checkpoint_prefix = checkpoint.mlflow_experiment_name
        self.checkpoint_manager.continue_from(path)

        if is_level_enabled("TRACE"):
            logger.trace(
                "{} checkpoint algorithm={}", self._algo_label, checkpoint.algorithm
            )

        self._restore(checkpoint)

        replay_buffer = getattr(self, "replay_buffer", None)
        if replay_buffer is not None:
            # Prefer the buffer next to the checkpoint actually loaded: the stored
            # path may be relative to the cwd at save time (legacy files). Only
            # when the checkpoint recorded a buffer, though: a sibling left by an
            # earlier run under the same checkpoint name holds another run's
            # transitions (#1661).
            buffer_path = checkpoint.replay_buffer_path
            sibling = self.checkpoint_manager.buffer_dir(path)
            if buffer_path and sibling.exists():
                buffer_path = str(sibling)
            if buffer_path and Path(buffer_path).exists():
                try:
                    replay_buffer.loads(buffer_path)
                    logger.info(
                        "load replay buffer path={} n_experiences={}",
                        buffer_path,
                        len(replay_buffer),
                    )
                    expected = (checkpoint.buffer_metadata or {}).get("buffer_size")
                    if expected is not None and int(expected) != len(replay_buffer):
                        logger.warning(
                            "replay buffer size mismatch path={} expected={} loaded={}",
                            buffer_path,
                            expected,
                            len(replay_buffer),
                        )
                except Exception:
                    logger.exception(
                        "Failed to load replay buffer from {}", buffer_path
                    )
            else:
                logger.info("no replay buffer in checkpoint start_fresh=true")

        logger.debug(
            "load checkpoint state total_count={} total_episodes={} mlflow_run_id={} "
            "mlflow_run_name={} experiment={}",
            self.total_count,
            self.total_episodes,
            self.mlflow_run_id,
            self.mlflow_run_name,
            self.mlflow_experiment_name,
        )
        logger.info("load checkpoint path={}", path)

    def _compute_exploration_ratio(self) -> float:
        """Algorithm-specific exploration metric."""
        return 0.0

    def _deterministic_policy_actions(self, observations: torch.Tensor) -> Any:
        """Noise-free actor output on ``observations``, for the staleness monitor.

        Returns None for actors that need more than the observation (recurrent
        state), which cannot be evaluated statelessly.
        """
        actor = getattr(self, "actor", None)
        in_keys = list(getattr(actor, "in_keys", []) or [])
        if actor is None or any(k != "observation" for k in in_keys):
            return None
        modules = actor.modules() if isinstance(actor, torch.nn.Module) else []
        if any(getattr(m, "requires_recurrent_state", False) for m in modules):
            return None
        from tensordict import TensorDict

        td = TensorDict(
            {"observation": observations.detach()},
            batch_size=observations.shape[:1],
        )
        with torch.no_grad(), set_exploration_type(InteractionType.DETERMINISTIC):
            return actor(td)["action"]

    def _get_last_episode_final_nlv(self) -> tuple[float | None, int | None]:
        """Pop and return (final_nlv, n_steps) of the next unconsumed completed
        training episode, in completion order.

        Backed by a FIFO queue rather than a single scalar so that a collector
        batch spanning multiple episode boundaries matches each completed
        episode to its own NLV instead of always the most recent one.
        """
        obj = self.env
        for _ in range(10):
            queue = getattr(obj, "_episode_final_nlv_queue", None)
            if queue is not None:
                return queue.pop(0) if queue else (None, None)
            obj = getattr(obj, "_env", None) or getattr(obj, "env", None)
            if obj is None:
                break
        return None, None

    def _get_current_episode_context(self) -> tuple[str | None, str | None, str | None]:
        """Pop and return (symbol, start_ts, end_ts) of the next unconsumed
        completed training episode, in completion order.

        Backed by a FIFO queue (mirrors _get_last_episode_final_nlv above)
        rather than reading the live _current_episode_symbol/_start_ts/_end_ts
        attributes directly: by the time this is called (after the collector's
        auto-reset on done), those attributes already describe the NEXT
        episode's window, not the one being logged.
        """
        obj = self.env
        for _ in range(10):
            queue = getattr(obj, "_episode_context_queue", None)
            if queue is not None:
                return queue.pop(0) if queue else (None, None, None)
            obj = getattr(obj, "_env", None) or getattr(obj, "env", None)
            if obj is None:
                break
        return None, None, None

    def _get_episode_latency_ticks(self) -> int | None:
        """Pop and return the resolved latency row offset of the next
        unconsumed completed training episode, in completion order.

        Popped in lockstep with _get_current_episode_context, for the same
        reason: the live attribute already describes the next episode. Returns
        None when the env does not record it (non-streaming backends).
        """
        obj = self.env
        for _ in range(10):
            queue = getattr(obj, "_episode_latency_queue", None)
            if queue is not None:
                return queue.pop(0) if queue else None
            obj = getattr(obj, "_env", None) or getattr(obj, "env", None)
            if obj is None:
                break
        return None

    def create_action_probabilities_plot(
        self,
        max_steps: int,
        df: Any = None,
        config: Any = None,
        eval_env: Any | None = None,
    ) -> Any:
        """Optional action-probability visualization; default is not implemented."""
        return None

    def _initialize_offpolicy_collection_policy(
        self,
        exploration_policy: Any,
        action_spec: Any,
        *,
        algorithm_label: str = "Off-policy",
    ) -> None:
        """Delegate to WarmupController."""
        self.warmup_controller.initialize(
            exploration_policy,
            action_spec,
            total_count=self.total_count,
            algorithm_label=algorithm_label,
        )

    def _maybe_switch_from_random_warmup(
        self,
        *,
        algorithm_label: str = "Off-policy",
    ) -> None:
        """Delegate to WarmupController."""
        self.warmup_controller.maybe_switch(
            self.total_count, algorithm_label=algorithm_label
        )

    # ------------------------------------------------------------------ #
    # Episode stats — delegated to EpisodeStatsTracker                   #
    # ------------------------------------------------------------------ #

    @property
    def _pending_episode_rewards(self) -> list[float]:
        return self.episode_stats._pending_rewards

    @_pending_episode_rewards.setter
    def _pending_episode_rewards(self, value: list[float]) -> None:
        self.episode_stats._pending_rewards = value

    @property
    def _pending_episode_actions(self) -> list[Any]:
        return self.episode_stats._pending_actions

    @_pending_episode_actions.setter
    def _pending_episode_actions(self, value: list[Any]) -> None:
        self.episode_stats._pending_actions = value

    def _log_episode_stats(self, data: Any, callback: Any) -> None:
        self.episode_stats.process_batch(data, callback)

    def _extract_logged_actions(
        self, actions_tensor: Any, callback: Any | None = None
    ) -> list[Any]:
        return self.episode_stats.extract_logged_actions(actions_tensor, callback)

    def _log_sample_transitions(self, data: Any, n: int = 3) -> None:
        self.episode_stats.log_sample_transitions(data, n)

    def evaluate(
        self,
        df: Any,
        max_steps: int,
        config: Any = None,
        algorithm: str | None = None,
        eval_env: Any | None = None,
    ) -> tuple[Any, ...]:
        """Run policy evaluation and return result plots and metrics."""
        return _run_evaluation(self, df, max_steps, config, algorithm, eval_env)

    def setup_periodic_evaluation(
        self,
        splits: Any,
        config: Any,
        algorithm: str,
    ) -> None:
        """Setup parameters for periodic evaluation during training.

        Call this before train() to enable temporary evaluations every N steps.

        Args:
            splits: List of SplitEvalContext objects (one per split to evaluate).
            config: Experiment configuration (must have training.temp_eval_interval set).
            algorithm: Algorithm name.
        """
        self.runtime_hooks.configure_periodic_evaluation(
            splits=splits,
            config=config,
            algorithm=algorithm,
        )

    def setup_periodic_explainability(
        self,
        df: Any,
        max_steps: int,
        config: Any,
        eval_env: Any = None,
    ) -> None:
        """Setup parameters for periodic explainability analysis during training.

        Call this before train() to enable temporary explainability every N steps.

        Args:
            df: DataFrame with evaluation data
            max_steps: Maximum steps for explainability rollout
            config: Experiment configuration (must have explainability.temp_explainability_interval set)
            eval_env: Optional dedicated evaluation environment
        """
        self.runtime_hooks.configure_periodic_explainability(
            df=df,
            max_steps=max_steps,
            config=config,
            eval_env=eval_env,
        )

    def teardown_runtime_hooks(self) -> None:
        """Close periodic-hook evaluation environments and clear hook state.

        Call after training finishes so hook-owned envs are released
        deterministically instead of waiting for garbage collection.
        """
        self.runtime_hooks.teardown()

    def _run_training_loop(
        self,
        callback: Any = None,
        *,
        start_message: str = "Starting training",
        completion_prefix: str = "Training complete",
        on_batch_start: Callable[[int, Any], None] | None = None,
        on_batch_end: Callable[[int, Any], None] | None = None,
        on_train_end: Callable[[], None] | None = None,
    ) -> dict[str, list]:
        """Delegate to TrainingLoop."""
        return TrainingLoop().run(
            self,
            callback,
            start_message=start_message,
            completion_prefix=completion_prefix,
            on_batch_start=on_batch_start,
            on_batch_end=on_batch_end,
            on_train_end=on_train_end,
        )

    def train(self, callback: Any = None) -> dict[str, list]:
        """Run training loop for RL agent."""
        return self._run_training_loop(callback)
