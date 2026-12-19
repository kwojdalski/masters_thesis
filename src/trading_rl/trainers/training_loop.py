"""Training loop extracted from BaseTrainer._run_training_loop."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from logger import get_logger, is_level_enabled, log_banner
from trading_rl.profiler import get_profiler
from trading_rl.signals import sigint_as_keyboard_interrupt, stop_requested
from trading_rl.trainers.episode_stats import NullEpisodeStatsCallback

logger = get_logger(__name__)


def _finish_batch_bookkeeping(
    trainer: Any, data: Any, callback: Any, *, episodes_counted: bool
) -> None:
    """Count and log the episodes of a batch interrupted before its logging.

    Without this, the interrupt checkpoint holds a ``total_count`` (and, past
    the episode count, a ``total_episodes``) that include the batch while
    ``episode_log_count`` does not, so a resumed run logs every later episode
    one step behind (#1364, #1658).

    Args:
        trainer: The trainer whose counters and logs are completed.
        data: The interrupted collector batch.
        callback: Episode-stats callback used by the loop.
        episodes_counted: Whether ``total_episodes`` already includes the batch.
    """
    try:
        if not episodes_counted:
            trainer.total_episodes += int(data["next", "done"].sum().item())
        trainer._log_episode_stats(data, callback)
    except Exception:
        # The interrupt checkpoint matters more than complete bookkeeping.
        logger.exception("failed to finish interrupted batch bookkeeping")


class TrainingLoop:
    """The collect-optimize-checkpoint loop.

    Owns the loop structure (iteration, stopping conditions, interrupt
    handling) while delegating every algorithm-specific decision back to the
    trainer via its abstract interface.
    """

    def run(
        self,
        trainer: Any,
        callback: Any = None,
        *,
        start_message: str = "Starting training",
        completion_prefix: str = "Training complete",
        on_batch_start: Callable[[int, Any], None] | None = None,
        on_batch_end: Callable[[int, Any], None] | None = None,
        on_train_end: Callable[[], None] | None = None,
    ) -> dict[str, list]:
        """Run the training loop and return the logs dict."""
        log_banner(logger, f"TRAINING START  {start_message}")
        t0 = time.time()
        trainer.callback = callback
        last_optimization_step = getattr(trainer, "_last_optimization_step", None)
        if last_optimization_step is not None:
            # Continue the global step axis from the last optimization step
            # actually consumed (persisted in the checkpoint), not from the
            # length of the logs lists — skipped inner steps advance the step
            # index without appending to those lists, so their lengths
            # undercount how far the step axis actually reached.
            trainer._log_step_offset = last_optimization_step + 1
        else:
            # Fresh run, or a legacy checkpoint saved before this field
            # existed: fall back to inferring from log-list lengths.
            trainer._log_step_offset = max(
                len(trainer.logs.get("loss_actor", [])),
                len(trainer.logs.get("loss_value", [])),
            )
            fpb = int(getattr(trainer.config, "frames_per_batch", 0) or 0)
            if trainer._log_step_offset == 0 and trainer.total_count > 0 and fpb > 0:
                # Checkpointed during warm-up: a fresh run numbers steps by
                # collector batch, so the warm-up batches already consumed
                # indices and the resumed batch counter restarts at 0 (#1398).
                trainer._log_step_offset = (trainer.total_count // fpb) * int(
                    trainer.config.optim_steps_per_batch
                )

        # A run resumed without its replay buffer restores total_count but not
        # the transitions; gating on total_count alone trained at once on the
        # first few hundred. Refill init_rand_steps transitions first.
        refill_from = 0
        if (
            trainer._use_replay_buffer
            and trainer.total_count > 0
            and len(trainer.replay_buffer) == 0
        ):
            refill_from = trainer.total_count
            logger.warning(
                "resumed without a replay buffer total_count={} refilling "
                "init_rand_steps={} before training",
                trainer.total_count,
                trainer.config.init_rand_steps,
            )

        # The stop check sits at the end of the loop body, so a run resumed at
        # max_steps would otherwise collect and train one extra batch.
        already_complete = trainer.total_count >= trainer.config.max_steps
        if already_complete:
            logger.info(
                "training already complete total_count={} max_steps={}",
                trainer.total_count,
                trainer.config.max_steps,
            )

        episode_stats_callback = (
            trainer.callback
            if hasattr(trainer.callback, "log_episode_stats")
            else NullEpisodeStatsCallback()
        )

        _profiler = get_profiler()
        # Batch whose total_count was advanced but whose episodes were not yet
        # counted and logged; an interrupt checkpoint must not freeze that
        # half-done bookkeeping (#1658).
        unfinished_batch: Any = None
        episodes_counted = False
        with sigint_as_keyboard_interrupt() as sigint:
            try:
                for i, data in enumerate(() if already_complete else trainer.collector):
                    if on_batch_start is not None:
                        on_batch_start(i, data)

                    trainer._current_batch = data

                    with _profiler.stage("buffer_extend", 2):
                        if trainer._use_replay_buffer:
                            trainer.replay_buffer.extend(data)
                            batch_max_step_count = data["next", "step_count"].max()
                            trainer._replay_buffer_max_step_count = max(
                                trainer._replay_buffer_max_step_count,
                                batch_max_step_count,
                            )
                            max_length = trainer._replay_buffer_max_step_count
                            buffer_len = len(trainer.replay_buffer)
                        else:
                            max_length = data["next", "step_count"].max()
                            buffer_len = data.numel()

                    trainer.total_count += data.numel()
                    unfinished_batch = data
                    episodes_counted = False
                    if is_level_enabled("TRACE"):
                        logger.trace(
                            "batch collected batch={} n_frames={} total_count={} buffer_len={}",
                            i,
                            data.numel(),
                            trainer.total_count,
                            buffer_len,
                        )

                    # total_count tracks every transition collected so far,
                    # independent of the replay buffer's bounded capacity.
                    # buffer_len is capped at buffer_size once the buffer
                    # fills, so gating on it instead would make this
                    # condition permanently false whenever
                    # init_rand_steps > buffer_size -- zero gradient updates
                    # for the entire run, silently (issue #356).
                    # init_rand_steps is the random warmup of the off-policy
                    # trainers. On-policy PPO collects with its own policy from
                    # the start, so gating it threw away those rollouts.
                    # Gated on the raw value, not the controller's batch-rounded
                    # one: training on random-policy transitions is intended,
                    # only their episode stats are excluded (#1744).
                    collected_steps = trainer.total_count - refill_from
                    warmup_steps = (
                        trainer.config.init_rand_steps
                        if trainer._use_replay_buffer
                        else 0
                    )
                    if collected_steps > warmup_steps:
                        # A Ctrl-C inside the loss would surface as a
                        # tensordict cleanup error and skip the interrupt
                        # checkpoint (#1848), so it is raised after the step.
                        with _profiler.stage("optimization", 2), sigint.deferred():
                            trainer._optimization_step(i, max_length, buffer_len)

                    episodes_in_batch = int(data["next", "done"].sum().item())
                    trainer.total_episodes += episodes_in_batch
                    episodes_counted = True
                    if is_level_enabled("TRACE") and episodes_in_batch > 0:
                        logger.trace(
                            "episodes completed batch={} n_episodes={} total_episodes={}",
                            i,
                            episodes_in_batch,
                            trainer.total_episodes,
                        )

                    with _profiler.stage("periodic_hooks", 2):
                        trainer.runtime_hooks.maybe_run(trainer.total_count)

                    # Always run: the health monitor is fed and the env's per-episode
                    # queues are drained from here, callback or not. Cleared first:
                    # an interrupt inside the logging must not log the batch twice.
                    unfinished_batch = None
                    trainer._log_episode_stats(data, episode_stats_callback)

                    # After the episode stats: a checkpoint taken earlier would carry
                    # total_episodes that include this batch while the logged
                    # episode_log_count does not (#1364).
                    with _profiler.stage("checkpoint", 2):
                        trainer.checkpoint_manager.maybe_save(
                            trainer.total_count, trainer.save_checkpoint
                        )

                    finding = trainer.health_monitor.check()
                    if finding is not None:
                        logger.warning(
                            "runtime guardrail {} [{}] {} | suggestion: {}",
                            finding.severity.value,
                            finding.parameter,
                            finding.message,
                            finding.suggestion,
                        )
                        trainer.logs["early_stop_reason"].append(
                            f"{finding.severity.value}:{finding.parameter}:{finding.message}"
                        )
                        break

                    if on_batch_end is not None:
                        on_batch_end(i, data)

                    # A host shutting down (the MCP server) cannot send a
                    # Ctrl-C to this worker thread; stopping here, with the
                    # batch fully booked, saves the interrupt checkpoint (#1984).
                    if stop_requested():
                        raise KeyboardInterrupt()

                    if trainer.total_count >= trainer.config.max_steps:
                        logger.info(
                            "training stopped max_steps={}", trainer.config.max_steps
                        )
                        break
                    if (
                        trainer.config.max_train_seconds is not None
                        and (time.time() - t0) >= trainer.config.max_train_seconds
                    ):
                        logger.info(
                            "training stopped max_train_seconds={} elapsed_s={:.1f}",
                            trainer.config.max_train_seconds,
                            time.time() - t0,
                        )
                        trainer.logs["early_stop_reason"].append(
                            f"timeout:max_train_seconds:{trainer.config.max_train_seconds}"
                        )
                        break
            except KeyboardInterrupt:
                logger.warning("training interrupted by user saving checkpoint")
                if unfinished_batch is not None:
                    _finish_batch_bookkeeping(
                        trainer,
                        unfinished_batch,
                        episode_stats_callback,
                        episodes_counted=episodes_counted,
                    )
                checkpoint_path = trainer.checkpoint_manager.save_interrupt(
                    trainer.total_count, trainer.save_checkpoint
                )
                if checkpoint_path:
                    logger.info("interrupt checkpoint saved path={}", checkpoint_path)
                raise

        if on_train_end is not None:
            on_train_end()

        elapsed = time.time() - t0
        early_stop_reasons = trainer.logs.get("early_stop_reason", [])
        if early_stop_reasons:
            logger.warning(
                "training ended early reason={} steps={}/{}",
                early_stop_reasons[-1],
                trainer.total_count,
                trainer.config.max_steps,
            )
        log_banner(
            logger,
            f"TRAINING END  {trainer.total_count} steps  "
            f"{trainer.total_episodes} episodes  {elapsed:.2f}s",
        )
        trainer.logs["training_duration_s"].append(elapsed)
        return dict(trainer.logs)
