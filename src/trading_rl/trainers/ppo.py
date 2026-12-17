"""PPO Trainer implementation."""

from typing import Any

import numpy as np
import pandas as pd
import torch
from plotnine import (
    aes,
    geom_area,
    geom_line,
    geom_ribbon,
    ggplot,
    labs,
    scale_fill_manual,
    scale_x_continuous,
)
from tensordict import TensorDict
from tensordict.nn import InteractionType
from torch.optim import Adam
from torchrl.envs.utils import set_exploration_type
from torchrl.objectives import ClipPPOLoss

from logger import get_logger, is_level_enabled
from trading_rl.config import EvaluationConfig, TrainingConfig
from trading_rl.constants import LossFunction
from trading_rl.evaluation.thesis_theme import FIGURE_HEIGHT, FIGURE_WIDTH, thesis_theme
from trading_rl.models import (
    create_continuous_ppo_actor,
    create_ppo_actor,
    create_ppo_value_network,
)
from trading_rl.trainers.base import BaseTrainer, EvaluationOutput, _log_network_stats
from trading_rl.trainers.checkpointing import load_optimizer_state

logger = get_logger(__name__)


# Steps shown in the action-distribution plots; more is unreadable and slow.
_MAX_VIZ_STEPS = 1_000


def _viz_rollout(env, actor, max_steps: int) -> TensorDict:
    """Collect one episode for the action-distribution plots.

    A plain rollout executes the actor's own actions and keeps its distribution
    parameters, so the plots show the policy as it acts.
    """
    with torch.no_grad():
        return env.rollout(min(max_steps, _MAX_VIZ_STEPS), actor)


def reject_throttled_env(config: Any) -> None:
    """PPO needs the stored log-prob to belong to the stored action (#1333).

    The throttle overwrites the action on held steps but leaves the policy's
    log-prob of the proposal, so the first-epoch ratio is not 1 and the clipped
    objective is wrong. Refuse instead of training on a biased update.
    """
    every_n = int(getattr(getattr(config, "env", None), "action_every_n_steps", 1) or 1)
    if every_n > 1:
        raise ValueError(
            f"env.action_every_n_steps={every_n} is not supported by PPO trainers: "
            "held actions keep the log-prob of the proposed action. Use 1, or an "
            "off-policy algorithm (TD3, DDPG, SAC)."
        )


_ACTION_COLORS = {"Short": "#F8766D", "Hold": "#C0C0C0", "Long": "#00BFC4"}
_FALLBACK_COLORS = ("#F8766D", "#B79F00", "#00BA38", "#00BFC4", "#C77CFF")


def _action_labels(env: Any, config: Any, n_actions: int) -> list[str]:
    """Name each discrete action by the position it selects.

    Fixed Short/Hold/Long names are wrong for long-only or fractional position
    sets (e.g. [0, 1] has no short), so labels come from the env positions.
    gym_anytrading ignores the positions list (Short=0, Long=1) and keeps the
    index-based names.
    """
    backend = str(getattr(getattr(config, "env", None), "backend", "") or "")
    positions = None
    if "anytrading" not in backend:
        positions = getattr(getattr(config, "env", None), "positions", None)
        if positions is None:
            positions = getattr(env, "positions", None)
    if positions is not None and len(positions) == n_actions:
        labels = [f"pos={float(p):g}" for p in positions]
        if len(set(labels)) == n_actions:
            return labels
    # Two actions are short/long (gym_anytrading), three are short/hold/long.
    return {2: ["Short", "Long"], 3: ["Short", "Hold", "Long"]}.get(
        n_actions, [f"Action {i}" for i in range(n_actions)]
    )


class PPOTrainer(BaseTrainer):
    """Trainer for PPO algorithm on trading environments."""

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
        eval_config: "EvaluationConfig | None" = None,
        eval_env: Any | None = None,
        eval_data_len: int | None = None,
        checkpoint_dir: str | None = None,
        checkpoint_prefix: str | None = None,
    ):
        super().__init__(
            actor=actor,
            value_net=value_net,
            env=env,
            config=config,
            n_obs=n_obs,
            n_act=n_act,
            actor_hidden_dims=actor_hidden_dims,
            value_hidden_dims=value_hidden_dims,
            eval_config=eval_config,
            eval_env=eval_env,
            eval_data_len=eval_data_len,
            enable_composite_lp=False,
            checkpoint_dir=checkpoint_dir,
            checkpoint_prefix=checkpoint_prefix,
            use_replay_buffer=False,
        )

        # Initialize PPO loss module
        self.ppo_loss = ClipPPOLoss(
            actor_network=actor,
            critic_network=value_net,
            clip_epsilon=config.ppo.clip_epsilon,
            # entropy_bonus is an on/off flag in TorchRL; the weight is entropy_coeff.
            # Passing the weight as the flag left it at the default 0.01. Always on:
            # the update reads loss_entropy, which is zero for a zero weight.
            entropy_bonus=True,
            entropy_coeff=config.ppo.entropy_bonus,
            critic_coeff=config.ppo.vf_coef,
            loss_critic_type=getattr(config, "loss_function", LossFunction.L2),
            normalize_advantage=True,
        )
        # gamma can no longer be passed to the constructor (TorchRL raises
        # TypeError); must be set via make_value_estimator instead. lmbda
        # is left at TorchRL's GAE default (0.95).
        self.ppo_loss.make_value_estimator(gamma=getattr(config, "gamma", 0.99))

        # Separate optimizers with distinct weight decay for actor vs critic
        self.optimizer = Adam(
            [
                {
                    "params": list(
                        self.ppo_loss.actor_network_params.values(True, True)
                    ),
                    "lr": config.actor_lr,
                    "weight_decay": getattr(config, "actor_weight_decay", 0.0),
                },
                {
                    "params": list(
                        self.ppo_loss.critic_network_params.values(True, True)
                    ),
                    "lr": getattr(config, "value_lr", config.actor_lr),
                    "weight_decay": getattr(config, "value_weight_decay", 0.0),
                },
            ]
        )

        logger.info(
            "init ppo trainer lr={} clip_epsilon={} entropy_bonus={}",
            config.actor_lr,
            config.ppo.clip_epsilon,
            config.ppo.entropy_bonus,
        )

    def _optimization_step(
        self, batch_idx: int, max_length: int, buffer_len: int
    ) -> None:
        """Perform PPO optimization steps on sampled batches.

        Args:
            batch_idx: Current batch index
            max_length: Maximum episode length in buffer
            buffer_len: Current replay buffer size
        """
        # PPO typically does multiple epochs per batch
        ppo_epochs = self.config.ppo.epochs

        # Compute trajectory-based targets (GAE/value_target) on the full ordered
        # rollout before random minibatch sampling. Computing these on shuffled
        # minibatches breaks temporal structure and can destabilize PPO updates.
        ppo_batch = self._current_batch.clone()
        # One NaN reward makes GAE, the loss and every clipped gradient NaN,
        # and Adam then writes NaN into all parameters.
        if not torch.isfinite(ppo_batch["next", "reward"]).all():
            self._record_skipped_batch("nan/inf in reward")
            return
        with torch.no_grad():
            self.ppo_loss.value_estimator(
                ppo_batch,
                params=self.ppo_loss._cached_critic_network_params_detached,
                target_params=getattr(
                    self.ppo_loss, "target_critic_network_params", None
                ),
            )

        # PPO is on-policy: sample from the fresh batch only, never from
        # accumulated old experience. SamplerWithoutReplacement ensures every
        # transition is seen exactly once per epoch — RandomSampler (the
        # default) allows duplicates and skips some transitions, violating
        # the on-policy assumption. A fresh buffer (and thus a fresh shuffle)
        # is built at the start of *every* epoch: SamplerWithoutReplacement's
        # shuffled index list is only exhausted once per buffer lifetime, so
        # reusing one buffer across epochs would silently split a single pass
        # over the rollout across all epochs instead of giving each epoch its
        # own complete, independent pass.
        from math import ceil

        from torchrl.data import LazyTensorStorage, ReplayBuffer
        from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement

        n_transitions = ppo_batch.numel()
        sample_size = self.config.sample_size
        n_minibatches = ceil(n_transitions / sample_size)
        steps_per_batch = ppo_epochs * n_minibatches

        # Clear gradients before starting PPO epochs to prevent accumulation
        self.optimizer.zero_grad()

        for j in range(ppo_epochs):
            epoch_buffer = ReplayBuffer(
                storage=LazyTensorStorage(self.config.frames_per_batch),
                sampler=SamplerWithoutReplacement(),
            )
            epoch_buffer.extend(ppo_batch)

            for m in range(n_minibatches):
                # Final minibatch of an epoch may be smaller than sample_size
                # when n_transitions doesn't divide evenly; the sampler
                # returns whatever remains rather than erroring or repeating.
                sample = epoch_buffer.sample(sample_size)
                current_step = self._global_optimization_step(
                    batch_idx, j * n_minibatches + m, steps_per_batch
                )

                # Compute PPO losses
                loss_vals = self.ppo_loss(sample)

                # Combined optimization step (actor + critic)
                total_loss = (
                    loss_vals["loss_objective"]
                    + loss_vals["loss_critic"]
                    + loss_vals["loss_entropy"]
                )
                if not torch.isfinite(total_loss):
                    self.optimizer.zero_grad()
                    self._record_skipped_batch("nan/inf in loss")
                    continue
                # Clear before backward, not after step, so the TRACE/DEBUG
                # network_stats read the gradients of the update just applied
                # rather than None (#1790).
                self.optimizer.zero_grad()
                total_loss.backward()
                if self.config.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [
                            p
                            for group in self.optimizer.param_groups
                            for p in group["params"]
                        ],
                        self.config.max_grad_norm,
                    )
                self.optimizer.step()
                self._consecutive_skips = 0
                self.ppo_loss.actor_network_params.to_module(self.actor)
                self.ppo_loss.critic_network_params.to_module(self.value_net)

                # Log losses
                actor_loss = loss_vals["loss_objective"].item()
                value_loss = loss_vals["loss_critic"].item()
                entropy_loss = loss_vals["loss_entropy"].item()

                self.logs["loss_actor"].append(actor_loss)
                self.logs["loss_value"].append(value_loss)
                self.logs["loss_entropy"].append(entropy_loss)

                self.callback.log_training_step(current_step, actor_loss, value_loss)

                # Periodic logging and evaluation
                if self._should_log_step(current_step):
                    self._log_progress(max_length, buffer_len, loss_vals)

                # Periodic evaluation
                if self._should_eval_step(current_step):
                    self._evaluate()

    def _log_progress(self, max_length: int, buffer_len: int, loss_vals: dict) -> None:
        curr_loss_actor = loss_vals["loss_objective"].item()
        curr_loss_value = loss_vals["loss_critic"].item()
        curr_loss_entropy = loss_vals["loss_entropy"].item()

        logger.info(
            "ppo step max_steps={} buffer_size={} loss_value={:.4f} loss_actor={:.4f} loss_entropy={:.4f}",
            max_length,
            buffer_len,
            curr_loss_value,
            curr_loss_actor,
            curr_loss_entropy,
        )

        if is_level_enabled("TRACE"):
            _log_network_stats(logger, "ppo", self.actor, self.value_net)

    def _evaluate(self) -> None:
        """Evaluate current PPO policy."""
        with torch.no_grad():
            # Fixed budget, not resolve_eval_steps(): eval_fraction belongs to
            # the final evaluation only (see EvaluationConfig.periodic_eval_steps).
            n_eval = self.eval_config.periodic_eval_steps
            eval_env = self._eval_env or self.env
            if self._eval_env is None:
                logger.warning(
                    "ppo _evaluate: no dedicated eval env set; using training env "
                    "which may corrupt the collector state"
                )
            try:
                with set_exploration_type(InteractionType.MODE):
                    eval_rollout = eval_env.rollout(n_eval, self.actor)
            except RuntimeError:
                logger.debug(
                    "Mode not available for distribution, falling back to Mean"
                )
                with set_exploration_type(InteractionType.DETERMINISTIC):
                    eval_rollout = eval_env.rollout(n_eval, self.actor)
            except IndexError:
                # gym_anytrading raises IndexError when the episode (val_df) is too
                # short relative to window_size, so prices[tick+1] goes out of bounds.
                # Skip this eval step rather than crashing the training run.
                logger.warning(
                    "ppo _evaluate: eval env raised IndexError (episode too short for "
                    "gym_anytrading window); skipping this eval step"
                )
                return

            # Log evaluation metrics
            mean_reward = eval_rollout["next", "reward"].mean().item()
            sum_reward = eval_rollout["next", "reward"].sum().item()
            max_steps = eval_rollout["next", "step_count"].max().item()

            self.logs["eval_reward_mean"].append(mean_reward)
            self.logs["eval_reward_sum"].append(sum_reward)
            self.logs["eval_step_count"].append(max_steps)
            self._log_periodic_eval_metrics(mean_reward, sum_reward)

            eval_data_len = (
                self._eval_data_len if self._eval_data_len is not None else "?"
            )
            logger.info(
                "ppo eval mean_reward={:.4f} sum_reward={:.4f} eval_steps={} eval_data_len={}",
                mean_reward,
                sum_reward,
                max_steps,
                eval_data_len,
            )

            del eval_rollout

    def _compute_exploration_ratio(self) -> float:
        return self.config.ppo.entropy_bonus

    @property
    def _algo_label(self) -> str:
        return "ppo"

    def _get_checkpoint_network_state(self) -> dict:
        return {
            "actor_params_state": self.ppo_loss.actor_network_params.state_dict(),
            "value_params_state": self.ppo_loss.critic_network_params.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }

    def _load_checkpoint_network_state(self, checkpoint: dict) -> None:
        self.ppo_loss.actor_network_params.load_state_dict(
            checkpoint["actor_params_state"]
        )
        self.ppo_loss.critic_network_params.load_state_dict(
            checkpoint["value_params_state"]
        )
        self.ppo_loss.actor_network_params.to_module(self.actor)
        self.ppo_loss.critic_network_params.to_module(self.value_net)
        load_optimizer_state(self.optimizer, checkpoint["optimizer_state_dict"], "ppo")

    def train(self, callback: Any = None) -> dict[str, list]:
        """Run training loop for PPO agent."""
        return self._run_training_loop(
            callback,
            start_message="Starting PPO training",
            completion_prefix="PPO Training complete",
        )

    @staticmethod
    def build_models(n_obs: int, n_act: int, config: Any, env: Any):
        """Factory for PPO actor and value network."""
        reject_throttled_env(config)
        obs_ndim = len(env.observation_spec["observation"].shape)
        actor = create_ppo_actor(
            n_obs,
            n_act,
            hidden_dims=config.network.actor_hidden_dims,
            spec=env.action_spec,
            obs_ndim=obs_ndim,
        )
        value_net = create_ppo_value_network(
            n_obs,
            hidden_dims=config.network.value_hidden_dims,
            obs_ndim=obs_ndim,
        )
        return actor, value_net

    def create_action_probabilities_plot(
        self,
        max_steps: int,
        df=None,
        config=None,
        eval_env: Any | None = None,
    ):
        env_for_plot = eval_env or self._eval_env
        if env_for_plot is None:
            logger.warning(
                "skipping action probabilities plot: no eval env provided "
                "and using the training env risks corrupting the collector state"
            )
            return None
        try:
            return self._build_action_probabilities_plot(
                env_for_plot, self.actor, max_steps, df, config
            )
        except Exception:
            logger.exception("action probabilities plot failed")
            return None

    def evaluate(
        self,
        df: Any,
        max_steps: int,
        config: Any = None,
        algorithm: str | None = None,
        eval_env: Any | None = None,
    ) -> EvaluationOutput:
        output = super().evaluate(
            df,
            max_steps,
            config=config,
            algorithm=algorithm,
            eval_env=eval_env,
        )
        action_probs_plot = self.create_action_probabilities_plot(
            max_steps=max_steps, df=df, config=config, eval_env=eval_env
        )
        return EvaluationOutput(
            reward_plot=output.reward_plot,
            action_plot=output.action_plot,
            action_probs_plot=action_probs_plot,
            final_reward=output.final_reward,
            last_positions=output.last_positions,
            equity_curve_plot=output.equity_curve_plot,
            merged_plot=output.merged_plot,
            result=output.result,
        )

    @staticmethod
    def _build_action_probabilities_plot(env, actor, max_steps, df=None, config=None):
        """Create a plot showing action probability distributions over time steps for PPO."""
        rollout = _viz_rollout(env, actor, max_steps)
        probs = (
            rollout["probs"]
            if "probs" in rollout.keys()
            else torch.softmax(rollout["logits"], dim=-1)
        )
        probs = probs.reshape(-1, probs.shape[-1]).cpu().numpy()
        n_steps, n_actions = probs.shape
        names = _action_labels(env, config, n_actions)
        df_probs = pd.DataFrame(
            {
                "Step": np.repeat(np.arange(n_steps), n_actions),
                "Action": pd.Categorical(
                    names * n_steps, categories=names, ordered=True
                ),
                "Probability": probs.reshape(-1),
            }
        )

        plot = (
            ggplot(df_probs, aes(x="Step", y="Probability", fill="Action"))
            + geom_area(position="stack", alpha=0.8)
            + labs(
                title="Action Probability Distributions Over Time",
                x="Time Step",
                y="Probability",
                fill="Action",
            )
            + scale_fill_manual(
                name="Action",
                values={
                    name: _ACTION_COLORS.get(name, _FALLBACK_COLORS[i % 5])
                    for i, name in enumerate(names)
                },
            )
            + scale_x_continuous(expand=(0, 0))
            + thesis_theme(figure_size=(FIGURE_WIDTH * 2, FIGURE_HEIGHT))
        )

        return plot


class PPOTrainerContinuous(PPOTrainer):
    """Trainer for PPO algorithm with continuous action spaces."""

    @staticmethod
    def build_models(n_obs: int, n_act: int, config: Any, env: Any):
        """Factory for Continuous PPO actor and value network."""
        reject_throttled_env(config)
        actor = create_continuous_ppo_actor(
            n_obs,
            n_act,
            hidden_dims=config.network.actor_hidden_dims,
            spec=env.action_spec,
        )
        value_net = create_ppo_value_network(
            n_obs,
            hidden_dims=config.network.value_hidden_dims,
        )
        return actor, value_net

    @staticmethod
    def _build_action_probabilities_plot(env, actor, max_steps, df=None, config=None):
        """Create a plot showing continuous action distributions over time steps."""
        rollout = _viz_rollout(env, actor, max_steps)
        mean = rollout["loc"].reshape(len(rollout), -1)[:, 0].cpu().numpy()
        std = rollout["scale"].reshape(len(rollout), -1)[:, 0].cpu().numpy()
        # loc/scale are pre-tanh; the policy acts on tanh(loc) mapped to the
        # action-spec bounds, so plot the band in action units (#1287).
        try:
            low = float(env.action_spec.space.low.flatten()[0])
            high = float(env.action_spec.space.high.flatten()[0])
        except Exception:
            low, high = -1.0, 1.0

        def _to_action(x: np.ndarray) -> np.ndarray:
            return low + (np.tanh(x) + 1.0) * 0.5 * (high - low)

        df_cont = pd.DataFrame(
            {
                "Step": np.arange(len(mean)),
                "Mean": _to_action(mean),
                "Upper": _to_action(mean + std),
                "Lower": _to_action(mean - std),
            }
        )

        plot = (
            ggplot(df_cont, aes(x="Step"))
            + geom_ribbon(aes(ymin="Lower", ymax="Upper"), fill="#00BFC4", alpha=0.3)
            + geom_line(aes(y="Mean"), color="#00BFC4", size=1)
            + labs(
                title="Continuous Action Distribution (Mean ± Std)",
                x="Time Step",
                y="Action Value",
            )
            + thesis_theme(figure_size=(FIGURE_WIDTH * 2, FIGURE_HEIGHT))
        )
        return plot
