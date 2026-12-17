"""Linear (ridge regression) baseline trainer -- a non-RL reference model.

The trainer answers the reviewer's question "how much of the result does a plain
linear model on the same features already deliver?".  It plugs into the same
pipeline as the RL trainers (data loading, environment, evaluation, benchmarks)
but replaces learning with a closed-form fit:

1. Roll out the training environment for ``training.max_steps`` steps under a
   fixed behaviour policy that does not depend on the fit: constant action +1
   (fully long).  A constant long position makes the per-step broker NLV change
   equal the instrument's mid-price log return, so the target is the market
   move itself and not a function of the agent.  A random policy would mix the
   position into the target and needs the price series separately; the constant
   policy extracts the target from the broker alone and is deterministic given
   the env seed.
2. Record each observation without the runtime position feature the env appends
   (the last element) and the forward log return of the instrument over
   ``training.linear.horizon`` steps.  Timing (verified against the broker): the
   NLV read after step ``k`` is valued at the price one step later, so the
   observation seen before action ``k`` is paired with ``log(NLV_k / NLV_{k-1})``,
   the move that action ``k`` would capture.  Pairs never cross an episode
   boundary, so an observation is never matched with a return from another
   episode or symbol.
3. Fit ridge regression with intercept on standardised features in closed form.
4. The actor is ``sign(w . z + b)`` with ``z = (x - mean) / std``, an action in
   {-1, 0, +1} that ignores the position feature.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from tensordict.nn import TensorDictModule
from torch import nn

from logger import get_logger
from trading_rl.evaluation.asset_meta import write_asset_meta
from trading_rl.trainers.base import BaseTrainer, _collect_mlflow_meta
from trading_rl.trainers.checkpointing import atomic_torch_save

logger = get_logger(__name__)

_RUNTIME_POSITION_FEATURE = "feature_position"
_MIN_STD = 1e-8


def n_runtime_features(env_config: Any) -> int:
    """Number of runtime features (the position) the env appends to observations."""
    columns = getattr(env_config, "feature_columns", None) or []
    has_position = bool(getattr(env_config, "include_position_feature", False)) or (
        _RUNTIME_POSITION_FEATURE in columns
    )
    return 1 if has_position else 0


class LinearSignPolicy(nn.Module):
    """``action = sign(w . ((x - mean) / std) + b)`` on the leading features.

    ``x`` is the observation; only its first ``n_features`` entries are used so
    the trailing runtime position feature never reaches the model.  The output is
    broadcast to ``n_act`` action dimensions.
    """

    def __init__(self, n_features: int, n_obs: int, n_act: int = 1) -> None:
        super().__init__()
        if not 0 < n_features <= n_obs:
            raise ValueError(f"n_features={n_features} must be in (0, n_obs={n_obs}]")
        self.n_features = n_features
        self.n_obs = n_obs
        self.n_act = n_act
        self.register_buffer("weight", torch.zeros(n_features))
        self.register_buffer("bias", torch.zeros(()))
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))

    def set_parameters(self, weight: Any, bias: float, mean: Any, std: Any) -> None:
        """Overwrite the fitted coefficients in place."""
        self.weight.copy_(torch.as_tensor(weight, dtype=torch.float32))
        self.bias.copy_(torch.as_tensor(bias, dtype=torch.float32))
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def score(self, observation: torch.Tensor) -> torch.Tensor:
        x = observation[..., : self.n_features].to(self.weight.dtype)
        z = (x - self.mean) / self.std
        return z @ self.weight + self.bias

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        score = self.score(observation).unsqueeze(-1)
        action = torch.sign(score)
        shape = (*score.shape[:-1], self.n_act)
        # The raw score is also returned (as "loc") so attribution methods can
        # differentiate it; the gradient of sign() is zero everywhere.
        return action.expand(*shape).contiguous(), score.expand(*shape).contiguous()


def build_linear_actor(n_features: int, n_obs: int, n_act: int) -> TensorDictModule:
    """Wrap a LinearSignPolicy as a deterministic observation -> action module."""
    return TensorDictModule(
        LinearSignPolicy(n_features, n_obs, n_act),
        in_keys=["observation"],
        out_keys=["action", "loc"],
    )


@dataclass
class RidgeFit:
    """Closed-form ridge solution on standardised features."""

    weight: np.ndarray
    bias: float
    mean: np.ndarray
    std: np.ndarray
    n_samples: int


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> RidgeFit:
    """Fit ``y ~ w . z + b`` with ``z = (X - mean) / std`` by ridge regression.

    The intercept is not penalised: with centred ``z`` and ``y`` it equals
    ``mean(y)``.  Solved in float64 through the normal equations.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError(f"X {X.shape} and y {y.shape} are inconsistent")
    if X.shape[0] < 2:
        raise ValueError("ridge fit needs at least 2 samples")
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < _MIN_STD, 1.0, std)
    Z = (X - mean) / std
    y_mean = float(y.mean())
    gram = Z.T @ Z + alpha * np.eye(Z.shape[1])
    weight = np.linalg.lstsq(gram, Z.T @ (y - y_mean), rcond=None)[0]
    return RidgeFit(
        weight=weight, bias=y_mean, mean=mean, std=std, n_samples=X.shape[0]
    )


def horizon_pairs(
    obs: np.ndarray, log_nlv: np.ndarray, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pair observations with forward ``horizon``-step log returns of one episode.

    ``obs`` has ``T`` rows (observation before action ``k``); ``log_nlv`` has
    ``T + 1`` entries, entry ``k`` being the log NLV before step ``k`` and entry
    ``k + 1`` the log NLV after it.  The target of row ``k`` is
    ``log_nlv[k + horizon] - log_nlv[k]``, available for ``k <= T - horizon``;
    later rows have no complete forward window and are dropped.  Rows whose
    target is not finite (bankruptcy) are dropped too.
    """
    n = obs.shape[0]
    if log_nlv.shape[0] != n + 1:
        raise ValueError(f"log_nlv must have {n + 1} entries, got {log_nlv.shape[0]}")
    m = n - horizon + 1
    if m <= 0:
        return obs[:0], np.empty(0, dtype=np.float64)
    target = log_nlv[horizon : horizon + m] - log_nlv[:m]
    keep = np.isfinite(target)
    return obs[:m][keep], target[keep]


class LinearTrainer(BaseTrainer):
    """Non-RL baseline: ridge regression of forward returns, traded by its sign."""

    @staticmethod
    def build_models(n_obs: int, n_act: int, config: Any, env: Any):
        n_features = n_obs - n_runtime_features(getattr(config, "env", None))
        actor = build_linear_actor(n_features, n_obs, n_act)
        return actor, None

    # -- BaseTrainer contract ------------------------------------------------

    def _optimization_step(
        self, batch_idx: int, max_length: int, buffer_len: int
    ) -> None:
        pass

    @property
    def _algo_label(self) -> str:
        return "linear"

    def _get_checkpoint_network_state(self) -> dict:
        return {}

    def _load_checkpoint_network_state(self, checkpoint: dict) -> None:
        pass

    def _evaluate(self) -> None:
        pass

    @property
    def horizon(self) -> int:
        """Forward-return horizon: the fitted one, else the configured one."""
        if "_horizon" in self.__dict__:
            return self._horizon
        return int(self.config.linear.horizon)

    @horizon.setter
    def horizon(self, value: int) -> None:
        self._horizon = int(value)

    @property
    def ridge_alpha(self) -> float:
        """Ridge penalty: the fitted one, else the configured one."""
        if "_ridge_alpha" in self.__dict__:
            return self._ridge_alpha
        return float(self.config.linear.ridge_alpha)

    @ridge_alpha.setter
    def ridge_alpha(self, value: float) -> None:
        self._ridge_alpha = float(value)

    _fitted: bool = False

    @property
    def _policy(self) -> LinearSignPolicy:
        return self.actor.module

    # -- training ------------------------------------------------------------

    def _rollout_episode_arrays(self) -> Any:
        """Yield ``(obs, log_nlv)`` per finished episode of the constant-long rollout."""
        from torchrl.envs.utils import step_mdp

        from trading_rl.evaluation.returns import _find_broker

        env = self.env
        n_features = self._policy.n_features
        action_spec = env.action_spec
        long_action = torch.ones(action_spec.shape, dtype=action_spec.dtype)
        max_steps = int(self.config.max_steps)
        budget_s = getattr(self.config, "max_train_seconds", None)
        t0 = time.time()

        def live_log_nlv() -> float:
            broker = _find_broker(env)
            if broker is None:
                raise RuntimeError(
                    "LINEAR baseline needs a tradingenv broker to read the "
                    "instrument return; use env.backend=tradingenv"
                )
            nlv = float(broker.net_liquidation_value(raise_if_broke=False))
            return float(np.log(nlv)) if nlv > 0 and np.isfinite(nlv) else float("nan")

        steps = 0
        obs_rows: list[np.ndarray] = []
        log_nlv: list[float] = []
        td = env.reset()
        log_nlv.append(live_log_nlv())
        while steps < max_steps:
            if budget_s is not None and (time.time() - t0) >= budget_s:
                logger.info(
                    "linear rollout stopped max_train_seconds={} steps={}",
                    budget_s,
                    steps,
                )
                self.logs.setdefault("early_stop_reason", []).append(
                    f"timeout:max_train_seconds:{budget_s}"
                )
                break
            obs_rows.append(
                td["observation"].detach().cpu().numpy().reshape(-1)[:n_features]
            )
            td["action"] = long_action
            td = env.step(td)
            log_nlv.append(live_log_nlv())
            steps += 1
            done = bool(td["next", "done"].any())
            td = step_mdp(td)
            self.total_count = steps
            if done:
                self.total_episodes += 1
                yield (
                    np.asarray(obs_rows, dtype=np.float32),
                    np.asarray(log_nlv, dtype=np.float64),
                )
                obs_rows, log_nlv = [], []
                td = env.reset()
                log_nlv.append(live_log_nlv())
        if obs_rows:
            # Unfinished last episode: pairs inside it are still valid.
            yield (
                np.asarray(obs_rows, dtype=np.float32),
                np.asarray(log_nlv, dtype=np.float64),
            )

    def collect_dataset(self, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        """Roll out the training env and return stacked ``(X, y)``."""
        # Kept on the instance so an interrupt can still fit on what was gathered.
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        self._partial_xy = (xs, ys)
        for obs, log_nlv in self._rollout_episode_arrays():
            x, y = horizon_pairs(obs, log_nlv, horizon)
            if len(y):
                xs.append(x)
                ys.append(y)
        if not xs:
            raise RuntimeError("LINEAR rollout produced no (observation, return) pairs")
        return np.concatenate(xs), np.concatenate(ys)

    def train(self, callback: Any = None) -> dict[str, list]:
        """Collect the rollout, fit the ridge model and load it into the actor."""
        t0 = time.time()
        cfg = self.config.linear
        logger.info(
            "linear baseline rollout max_steps={} horizon={} ridge_alpha={}",
            self.config.max_steps,
            cfg.horizon,
            cfg.ridge_alpha,
        )
        if self._fitted and self.total_count >= int(self.config.max_steps):
            # Resumed run that already finished: nothing left to train (#1081).
            # The restored logs keep the original run's duration.
            logger.info("linear baseline already at max_steps; nothing to train")
            return dict(self.logs)
        # A ridge refit cannot continue from coefficients; counters describe
        # this rollout only.
        self.total_count = 0
        self.total_episodes = 0
        try:
            X, y = self.collect_dataset(int(cfg.horizon))
        except KeyboardInterrupt:
            xs, ys = getattr(self, "_partial_xy", ([], []))
            if ys and sum(len(v) for v in ys) >= 2:
                partial_X, partial_y = np.concatenate(xs), np.concatenate(ys)
                self._apply_fit(
                    fit_ridge(partial_X, partial_y, float(cfg.ridge_alpha)), cfg
                )
                logger.warning(
                    "linear rollout interrupted; fitted on {} collected pairs",
                    len(partial_y),
                )
            raise
        fit = fit_ridge(X, y, float(cfg.ridge_alpha))
        self._apply_fit(fit, cfg)

        score = ((X - fit.mean) / fit.std) @ fit.weight + fit.bias
        corr = (
            float(np.corrcoef(score, y)[0, 1])
            if np.std(score) > 0 and np.std(y) > 0
            else 0.0
        )
        hit = float(np.mean(np.sign(score) == np.sign(y)))
        self.fit_summary = {
            "n_samples": int(fit.n_samples),
            "in_sample_corr": corr,
            "in_sample_sign_hit_rate": hit,
            "pct_long": float(np.mean(score > 0)),
            "pct_short": float(np.mean(score < 0)),
        }
        logger.info("linear baseline fit {}", self.fit_summary)
        # This trainer bypasses TrainingLoop.run, which records the duration for
        # the RL trainers; without it results.json reports null (#1642).
        self.logs.setdefault("training_duration_s", []).append(time.time() - t0)
        return dict(self.logs)

    def _apply_fit(self, fit: RidgeFit, cfg: Any) -> None:
        self._policy.set_parameters(fit.weight, fit.bias, fit.mean, fit.std)
        self.fit = fit
        self.horizon = int(cfg.horizon)
        self.ridge_alpha = float(cfg.ridge_alpha)
        self._fitted = True

    # -- checkpointing -------------------------------------------------------

    def save_checkpoint(
        self,
        path: str,
        feature_pipeline_state: dict[str, dict[str, float]] | None = None,
        mlflow_meta: dict | None = None,
    ) -> None:
        if not self._fitted:
            raise RuntimeError(
                "LINEAR model was never fitted or loaded; refusing to save the "
                "all-zero policy as a trained checkpoint"
            )
        if feature_pipeline_state is None:
            feature_pipeline_state = self.feature_pipeline_state
        if mlflow_meta is None:
            mlflow_meta = _collect_mlflow_meta()
        policy = self._policy
        atomic_torch_save(
            {
                "algorithm": "LINEAR",
                "n_obs": self.n_obs,
                "n_act": self.n_act,
                "n_features": policy.n_features,
                "weight": policy.weight.detach().cpu().tolist(),
                "bias": float(policy.bias),
                "mean": policy.mean.detach().cpu().tolist(),
                "std": policy.std.detach().cpu().tolist(),
                "horizon": int(self.horizon),
                "ridge_alpha": float(self.ridge_alpha),
                "actor_state_dict": self.actor.state_dict(),
                "total_count": int(self.total_count),
                "total_episodes": int(self.total_episodes),
                "feature_pipeline_state": feature_pipeline_state,
                "seed": getattr(self, "seed", None),
                "feature_columns": getattr(self, "feature_columns", None),
                "feature_definitions": getattr(self, "feature_definitions", None),
                "mlflow_run_id": mlflow_meta.get("run_id"),
                "mlflow_run_name": mlflow_meta.get("run_name"),
                "mlflow_tracking_uri": mlflow_meta.get("tracking_uri"),
                "mlflow_experiment_id": mlflow_meta.get("experiment_id"),
                "mlflow_experiment_name": mlflow_meta.get("experiment_name"),
            },
            path,
        )
        write_asset_meta(path, generator="trainers/linear_trainer.py")

    def load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self._policy.set_parameters(
            checkpoint["weight"],
            checkpoint["bias"],
            checkpoint["mean"],
            checkpoint["std"],
        )
        self.horizon = int(checkpoint["horizon"])
        self.ridge_alpha = float(checkpoint["ridge_alpha"])
        self.total_count = int(checkpoint.get("total_count", 0))
        self.total_episodes = int(checkpoint.get("total_episodes", 0))
        self.feature_pipeline_state = checkpoint.get("feature_pipeline_state")
        self.mlflow_run_id = checkpoint.get("mlflow_run_id")
        self.mlflow_run_name = checkpoint.get("mlflow_run_name")
        self.mlflow_tracking_uri = checkpoint.get("mlflow_tracking_uri")
        self.mlflow_experiment_id = checkpoint.get("mlflow_experiment_id")
        self.mlflow_experiment_name = checkpoint.get("mlflow_experiment_name")
        self._fitted = True
        logger.info("load linear checkpoint path={}", path)

    def setup_periodic_explainability(
        self,
        df: Any,
        max_steps: int,
        config: Any,
        eval_env: Any = None,
    ) -> None:
        pass

    def setup_periodic_evaluation(
        self,
        splits: Any,
        config: Any,
        algorithm: str,
    ) -> None:
        pass
