"""Post-training explainability analysis for trained RL agents."""

from __future__ import annotations

from typing import Any

import pandas as pd

from trading_rl.callbacks import MLflowTrainingCallback
from trading_rl.config import ExperimentConfig
from trading_rl.constants import ExplainabilityMethod
from trading_rl.envs.tradingenvxy_wrapper import RUNTIME_POSITION_FEATURE
from trading_rl.evaluation import EvaluationContext
from trading_rl.evaluation.explainability import (
    RLInterpretabilityAnalyzer,
    recorded_recurrent_state,
)
from trading_rl.evaluation.returns import is_anytrading_backend

# Default dynamic features gym_trading_env appends to every observation, in the
# order its dynamic_feature_functions build them.
GYM_TRADING_ENV_DYNAMIC_FEATURES: tuple[str, ...] = (
    "dynamic_feature_last_position_taken",
    "dynamic_feature_real_position",
)

# Signal columns gym_anytrading's _process_data builds when its legacy window
# is kept (env.anytrading_use_features=false, or no feature_* columns).
ANYTRADING_RAW_SIGNAL_FEATURES: tuple[str, ...] = ("Close", "Close_diff")


def run_explainability_analysis(
    *,
    config: ExperimentConfig,
    trainer: Any,
    eval_ctx: EvaluationContext,
    train_df: pd.DataFrame,
    logger: Any,
    artifact_path_prefix: str | None = None,
) -> None:
    """Run explainability analysis and log results to MLflow.

    Args:
        config: Experiment configuration with explainability settings.
        trainer: Trained agent.
        eval_ctx: Evaluation context with environment for rollout.
        train_df: Training dataframe to extract feature names.
        logger: Any instance.
        artifact_path_prefix: Optional path prefix for MLflow artifacts.
    """
    if not config.explainability.enabled:
        return

    logger.info("run explainability analysis")

    try:
        # None means "every feature_* column"; [] is an explicit empty static
        # selection (e.g. a position-only observation) in the tradingenv
        # builders. The gym_trading_env builders ignore an empty selection and
        # observe every feature column, so [] must mean "all" there (#1723).
        is_gym_backend = str(getattr(config.env, "backend", "")).startswith(
            "gym_trading_env"
        )
        # gym_anytrading's feature hook falls back to every feature_* column
        # for an empty selection as well.
        is_anytrading = is_anytrading_backend(getattr(config.env, "backend", ""))
        selected = config.env.feature_columns
        if selected is not None and (
            len(selected) > 0 or not (is_gym_backend or is_anytrading)
        ):
            feature_names = list(selected)
        else:
            feature_names = [
                col for col in train_df.columns if str(col).startswith("feature_")
            ]

        # With its legacy window gym_anytrading observes (Close, diff(Close)),
        # not the feature columns; naming them after features would report
        # each importance under an input the policy never saw (#1731).
        if is_anytrading and (
            not getattr(config.env, "anytrading_use_features", True)
            or not feature_names
        ):
            feature_names = list(ANYTRADING_RAW_SIGNAL_FEATURES)

        # The env builds observations as [static columns..., runtime position],
        # regardless of where the position feature was listed in the config.
        if getattr(config.env, "include_position_feature", False):
            feature_names = [
                *(c for c in feature_names if c != RUNTIME_POSITION_FEATURE),
                RUNTIME_POSITION_FEATURE,
            ]

        # gym_trading_env appends its two default dynamic features (last and
        # real position) after the static columns; without names the count
        # check below rejects every run on these backends (#1487).
        if is_gym_backend:
            # gym_trading_env observes the kept feature columns in dataframe
            # order, not in config order; a ranked selection would otherwise
            # report each importance under another feature's name (#1571).
            if train_df is not None:
                frame_pos = {c: i for i, c in enumerate(train_df.columns)}
                feature_names = sorted(
                    feature_names, key=lambda c: frame_pos.get(c, len(frame_pos))
                )
            feature_names = [
                *feature_names,
                *(
                    n
                    for n in GYM_TRADING_ENV_DYNAMIC_FEATURES
                    if n not in feature_names
                ),
            ]

        logger.debug(
            "explainability n_features={} features={}",
            len(feature_names),
            feature_names,
        )

        # Without a policy, env.rollout acts at random: importance would then be
        # measured on states the trained agent never visits.
        from trading_rl.pipeline.evaluation import _run_rollout

        rollout = _run_rollout(trainer, eval_ctx, config.explainability.n_steps)
        obs_batch = rollout["observation"]
        # A recurrent policy acted with a memory; score each row with it (#1686).
        recurrent_state = recorded_recurrent_state(rollout)
        logger.debug("explainability obs_batch n_rows={} n_cols={}", *obs_batch.shape)
        if len(feature_names) != obs_batch.shape[-1]:
            raise ValueError(
                f"explainability: {len(feature_names)} feature names for "
                f"{obs_batch.shape[-1]} observation columns"
            )

        analyzer = RLInterpretabilityAnalyzer(trainer, feature_names)
        results = {}

        for method in config.explainability.methods:
            if method == ExplainabilityMethod.PERMUTATION:
                logger.info("compute permutation importance")
                df = analyzer.compute_global_importance(obs_batch, recurrent_state)
                plot = analyzer.plot_importance(
                    df,
                    title="Global Feature Importance (Permutation)",
                    color="steelblue",
                )
                MLflowTrainingCallback.log_explainability_results(
                    df,
                    plot,
                    method=ExplainabilityMethod.PERMUTATION,
                    metrics=None,
                    artifact_path_prefix=artifact_path_prefix,
                )
                results[ExplainabilityMethod.PERMUTATION] = df
                logger.info("compute permutation importance complete")

            elif method == ExplainabilityMethod.INTEGRATED_GRADIENTS:
                logger.info("compute integrated gradients importance")
                df = analyzer.compute_global_ig(obs_batch, recurrent_state)
                plot = analyzer.plot_importance(
                    df,
                    title="Global Feature Importance (Integrated Gradients)",
                    color="coral",
                )
                MLflowTrainingCallback.log_explainability_results(
                    df,
                    plot,
                    method=ExplainabilityMethod.INTEGRATED_GRADIENTS,
                    metrics=None,
                    artifact_path_prefix=artifact_path_prefix,
                )
                results[ExplainabilityMethod.INTEGRATED_GRADIENTS] = df
                logger.info("compute integrated gradients importance complete")

            else:
                logger.warning(
                    "explainability method={} is not computed; use permutation "
                    "and/or integrated_gradients (merged is drawn when both run)",
                    method,
                )

        if (
            ExplainabilityMethod.PERMUTATION in results
            and ExplainabilityMethod.INTEGRATED_GRADIENTS in results
        ):
            logger.info("create merged explainability plot")
            merged_plot = analyzer.plot_importance_merged(
                results[ExplainabilityMethod.PERMUTATION],
                results[ExplainabilityMethod.INTEGRATED_GRADIENTS],
            )
            MLflowTrainingCallback.log_explainability_results(
                None,
                merged_plot,
                method=ExplainabilityMethod.MERGED,
                metrics=None,
                artifact_path_prefix=artifact_path_prefix,
            )
            logger.info("save merged explainability plot")

    except Exception as e:
        # Re-raise: the periodic hook counts failures and must not report a
        # failed run as complete (#1279). The final-evaluation caller catches.
        logger.error("explainability analysis failed err={}", e)
        raise
