"""
Plotting utilities for trading RL experiments.

This module contains plotting functions for visualizing training progress
using plotnine.
"""

import pandas as pd
from plotnine import (
    aes,
    facet_wrap,
    geom_line,
    ggplot,
)

from logger import get_logger
from trading_rl.evaluation.thesis_theme import thesis_theme

logger = get_logger(__name__)


def loss_frame(logs: dict) -> pd.DataFrame:
    """Long frame (step, Loss, Loss Type) with each loss at its own step.

    Trainers log ``loss_*_step`` next to each loss list. Delayed actor updates
    are shorter than the critic series, so indexing both by list position drew
    the k-th actor loss at step k instead of k * policy_delay. Logs without the
    step lists (PPO, older runs) fall back to the list position.
    """
    rows = []
    for key, label in (("loss_value", "Value Loss"), ("loss_actor", "Actor Loss")):
        values = list(logs.get(key, []) or [])
        steps = list(logs.get(f"{key}_step", []) or [])
        if len(steps) != len(values):
            steps = list(range(len(values)))
        rows.extend(
            {"step": st, "Loss": v, "Loss Type": label}
            for st, v in zip(steps, values, strict=True)
        )
    return pd.DataFrame(rows, columns=["step", "Loss", "Loss Type"])


def visualize_training(logs: dict, save_path: str | None = None):
    """Visualize training progress.

    Args:
        logs: Dictionary of training logs
        save_path: Optional path to save plot
    """
    loss_df = loss_frame(logs)
    if loss_df.empty:
        # Return empty plot if no training occurred
        logger.warning(
            "No training loss data available for plotting - all optimization steps may have been skipped due to tensor shape issues"
        )
        return None

    # Create plot
    plot = (
        ggplot(loss_df)
        + geom_line(aes(x="step", y="Loss", color="Loss Type"), size=0.3)
        + facet_wrap("Loss Type", ncol=1, scales="free")
        + thesis_theme()
    )

    if save_path:
        import contextlib
        import io

        @contextlib.contextmanager
        def suppress_plotnine_output():
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                yield

        with suppress_plotnine_output():
            plot.save(save_path)

    return plot
