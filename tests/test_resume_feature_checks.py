"""Consistency checks run before a checkpoint is resumed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from logger import get_logger
from trading_rl.pipeline.checkpoint import (
    check_resume_feature_state,
    setup_checkpoint_resumption,
)

_STATE = {
    "feature_lag1": {"mean": -0.000338, "var": 0.000103, "count": 300},
    "feature_lag2": {"mean": -0.000296, "var": 0.000102, "count": 300},
}


def test_resume_refuses_changed_feature_normalization(tmp_path) -> None:
    """#1969: a refit pipeline that differs from the stored state is refused."""
    log = get_logger(__name__)
    path = tmp_path / "ckpt.pt"
    check_resume_feature_state(_STATE, dict(_STATE), path, log)
    lag2_raw = {"feature_lag1": _STATE["feature_lag1"]}
    with pytest.raises(ValueError, match="normalized in training but not now"):
        check_resume_feature_state(_STATE, lag2_raw, path, log)
    # Legacy checkpoints without a stored state are not refused.
    check_resume_feature_state(None, lag2_raw, path, log)


def test_setup_checkpoint_resumption_checks_state_before_loading(tmp_path) -> None:
    """The refusal comes before any trainer state is overwritten."""
    path = tmp_path / "ckpt.pt"
    torch.save({"feature_pipeline_state": _STATE}, path)

    class _Trainer:
        def load_checkpoint(self, _path: str) -> None:
            raise AssertionError("checkpoint loaded despite a changed pipeline")

    config = SimpleNamespace(env=SimpleNamespace(backend="tradingenv"))
    with pytest.raises(ValueError, match="feature_lag2"):
        setup_checkpoint_resumption(
            checkpoint_path=str(path),
            trainer=_Trainer(),
            config=config,
            train_df=None,
            effective_experiment_name="x",
            additional_steps=None,
            logger=get_logger(__name__),
            setup_mlflow_experiment_fn=None,
            feature_pipeline_state={"feature_lag1": _STATE["feature_lag1"]},
        )
