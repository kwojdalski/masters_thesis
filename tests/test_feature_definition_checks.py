"""Checks that evaluation features match the ones a checkpoint was trained on."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_rl.data.loading import (
    dump_pipeline_state,
    feature_definition_fingerprints,
    feature_definition_mismatches,
)
from trading_rl.features.base import FeatureConfig
from trading_rl.features.pipeline import FeaturePipeline


def _pipeline(lag1: dict | None = None) -> FeaturePipeline:
    lag1_cfg = {
        "name": "lag1",
        "feature_type": "return_lag",
        "normalize": True,
        "params": {"column": "close", "lag": 1},
        **(lag1 or {}),
    }
    return FeaturePipeline(
        [
            FeatureConfig(**lag1_cfg),
            FeatureConfig(
                name="lag2",
                feature_type="return_lag",
                params={"column": "close", "lag": 2},
            ),
            FeatureConfig(name="trend", feature_type="trend", normalize=False),
        ]
    )


def _trained() -> tuple[dict, dict]:
    pipeline = _pipeline()
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    index = pd.date_range("2024-01-01", periods=300, freq="min")
    pipeline.fit(pd.DataFrame({"close": close}, index=index))
    return feature_definition_fingerprints(pipeline), dump_pipeline_state(pipeline)


def test_unchanged_features_pass() -> None:
    definitions, state = _trained()
    assert feature_definition_mismatches(definitions, state, _pipeline()) == []


def test_changed_formula_is_reported() -> None:
    """#1974: a lag changed under the same name restores foreign statistics."""
    definitions, state = _trained()
    lag5 = _pipeline({"params": {"column": "close", "lag": 5}})
    problems = feature_definition_mismatches(definitions, state, lag5)
    assert problems == ["feature definitions changed since training: ['feature_lag1']"]


def test_dropped_normalization_is_reported_without_fingerprints() -> None:
    """Legacy checkpoints still catch a feature that lost its scaler."""
    _, state = _trained()
    raw = _pipeline({"normalize": False})
    problems = feature_definition_mismatches(None, state, raw)
    assert problems == ["features normalized in training but not now: ['feature_lag1']"]


def test_evaluate_input_path_refuses_edited_feature_file(tmp_path) -> None:
    """The --input / --per-symbol guard reads the checkpoint and feature file."""
    from types import SimpleNamespace

    import pytest
    import torch

    from cli.commands.evaluate_command import (
        _check_feature_definitions_match_checkpoint,
    )
    from logger import get_logger

    definitions, state = _trained()
    ckpt = tmp_path / "ckpt.pt"
    torch.save(
        {"feature_definitions": definitions, "feature_pipeline_state": state}, ckpt
    )
    feature_file = tmp_path / "features.yaml"
    feature_file.write_text(
        "features:\n"
        "  - {name: lag1, feature_type: return_lag, normalize: true,"
        " params: {column: close, lag: 5}}\n"
        "  - {name: lag2, feature_type: return_lag,"
        " params: {column: close, lag: 2}}\n"
        "  - {name: trend, feature_type: trend, normalize: false}\n"
    )
    config = SimpleNamespace(
        data=SimpleNamespace(feature_groups=None, feature_config=str(feature_file))
    )
    with pytest.raises(ValueError, match="feature_lag1"):
        _check_feature_definitions_match_checkpoint(config, ckpt, get_logger("t"))


def test_unobserved_feature_changes_are_ignored() -> None:
    """#1973: a feature the policy never observes does not refuse a checkpoint."""
    from trading_rl.data.loading import feature_pipeline_state_mismatches

    definitions, state = _trained()
    observed = ["feature_lag1", "feature_trend"]
    lag2_raw = {k: v for k, v in state.items() if k != "feature_lag2"}
    assert feature_pipeline_state_mismatches(state, lag2_raw, observed=observed) == []
    assert feature_pipeline_state_mismatches(state, lag2_raw) != []

    pipeline = FeaturePipeline(
        [
            *_pipeline().feature_configs[:1],
            FeatureConfig(
                name="lag2",
                feature_type="return_lag",
                normalize=False,
                params={"column": "close", "lag": 3},
            ),
            *_pipeline().feature_configs[2:],
        ]
    )
    assert feature_definition_mismatches(definitions, state, pipeline, observed) == []
    assert feature_definition_mismatches(definitions, state, pipeline) != []
    # An observed feature is still compared.
    edited = _pipeline({"params": {"column": "close", "lag": 5}})
    assert feature_definition_mismatches(definitions, state, edited, observed) != []


def test_policy_observed_columns_prefers_the_checkpoint() -> None:
    from types import SimpleNamespace

    from trading_rl.trainers.checkpointing import policy_observed_columns

    env = SimpleNamespace(backend="tradingenv", feature_columns=["feature_b"])
    assert policy_observed_columns({"feature_columns": ["feature_a"]}, env) == [
        "feature_a"
    ]
    assert policy_observed_columns({}, env) == ["feature_b"]
    assert policy_observed_columns({}, SimpleNamespace(feature_columns=None)) is None
