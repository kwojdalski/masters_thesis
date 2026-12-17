"""Issue #1783: a session break threshold <= 0 must be rejected."""

import numpy as np
import pandas as pd
import pytest

from trading_rl.features.base import FeatureConfig
from trading_rl.features.pipeline import FeaturePipeline


@pytest.mark.parametrize("hours", [0, 0.0, -1.0, "-2"])
def test_feature_config_rejects_non_positive_threshold(hours):
    with pytest.raises(ValueError, match="session_break_threshold_hours"):
        FeatureConfig(name="r", feature_type="ofi", session_break_threshold_hours=hours)


def test_feature_config_coerces_threshold_to_float():
    cfg = FeatureConfig(name="r", feature_type="ofi", session_break_threshold_hours="2")
    assert cfg.session_break_threshold_hours == 2.0


@pytest.mark.parametrize("hours", [0, -1.0])
def test_params_override_rejects_non_positive_threshold(hours):
    idx = pd.date_range("2026-01-02 09:30", periods=20, freq="s")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "bid_px_00": 100.0 - rng.random(20) * 0.01,
            "ask_px_00": 100.01 + rng.random(20) * 0.01,
            "bid_sz_00": rng.integers(1, 100, 20).astype(float),
            "ask_sz_00": rng.integers(1, 100, 20).astype(float),
        },
        index=idx,
    )
    pipeline = FeaturePipeline(
        [
            FeatureConfig(
                name="r",
                feature_type="ofi_rolling",
                params={"session_break_threshold_hours": hours},
                normalize=False,
            )
        ]
    )
    with pytest.raises(ValueError, match="session_break_threshold_hours"):
        pipeline.fit_transform(df)
