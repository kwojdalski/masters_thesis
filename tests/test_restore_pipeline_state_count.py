"""Restoring saved feature scaler state (#973)."""

from trading_rl.data.loading import build_feature_pipeline_with_state
from trading_rl.features import create_default_pipeline


def test_state_for_other_features_is_not_reported_as_restored() -> None:
    result = build_feature_pipeline_with_state(
        create_default_pipeline(),
        feature_pipeline_state={"feature_other": {"mean": 0.0, "scale": 1.0}},
    )

    assert not result.restored
    assert result.state_size == 0
