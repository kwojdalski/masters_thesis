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


def test_pipeline_without_fitted_statistics_is_ready_without_state() -> None:
    """#1251: rolling or unnormalized features have nothing to restore."""
    from trading_rl.features import FeaturePipeline
    from trading_rl.features.base import FeatureConfig

    for kwargs in ({"normalization_method": "rolling"}, {"normalize": False}):
        pipeline = FeaturePipeline(
            [FeatureConfig(name="bp", feature_type="book_pressure", **kwargs)]
        )
        result = build_feature_pipeline_with_state(
            pipeline, feature_pipeline_state=None
        )
        assert result.restored, kwargs
        assert result.state_size == 0
        assert result.pipeline._is_fitted

    # A pipeline with fitted scalers still needs saved state.
    assert not build_feature_pipeline_with_state(
        create_default_pipeline(), feature_pipeline_state=None
    ).restored
