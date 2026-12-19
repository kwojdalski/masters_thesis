"""Restoring saved feature scaler state (#973)."""

import pandas as pd
import pytest

from trading_rl.data.loading import (
    build_feature_pipeline_with_state,
    dump_pipeline_state,
    with_symbol_states,
)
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


def _two_scaler_pipeline(**options):
    from trading_rl.features import FeaturePipeline
    from trading_rl.features.base import FeatureConfig

    return FeaturePipeline(
        [
            FeatureConfig(name=name, feature_type=name, **options)
            for name in ("high", "low")
        ]
    )


@pytest.mark.parametrize(
    ("options", "saved"),
    [
        ({"normalization_method": "global"}, {"mean": 0.0, "scale": 1.0}),
        ({"reset_on_session_break": False}, {"mean": 0.0, "var": 1.0, "count": 5}),
    ],
)
def test_partial_state_is_not_reported_as_restored(options, saved) -> None:
    """#2017: one of two needed scalers is missing."""
    result = build_feature_pipeline_with_state(
        _two_scaler_pipeline(**options), feature_pipeline_state={"feature_high": saved}
    )
    assert not result.restored
    assert not result.pipeline.is_fitted

    full = {"feature_high": saved, "feature_low": saved}
    assert build_feature_pipeline_with_state(
        _two_scaler_pipeline(**options), feature_pipeline_state=full
    ).restored


def test_feature_added_later_does_not_refuse_a_session_reset_pipeline() -> None:
    """#1973: session-reset scalers never read the saved statistics."""
    state = {"feature_high": {"mean": 0.0, "var": 1.0, "count": 5}}
    assert build_feature_pipeline_with_state(
        _two_scaler_pipeline(), feature_pipeline_state=state
    ).restored


def test_count_zero_state_is_not_counted_as_restored() -> None:
    """#2020."""
    empty = {"mean": 0.0, "var": 1.0, "count": 0}
    fitted = {"mean": 0.0, "var": 1.0, "count": 5}
    pipeline = _two_scaler_pipeline(reset_on_session_break=False)
    state = {"feature_high": fitted, "feature_low": empty}
    assert pipeline.load_state(state) == 1
    assert not build_feature_pipeline_with_state(
        _two_scaler_pipeline(reset_on_session_break=False),
        feature_pipeline_state=state,
    ).restored


def test_constant_input_variance_survives_a_round_trip() -> None:
    """#2064: StandardScaler stores scale 1 for variance 0."""
    frame = pd.DataFrame({"high": 2.0, "low": 1.0, "close": 1.0}, index=range(5))
    fitted = _two_scaler_pipeline(normalization_method="global").fit(frame)
    fresh = _two_scaler_pipeline(normalization_method="global")
    assert fresh.load_state(dump_pipeline_state(fitted)) == 2
    assert fresh.features[0].scaler.var_[0] == fitted.features[0].scaler.var_[0] == 0.0

    # A state saved by older code has no variance.
    fresh.load_state({"feature_high": {"mean": 0.0, "scale": 3.0}})
    assert fresh.features[0].scaler.var_[0] == 9.0


def test_symbol_states_survive_a_missing_representative_state() -> None:
    """#2016."""
    other = {"feature_high": {"mean": 1.0, "scale": 1.0}}
    assert with_symbol_states(None, {"AAPL": None, "MSFT": other}) == {
        "__by_symbol__": {"MSFT": other}
    }
    assert with_symbol_states(None, {"AAPL": None}) is None
