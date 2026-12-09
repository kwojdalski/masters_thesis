"""Issues #931 and #932: microsecond indexes must be read as nanoseconds."""

import pandas as pd
import pytest

from trading_rl.features.base import FeatureConfig
from trading_rl.features.registry import FeatureRegistry


def _index(unit: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(["2026-03-02 14:30:00", "2026-03-02 14:30:00.001"]).as_unit(
        unit
    )


def test_inter_event_time_is_unit_independent():
    feature = FeatureRegistry.create(
        FeatureConfig(name="t", feature_type="inter_event_time", params={})
    )
    us = feature.compute(pd.DataFrame({"x": [1, 2]}, index=_index("us")))
    ns = feature.compute(pd.DataFrame({"x": [1, 2]}, index=_index("ns")))
    assert list(us) == pytest.approx(list(ns))


def test_hft_dedup_keeps_microsecond_dates():
    from loguru import logger

    from trading_rl.data.hft import _deduplicate_hft_index_single

    idx = pd.DatetimeIndex(["2026-03-02 14:30:00"] * 3).as_unit("us")
    out = _deduplicate_hft_index_single(
        pd.DataFrame({"x": [1, 2, 3]}, index=idx), "train", logger
    )
    assert out.index.is_unique
    assert (out.index.year == 2026).all()
