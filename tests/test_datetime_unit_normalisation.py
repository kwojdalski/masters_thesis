"""Issues #931 and #932: microsecond indexes must be read as nanoseconds."""

from types import SimpleNamespace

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


def test_inter_event_time_exact_ns_gaps():
    # #1314: epoch-scale ns timestamps must not be rounded to 256 ns.
    import numpy as np

    base = pd.Timestamp("2026-03-02 14:30:00").value
    idx = pd.DatetimeIndex([base, base, base + 1000, base + 1100]).as_unit("ns")
    feature = FeatureRegistry.create(
        FeatureConfig(name="t", feature_type="inter_event_time", params={})
    )
    out = feature.compute(pd.DataFrame({"x": [1, 2, 3, 4]}, index=idx))
    assert list(out) == pytest.approx(list(np.log1p([0.0, 0.0, 1000.0, 100.0])))


def test_hft_dedup_keeps_microsecond_dates():
    from loguru import logger

    from trading_rl.data.hft import _deduplicate_hft_index_single

    idx = pd.DatetimeIndex(["2026-03-02 14:30:00"] * 3).as_unit("us")
    out = _deduplicate_hft_index_single(
        pd.DataFrame({"x": [1, 2, 3]}, index=idx), "train", logger
    )
    assert out.index.is_unique
    assert (out.index.year == 2026).all()


def test_hft_index_adjustment_logs_the_duplicates_it_removed() -> None:
    from trading_rl.data.hft import _deduplicate_hft_index_single

    messages: list[tuple] = []
    log = SimpleNamespace(info=lambda *a, **k: messages.append(a))
    index = pd.DatetimeIndex(["2024-01-02 09:30:00"] * 5)

    _deduplicate_hft_index_single(pd.DataFrame({"x": range(5)}, index=index), "t", log)

    assert messages[-1][2] == 4  # four of five timestamps repeat an earlier one


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    ("index", "message"),
    [
        (pd.RangeIndex(2), "DatetimeIndex"),  # 2114
        (pd.DatetimeIndex(["2024-01-01", None]), "missing timestamps"),  # 2068
    ],
)
def test_inter_event_time_rejects_indexes_without_times(index, message, legacy):
    feature = FeatureRegistry.create(
        FeatureConfig(
            name="t", feature_type="inter_event_time", params={"legacy_formula": legacy}
        )
    )
    with pytest.raises(ValueError, match=message):
        feature.compute(pd.DataFrame(index=index))
