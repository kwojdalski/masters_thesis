"""validate_ohlcv rejects NaN, non-positive prices and negative volume (#1023)."""

import pandas as pd
import pytest

from trading_rl.data_fetchers.base import BaseDataSource


class _Source(BaseDataSource):
    def generate_data(self, **kwargs) -> pd.DataFrame:
        return pd.DataFrame()


def _bars(**overrides) -> pd.DataFrame:
    row = {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0}
    return pd.DataFrame([{**row, **overrides}])


@pytest.fixture
def source(tmp_path) -> _Source:
    return _Source(output_dir=str(tmp_path))


def test_clean_bar_is_valid(source: _Source) -> None:
    assert source.validate_ohlcv(_bars())


@pytest.mark.parametrize(
    "overrides",
    [
        {"close": float("nan")},
        {"open": float("nan")},
        {"low": -1.0},
        {"low": 0.0},
        {"volume": -5.0},
        {"volume": float("nan")},
        {"high": float("inf")},
        {"volume": float("inf")},
    ],
)
def test_bad_values_are_invalid(source: _Source, overrides: dict) -> None:
    assert not source.validate_ohlcv(_bars(**overrides))
