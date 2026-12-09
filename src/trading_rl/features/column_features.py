"""Generic pass-through column features."""

from __future__ import annotations

import pandas as pd

from trading_rl.features.base import Feature
from trading_rl.features.lob_common import LOBFeature
from trading_rl.features.registry import register_feature


@register_feature("column_diff")
class ColumnDiffFeature(LOBFeature):
    """First difference of a raw input column: x[t] - x[t-1].

    Captures tick-to-tick velocity for any LOB or price column.

    Params:
        column: Input dataframe column to differentiate (required)
        legacy_formula: diff across session breaks (the overnight gap shows up
            as one huge velocity tick)
    """

    FORMULA_VERSION = 2  # computed per session
    SESSION_LOCAL = True

    def _column_name(self) -> str:
        column = self.config.params.get("column")
        if not column:
            raise ValueError(
                "column_diff feature requires params.column (e.g. column: bid_px_00)"
            )
        return str(column)

    def required_columns(self) -> list[str]:
        return [self._column_name()]

    def compute(self, df: pd.DataFrame) -> pd.Series:
        # Book sizes are unsigned: an integer difference wraps at zero.
        return df[self._column_name()].astype(float).diff().fillna(0)


@register_feature("column_value")
class ColumnValueFeature(Feature):
    """Pass through a raw input column as a feature.

    This is useful when observations must be feature_* columns only, but the
    researcher still wants direct access to raw OHLCV values (optionally
    normalized via the standard feature pipeline fit/transform workflow).

    Params:
        column: Input dataframe column to copy (required)
    """

    def _column_name(self) -> str:
        column = self.config.params.get("column")
        if not column:
            raise ValueError(
                "column_value feature requires params.column (e.g. column: close)"
            )
        return str(column)

    def required_columns(self) -> list[str]:
        return [self._column_name()]

    def compute(self, df: pd.DataFrame) -> pd.Series:
        column = self._column_name()
        return df[column].copy()
