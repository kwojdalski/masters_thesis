"""DataValidator split checks that must fail before any env is built."""

from __future__ import annotations

import pandas as pd
import pytest

from trading_rl.data.validation import DataValidator


def _frame(start: str, rows: int) -> pd.DataFrame:
    index = pd.date_range(start, periods=rows, freq="1h")
    return pd.DataFrame({"close": [100.0 + i for i in range(rows)]}, index=index)


@pytest.mark.parametrize("short", ["train", "val", "test"])
def test_one_row_split_is_rejected(short: str) -> None:
    # #1857: a one-row split passed, then the env failed on its first step.
    splits = {
        "train": _frame("2024-01-01", 5),
        "val": _frame("2024-01-02", 5),
        "test": _frame("2024-01-03", 5),
    }
    splits[short] = splits[short].iloc[:1]
    with pytest.raises(ValueError, match=rf"{short} split has 1 row"):
        DataValidator().check_empty_splits(
            splits["train"], splits["val"], splits["test"]
        )


def test_two_row_splits_pass() -> None:
    DataValidator().check_empty_splits(
        _frame("2024-01-01", 2), _frame("2024-01-02", 2), _frame("2024-01-03", 2)
    )


def test_out_of_order_rows_inside_a_split_are_rejected() -> None:
    # #1858: only split min/max were compared, so swapped rows passed.
    val = _frame("2024-01-02", 5)
    order = [0, 1, 3, 2, 4]
    val = val.iloc[order]
    with pytest.raises(ValueError, match=r"inside the val split: row 3"):
        DataValidator().check_temporal_ordering(
            _frame("2024-01-01", 5), val, _frame("2024-01-03", 5)
        )


def test_pooled_splits_skip_the_within_split_order_check() -> None:
    from types import SimpleNamespace

    from trading_rl.data.validation import splits_pool_symbols

    pooled = pd.concat([_frame("2024-01-01", 3), _frame("2024-01-01", 3)])
    DataValidator().check_temporal_ordering(
        pooled, _frame("2024-01-02", 3), _frame("2024-01-03", 3), within_split=False
    )
    config = SimpleNamespace(
        data=SimpleNamespace(
            data_paths=["a.parquet", "b.parquet"], memmap_dir=None, val_data_paths=None
        )
    )
    assert splits_pool_symbols(config)


@pytest.mark.parametrize("bad", [0.0, -5.0])
def test_non_positive_price_is_rejected(bad: float) -> None:
    # #1862: zero/negative prices passed and failed only after preparation.
    val = _frame("2024-01-02", 5)
    val.iloc[2, 0] = bad
    with pytest.raises(ValueError, match=r"val data has 1 non-positive value"):
        DataValidator().check_positive_prices(
            _frame("2024-01-01", 5), val, _frame("2024-01-03", 5)
        )


def test_bid_ask_columns_are_price_columns_when_filling_at_them() -> None:
    from types import SimpleNamespace

    from trading_rl.data.validation import price_columns

    env = SimpleNamespace(
        price_column=None,
        execution_price="bid_ask",
        bid_column="bid_px_00",
        ask_column="ask_px_00",
    )
    assert price_columns(SimpleNamespace(env=env)) == [
        "close",
        "bid_px_00",
        "ask_px_00",
    ]


@pytest.mark.parametrize("value", [0.0, 0.3, 123.456, 0.01 / 185.37 * 1e4])
def test_constant_feature_is_zero_variance_whatever_its_value(value: float) -> None:
    # #1884: a constant 0.3 has std ~1e-16 from round-off and passed `std == 0`.
    splits = [
        _frame(start, 1000) for start in ("2024-01-01", "2024-03-01", "2024-05-01")
    ]
    for split in splits:
        split["feature_spread_bps"] = value
    with pytest.raises(ValueError, match="train data has zero-variance"):
        DataValidator().check_zero_variance_features(*splits)


def test_varying_feature_is_not_zero_variance() -> None:
    splits = [
        _frame(start, 1000) for start in ("2024-01-01", "2024-03-01", "2024-05-01")
    ]
    for split in splits:
        split["feature_x"] = [1e6 + 1e-3 * i for i in range(len(split))]
    DataValidator().check_zero_variance_features(*splits)


def _quoted(start: str, rows: int, half_spread: float) -> pd.DataFrame:
    df = _frame(start, rows)
    df["bid_px_00"] = df["close"] - half_spread
    df["ask_px_00"] = df["close"] + half_spread
    return df


@pytest.mark.parametrize("half_spread", [-0.01, -1e-6])
def test_crossed_quotes_are_rejected(half_spread: float) -> None:
    # #1888: bid >= ask turned the bid_ask spread cost into a free gain.
    good = _quoted("2024-01-01", 5, 0.01)
    bad = _quoted("2024-01-02", 5, 0.01)
    bad.iloc[2, bad.columns.get_loc("bid_px_00")] = bad["close"].iloc[2] - half_spread
    bad.iloc[2, bad.columns.get_loc("ask_px_00")] = bad["close"].iloc[2] + half_spread
    with pytest.raises(ValueError, match="val data has 1 crossed quote"):
        DataValidator().check_quotes(good, bad, _quoted("2024-01-03", 5, 0.01))


def test_locked_quotes_pass() -> None:
    # A zero spread occurs in real feeds and gives no free fill.
    locked = _quoted("2024-01-02", 5, 0.0)
    DataValidator().check_quotes(
        _quoted("2024-01-01", 5, 0.01), locked, _quoted("2024-01-03", 5, 0.01)
    )


def test_normal_quotes_and_missing_quote_columns_pass() -> None:
    DataValidator().check_quotes(
        _quoted("2024-01-01", 5, 0.01),
        _frame("2024-01-02", 5),
        _quoted("2024-01-03", 5, 0.01),
    )


def test_custom_quote_columns_are_checked() -> None:
    df = _frame("2024-01-01", 3)
    df["b"] = df["close"] + 0.01
    df["a"] = df["close"] - 0.01
    with pytest.raises(ValueError, match="b > a"):
        DataValidator().check_quotes(df, df, df, bid_column="b", ask_column="a")


def _splits(**columns: float) -> dict[str, pd.DataFrame]:
    return {
        name: _frame(start, 5).assign(**columns)
        for name, start in (
            ("train", "2024-01-01"),
            ("val", "2024-01-02"),
            ("test", "2024-01-03"),
        )
    }


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_close_is_required_in_every_split_2030(split: str) -> None:
    splits = _splits()
    DataValidator().check_close_column(*splits.values())
    splits[split] = splits[split].drop(columns="close")
    with pytest.raises(ValueError, match=f"{split} data"):
        DataValidator().check_close_column(*splits.values())


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_selected_features_are_required_in_every_split_2031(split: str) -> None:
    splits = _splits(feature_x=1.0, feature_y=1.0)
    selected = ["feature_y", "feature_position"]  # position is added by the env
    DataValidator().check_feature_columns(*splits.values(), selected)
    splits[split] = splits[split].drop(columns="feature_y")
    with pytest.raises(ValueError, match=rf"{split} data lacks .*\['feature_y'\]"):
        DataValidator().check_feature_columns(*splits.values(), selected)


@pytest.mark.parametrize(
    ("plain", "earlier", "later"),
    [("test", "train", "val"), ("train", "val", "test"), ("val", "train", "test")],
)
def test_a_split_without_dates_does_not_hide_reversed_ones_2121(
    plain: str, earlier: str, later: str
) -> None:
    splits = _splits()
    splits[plain] = splits[plain].reset_index(drop=True)
    DataValidator().check_temporal_ordering(*splits.values())
    splits[earlier], splits[later] = splits[later], splits[earlier]
    with pytest.raises(ValueError, match=f"{earlier} ends at .* {later} starts"):
        DataValidator().check_temporal_ordering(*splits.values())
