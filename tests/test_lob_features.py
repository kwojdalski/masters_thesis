"""Unit tests for LOB feature compute() logic."""

import numpy as np
import pandas as pd
import pytest

from trading_rl.features.base import FeatureConfig
from trading_rl.features.registry import FeatureRegistry

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def lob_df():
    """Minimal LOB snapshot DataFrame with 5 levels + trade tape columns."""
    n = 20
    np.random.seed(42)
    data = {}
    for i in range(5):
        data[f"bid_px_{i:02d}"] = 100.0 - i * 0.1 + np.random.randn(n) * 0.01
        data[f"bid_sz_{i:02d}"] = np.random.uniform(50, 200, n)
        data[f"ask_px_{i:02d}"] = 100.1 + i * 0.1 + np.random.randn(n) * 0.01
        data[f"ask_sz_{i:02d}"] = np.random.uniform(50, 200, n)
    data["bid_ct_00"] = np.random.randint(1, 20, n)
    data["ask_ct_00"] = np.random.randint(1, 20, n)
    data["action"] = np.random.choice(["A", "C", "T"], n, p=[0.5, 0.3, 0.2])
    data["side"] = np.random.choice(["B", "A"], n)
    data["size"] = np.random.uniform(1, 500, n)
    idx = pd.date_range("2024-01-01", periods=n, freq="100ms")
    return pd.DataFrame(data, index=idx)


def _make_config(feature_type: str, **params) -> FeatureConfig:
    return FeatureConfig(
        name=f"test_{feature_type}",
        feature_type=feature_type,
        domain="hft",
        params=params if params else None,
    )


def _compute(feature_type: str, df: pd.DataFrame, **params) -> pd.Series:
    config = _make_config(feature_type, **params)
    feat = FeatureRegistry.create(config)
    return feat.compute(df)


# ---------------------------------------------------------------------------
# Baseline features
# ---------------------------------------------------------------------------


class TestBookPressure:
    def test_range(self, lob_df):
        result = _compute("book_pressure", lob_df, level=0)
        assert result.notna().all()
        assert (result >= -1).all() and (result <= 1).all()

    def test_zero_imbalance(self):
        df = pd.DataFrame({"bid_sz_00": [100.0], "ask_sz_00": [100.0]})
        result = _compute("book_pressure", df, level=0)
        assert result.iloc[0] == pytest.approx(0.0)

    def test_full_bid_imbalance(self):
        df = pd.DataFrame({"bid_sz_00": [100.0], "ask_sz_00": [0.0]})
        result = _compute("book_pressure", df, level=0)
        assert result.iloc[0] == pytest.approx(1.0)

    def test_level_param(self, lob_df):
        l0 = _compute("book_pressure", lob_df, level=0)
        l2 = _compute("book_pressure", lob_df, level=2)
        # Different levels should generally give different values
        assert not (l0 == l2).all()


class TestSpreadBps:
    def test_positive(self, lob_df):
        result = _compute("spread_bps", lob_df)
        assert (result > 0).all()

    def test_known_spread(self):
        df = pd.DataFrame({"bid_px_00": [100.0], "ask_px_00": [100.1]})
        result = _compute("spread_bps", df)
        # Spread = (100.1 - 100.0) / 100.05 * 10000 = 9.995 bps
        assert result.iloc[0] == pytest.approx(9.995, rel=1e-3)


class TestMicroprice:
    def test_equals_mid_when_balanced(self):
        df = pd.DataFrame(
            {
                "bid_px_00": [100.0],
                "ask_px_00": [100.2],
                "bid_sz_00": [100.0],
                "ask_sz_00": [100.0],
            }
        )
        result = _compute("microprice", df)
        assert result.iloc[0] == pytest.approx(100.1)

    def test_shifts_toward_thin_side(self):
        df = pd.DataFrame(
            {
                "bid_px_00": [100.0],
                "ask_px_00": [100.2],
                "bid_sz_00": [200.0],
                "ask_sz_00": [50.0],
            }
        )
        result = _compute("microprice", df)
        mid = 100.1
        # Microprice should be pulled toward ask side (thin side)
        assert result.iloc[0] > mid

    def test_fallback_to_mid_when_zero_volume(self):
        df = pd.DataFrame(
            {
                "bid_px_00": [100.0],
                "ask_px_00": [100.2],
                "bid_sz_00": [0.0],
                "ask_sz_00": [0.0],
            }
        )
        result = _compute("microprice", df)
        assert result.iloc[0] == pytest.approx(100.1)


class TestMicropriceDivergence:
    def test_zero_when_balanced(self):
        df = pd.DataFrame(
            {
                "bid_px_00": [100.0],
                "ask_px_00": [100.2],
                "bid_sz_00": [100.0],
                "ask_sz_00": [100.0],
            }
        )
        result = _compute("microprice_divergence", df)
        assert result.iloc[0] == pytest.approx(0.0, abs=1e-10)

    def test_positive_when_ask_side_thin(self):
        # microprice = (ask_sz*bid_px + bid_sz*ask_px) / (bid_sz + ask_sz)
        #            = (50*100 + 200*100.2) / 250 = 100.16; mid = 100.1.
        df = pd.DataFrame(
            {
                "bid_px_00": [100.0],
                "ask_px_00": [100.2],
                "bid_sz_00": [200.0],
                "ask_sz_00": [50.0],
            }
        )
        result = _compute("microprice_divergence", df)
        assert result.iloc[0] == pytest.approx(0.06)


class TestOrderBookImbalance:
    def test_range(self, lob_df):
        result = _compute("order_book_imbalance", lob_df, levels=3)
        assert result.notna().all()
        assert (result >= -1).all() and (result <= 1).all()

    def test_bid_heavy_book_is_positive(self):
        # (bid - ask) / (bid + ask) = (300 - 100) / 400 = 0.5
        df = pd.DataFrame(
            {
                "bid_sz_00": [300.0],
                "bid_sz_01": [0.0],
                "bid_sz_02": [0.0],
                "ask_sz_00": [100.0],
                "ask_sz_01": [0.0],
                "ask_sz_02": [0.0],
            }
        )
        result = _compute("order_book_imbalance", df, levels=3)
        assert result.iloc[0] == pytest.approx(0.5)


class TestDepthRatio:
    def test_positive(self, lob_df):
        result = _compute("depth_ratio", lob_df, levels_deep=4)
        assert (result > 0).all()


class TestVWMPSkew:
    def test_range(self, lob_df):
        result = _compute("vwmp_skew", lob_df, levels=3)
        assert result.notna().all()


class TestBidAskSlope:
    def test_bid_slope_positive(self, lob_df):
        result = _compute("bid_ask_slope", lob_df, side="bid", levels=5)
        # Price decreases down the book, so bid slope numerator > 0
        # Denominator (volume) > 0, so result should be positive
        assert (result > 0).all() or result.isna().any()

    def test_ask_slope_positive(self, lob_df):
        result = _compute("bid_ask_slope", lob_df, side="ask", levels=5)
        assert result.notna().all()
        # Ask prices rise down the book, so the ask slope must be positive.
        assert (result > 0).all()

    def test_ask_slope_exact_value(self):
        # (ask_px_04 - ask_px_00) / total ask size = (100.5 - 100.1) / 500
        df = pd.DataFrame(
            {
                "ask_px_00": [100.1],
                "ask_px_01": [100.2],
                "ask_px_02": [100.3],
                "ask_px_03": [100.4],
                "ask_px_04": [100.5],
                **{f"ask_sz_{i:02d}": [100.0] for i in range(5)},
            }
        )
        result = _compute("bid_ask_slope", df, side="ask", levels=5)
        assert result.iloc[0] == pytest.approx(0.4 / 500.0)


# ---------------------------------------------------------------------------
# Alpha-oriented features
# ---------------------------------------------------------------------------


class TestOFI:
    def test_first_row_zero(self, lob_df):
        result = _compute("ofi", lob_df)
        assert result.iloc[0] == 0.0

    def test_not_all_zero(self, lob_df):
        result = _compute("ofi", lob_df)
        assert not (result == 0).all()


def _ofi_frame(bid_px, bid_sz, ask_px, ask_sz):
    return pd.DataFrame(
        {
            "bid_px_00": bid_px,
            "bid_sz_00": bid_sz,
            "ask_px_00": ask_px,
            "ask_sz_00": ask_sz,
        }
    )


class TestOFIFormula:
    """Cont et al. (2014) best-level events, derived by hand."""

    def test_bid_improvement_then_retreat(self):
        # Ask fixed at 101 with unchanged size 30 -> ask event 0.
        # Row1 bid 100 -> 100.5: +bid_sz[1] = +40.
        # Row2 bid 100.5 -> 100: -prev_bid_sz = -40.
        df = _ofi_frame(
            [100.0, 100.5, 100.0], [50.0, 40.0, 70.0], [101.0] * 3, [30.0] * 3
        )
        result = _compute("ofi", df)
        np.testing.assert_allclose(result.to_numpy(), [0.0, 40.0, -40.0])

    def test_ask_improvement_and_retreat(self):
        # Bid fixed with unchanged size. Row1 ask 101 -> 100.8: ask event
        # +ask_sz[1] = 25, ofi = -25. Row2 ask 100.8 -> 101: ask event
        # -prev_ask_sz = -25, ofi = +25.
        df = _ofi_frame(
            [100.0] * 3, [50.0] * 3, [101.0, 100.8, 101.0], [30.0, 25.0, 60.0]
        )
        result = _compute("ofi", df)
        np.testing.assert_allclose(result.to_numpy(), [0.0, -25.0, 25.0])

    def test_same_price_size_change(self):
        # Bid size +10 at an unchanged price is buy pressure (+10); ask size
        # +4 at an unchanged price is sell pressure (-4).
        df = _ofi_frame([100.0] * 2, [50.0, 60.0], [101.0] * 2, [30.0, 34.0])
        result = _compute("ofi", df)
        np.testing.assert_allclose(result.to_numpy(), [0.0, 6.0])

    def test_rolling_is_sum_not_mean(self):
        df = _ofi_frame(
            [100.0, 100.5, 100.0, 100.0],
            [50.0, 40.0, 70.0, 75.0],
            [101.0] * 4,
            [30.0] * 4,
        )
        # ofi = [0, 40, -40, +5]; window 2 sums: [0, 40, 0, -35].
        result = _compute("ofi_rolling", df, window=2)
        np.testing.assert_allclose(result.to_numpy(), [0.0, 40.0, 0.0, -35.0])
        ofi = _compute("ofi", df)
        np.testing.assert_allclose(
            result.to_numpy(), ofi.rolling(2, min_periods=1).sum().to_numpy()
        )


class TestRollingOFI:
    def test_first_row_zero(self, lob_df):
        result = _compute("ofi_rolling", lob_df, window=10)
        assert result.iloc[0] == 0.0

    def test_window_param(self, lob_df):
        r10 = _compute("ofi_rolling", lob_df, window=10)
        r50 = _compute("ofi_rolling", lob_df, window=50)
        # Different windows should give different results
        assert not (r10 == r50).all()


class TestQueueDepletion:
    def test_range(self, lob_df):
        for side in ["bid", "ask"]:
            result = _compute("queue_depletion", lob_df, side=side)
            assert (result >= 0).all() and (result <= 1).all()

    def test_first_row_zero(self, lob_df):
        result = _compute("queue_depletion", lob_df, side="bid")
        assert result.iloc[0] == 0.0

    @pytest.mark.parametrize("side", ["asks", "b", "buy"])
    def test_unknown_side_rejected(self, lob_df, side):
        # #1720: a typo used to read bid columns with the ask price rule.
        feat = FeatureRegistry.create(_make_config("queue_depletion", side=side))
        with pytest.raises(ValueError, match="side='bid' or 'ask'"):
            feat.required_columns()
        with pytest.raises(ValueError, match="side='bid' or 'ask'"):
            feat.compute(lob_df)


class TestMidPriceFutureVelocity:
    def test_uses_next_mid_price_difference_shifted_back(self):
        mid = np.array([100.0, 101.0, 99.0, 102.0])
        df = pd.DataFrame(
            {
                "bid_px_00": mid - 0.05,
                "ask_px_00": mid + 0.05,
            }
        )

        result = _compute("mid_price_future_velocity", df)

        np.testing.assert_allclose(result.to_numpy(), [1.0, -2.0, 3.0, 0.0])


class TestMidPriceAcceleration:
    def test_first_two_rows_zero(self, lob_df):
        result = _compute("mid_price_acceleration", lob_df)
        assert result.iloc[0] == 0.0
        assert result.iloc[1] == 0.0


class TestInterEventTime:
    def test_first_row_zero(self, lob_df):
        result = _compute("inter_event_time", lob_df)
        assert result.iloc[0] == 0.0

    def test_positive(self, lob_df):
        result = _compute("inter_event_time", lob_df)
        assert (result.iloc[1:] > 0).all()


class TestSpreadRatio:
    def test_positive(self, lob_df):
        result = _compute("spread_ratio", lob_df, window=10)
        assert (result > 0).all()


class TestBookConvexity:
    def test_bid_ask_symmetric(self, lob_df):
        bid_conv = _compute("book_convexity", lob_df, side="bid")
        ask_conv = _compute("book_convexity", lob_df, side="ask")
        assert bid_conv.notna().all()
        assert ask_conv.notna().all()


class TestOrderCountImbalance:
    def test_range(self, lob_df):
        result = _compute("order_count_imbalance", lob_df, level=0)
        assert (result >= -1).all() and (result <= 1).all()

    def test_more_bid_orders_is_positive(self):
        # (bid_ct - ask_ct) / (bid_ct + ask_ct) = (3 - 1) / 4 = 0.5
        df = pd.DataFrame({"bid_ct_00": [3], "ask_ct_00": [1]})
        result = _compute("order_count_imbalance", df, level=0)
        assert result.iloc[0] == pytest.approx(0.5)


class TestSignedTradeFlow:
    def test_buy_aggressor_positive(self):
        # Buy-aggressor ("B") trade of 100 adds +100; sell-aggressor ("A")
        # trade of 40 subtracts 40; non-trade rows contribute nothing.
        df = pd.DataFrame(
            {
                "action": ["T", "T", "A"],
                "side": ["B", "A", "B"],
                "size": [100.0, 40.0, 999.0],
            }
        )
        result = _compute("signed_trade_flow", df, window=3)
        np.testing.assert_allclose(result.to_numpy(), [100.0, 60.0, 60.0])

    def test_range(self, lob_df):
        result = _compute("signed_trade_flow", lob_df, window=50)
        assert result.notna().all()


class TestOddLotTradeRatio:
    def test_range(self, lob_df):
        result = _compute("odd_lot_trade_ratio", lob_df, window=100)
        assert (result >= 0).all() and (result <= 1).all()


class TestOddLotImbalance:
    def test_range(self, lob_df):
        result = _compute("odd_lot_imbalance", lob_df, window=100)
        assert (result >= -1).all() and (result <= 1).all()


# ---------------------------------------------------------------------------
# Price VAMP
# ---------------------------------------------------------------------------


class TestPriceVamp:
    def test_filled_row_ignores_missing_deeper_quotes(self):
        df = pd.DataFrame(
            {
                "bid_px_00": [100.0, 100.0],
                "bid_sz_00": [10.0, 1.0],
                "ask_px_00": [102.0, 102.0],
                "ask_sz_00": [10.0, 1.0],
                "bid_px_01": [np.nan, 99.0],
                "bid_sz_01": [0.0, 10.0],
                "ask_px_01": [np.nan, 104.0],
                "ask_sz_01": [0.0, 10.0],
            }
        )
        vamp = _compute("price_vamp", df, notional=500, levels=2)

        assert vamp.iloc[0] == pytest.approx(101.0)
        assert vamp.iloc[1] == pytest.approx(
            (500 / (1 + 400 / 99) + 500 / (1 + 398 / 104)) / 2
        )
        legacy = _compute("price_vamp", df, notional=500, levels=2, legacy_formula=True)
        assert pd.isna(legacy.iloc[0])

    def test_close_to_mid_with_small_notional(self, lob_df):
        """Small notional should produce VAMP close to simple mid-price."""
        vamp = _compute("price_vamp", lob_df, notional=1.0, levels=5)
        mid = (lob_df["bid_px_00"] + lob_df["ask_px_00"]) / 2.0
        # With $1 notional, only the best level is touched
        np.testing.assert_allclose(vamp.values, mid.values, atol=0.02)

    def test_shifts_with_large_notional(self, lob_df):
        """Larger notional should diverge from mid-price."""
        vamp_1k = _compute("price_vamp", lob_df, notional=1000, levels=5)
        vamp_50k = _compute("price_vamp", lob_df, notional=50000, levels=5)
        # They should differ (notional walks deeper into book)
        assert not np.allclose(vamp_1k.values, vamp_50k.values)

    def test_symmetric_book_equals_mid(self):
        """With perfectly symmetric book, VAMP equals mid-price."""
        n = 5
        data = {}
        for i in range(n):
            data[f"bid_px_{i:02d}"] = [100.0 - i * 0.1] * 3
            data[f"bid_sz_{i:02d}"] = [100.0] * 3
            data[f"ask_px_{i:02d}"] = [100.1 + i * 0.1] * 3
            data[f"ask_sz_{i:02d}"] = [100.0] * 3
        df = pd.DataFrame(data)
        vamp = _compute("price_vamp", df, notional=1000, levels=n)
        mid = (df["bid_px_00"] + df["ask_px_00"]) / 2.0
        np.testing.assert_allclose(vamp.values, mid.values, atol=0.01)

    def test_bid_notional_drives_bid_side_walk(self):
        """bid_notional must size the walk on the bid side (and ask_notional
        the ask side) — not the other way around."""
        n = 3
        data = {}
        for i in range(n):
            data[f"bid_px_{i:02d}"] = [100.0 - i * 1.0]
            data[f"bid_sz_{i:02d}"] = [1.0]
            data[f"ask_px_{i:02d}"] = [100.2 + i * 1.0]
            data[f"ask_sz_{i:02d}"] = [1.0]
        df = pd.DataFrame(data)

        # Large bid_notional forces a deep walk into the (steeply falling)
        # bid book, which should pull VAMP down relative to the case where
        # the large notional instead walks the ask side.
        vamp_deep_bid = _compute(
            "price_vamp", df, bid_notional=250, ask_notional=50, levels=n
        )
        vamp_deep_ask = _compute(
            "price_vamp", df, bid_notional=50, ask_notional=250, levels=n
        )

        assert vamp_deep_bid.iloc[0] < vamp_deep_ask.iloc[0]


# ---------------------------------------------------------------------------
# Cancel-to-Trade Ratio
# ---------------------------------------------------------------------------


class TestCancelToTradeRatio:
    def test_range(self, lob_df):
        result = _compute("cancel_to_trade_ratio", lob_df, window=20)
        assert (result >= 0).all()

    def test_all_trades_gives_zero(self):
        df = pd.DataFrame({"action": ["T"] * 10})
        result = _compute("cancel_to_trade_ratio", df, window=10)
        # No cancels -> ratio = 0
        assert (result == 0).all()

    def test_all_cancels_reads_as_the_cancel_count(self):
        df = pd.DataFrame({"action": ["C"] * 10})
        result = _compute("cancel_to_trade_ratio", df, window=10)
        # No trades: the ratio with one trade, not the no-cancel value 0 (#924)
        assert list(result) == list(range(1, 11))

    def test_all_cancels_legacy_formula_gives_zero(self):
        df = pd.DataFrame({"action": ["C"] * 10})
        result = _compute("cancel_to_trade_ratio", df, window=10, legacy_formula=True)
        assert (result == 0).all()

    def test_mixed(self):
        df = pd.DataFrame({"action": ["C", "T", "C", "T", "C"]})
        result = _compute("cancel_to_trade_ratio", df, window=5)
        # 3 cancels / 2 trades = 1.5
        assert result.iloc[-1] == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# Multi-level OFI
# ---------------------------------------------------------------------------


class TestMultiLevelOFI:
    def test_first_row_zero(self, lob_df):
        result = _compute("ofi_multilevel", lob_df, levels=3)
        assert result.iloc[0] == 0.0

    def test_not_all_zero(self, lob_df):
        result = _compute("ofi_multilevel", lob_df, levels=3)
        assert not (result == 0).all()

    def test_levels_param(self, lob_df):
        r3 = _compute("ofi_multilevel", lob_df, levels=3)
        r5 = _compute("ofi_multilevel", lob_df, levels=5)
        # More levels should change the result
        assert not (r3 == r5).all()

    def test_known_values_bid_improvement(self):
        """When bid improves at level 0, bid_event should = bid_sz_00."""
        df = pd.DataFrame(
            {
                "bid_px_00": [100.0, 100.1],  # bid price goes up
                "ask_px_00": [100.2, 100.2],
                "bid_sz_00": [50.0, 80.0],  # new volume at new price
                "ask_sz_00": [60.0, 60.0],
            }
        )
        result = _compute("ofi_multilevel", df, levels=1)
        # Bid event = bid_sz_00[t] = 80 (price improved)
        # Ask event = ask_sz_00[t] - ask_sz_00[t-1] = 0 (price unchanged)
        # OFI = 80 - 0 = 80
        assert result.iloc[1] == pytest.approx(80.0)

    def test_known_values_bid_deterioration(self):
        """When bid drops at level 0, bid_event should = -bid_sz_00[t-1]."""
        df = pd.DataFrame(
            {
                "bid_px_00": [100.1, 100.0],  # bid price drops
                "ask_px_00": [100.2, 100.2],
                "bid_sz_00": [50.0, 30.0],
                "ask_sz_00": [60.0, 60.0],
            }
        )
        result = _compute("ofi_multilevel", df, levels=1)
        # Bid event = -bid_sz_00[t-1] = -50 (price deteriorated)
        # Ask event = 0 (price unchanged)
        # OFI = -50 - 0 = -50
        assert result.iloc[1] == pytest.approx(-50.0)


# ---------------------------------------------------------------------------
# VPIN
# ---------------------------------------------------------------------------


class TestVPIN:
    def test_range(self, lob_df):
        result = _compute("vpin", lob_df, window=10)
        assert (result >= 0).all() and (result <= 1).all()

    def test_all_buy_trades(self):
        """With all buyer-initiated trades, VPIN should be 1."""
        df = pd.DataFrame(
            {
                "action": ["T"] * 5,
                "side": ["B"] * 5,
                "size": [100.0] * 5,
            }
        )
        result = _compute("vpin", df, window=5)
        assert result.iloc[-1] == pytest.approx(1.0)

    def test_balanced_trades(self):
        """With equal buy/sell volume, VPIN should be 0."""
        df = pd.DataFrame(
            {
                "action": ["T", "T", "T", "T"],
                "side": ["B", "A", "B", "A"],
                "size": [100.0, 100.0, 100.0, 100.0],
            }
        )
        result = _compute("vpin", df, window=4)
        assert result.iloc[-1] == pytest.approx(0.0)

    def test_non_trade_rows_excluded(self):
        """Non-trade rows should not affect VPIN."""
        df = pd.DataFrame(
            {
                "action": ["A", "A", "T", "T"],
                "side": ["B", "A", "B", "A"],
                "size": [999.0, 999.0, 100.0, 100.0],
            }
        )
        result = _compute("vpin", df, window=4)
        # Only 2 trades: 100 buy, 100 sell -> VPIN = 0
        assert result.iloc[-1] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Trade Arrival Rate
# ---------------------------------------------------------------------------


class TestTradeArrivalRate:
    def test_count(self):
        df = pd.DataFrame({"action": ["A", "T", "C", "T", "T"]})
        result = _compute("trade_arrival_rate", df, window=5)
        assert result.iloc[-1] == pytest.approx(3.0)

    def test_no_trades(self):
        df = pd.DataFrame({"action": ["A", "C", "A", "C", "A"]})
        result = _compute("trade_arrival_rate", df, window=5)
        assert result.iloc[-1] == pytest.approx(0.0)

    def test_range(self, lob_df):
        result = _compute("trade_arrival_rate", lob_df, window=100)
        assert (result >= 0).all()


# ---------------------------------------------------------------------------
# Large Trade Ratio
# ---------------------------------------------------------------------------


class TestLargeTradeRatio:
    def test_all_large_trades(self):
        df = pd.DataFrame(
            {
                "action": ["T", "T", "T"],
                "size": [600.0, 700.0, 800.0],
            }
        )
        result = _compute("large_trade_ratio", df, window=3, threshold=500)
        assert result.iloc[-1] == pytest.approx(1.0)

    def test_no_large_trades(self):
        df = pd.DataFrame(
            {
                "action": ["T", "T", "T"],
                "size": [10.0, 20.0, 30.0],
            }
        )
        result = _compute("large_trade_ratio", df, window=3, threshold=500)
        assert result.iloc[-1] == pytest.approx(0.0)

    def test_mixed(self):
        df = pd.DataFrame(
            {
                "action": ["T", "T", "T", "T"],
                "size": [10.0, 600.0, 20.0, 700.0],
            }
        )
        result = _compute("large_trade_ratio", df, window=4, threshold=500)
        assert result.iloc[-1] == pytest.approx(0.5)

    def test_non_trades_excluded(self):
        df = pd.DataFrame(
            {
                "action": ["A", "T", "A", "T"],
                "size": [600.0, 10.0, 600.0, 600.0],
            }
        )
        result = _compute("large_trade_ratio", df, window=4, threshold=500)
        # Only 2 trades: size 10 (small) and 600 (large) -> 1/2 = 0.5
        assert result.iloc[-1] == pytest.approx(0.5)

    def test_range(self, lob_df):
        result = _compute("large_trade_ratio", lob_df, window=50, threshold=500)
        assert (result >= 0).all() and (result <= 1).all()


# ---------------------------------------------------------------------------
# OFI Autocorrelation
# ---------------------------------------------------------------------------


class TestOFIAutocorrelation:
    def test_range(self, lob_df):
        result = _compute("ofi_autocorrelation", lob_df, window=10)
        assert (result >= -1).all() and (result <= 1).all()

    def test_first_values_zero(self, lob_df):
        """Early values should be 0 (not enough data for autocorrelation)."""
        result = _compute("ofi_autocorrelation", lob_df, window=10)
        assert result.iloc[0] == 0.0

    def test_known_autocorrelation(self):
        """With constant OFI, autocorrelation should be ~0 (no variance)."""
        df = pd.DataFrame(
            {
                "bid_px_00": [100.0] * 20,
                "ask_px_00": [100.1] * 20,
                "bid_sz_00": [100.0] * 20,
                "ask_sz_00": [100.0] * 20,
            }
        )
        result = _compute("ofi_autocorrelation", df, window=10)
        # Constant OFI = 0 everywhere -> autocorrelation is undefined -> fillna(0)
        assert (result == 0.0).all()

    @pytest.mark.parametrize("window", [2, 3, 9])
    def test_small_window_rejected(self, lob_df, window):
        # #1721: windows below 10 give a constant 0 or a saturated +-1.
        feat = FeatureRegistry.create(
            _make_config("ofi_autocorrelation", window=window)
        )
        with pytest.raises(ValueError, match="window >= 10"):
            feat.required_columns()
        with pytest.raises(ValueError, match="window >= 10"):
            feat.compute(lob_df)

    def test_small_window_allowed_with_legacy_formula(self, lob_df):
        result = _compute("ofi_autocorrelation", lob_df, window=3, legacy_formula=True)
        assert len(result) == len(lob_df)


# ---------------------------------------------------------------------------
# Level-count validation (#1722)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("feature_type", "params", "key"),
    [
        ("bid_ask_slope", {"side": "bid", "levels": 1}, "levels"),
        ("bid_ask_slope", {"side": "ask", "levels": 0}, "levels"),
        ("depth_ratio", {"levels_deep": 0}, "levels_deep"),
        ("order_book_imbalance", {"levels": 0}, "levels"),
        ("vwmp_skew", {"levels": 0}, "levels"),
        ("ofi_multilevel", {"levels": 0}, "levels"),
        ("price_vamp", {"levels": 0}, "levels"),
    ],
)
def test_too_few_levels_rejected(lob_df, feature_type, params, key):
    feat = FeatureRegistry.create(_make_config(feature_type, **params))
    with pytest.raises(ValueError, match=rf"params\.{key} must be >="):
        feat.required_columns()
    with pytest.raises(ValueError, match=rf"params\.{key} must be >="):
        feat.compute(lob_df)


# ---------------------------------------------------------------------------
# price_vamp notional validation (#1784)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "params",
    [
        {"notional": 0},
        {"notional": -1000},
        {"notional": 0, "bid_notional": 1000},
        {"notional": 1000, "ask_notional": -5},
    ],
)
def test_price_vamp_rejects_non_positive_notional(lob_df, params):
    feat = FeatureRegistry.create(_make_config("price_vamp", **params))
    with pytest.raises(ValueError, match="price_vamp"):
        feat.required_columns()
    with pytest.raises(ValueError, match="price_vamp"):
        feat.compute(lob_df)


def test_price_vamp_accepts_side_notionals_with_default_notional(lob_df):
    vamp = _compute("price_vamp", lob_df, bid_notional=500, ask_notional=2000)
    mid = (lob_df["bid_px_00"] + lob_df["ask_px_00"]) / 2.0
    assert (vamp - mid).abs().max() < 1.0


# ---------------------------------------------------------------------------
# Rolling window validation (#1785)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("window", [0, -5])
@pytest.mark.parametrize(
    "feature_type",
    [
        "ofi_rolling",
        "cancel_to_trade_ratio",
        "trade_arrival_rate",
        "signed_trade_flow",
        "odd_lot_trade_ratio",
        "odd_lot_imbalance",
        "vpin",
        "large_trade_ratio",
        "spread_ratio",
    ],
)
def test_window_below_one_rejected(lob_df, feature_type, window):
    feat = FeatureRegistry.create(_make_config(feature_type, window=window))
    match = rf"{feature_type}: params\.window must be >= 1, got {window}"
    with pytest.raises(ValueError, match=match):
        feat.required_columns()
    with pytest.raises(ValueError, match=match):
        feat.compute(lob_df)
