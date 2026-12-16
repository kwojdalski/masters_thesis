"""Tests for IC/ICIR arithmetic and multi-file aggregation in feature research."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from trading_rl.feature_research.config import FeatureResearchConfig, TargetType
from trading_rl.feature_research.service import (
    _aggregate_symbol_scores,
    _build_horizon_table,
    _build_return_target,
    _build_score_table,
    _build_sharpe_proxy_target,
    _compute_ic_series,
    _drop_warmup,
    _score_feature_at_horizon,
    _score_single_symbol,
    _select_features,
    _SelectionRows,
    run_feature_research,
)

# ---------------------------------------------------------------------------
# Group 1: IC/ICIR arithmetic correctness
# ---------------------------------------------------------------------------


def _make_series(n: int, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.standard_normal(n), name="x")


class TestComputeIcSeries:
    def test_perfect_correlation_returns_one(self):
        feat = pd.Series(np.arange(50, dtype=float), name="f")
        target = pd.Series(np.arange(50, dtype=float), name="t")
        result = _compute_ic_series(feat, target, window_size=None)
        assert len(result) == 1
        assert pytest.approx(result.iloc[0], abs=1e-9) == 1.0

    def test_perfect_anti_correlation_returns_minus_one(self):
        feat = pd.Series(np.arange(50, dtype=float), name="f")
        target = pd.Series(-np.arange(50, dtype=float), name="t")
        result = _compute_ic_series(feat, target, window_size=None)
        assert pytest.approx(result.iloc[0], abs=1e-9) == -1.0

    def test_noise_feature_near_zero_ic(self):
        rng = np.random.default_rng(42)
        feat = pd.Series(rng.standard_normal(500), name="f")
        target = pd.Series(rng.standard_normal(500), name="t")
        result = _compute_ic_series(feat, target, window_size=None)
        assert abs(result.iloc[0]) < 0.15

    def test_matches_scipy_spearman(self):
        rng = np.random.default_rng(7)
        x = pd.Series(rng.standard_normal(80), name="f")
        y = pd.Series(rng.standard_normal(80), name="t")
        result = _compute_ic_series(x, y, window_size=None)
        expected, _ = spearmanr(x.values, y.values)
        assert pytest.approx(result.iloc[0], abs=1e-9) == expected

    def test_rolling_window_produces_multiple_values(self):
        # Need random data: perfectly sequential ranks become constant inside the
        # second rolling window, so all correlations are NaN after dropna().
        rng = np.random.default_rng(42)
        n = 200
        feat = pd.Series(rng.standard_normal(n), name="f")
        target = pd.Series(feat.values + rng.standard_normal(n) * 0.05, name="t")
        result = _compute_ic_series(feat, target, window_size=20)
        assert len(result) > 1
        assert result.mean() > 0.8

    def test_short_series_returns_empty_not_crash(self):
        """Issue #1595: too few rows give no IC, not a fabricated 0.0."""
        feat = pd.Series([1.0, 2.0, 3.0], name="f")
        target = pd.Series([1.0, 2.0, 3.0], name="t")
        result = _compute_ic_series(feat, target, window_size=None)
        assert len(result) == 0

    def test_windowed_ic_matches_local_spearman_under_global_drift(self):
        """A rolling IC must re-rank feature/target within each window (true
        rolling Spearman), not rank the whole series once and run a rolling
        Pearson correlation over those global ranks -- the two diverge under
        non-stationary data (issue #451)."""
        n = 400
        window = 20
        base = np.linspace(0, 50, n)
        feature = base.copy()
        target = base.copy() * 0.5

        # Embed a window with perfect local rank anti-correlation inside an
        # overall upward-drifting series.
        w_start = 200
        idx = np.arange(w_start, w_start + window)
        feature[idx] = base[w_start] + np.arange(window)
        target[idx] = base[w_start] * 0.5 - np.arange(window)

        result = _compute_ic_series(
            pd.Series(feature), pd.Series(target), window_size=window
        )

        assert result.loc[idx[-1]] == pytest.approx(-1.0, abs=1e-9)


class TestScoreFeatureAtHorizon:
    # window_size=1 triggers the global-Spearman path, which returns a 1-element
    # series; its std() is NaN, so the ICIR branch zeros everything out.
    # Use window_size=20 with enough data to get multiple IC windows.

    def test_high_ic_feature_has_positive_icir(self):
        rng = np.random.default_rng(0)
        n, window = 500, 20
        feat_train = pd.Series(rng.standard_normal(n), name="f_train")
        feat_val = pd.Series(rng.standard_normal(n // 5), name="f_val")
        train_target = pd.Series(feat_train.values + rng.standard_normal(n) * 0.1)
        val_target = pd.Series(feat_val.values + rng.standard_normal(n // 5) * 0.1)
        stats = _score_feature_at_horizon(
            feat_train, feat_val, train_target, val_target, window_size=window
        )
        assert stats["mean_ic"] > 0.5
        assert stats["icir"] > 0.0

    def test_noise_feature_has_low_icir(self):
        rng = np.random.default_rng(99)
        n, window = 500, 20
        feat_train = pd.Series(rng.standard_normal(n), name="f")
        feat_val = pd.Series(rng.standard_normal(n // 5), name="fv")
        train_target = pd.Series(rng.standard_normal(n), name="t")
        val_target = pd.Series(rng.standard_normal(n // 5), name="tv")
        stats = _score_feature_at_horizon(
            feat_train, feat_val, train_target, val_target, window_size=window
        )
        assert abs(stats["mean_ic"]) < 0.3

    def test_icir_equals_mean_ic_over_std_ic(self):
        rng = np.random.default_rng(3)
        n, window = 500, 30
        feat_train = pd.Series(rng.standard_normal(n), name="f")
        feat_val = pd.Series(rng.standard_normal(80), name="fv")
        train_target = pd.Series(feat_train.values * 0.5 + rng.standard_normal(n))
        val_target = pd.Series(feat_val.values * 0.5 + rng.standard_normal(80))
        stats = _score_feature_at_horizon(
            feat_train, feat_val, train_target, val_target, window_size=window
        )
        if stats["ic_std"] > 1e-10:
            expected_icir = stats["mean_ic"] / stats["ic_std"]
            assert pytest.approx(stats["icir"], rel=1e-6) == expected_icir

    def test_anti_correlated_feature_has_negative_mean_ic(self):
        rng = np.random.default_rng(5)
        n, window = 500, 20
        feat_train = pd.Series(rng.standard_normal(n), name="f")
        feat_val = pd.Series(rng.standard_normal(n // 5), name="fv")
        train_target = pd.Series(-feat_train.values + rng.standard_normal(n) * 0.1)
        val_target = pd.Series(-feat_val.values + rng.standard_normal(n // 5) * 0.1)
        stats = _score_feature_at_horizon(
            feat_train, feat_val, train_target, val_target, window_size=window
        )
        assert stats["mean_ic"] < -0.5
        assert stats["icir"] < 0.0

    def test_val_ic_is_computed_on_val_split_not_train(self):
        # Train: strong positive correlation. Val: independent noise.
        # mean_ic (from rolling train IC) should be high; val_mean_ic should be near 0.
        rng = np.random.default_rng(11)
        n, window = 500, 20
        feat_train = pd.Series(rng.standard_normal(n), name="f")
        train_target = pd.Series(feat_train.values + rng.standard_normal(n) * 0.05)
        feat_val = pd.Series(rng.standard_normal(100), name="fv")
        val_target = pd.Series(rng.standard_normal(100))
        stats = _score_feature_at_horizon(
            feat_train, feat_val, train_target, val_target, window_size=window
        )
        assert stats["mean_ic"] > 0.8
        assert abs(stats["val_mean_ic"]) < 0.5

    def test_degenerate_ic_std_preserves_mean_ic_not_zeroed(self):
        """window_size=1 collapses the rolling IC to a single value, whose
        std() is NaN -- mean_ic must still be reported (icir falls back to
        mean_ic), not silently zeroed just because std is degenerate
        (issue #453)."""
        rng = np.random.default_rng(0)
        n = 50
        feat_train = pd.Series(rng.standard_normal(n), name="f")
        train_target = pd.Series(
            feat_train.values * 2.0, name="t"
        )  # perfectly correlated
        feat_val = pd.Series(rng.standard_normal(20), name="fv")
        val_target = pd.Series(rng.standard_normal(20), name="tv")

        stats = _score_feature_at_horizon(
            feat_train, feat_val, train_target, val_target, window_size=1
        )

        assert stats["mean_ic"] == pytest.approx(1.0)
        assert stats["icir"] == pytest.approx(1.0)

    def test_full_sample_ic_reports_its_t_stat_and_nan_std(self):
        """Issue #1779: a single full-sample IC reports r*sqrt((n-2)/(1-r^2))
        as its t-stat and NaN as its std, not 0.0 and 1e-10."""
        rng = np.random.default_rng(0)
        n = 2000
        feat = pd.Series(rng.standard_normal(n))
        target = pd.Series(0.3 * feat.to_numpy() + rng.standard_normal(n))
        stats = _score_feature_at_horizon(
            feat, feat.iloc[:0], target, target.iloc[:0], window_size=None
        )
        r = feat.corr(target, method="spearman")
        assert stats["icir"] == pytest.approx(r)
        assert np.isnan(stats["ic_std"])
        assert stats["ic_tstat"] == pytest.approx(r * np.sqrt((n - 2) / (1 - r * r)))
        assert stats["ic_tstat"] > 10


class TestTargetAlignment:
    def test_return_target_uses_forward_price_at_requested_horizon(self):
        df = pd.DataFrame({"close": [100.0, 105.0, 110.0, 99.0]})

        target = _build_return_target(df, horizon=2)

        assert target.iloc[0] == pytest.approx(np.log(110.0 / 100.0))
        assert target.iloc[1] == pytest.approx(np.log(99.0 / 105.0))
        assert target.iloc[2:].isna().all()

    def test_sharpe_proxy_target_scales_forward_return_by_current_rolling_vol(self):
        prices = pd.Series([100.0, 105.0, 115.0, 120.0, 132.0])
        df = pd.DataFrame({"close": prices})
        log_returns = np.log(prices / prices.shift(1))
        rolling_vol = log_returns.rolling(2).std()
        expected = np.log(prices.shift(-2) / prices) / (rolling_vol + 1e-10)

        target = _build_sharpe_proxy_target(df, horizon=2, vol_window=2)

        assert target.iloc[2] == pytest.approx(expected.iloc[2])
        assert target.iloc[-2:].isna().all()

    def test_sharpe_proxy_target_is_undefined_on_zero_vol_windows(self):
        """Issue #904: a flat book must not produce a ~1e6 target."""
        prices = pd.Series([100.0] * 60 + [100.01] * 10)
        target = _build_sharpe_proxy_target(
            pd.DataFrame({"close": prices}), horizon=5, vol_window=50
        )
        assert target.iloc[55:60].isna().all()
        assert target.abs().max() < 100

    def test_score_table_aligns_feature_with_same_timestamp_forward_target(self):
        rng = np.random.default_rng(123)
        n_train, n_val = 160, 80
        train_returns = rng.normal(loc=0.0, scale=0.01, size=n_train)
        val_returns = rng.normal(loc=0.0, scale=0.01, size=n_val)
        train_raw = pd.DataFrame({"close": 100.0 * np.exp(np.cumsum(train_returns))})
        val_raw = pd.DataFrame({"close": 100.0 * np.exp(np.cumsum(val_returns))})

        train_target = _build_return_target(train_raw, horizon=1)
        val_target = _build_return_target(val_raw, horizon=1)
        train_features = pd.DataFrame(
            {"feature_predictive": train_target + rng.normal(0.0, 1e-4, n_train)}
        )
        val_features = pd.DataFrame(
            {"feature_predictive": val_target + rng.normal(0.0, 1e-4, n_val)}
        )

        scores = _build_score_table(
            train_features=train_features,
            val_features=val_features,
            train_raw=train_raw,
            val_raw=val_raw,
            horizons=[1],
            vol_window=5,
            window_size=20,
            target_type=TargetType.RETURN,
        )

        assert scores.loc[0, "feature"] == "feature_predictive"
        assert scores.loc[0, "best_horizon"] == 1
        assert scores.loc[0, "mean_ic"] > 0.95
        assert scores.loc[0, "val_mean_ic"] > 0.95


def _one_file(features: pd.DataFrame, target: pd.Series, horizon: int = 1):
    """Wrap one file's training rows for _select_features."""
    return [_SelectionRows(features=features, targets={horizon: target})]


class TestSelectFeatures:
    def test_linear_duplicate_is_skipped_after_residualization(self):
        rng = np.random.default_rng(123)
        primary = rng.standard_normal(200)
        incremental = rng.standard_normal(200)
        target = pd.Series(primary + incremental, name="target")
        feature_data = pd.DataFrame(
            {
                "feature_primary": primary,
                "feature_duplicate": primary * 3.0,
                "feature_incremental": incremental,
            }
        )
        scores = pd.DataFrame(
            {
                "feature": [
                    "feature_primary",
                    "feature_duplicate",
                    "feature_incremental",
                ],
                "icir": [3.0, 2.9, 2.0],
            }
        )

        scores["best_horizon"] = 1
        selected = _select_features(
            scores=scores,
            per_file_rows=_one_file(feature_data, target),
            top_k=2,
            icir_threshold=0.05,
        )

        assert selected == ["feature_primary", "feature_incremental"]

    def test_near_duplicate_rejected_by_conditional_ic_not_variance(self):
        """Regression test for the sibling bug of issue #170: a candidate
        that survives the residual-variance guard (not an exact linear
        multiple) must still be rejected once its conditional IC against the
        target collapses after residualizing out an already-selected,
        highly-correlated feature.
        """
        rng = np.random.default_rng(7)
        n = 500
        primary = rng.standard_normal(n)
        # 99% correlated with primary but not an exact multiple, so the
        # residual-std guard alone would let it through.
        near_duplicate = 3.0 * primary + 0.15 * rng.standard_normal(n)
        incremental = rng.standard_normal(n)
        target = pd.Series(primary + incremental, name="target")
        feature_data = pd.DataFrame(
            {
                "feature_primary": primary,
                "feature_near_duplicate": near_duplicate,
                "feature_incremental": incremental,
            }
        )
        scores = pd.DataFrame(
            {
                "feature": [
                    "feature_primary",
                    "feature_near_duplicate",
                    "feature_incremental",
                ],
                "icir": [3.0, 2.9, 2.0],
            }
        )

        scores["best_horizon"] = 1
        selected = _select_features(
            scores=scores,
            per_file_rows=_one_file(feature_data, target),
            top_k=3,
            icir_threshold=0.05,
        )

        assert selected == ["feature_primary", "feature_incremental"]
        assert "feature_near_duplicate" not in selected

    @pytest.mark.parametrize("window_size", [200, None])
    def test_residual_gate_rejects_noise_and_keeps_weak_signal(self, window_size):
        """Issue #1776: the residual gate is an IC t-statistic, not an ICIR.

        ``copy`` is ``a`` plus 1% noise, so its residual on ``a`` is pure
        noise, as is ``noise``. A residual ICIR has a noise floor of about
        sqrt(window / n), far above the 0.02 ICIR threshold, and kept such
        near-copies. ``weak`` is an independent predictor with an IC of about
        0.15 and must still be kept.
        """
        rng = np.random.default_rng(3)
        n = 2000
        target = rng.standard_normal(n)
        a = target + rng.standard_normal(n) * 3.0
        weak = 0.15 * target + rng.standard_normal(n)
        features = pd.DataFrame(
            {
                "a": a,
                "copy": a + rng.standard_normal(n) * 0.03,
                "noise": rng.standard_normal(n),
                "weak": weak,
            }
        )
        scores = pd.DataFrame(
            {
                "feature": ["a", "copy", "noise", "weak"],
                "icir": [1.0, 0.99, 0.5, 0.4],
                "best_horizon": [10] * 4,
            }
        )
        rows = _one_file(features, pd.Series(target), horizon=10)
        assert _select_features(
            scores, rows, top_k=4, icir_threshold=0.02, window_size=window_size
        ) == ["a", "weak"]

    def test_residual_tstat_is_pooled_across_files(self):
        """Issue #1776: per-file t-stats are pooled as sum(t) / sqrt(n_files).

        ``b`` is a weak independent predictor. Its residual t-stat in the
        first file (about 1.3) is below the 2.0 threshold, but the four files
        pooled (about 2.5) clear it.
        """
        files = []
        for seed in range(4):
            rng = np.random.default_rng(200 + seed)
            n = 1000
            a = rng.standard_normal(n)
            b = rng.standard_normal(n)
            files.append(
                _SelectionRows(
                    features=pd.DataFrame({"a": a, "b": b}),
                    targets={1: pd.Series(a + 0.04 * b)},
                )
            )
        scores = pd.DataFrame(
            {"feature": ["a", "b"], "icir": [3.0, 0.5], "best_horizon": [1, 1]}
        )
        assert _select_features(scores, files[:1], top_k=2) == ["a"]
        assert _select_features(scores, files, top_k=2) == ["a", "b"]

    def test_residual_icir_is_averaged_across_files_at_best_horizon(self):
        """Issue #1316: each file is residualized on its own rows and the
        residual ICIR at the candidate's best horizon is averaged across files.
        """
        rng = np.random.default_rng(0)
        n = 400
        files = []
        for sign in (1.0, -1.0):
            a = rng.standard_normal(n)
            b = rng.standard_normal(n)
            # At h=5 b's sign flips between files, so its mean residual IC
            # cancels; at h=1 it agrees and is strong.
            files.append(
                _SelectionRows(
                    features=pd.DataFrame({"a": a, "b": b}),
                    targets={1: pd.Series(a + b), 5: pd.Series(a + sign * b)},
                )
            )
        scores = pd.DataFrame(
            {"feature": ["a", "b"], "icir": [3.0, 0.5], "best_horizon": [1, 5]}
        )
        assert _select_features(scores, files, top_k=2, icir_threshold=0.05) == ["a"]
        scores["best_horizon"] = [1, 1]
        assert _select_features(scores, files, top_k=2, icir_threshold=0.05) == [
            "a",
            "b",
        ]


# ---------------------------------------------------------------------------
# Group 2: Multi-file aggregation and significance counts
# ---------------------------------------------------------------------------


def _make_per_symbol_scores(
    icirs: list[float], threshold: float = 0.02
) -> list[pd.DataFrame]:
    """Build synthetic per-symbol score DataFrames with one feature each."""
    rows = []
    for icir in icirs:
        rows.append(
            pd.DataFrame(
                {
                    "feature": ["feature_a"],
                    "horizon": [1],
                    "mean_ic": [icir * 0.5],
                    "ic_std": [0.5 if abs(icir) > 0 else 0.0],
                    "icir": [icir],
                    "ic_tstat": [icir * 2],
                    "ic_positive_ratio": [0.6 if icir > 0 else 0.4],
                    "val_mean_ic": [icir * 0.4],
                    "ic_stability": [abs(icir) * 0.1],
                }
            )
        )
    return rows


class TestAggregateSymbolScores:
    def test_average_icir_is_mean_of_per_file_icirs(self):
        icirs = [0.5, 0.3, 0.7]
        per_sym = _make_per_symbol_scores(icirs)
        agg = _aggregate_symbol_scores(per_sym)
        assert pytest.approx(agg.loc[0, "icir"], rel=1e-6) == np.mean(icirs)

    def test_horizon_is_chosen_after_averaging_files(self):
        """Issue #1408: average each horizon across files, then pick the best.

        Per file, h=5 wins in two files and h=10 in one, but the h=5 ICIRs
        have opposite signs, so the mean at h=5 is small. The reported ICIR
        must be the h=10 mean, not a mix of per-file maxima at the mode.
        """

        def frame(icir5: float, icir10: float) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "feature": ["f", "f"],
                    "horizon": [5, 10],
                    "mean_ic": [icir5 / 10, icir10 / 10],
                    "ic_std": [0.1, 0.1],
                    "icir": [icir5, icir10],
                    "ic_tstat": [0.0, 0.0],
                    "ic_positive_ratio": [0.5, 0.5],
                    "val_mean_ic": [icir5 / 20, icir10 / 20],
                    "ic_stability": [0.0, 0.0],
                }
            )

        files = [frame(0.9, 0.5), frame(-0.9, 0.4), frame(0.1, 0.6)]
        agg = _aggregate_symbol_scores(files)
        assert int(agg.loc[0, "best_horizon"]) == 10
        assert agg.loc[0, "icir"] == pytest.approx(0.5)
        assert agg.loc[0, "mean_ic"] == pytest.approx(0.05)
        assert agg.loc[0, "val_mean_ic"] == pytest.approx(0.025)

    def test_sorted_by_abs_icir_descending(self):
        rows = [
            pd.DataFrame(
                {
                    "feature": ["low", "high"],
                    "horizon": [1, 1],
                    "mean_ic": [0.1, 0.4],
                    "ic_std": [0.1, 0.1],
                    "icir": [0.3, 0.8],
                    "ic_tstat": [1.0, 3.0],
                    "ic_positive_ratio": [0.5, 0.7],
                    "val_mean_ic": [0.05, 0.3],
                    "ic_stability": [0.05, 0.1],
                }
            )
        ]
        agg = _aggregate_symbol_scores(rows)
        assert list(agg["feature"]) == ["high", "low"]


class TestSignificanceCounts:
    """Test n_files_significant and pct_files_significant via run_feature_research."""

    def _write_parquet(self, path, n: int = 120, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        idx = pd.date_range("2024-01-01", periods=n, freq="min")
        close = 100.0 + np.cumsum(rng.standard_normal(n) * 0.1)
        pd.DataFrame(
            {
                "open": close - 0.01,
                "high": close + 0.02,
                "low": close - 0.02,
                "close": close,
                "volume": 1000.0,
            },
            index=idx,
        ).to_parquet(path)

    def _write_feature_config(self, path) -> None:
        path.write_text(
            "features:\n"
            "  - name: lag1\n"
            "    feature_type: return_lag\n"
            "    normalize: true\n"
            "    params:\n"
            "      column: close\n"
            "      lag: 1\n"
            "  - name: lag2\n"
            "    feature_type: return_lag\n"
            "    normalize: true\n"
            "    params:\n"
            "      column: close\n"
            "      lag: 2\n",
            encoding="utf-8",
        )

    def _make_config(self, tmp_path, data_paths: list, threshold: float = 0.0):
        feature_cfg = tmp_path / "features.yaml"
        self._write_feature_config(feature_cfg)
        output_dir = tmp_path / "out"
        paths_yaml = "\n".join(f"  - {p}" for p in data_paths)
        cfg_text = (
            "experiment_name: sig_count_test\n"
            "data:\n"
            f"  data_paths:\n{paths_yaml}\n"
            f"  feature_config: {feature_cfg}\n"
            "  train_size: 9999999\n"
            "research:\n"
            "  horizons: [1]\n"
            "  top_k: 2\n"
            f"  icir_threshold: {threshold}\n"
            f"  output_dir: {output_dir}\n"
        )
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(cfg_text, encoding="utf-8")
        return FeatureResearchConfig.from_yaml(cfg_path)

    def test_n_files_significant_column_present(self, tmp_path):
        p1, p2 = tmp_path / "a.parquet", tmp_path / "b.parquet"
        self._write_parquet(p1, seed=1)
        self._write_parquet(p2, seed=2)
        config = self._make_config(tmp_path, [p1, p2], threshold=0.0)
        artifacts = run_feature_research(config=config)
        assert "n_files_significant" in artifacts.scores.columns
        assert "pct_files_significant" in artifacts.scores.columns

    def test_pct_significant_is_n_over_total_times_100(self, tmp_path):
        paths = []
        for i in range(3):
            p = tmp_path / f"sym_{i}.parquet"
            self._write_parquet(p, seed=i + 10)
            paths.append(p)
        config = self._make_config(tmp_path, paths, threshold=0.0)
        artifacts = run_feature_research(config=config)
        scores = artifacts.scores
        n_total = len(paths)
        for _, row in scores.iterrows():
            expected_pct = round(row["n_files_significant"] / n_total * 100, 1)
            assert pytest.approx(row["pct_files_significant"], abs=0.05) == expected_pct

    def test_n_files_significant_respects_threshold(self, tmp_path):
        # Build 3 parquets. Use icir_threshold=99 so nothing is significant.
        paths = []
        for i in range(3):
            p = tmp_path / f"sym_{i}.parquet"
            self._write_parquet(p, seed=i + 20)
            paths.append(p)
        config = self._make_config(tmp_path, paths, threshold=99.0)
        artifacts = run_feature_research(config=config)
        assert (artifacts.scores["n_files_significant"] == 0).all()
        assert (artifacts.scores["pct_files_significant"] == 0.0).all()

    def test_opposite_sign_files_do_not_count_as_significant(self, tmp_path):
        """Issue #1777: a file counts only if its ICIR has the pooled sign.

        Returns follow r_t = phi * r_(t-2) + noise with phi=+0.4 in one file
        and -0.4 in the other. The lag-1 return feature sees r_(t-1) and the
        target is r_(t+1), so its ICIR is clear and of opposite sign in each.
        """
        paths = []
        for name, phi in (("mom", 0.4), ("rev", -0.4)):
            rng = np.random.default_rng(0)
            n = 1000
            ret = np.zeros(n)
            noise = rng.standard_normal(n) * 1e-3
            for t in range(2, n):
                ret[t] = phi * ret[t - 2] + noise[t]
            close = 100.0 * np.exp(np.cumsum(ret))
            p = tmp_path / f"{name}.parquet"
            pd.DataFrame(
                {
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "volume": 1000.0,
                },
                index=pd.date_range("2024-01-01", periods=n, freq="min"),
            ).to_parquet(p)
            paths.append(p)
        config = self._make_config(tmp_path, paths, threshold=0.05)
        config.research.target_type = TargetType.RETURN
        artifacts = run_feature_research(config=config)
        per_file = [
            pd.read_csv(config.research.output_dir + f"/feature_scores_{n}.csv")
            .set_index("feature")
            .loc["feature_lag1", "icir"]
            for n in ("mom", "rev")
        ]
        assert per_file[0] > 0.05 and per_file[1] < -0.05
        row = artifacts.scores.set_index("feature").loc["feature_lag1"]
        assert row["n_files_significant"] == 1
        assert row["pct_files_significant"] == 50.0

    def test_single_file_sets_counts_to_one_and_100(self, tmp_path):
        p = tmp_path / "single.parquet"
        self._write_parquet(p, seed=5)
        feature_cfg = tmp_path / "features.yaml"
        self._write_feature_config(feature_cfg)
        output_dir = tmp_path / "out"
        cfg_text = (
            "experiment_name: single_file_test\n"
            "data:\n"
            f"  data_path: {p}\n"
            f"  feature_config: {feature_cfg}\n"
            "  train_size: 80\n"
            "  validation_size: 20\n"
            "research:\n"
            "  horizons: [1]\n"
            "  top_k: 2\n"
            "  icir_threshold: 0.0\n"
            f"  output_dir: {output_dir}\n"
        )
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(cfg_text, encoding="utf-8")
        config = FeatureResearchConfig.from_yaml(cfg_path)
        artifacts = run_feature_research(config=config)
        assert (artifacts.scores["n_files_significant"] == 1).all()
        assert (artifacts.scores["pct_files_significant"] == 100.0).all()


class TestSingleFileSignificance:
    """Issue #1046: a single file is not significant for every feature."""

    def _config(self, tmp_path, threshold: float):
        helper = TestSignificanceCounts()
        p = tmp_path / "single.parquet"
        helper._write_parquet(p, seed=5)
        config = helper._make_config(tmp_path, [p], threshold=threshold)
        config.data.data_paths = None
        config.data.data_path = str(p)
        config.data.train_size = 80
        config.data.validation_size = 20
        return config

    def test_high_threshold_marks_nothing_significant(self, tmp_path):
        artifacts = run_feature_research(config=self._config(tmp_path, 99.0))
        assert (artifacts.scores["n_files_significant"] == 0).all()
        assert (artifacts.scores["pct_files_significant"] == 0.0).all()


class TestFeatureResearchCacheKey:
    """Issue #984: a corrected feature formula must not hit a stale cache."""

    def test_formula_version_changes_the_cache_entry(self, tmp_path, monkeypatch):
        from trading_rl.feature_research import service

        helper = TestSignificanceCounts()
        p = tmp_path / "a.parquet"
        helper._write_parquet(p, seed=3)
        config = helper._make_config(tmp_path, [p])
        config.data.data_paths = None
        config.data.data_path = str(p)
        config.data.train_size = 80
        config.data.validation_size = 20
        cache = tmp_path / "cache"
        config.data.feature_cache_dir = str(cache)

        _score_single_symbol(str(p), config)
        assert len(list(cache.glob("fr_*"))) == 1
        _score_single_symbol(str(p), config)
        assert len(list(cache.glob("fr_*"))) == 1

        monkeypatch.setattr(
            service, "_formula_signature", lambda fc: {"formula_version": 9}
        )
        _score_single_symbol(str(p), config)
        assert len(list(cache.glob("fr_*"))) == 2


class TestWarmupRows:
    """Issue #1043: research scores the rows training keeps."""

    def test_drop_warmup_skips_leading_rows_of_features_and_prices(self):
        feats = pd.DataFrame({"f": np.arange(10.0)})
        prices = pd.DataFrame({"close": np.arange(10.0)})
        f, pr = _drop_warmup(feats, prices, 3, "sym")
        assert list(f["f"]) == list(range(3, 10))
        assert list(pr["close"]) == list(range(3, 10))

    def test_drop_warmup_is_a_noop_for_zero_or_oversized(self):
        feats = pd.DataFrame({"f": np.arange(5.0)})
        prices = pd.DataFrame({"close": np.arange(5.0)})
        assert len(_drop_warmup(feats, prices, 0, "s")[0]) == 5
        assert len(_drop_warmup(feats, prices, 5, "s")[0]) == 5

    def test_experiment_warmup_reaches_the_research_config(self):
        from trading_rl.config import ExperimentConfig

        experiment = ExperimentConfig()
        experiment.data.warmup_rows = 123
        experiment.data.feature_config = "x.yaml"
        research = FeatureResearchConfig.from_experiment_config(experiment)
        assert research.data.warmup_rows == 123


def test_ic_tstat_is_not_inflated_by_overlapping_windows():
    """Issue #1412: noise must not read |t| >> 2 in most seeds."""
    n_big = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        f = pd.Series(rng.normal(size=3000))
        t = pd.Series(rng.normal(size=3000))
        stats = _score_feature_at_horizon(f, f.iloc[:0], t, t.iloc[:0], 200)
        n_big += abs(stats["ic_tstat"]) > 3.0
    assert n_big <= 1


def test_summary_target_description_follows_target_type():
    """Issue #1290: summary.md must not call a return target a Sharpe proxy."""
    from types import SimpleNamespace

    from trading_rl.feature_research.service import _target_description

    def cfg(kind):
        return SimpleNamespace(
            research=SimpleNamespace(target_type=kind, vol_window=50)
        )

    assert "sharpe proxy, vol window=50" in _target_description(cfg("sharpe"))
    assert "vol" not in _target_description(cfg("return"))
    assert "return" in _target_description(cfg("return"))


def test_val_features_are_not_cold_started(monkeypatch):
    """Issue #1269: val rows are transformed in one pass with train."""
    from trading_rl.feature_research import service
    from trading_rl.features.base import FeatureConfig
    from trading_rl.features.pipeline import FeaturePipeline

    pipeline = FeaturePipeline(
        [
            FeatureConfig(
                name="x",
                feature_type="column_value",
                params={"column": "x"},
                normalization_method="running",
                normalization_min_periods=3,
            )
        ]
    )
    monkeypatch.setattr(service, "_research_pipeline", lambda _cfg: pipeline)
    index = pd.date_range("2024-01-02 09:30", periods=400, freq="1s")
    x = np.r_[np.zeros(200), np.random.default_rng(0).normal(size=200)]
    df = pd.DataFrame({"x": x + 100.0}, index=index)
    train, val, _ = service._align_feature_frames(df.iloc[:200], df.iloc[200:], None)
    assert len(train) == 200 and len(val) == 200
    # A cold start gives val[0:3] == 0 then a huge z-score at val[3].
    assert val.iloc[:3].abs().to_numpy().max() > 0
    assert val.abs().to_numpy().max() < 50


def test_window_larger_than_usable_rows_falls_back_to_full_sample():
    """Issue #1289: no silent all-zero scoring when no window fits."""
    rng = np.random.default_rng(0)
    n = 300
    raw = pd.DataFrame({"close": 100 + rng.normal(size=n).cumsum() + 50})
    target = _build_sharpe_proxy_target(raw, 5, 20)
    feats = pd.DataFrame({"feature_a": target.fillna(0.0).to_numpy()})
    scores = _build_score_table(feats, feats, raw, raw, [5], 20, 1000)
    assert scores["mean_ic"].abs().iloc[0] > 0.5


def test_align_feature_frames_duplicate_boundary_timestamp(monkeypatch):
    """Issue #1452: repeated timestamps at the split must not move train rows to val."""
    from trading_rl.feature_research import service
    from trading_rl.features.base import FeatureConfig
    from trading_rl.features.pipeline import FeaturePipeline

    pipeline = FeaturePipeline(
        [
            FeatureConfig(
                name="x",
                feature_type="column_value",
                params={"column": "x"},
                normalization_method="running",
                normalization_min_periods=3,
            )
        ]
    )
    monkeypatch.setattr(service, "_research_pipeline", lambda _cfg: pipeline)
    index = pd.date_range("2024-01-02 09:30", periods=400, freq="1s").to_numpy()
    for dup_rows in (1, 2):
        idx = index.copy()
        idx[200 : 200 + dup_rows] = idx[199]
        df = pd.DataFrame(
            {"x": np.random.default_rng(0).normal(size=400) + 100.0},
            index=pd.DatetimeIndex(idx),
        )
        train, val, _ = service._align_feature_frames(
            df.iloc[:200], df.iloc[200:], None
        )
        assert len(train) == 200 and len(val) == 200
        # Val must be exactly the one-pass transform of the val rows.
        full = pipeline.transform(df)
        np.testing.assert_allclose(val.to_numpy(), full.iloc[200:].to_numpy())


def test_window_fallback_is_shared_by_every_horizon():
    """Issue #1606: a long horizon's full-sample IC must not be compared with a
    short horizon's rolling ICIR when choosing the best horizon."""
    rng = np.random.default_rng(1)
    n = 1150
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 1e-4, n))))
    raw = pd.DataFrame({"close": close})
    fwd10 = np.log(close.shift(-10) / close).fillna(0.0)
    fwd200 = np.log(close.shift(-200) / close).fillna(0.0)
    feats = pd.DataFrame(
        {
            "A": fwd10 * 150 + rng.normal(0, 1, n),
            "B": fwd200 / 1e-3 + rng.normal(0, 0.3, n),
        }
    )
    scores = _build_score_table(
        feats, feats, raw, raw, [10, 200], 50, 1000, TargetType.RETURN
    ).set_index("feature")
    # h=200 has fewer than 1000 usable rows, so both horizons use full-sample IC
    # and B's strong 200-step signal wins.
    assert scores.loc["B", "best_horizon"] == 200
    assert scores.loc["B", "icir"] > 0.9
    assert scores["icir"].abs().max() <= 1.0


@pytest.mark.parametrize("n_train", [60, 120, 240])
def test_rolling_icir_needs_five_non_overlapping_windows(n_train):
    """Issue #1774: a rolling IC series a few rows longer than one window is a
    handful of near-identical windows whose std is close to zero, and its ICIR
    exploded. Below five windows of rows the score falls back to full-sample IC.
    """
    rng = np.random.default_rng(1)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n_train + 1))))
    raw = pd.DataFrame({"close": close})
    fwd = np.log(close.shift(-1) / close)
    feats = pd.DataFrame({"a": (fwd.fillna(0.0) / 1e-3 + rng.normal(0, 3, len(raw)))})
    table = _build_horizon_table(
        feats, feats, raw, raw, [1], 50, 50, TargetType.RETURN
    ).set_index("feature")
    row = table.loc["a"]
    aligned = pd.concat([feats["a"], fwd], axis=1).dropna()
    full_ic = aligned.iloc[:, 0].corr(aligned.iloc[:, 1], method="spearman")
    if n_train < 5 * 50:
        assert row["icir"] == pytest.approx(full_ic)
    assert abs(row["icir"]) < 5.0


def test_constant_feature_windows_count_as_zero_ic():
    """Issue #1778: windows where the feature is constant score IC 0.

    Dropping them left only the few windows that straddle the step, so a
    piecewise-constant feature's ICIR came from a small overlapping subsample.
    """
    rng = np.random.default_rng(0)
    n, window = 1000, 50
    step = pd.Series(np.where(np.arange(n) < n // 2, 0.0, 1.0))
    target = pd.Series(rng.standard_normal(n))
    ic = _compute_ic_series(step, target, window_size=window)
    assert len(ic) == n - window + 1
    # Only the window - 1 windows that straddle the change carry ranks.
    assert int((ic != 0.0).sum()) == window - 1


class TestUnscorableFeatures:
    """Issue #1608: horizons without 10 usable train rows are not scored as 0."""

    def test_unscorable_feature_gets_nan_not_zero(self):
        rng = np.random.default_rng(0)
        n = 60
        raw = pd.DataFrame({"close": 100 + rng.normal(size=n).cumsum() + 50})
        feats = pd.DataFrame({"feature_a": rng.normal(size=n)})
        scores = _build_score_table(feats, feats, raw, raw, [10, 50], 50, None)
        row = scores.iloc[0]
        assert pd.isna(row["best_horizon"])
        assert pd.isna(row["icir"]) and pd.isna(row["mean_ic"])
        assert pd.isna(row["val_mean_ic"])

    def test_nan_icir_is_never_selected(self):
        scores = pd.DataFrame(
            {"feature": ["a"], "icir": [float("nan")], "best_horizon": [None]}
        )
        data = pd.DataFrame({"a": np.arange(20.0)})
        target = pd.Series(np.arange(20.0))
        assert _select_features(scores, _one_file(data, target), top_k=1) == []

    def test_aggregate_skips_unscored_files(self):
        def frame(horizon, icir):
            return pd.DataFrame(
                {
                    "feature": ["a"],
                    "horizon": pd.array([horizon], dtype="Int64"),
                    **{
                        col: [icir]
                        for col in (
                            "mean_ic",
                            "ic_std",
                            "icir",
                            "ic_tstat",
                            "ic_positive_ratio",
                            "val_mean_ic",
                            "ic_stability",
                        )
                    },
                }
            )

        agg = _aggregate_symbol_scores([frame(5, 0.4), frame(None, float("nan"))])
        assert agg.loc[0, "icir"] == pytest.approx(0.4)
        assert agg.loc[0, "best_horizon"] == 5

    def test_run_fails_when_nothing_can_be_scored(self, tmp_path):
        helper = TestSignificanceCounts()
        p = tmp_path / "single.parquet"
        helper._write_parquet(p, seed=5)
        config = helper._make_config(tmp_path, [p])
        config.data.data_paths = None
        config.data.data_path = str(p)
        config.data.train_size = 80
        config.data.validation_size = 20
        config.research.horizons = [10]
        config.research.vol_window = 75
        with pytest.raises(ValueError, match="No feature could be scored"):
            run_feature_research(config=config)


def test_empty_selection_rows_fall_back_to_train_icir_ranking():
    """Issue #1613: no usable rows for the filter must not empty the selection."""
    scores = pd.DataFrame(
        {"feature": ["a", "b", "c", "d"], "icir": [0.01, -0.5, 0.3, float("nan")]}
    )
    empty = pd.DataFrame(columns=["a", "b", "c", "d"], dtype=float)
    selected = _select_features(
        scores, _one_file(empty, pd.Series(dtype=float)), top_k=2, icir_threshold=0.02
    )
    assert selected == ["b", "c"]


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("data", "max_rows_per_file", -300),
        ("data", "max_rows_per_file", 0),
        ("data", "warmup_rows", -5),
        ("research", "window_size", -7),
        ("research", "window_size", 1),
    ],
)
def test_research_config_rejects_invalid_row_settings(section, key, value):
    """Issue #1610: bad row settings fail at load time, not mid-run."""
    raw = {"data": {"feature_config": "f.yaml"}, "research": {}}
    raw[section][key] = value
    with pytest.raises(ValueError, match=key):
        FeatureResearchConfig.from_dict(raw)


def test_research_config_accepts_null_window_size():
    cfg = FeatureResearchConfig.from_dict(
        {"data": {"feature_config": "f.yaml"}, "research": {"window_size": None}}
    )
    assert cfg.research.window_size is None


def test_research_config_treats_null_warmup_rows_as_zero():
    """Issue #1775: data.warmup_rows null means no warm-up, as in training."""
    raw = {"data": {"feature_config": "f.yaml", "warmup_rows": None}, "research": {}}
    assert FeatureResearchConfig.from_dict(raw).data.warmup_rows == 0


def test_selection_rows_span_the_whole_training_split():
    """Issue #1829: the redundancy filter must not see only the open."""
    from types import SimpleNamespace

    from trading_rl.feature_research import service

    n, window = 200_000, 1000
    idx = pd.date_range("2026-02-25 14:30", "2026-02-25 21:00", periods=n)
    rng = np.random.default_rng(0)
    feats = pd.DataFrame({"f1": rng.normal(size=n)}, index=idx)
    price = pd.DataFrame({"close": 100 + np.cumsum(rng.normal(0, 0.01, n))}, index=idx)
    research = SimpleNamespace(
        horizons=[10], target_type=TargetType.RETURN, vol_window=50, window_size=window
    )
    config = SimpleNamespace(research=research)

    rows = service._selection_rows(feats.assign(t=np.arange(n)), price, config)
    kept = rows.features["t"].to_numpy().astype(np.int64)

    assert len(kept) == service._SELECTION_ROW_CAP
    assert np.all(np.diff(kept) > 0)
    # Evenly spaced blocks reach both ends of the session.
    assert kept[0] == 0 and kept[-1] == n - 1
    # Each block is one IC window long, so non-overlapping windows stay contiguous.
    blocks = kept.reshape(-1, window)
    assert np.all(np.diff(blocks, axis=1) == 1)
    # Targets follow the same rows: forward return from the full price path.
    expected = np.log(price["close"].shift(-10) / price["close"])
    np.testing.assert_allclose(
        rows.targets[10].to_numpy(),
        expected.to_numpy()[kept].astype(np.float32),
        rtol=1e-5,
    )


def test_selection_rows_keep_every_row_under_the_cap():
    """Issue #1829: short splits are used whole, not subsampled."""
    from trading_rl.feature_research import service

    assert np.array_equal(service._selection_positions(1234, 1000), np.arange(1234))


def test_oversized_train_size_scores_every_row_of_the_file(monkeypatch):
    """Issue #1828: the proportional split must not drop the end of the file."""
    from types import SimpleNamespace

    from trading_rl.feature_research import service

    n = 10_000
    idx = pd.date_range("2026-02-25 14:30", periods=n, freq="1s", tz="UTC")
    raw = pd.DataFrame({"close": np.linspace(100.0, 101.0, n)}, index=idx)
    monkeypatch.setattr(service, "_load_rows", lambda _path, _cfg: raw.copy())
    seen = {}

    def capture(train_df, val_df, _data_cfg):
        seen["train"], seen["val"] = train_df, val_df
        raise StopIteration

    monkeypatch.setattr(service, "_align_feature_frames", capture)
    data = SimpleNamespace(
        train_size=9_999_999, validation_size=None, feature_cache_dir=None
    )
    with pytest.raises(StopIteration):
        service._score_single_symbol(
            "AAPL_2026-02-25.parquet", SimpleNamespace(data=data)
        )

    assert len(seen["train"]) == 8_000
    assert seen["val"].index[0] == idx[8_000]
    assert seen["val"].index[-1] == idx[-1]


def test_explicit_split_still_leaves_rows_after_validation():
    """Issue #1828: an explicit train_size keeps halving the remainder."""
    from types import SimpleNamespace

    from trading_rl.feature_research.service import _resolve_split

    data = SimpleNamespace(train_size=600, validation_size=None)
    assert _resolve_split(1000, SimpleNamespace(data=data)) == (600, 200)
    data = SimpleNamespace(train_size=600, validation_size=401)
    with pytest.raises(ValueError, match="validation_size=401"):
        _resolve_split(1000, SimpleNamespace(data=data))
