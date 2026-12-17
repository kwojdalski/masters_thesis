"""Tests for _build_pooled_splits() and _build_per_day_splits().

These are the most complex data-splitting paths in the pipeline.  A regression
(wrong symbol picked as representative, off-by-one split boundary, incorrect
symbol grouping) would silently leak future data into training without raising
an error.

Both functions are tested via their public API, with expensive dependencies
(feature engineering, multiprocessing) replaced by lightweight fakes where
needed.
"""

from __future__ import annotations

import concurrent.futures
import types
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from logger import get_logger
from trading_rl.constants import EnvMode
from trading_rl.data.preparation import _build_per_day_splits, _build_pooled_splits

_TEST_LOGGER = get_logger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_ohlcv(
    tmp_path: Path, name: str, n_rows: int, price_offset: float = 100.0
) -> str:
    prices = price_offset + np.arange(n_rows, dtype=float)
    df = pd.DataFrame(
        {
            "open": prices * 0.99,
            "high": prices * 1.01,
            "low": prices * 0.98,
            "close": prices,
            "volume": np.full(n_rows, 1000.0),
        },
        index=pd.date_range("2020-01-01", periods=n_rows, freq="1min"),
    )
    path = str(tmp_path / f"{name}.parquet")
    df.to_parquet(path)
    return path


def _make_config(
    train_size: int = 60,
    validation_size: int | None = 30,
    test_size: int | None = 30,
    val_data_paths: list[str] | None = None,
    n_workers: int = 1,
) -> types.SimpleNamespace:
    data = types.SimpleNamespace(
        train_size=train_size,
        validation_size=validation_size,
        test_size=test_size,
        feature_groups=None,
        feature_config=None,
        feature_cache_dir=None,
        warmup_rows=0,
        filter_lob_levels=None,
        n_workers=n_workers,
        timeframe="1min",
        data_dir="data",
        download_data=False,
        exchange_names=None,
        symbols=None,
        download_since=None,
        val_data_paths=val_data_paths,
    )
    env = types.SimpleNamespace(mode=EnvMode.MFT, backend="")
    return types.SimpleNamespace(data=data, env=env)


@pytest.fixture(autouse=True)
def _skip_validation(monkeypatch):
    """Suppress validate_prepared_data so minimal test frames pass."""
    monkeypatch.setattr(
        "trading_rl.data.preparation.validate_prepared_data",
        lambda *a, **kw: None,
    )
    # The minimal frames reuse the same timestamps for train and val days.
    monkeypatch.setattr(
        "trading_rl.data.preparation._check_memmaps_precede_val",
        lambda *a, **kw: None,
    )


# ---------------------------------------------------------------------------
# _build_pooled_splits
# ---------------------------------------------------------------------------


class TestBuildPooledSplits:
    def test_single_symbol_split_sizes(self, tmp_path):
        path = _write_ohlcv(tmp_path, "AAPL", n_rows=150)
        cfg = _make_config(train_size=60, validation_size=30, test_size=30)
        train_df, val_df, test_df, memmaps, _ = _build_pooled_splits(
            cfg,
            _TEST_LOGGER,
            [path],
            memmap_dir=None,
        )
        assert len(train_df) == 60
        assert len(val_df) == 30
        assert len(test_df) == 30
        assert memmaps is None

    def test_single_symbol_no_temporal_overlap(self, tmp_path):
        """Train, val, and test must be strictly chronological — no future leakage."""
        path = _write_ohlcv(tmp_path, "AAPL", n_rows=180)
        cfg = _make_config(train_size=90, validation_size=45, test_size=45)
        train_df, val_df, test_df, _, _ = _build_pooled_splits(
            cfg,
            _TEST_LOGGER,
            [path],
            memmap_dir=None,
        )
        assert train_df.index.max() < val_df.index.min()
        assert val_df.index.max() < test_df.index.min()

    def test_two_symbols_no_memmap_concatenates_all_rows(self, tmp_path):
        p0 = _write_ohlcv(tmp_path, "SYM0", n_rows=150, price_offset=100.0)
        p1 = _write_ohlcv(tmp_path, "SYM1", n_rows=150, price_offset=200.0)
        cfg = _make_config(train_size=60, validation_size=30, test_size=30)
        train_df, val_df, test_df, memmaps, _ = _build_pooled_splits(
            cfg,
            _TEST_LOGGER,
            [p0, p1],
            memmap_dir=None,
        )
        # Each symbol contributes 60/30/30 rows → combined = 120/60/60
        assert len(train_df) == 120
        assert len(val_df) == 60
        assert len(test_df) == 60
        assert memmaps is None

    def test_two_symbols_memmap_default_uses_symbol_0(self, tmp_path):
        # SYM0 has closes near 100; SYM1 has closes near 500.
        p0 = _write_ohlcv(tmp_path, "SYM0", n_rows=150, price_offset=100.0)
        p1 = _write_ohlcv(tmp_path, "SYM1", n_rows=150, price_offset=500.0)
        memmap_dir = tmp_path / "mm"
        cfg = _make_config(train_size=60, validation_size=30, test_size=30)
        _, val_df, _, memmaps, _ = _build_pooled_splits(
            cfg,
            _TEST_LOGGER,
            [p0, p1],
            memmap_dir=memmap_dir,
        )
        # Default symbol_index=0 → representative sample from SYM0 (close < 300)
        assert val_df["close"].iloc[0] < 300.0
        assert memmaps is not None and len(memmaps) == 2

    def test_two_symbols_memmap_symbol_index_1_uses_second(self, tmp_path):
        """Off-by-one in symbol_index would pick the wrong representative sample."""
        p0 = _write_ohlcv(tmp_path, "SYM0", n_rows=150, price_offset=100.0)
        p1 = _write_ohlcv(tmp_path, "SYM1", n_rows=150, price_offset=500.0)
        memmap_dir = tmp_path / "mm"
        cfg = _make_config(train_size=60, validation_size=30, test_size=30)
        _, val_df, _, _, _ = _build_pooled_splits(
            cfg,
            _TEST_LOGGER,
            [p0, p1],
            memmap_dir=memmap_dir,
            symbol_index=1,
        )
        # symbol_index=1 → representative sample from SYM1 (close ≥ 500)
        assert val_df["close"].iloc[0] >= 500.0

    def test_pipeline_reset_called_once_per_symbol(self, tmp_path, monkeypatch):
        """Pipeline must be reset between symbols; without this, normalisation
        statistics from symbol N bleed into symbol N+1."""
        reset_calls: list[int] = []

        class _FakePipeline:
            features: ClassVar[list] = []
            feature_configs: ClassVar[list] = []

            def reset(self, symbol_id=None):
                reset_calls.append(1)

            def fit(self, df: pd.DataFrame) -> None:
                pass

            def transform(self, df: pd.DataFrame) -> pd.DataFrame:
                return pd.DataFrame(index=df.index)

        monkeypatch.setattr(
            "trading_rl.data.preparation.resolve_feature_pipeline",
            lambda *_: _FakePipeline(),
        )
        p0 = _write_ohlcv(tmp_path, "SYM0", n_rows=150)
        p1 = _write_ohlcv(tmp_path, "SYM1", n_rows=150)
        p2 = _write_ohlcv(tmp_path, "SYM2", n_rows=150)
        _build_pooled_splits(
            _make_config(),
            _TEST_LOGGER,
            [p0, p1, p2],
            memmap_dir=None,
        )
        assert sum(reset_calls) == 3

    def test_default_pipeline_state_is_returned_without_feature_file(self, tmp_path):
        """#1959: the default pipeline was built inside prepare_data and its
        train statistics were discarded."""
        path = _write_ohlcv(tmp_path, "AAPL", n_rows=150)
        cfg = _make_config(train_size=60, validation_size=30, test_size=30)
        _, _, _, _, state = _build_pooled_splits(
            cfg, _TEST_LOGGER, [path], memmap_dir=None
        )
        assert state

    def test_delegates_to_per_day_splits_when_val_data_paths_set(
        self, tmp_path, monkeypatch
    ):
        calls: list[tuple] = []
        _dummy = pd.DataFrame(
            {"close": [1.0]},
            index=pd.date_range("2020-01-01", periods=1),
        )

        def _fake_per_day(config, logger, train_paths, val_paths, memmap_dir, *a, **kw):
            calls.append((list(train_paths), list(val_paths)))
            return _dummy, _dummy, _dummy, None

        monkeypatch.setattr(
            "trading_rl.data.preparation._build_per_day_splits", _fake_per_day
        )
        p_train = _write_ohlcv(tmp_path, "SYM0", n_rows=150)
        p_val = _write_ohlcv(tmp_path, "VAL0", n_rows=100)
        _build_pooled_splits(
            _make_config(val_data_paths=[p_val]),
            _TEST_LOGGER,
            [p_train],
            memmap_dir=None,
        )
        assert len(calls) == 1
        assert calls[0][0] == [p_train]
        assert calls[0][1] == [p_val]


# ---------------------------------------------------------------------------
# _build_per_day_splits
# ---------------------------------------------------------------------------


def _fake_worker_factory(n_val_rows: int = 10):
    """Return a synchronous drop-in for _per_symbol_worker.

    Writes minimal parquet files to tmp_dir and returns the expected result
    tuple without performing any feature engineering.
    """

    def _worker(args):
        # _WorkerArgs is a dataclass, not a tuple/NamedTuple -- access fields
        # by attribute rather than positional unpacking.
        symbol = args.symbol
        train_indices = args.train_indices
        val_path = args.val_path
        val_index = args.val_index
        tmp_dir_str = args.tmp_dir_str

        tmp_dir = Path(tmp_dir_str)
        train_results = []
        for idx in train_indices:
            entry = None
            if args.memmap_dir_str is None:
                # Real worker contract: without memmaps the transformed day
                # comes back as a tmp parquet the parent trains on.
                train_p = tmp_dir / f"{idx}_train.parquet"
                pd.DataFrame(
                    {"close": [float(idx)]},
                    index=pd.date_range("2019-01-01", periods=1, freq="1min"),
                ).to_parquet(train_p)
                entry = {"train_parquet": str(train_p)}
            train_results.append((idx, entry))

        val_entry = None
        if val_path is not None and val_index is not None:
            idx_val = pd.date_range("2020-01-01", periods=n_val_rows, freq="1min")
            df = pd.DataFrame(
                {"close": np.arange(n_val_rows, dtype=float)},
                index=idx_val,
            )
            mid = n_val_rows // 2
            val_p = tmp_dir / f"{val_index}_val.parquet"
            test_p = tmp_dir / f"{val_index}_test.parquet"
            df.iloc[:mid].to_parquet(val_p)
            df.iloc[mid:].to_parquet(test_p)
            val_entry = {"val": str(val_p), "test": str(test_p)}

        return symbol, train_results, val_entry, val_index, None

    return _worker


def _sync_executor_class():
    """Return a drop-in ProcessPoolExecutor that runs submissions synchronously."""

    class _SyncExecutor:
        def __init__(self, max_workers=None, initializer=None, initargs=()):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def submit(self, fn, *args):
            f: concurrent.futures.Future = concurrent.futures.Future()
            try:
                f.set_result(fn(*args))
            except Exception as exc:
                f.set_exception(exc)
            return f

    return _SyncExecutor


class TestBuildPerDaySplits:
    def test_raises_when_val_symbol_has_no_training_path(self, tmp_path):
        """A val file for MSFT with no MSFT training file must raise immediately."""
        train_path = str(tmp_path / "AAPL_2020-01-01.parquet")
        val_path = str(tmp_path / "MSFT_val.parquet")
        pd.DataFrame({"close": [1.0]}).to_parquet(train_path)
        pd.DataFrame({"close": [1.0]}).to_parquet(val_path)

        cfg = _make_config(train_size=1)
        with pytest.raises(ValueError, match="No training paths for symbol 'MSFT'"):
            _build_per_day_splits(
                cfg,
                _TEST_LOGGER,
                train_paths=[train_path],
                val_paths=[val_path],
                memmap_dir=None,
            )

    def test_multi_day_files_grouped_by_symbol_prefix(self, tmp_path, monkeypatch):
        """AAPL_day1 and AAPL_day2 must both map to the 'AAPL' pipeline group."""
        train1 = str(tmp_path / "AAPL_2020-01-01.parquet")
        train2 = str(tmp_path / "AAPL_2020-01-02.parquet")
        val_p = str(tmp_path / "AAPL_val.parquet")
        for p in [train1, train2, val_p]:
            pd.DataFrame({"close": [1.0]}).to_parquet(p)

        monkeypatch.setattr(
            "trading_rl.data.preparation.ProcessPoolExecutor",
            _sync_executor_class(),
        )
        monkeypatch.setattr(
            "trading_rl.data.preparation._per_symbol_worker",
            _fake_worker_factory(),
        )
        cfg = _make_config(train_size=1)
        # Must not raise — both train files belong to 'AAPL' which matches the val file
        _build_per_day_splits(
            cfg,
            _TEST_LOGGER,
            train_paths=[train1, train2],
            val_paths=[val_p],
            memmap_dir=None,
        )

    def test_val_file_split_50_50_into_val_and_test(self, tmp_path, monkeypatch):
        """Val files must be split exactly in half; a boundary error here
        would leak future data from test into validation."""
        n_val_rows = 20  # fake worker writes exactly this many rows
        train_path = str(tmp_path / "AAPL_train.parquet")
        val_path = str(tmp_path / "AAPL_val.parquet")
        pd.DataFrame({"close": [1.0]}).to_parquet(train_path)
        pd.DataFrame({"close": [1.0]}).to_parquet(val_path)

        monkeypatch.setattr(
            "trading_rl.data.preparation.ProcessPoolExecutor",
            _sync_executor_class(),
        )
        monkeypatch.setattr(
            "trading_rl.data.preparation._per_symbol_worker",
            _fake_worker_factory(n_val_rows=n_val_rows),
        )
        cfg = _make_config(train_size=1)
        _, val_df, test_df, _, _ = _build_per_day_splits(
            cfg,
            _TEST_LOGGER,
            train_paths=[train_path],
            val_paths=[val_path],
            memmap_dir=None,
        )
        assert len(val_df) == n_val_rows // 2
        assert len(test_df) == n_val_rows // 2

    def test_memmap_results_ordered_by_original_train_index(
        self, tmp_path, monkeypatch
    ):
        """Memmaps must be assembled in original train_paths order, not worker
        completion order.  Out-of-order assembly would silently assign the wrong
        data to a symbol slot in the streaming env."""
        sym_a_train1 = str(tmp_path / "AAPL_2020-01-01.parquet")
        sym_a_train2 = str(tmp_path / "AAPL_2020-01-02.parquet")
        sym_b_train = str(tmp_path / "MSFT_2020-01-01.parquet")
        sym_a_val = str(tmp_path / "AAPL_val.parquet")
        sym_b_val = str(tmp_path / "MSFT_val.parquet")
        for p in [sym_a_train1, sym_a_train2, sym_b_train, sym_a_val, sym_b_val]:
            pd.DataFrame({"close": [1.0]}).to_parquet(p)

        memmap_dir = tmp_path / "mm"

        # Fake worker that writes memmaps
        from trading_rl.data_loading import save_symbol_memmap

        def _worker_with_memmap(args):
            # _WorkerArgs is a dataclass, not a tuple/NamedTuple -- access
            # fields by attribute rather than positional unpacking.
            symbol = args.symbol
            train_indices = args.train_indices
            train_paths_sym = args.train_paths_sym
            val_path = args.val_path
            val_index = args.val_index
            memmap_dir_str = args.memmap_dir_str
            tmp_dir_str = args.tmp_dir_str

            from pathlib import Path as P

            import numpy as _np
            import pandas as _pd

            mm_dir = P(memmap_dir_str)
            tmp_dir_p = P(tmp_dir_str)

            train_results = []
            for orig_idx, _ in zip(train_indices, train_paths_sym, strict=False):
                n = 20
                df_tr = _pd.DataFrame(
                    {"close": _np.full(n, float(orig_idx + 1) * 100)},
                    index=_pd.date_range("2020-01-01", periods=n, freq="1min"),
                )
                mp = save_symbol_memmap(
                    df_tr, mm_dir, prefix=str(orig_idx), symbol=symbol
                )
                train_results.append(
                    (
                        orig_idx,
                        {
                            "data_path": str(mp.data_path),
                            "index_path": str(mp.index_path),
                            "n_rows": mp.n_rows,
                            "columns": mp.columns,
                            "symbol": mp.symbol,
                        },
                    )
                )

            val_entry = None
            if val_path is not None and val_index is not None:
                df_v = _pd.DataFrame(
                    {"close": _np.arange(10, dtype=float)},
                    index=_pd.date_range("2020-01-01", periods=10, freq="1min"),
                )
                vp = tmp_dir_p / f"{val_index}_val.parquet"
                tp = tmp_dir_p / f"{val_index}_test.parquet"
                df_v.iloc[:5].to_parquet(vp)
                df_v.iloc[5:].to_parquet(tp)
                val_entry = {"val": str(vp), "test": str(tp)}

            return symbol, train_results, val_entry, val_index, None

        monkeypatch.setattr(
            "trading_rl.data.preparation.ProcessPoolExecutor",
            _sync_executor_class(),
        )
        monkeypatch.setattr(
            "trading_rl.data.preparation._per_symbol_worker",
            _worker_with_memmap,
        )
        cfg = _make_config(train_size=20, validation_size=5, test_size=5)
        _, _, _, memmaps, _ = _build_per_day_splits(
            cfg,
            _TEST_LOGGER,
            train_paths=[sym_a_train1, sym_a_train2, sym_b_train],
            val_paths=[sym_a_val, sym_b_val],
            memmap_dir=memmap_dir,
        )

        # Exactly one memmap per train file, ordered by original index
        assert memmaps is not None
        assert len(memmaps) == 3
        # Verify ordering: memmap[0] has close values near 100, memmap[2] near 300
        data0 = np.load(memmaps[0].data_path, mmap_mode="r")
        data2 = np.load(memmaps[2].data_path, mmap_mode="r")
        close_col_0 = list(memmaps[0].columns).index("close")
        close_col_2 = list(memmaps[2].columns).index("close")
        assert data0[0, close_col_0] == pytest.approx(100.0)
        assert data2[0, close_col_2] == pytest.approx(300.0)

    def test_two_symbols_separate_val_files(self, tmp_path, monkeypatch):
        """Each symbol's val file must be transformed by its own symbol pipeline,
        not a cross-symbol one."""
        train_a = str(tmp_path / "AAPL_train.parquet")
        train_b = str(tmp_path / "MSFT_train.parquet")
        val_a = str(tmp_path / "AAPL_val.parquet")
        val_b = str(tmp_path / "MSFT_val.parquet")
        for p in [train_a, train_b, val_a, val_b]:
            pd.DataFrame({"close": [1.0]}).to_parquet(p)

        n_per = 12
        monkeypatch.setattr(
            "trading_rl.data.preparation.ProcessPoolExecutor",
            _sync_executor_class(),
        )
        monkeypatch.setattr(
            "trading_rl.data.preparation._per_symbol_worker",
            _fake_worker_factory(n_val_rows=n_per),
        )
        cfg = _make_config(train_size=1)
        _, val_df, test_df, _, _ = _build_per_day_splits(
            cfg,
            _TEST_LOGGER,
            train_paths=[train_a, train_b],
            val_paths=[val_a, val_b],
            memmap_dir=None,
        )
        # In non-memmap mode both symbols' val/test are concatenated
        assert len(val_df) == n_per  # 6 per symbol × 2
        assert len(test_df) == n_per


def test_per_day_train_sample_follows_the_eval_symbol(tmp_path, monkeypatch):
    """With symbol_index=1 the train sample must be MSFT's, like val/test."""
    from trading_rl.data_loading import save_symbol_memmap

    paths = {
        name: str(tmp_path / f"{name}.parquet")
        for name in ("AAPL_train", "MSFT_train", "AAPL_val", "MSFT_val")
    }
    for p in paths.values():
        pd.DataFrame({"close": [1.0]}).to_parquet(p)

    def _worker(args):
        index = pd.date_range("2020-01-01", periods=20, freq="1min")
        results = []
        for orig_idx in args.train_indices:
            df = pd.DataFrame(
                {"close": np.full(20, 100.0 * (orig_idx + 1))}, index=index
            )
            mp = save_symbol_memmap(
                df, Path(args.memmap_dir_str), str(orig_idx), symbol=args.symbol
            )
            results.append(
                (
                    orig_idx,
                    {
                        "data_path": str(mp.data_path),
                        "index_path": str(mp.index_path),
                        "n_rows": mp.n_rows,
                        "columns": mp.columns,
                        "symbol": mp.symbol,
                    },
                )
            )
        val = pd.DataFrame({"close": np.arange(10.0)}, index=index[:10])
        vp = Path(args.tmp_dir_str) / f"{args.val_index}_val.parquet"
        tp = Path(args.tmp_dir_str) / f"{args.val_index}_test.parquet"
        val.iloc[:5].to_parquet(vp)
        val.iloc[5:].to_parquet(tp)
        return (
            args.symbol,
            results,
            {"val": str(vp), "test": str(tp)},
            args.val_index,
            None,
        )

    monkeypatch.setattr(
        "trading_rl.data.preparation.ProcessPoolExecutor", _sync_executor_class()
    )
    monkeypatch.setattr("trading_rl.data.preparation._per_symbol_worker", _worker)
    train_df, _, _, _, _ = _build_per_day_splits(
        _make_config(train_size=20, validation_size=5, test_size=5),
        _TEST_LOGGER,
        train_paths=[paths["AAPL_train"], paths["MSFT_train"]],
        val_paths=[paths["AAPL_val"], paths["MSFT_val"]],
        memmap_dir=tmp_path / "mm",
        symbol_index=1,
    )

    assert train_df["close"].iloc[0] == pytest.approx(200.0)


@pytest.mark.parametrize("folder", ["{s}", "flat"])
def test_per_day_cache_hit_train_sample_follows_rotated_symbol(
    tmp_path, monkeypatch, folder
) -> None:
    """On a prepared-cache hit the train-eval sample must come from the same
    symbol as the rotated val/test, not from the symbol that built the cache.

    Also with day files outside per-symbol folders: the symbol is the filename
    prefix, not the parent folder (#1603)."""
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd

    from trading_rl.data import preparation as prep
    from trading_rl.data_loading import MemmapPaths

    prepared = tmp_path / "prepared"
    memmap = tmp_path / "memmap"
    prepared.mkdir()
    memmap.mkdir()
    syms = ["AAA", "BBB"]
    idx = pd.date_range("2024-01-01", periods=10, freq="s")
    mps = []
    for k, s in enumerate(syms):
        pd.DataFrame({"x": [float(k)] * 10}, index=idx).to_parquet(
            prepared / f"val_{s}_prepared.parquet"
        )
        pd.DataFrame({"x": [float(k)] * 10}, index=idx).to_parquet(
            prepared / f"test_{s}_prepared.parquet"
        )
        np.save(memmap / f"{s}.npy", np.full((10, 1), float(k), dtype="float32"))
        np.save(memmap / f"{s}_idx.npy", idx.as_unit("ns").asi8)
        mps.append(
            MemmapPaths(memmap / f"{s}.npy", memmap / f"{s}_idx.npy", 10, ["x"], s)
        )
    cached_train = pd.DataFrame({"x": [0.0] * 10}, index=idx)

    monkeypatch.setattr(prep, "_prepared_cache_compatible", lambda *a, **k: True)
    monkeypatch.setattr(prep, "_load_prepared_pipeline_state", lambda *a, **k: {})
    monkeypatch.setattr(
        prep,
        "load_prepared_splits",
        lambda d: {"train": cached_train, "val": cached_train, "test": cached_train},
    )
    monkeypatch.setattr(prep, "load_memmap_paths", lambda *a, **k: mps)
    monkeypatch.setattr(prep, "memmap_limits", lambda d: (None, None))
    monkeypatch.setattr(prep, "_record_eval_symbol", lambda *a, **k: None)
    monkeypatch.setattr(prep, "_make_dataset", lambda tr, va, te, *a, **k: (tr, va, te))
    data = SimpleNamespace(
        lazy_load=True,
        prepared_data_dir=str(prepared),
        memmap_dir=str(memmap),
        data_paths=[f"/x/{folder.format(s=s)}/{s}_train.parquet" for s in syms],
        val_data_paths=[f"/x/{folder.format(s=s)}/{s}_val.parquet" for s in syms],
        eval_symbol_selection="rotated",
        train_size=None,
        validation_size=None,
        test_size=None,
    )
    cfg = SimpleNamespace(data=data, seed=1)
    train, val, _ = prep.build_prepared_dataset(
        cfg, SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    )
    assert float(val.iloc[0]["x"]) == 1.0
    assert float(train.iloc[0]["x"]) == 1.0


def test_per_day_cache_hit_pipeline_state_follows_rotated_symbol(
    tmp_path, monkeypatch
) -> None:
    """#1890: on a rotated cache hit the top-level scaler state must be the
    eval symbol's, as a fresh build returns, not the building run's."""
    from types import SimpleNamespace

    from trading_rl.data import preparation as prep
    from trading_rl.data.loading import with_symbol_states
    from trading_rl.data_loading import MemmapPaths

    prepared = tmp_path / "prepared"
    memmap = tmp_path / "memmap"
    prepared.mkdir()
    memmap.mkdir()
    syms = ["AAA", "BBB"]
    idx = pd.date_range("2024-01-01", periods=10, freq="s")
    mps = []
    for k, s in enumerate(syms):
        for split in ("val", "test"):
            pd.DataFrame({"x": [float(k)] * 10}, index=idx).to_parquet(
                prepared / f"{split}_{s}_prepared.parquet"
            )
        np.save(memmap / f"{s}.npy", np.full((10, 1), float(k), dtype="float32"))
        np.save(memmap / f"{s}_idx.npy", idx.as_unit("ns").asi8)
        mps.append(
            MemmapPaths(memmap / f"{s}.npy", memmap / f"{s}_idx.npy", 10, ["x"], s)
        )
    by_symbol = {
        "AAA": {"feature_x": {"mean": 1.0, "var": 1.0}},
        "BBB": {"feature_x": {"mean": 2.0, "var": 4.0}},
    }
    # Cache built by a run whose eval symbol was AAA.
    cached_state = with_symbol_states(by_symbol["AAA"], by_symbol)
    cached = pd.DataFrame({"x": [0.0] * 10}, index=idx)
    captured = {}

    monkeypatch.setattr(prep, "_prepared_cache_compatible", lambda *a, **k: True)
    monkeypatch.setattr(
        prep, "_load_prepared_pipeline_state", lambda *a, **k: cached_state
    )
    monkeypatch.setattr(
        prep,
        "load_prepared_splits",
        lambda d: {"train": cached, "val": cached, "test": cached},
    )
    monkeypatch.setattr(prep, "load_memmap_paths", lambda *a, **k: mps)
    monkeypatch.setattr(prep, "memmap_limits", lambda d: (None, None))
    monkeypatch.setattr(prep, "_record_eval_symbol", lambda *a, **k: None)
    monkeypatch.setattr(
        prep,
        "_make_dataset",
        lambda tr, va, te, cfg, mp, state: captured.setdefault("state", state),
    )
    data = SimpleNamespace(
        lazy_load=True,
        prepared_data_dir=str(prepared),
        memmap_dir=str(memmap),
        data_paths=[f"/x/{s}_train.parquet" for s in syms],
        val_data_paths=[f"/x/{s}_val.parquet" for s in syms],
        eval_symbol_selection="rotated",
        train_size=None,
        validation_size=None,
        test_size=None,
    )
    prep.build_prepared_dataset(
        SimpleNamespace(data=data, seed=1),
        SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
    )
    assert captured["state"] == with_symbol_states(by_symbol["BBB"], by_symbol)


def test_per_day_without_memmap_trains_on_the_training_days(tmp_path, monkeypatch):
    """#1250: without memmap_dir, train_df was symbol 0's validation half."""
    from trading_rl.data.preparation import build_prepared_dataset

    rng = np.random.default_rng(0)

    def _lob(day: str) -> pd.DataFrame:
        n = 400
        bid = 100 + np.cumsum(rng.normal(0, 0.01, n)).round(2)
        return pd.DataFrame(
            {
                "bid_px_00": bid,
                "ask_px_00": bid + 0.01,
                "bid_sz_00": rng.integers(1, 500, n).astype(float),
                "ask_sz_00": rng.integers(1, 500, n).astype(float),
            },
            index=pd.date_range(f"{day} 14:30", periods=n, freq="100ms"),
        )

    (tmp_path / "AAPL").mkdir()
    train_p = tmp_path / "AAPL" / "AAPL_2026-02-25_raw.parquet"
    val_p = tmp_path / "AAPL" / "AAPL_2026-03-02_raw.parquet"
    _lob("2026-02-25").to_parquet(train_p)
    _lob("2026-03-02").to_parquet(val_p)
    feature_yaml = tmp_path / "f.yaml"
    feature_yaml.write_text(
        "features:\n  - name: bp\n    feature_type: book_pressure\n"
        "    params: {level: 0}\n"
    )
    data = types.SimpleNamespace(
        data_paths=[str(train_p)],
        val_data_paths=[str(val_p)],
        feature_config=str(feature_yaml),
        feature_groups=None,
        filter_lob_levels=None,
        filter_lob_keep_trades=False,
        max_rows_per_file=None,
        warmup_rows=0,
        feature_cache_dir=None,
        n_workers=1,
        symbols=None,
        train_size=None,
        validation_size=None,
        test_size=None,
        lazy_load=False,
        prepared_data_dir=None,
        memmap_dir=None,
        eval_symbol_selection="first",
    )
    cfg = types.SimpleNamespace(
        data=data,
        env=types.SimpleNamespace(
            mode="hft", backend="streaming", price_column="close", feature_columns=None
        ),
        logging=types.SimpleNamespace(log_dir=str(tmp_path / "logs")),
        seed=0,
    )
    monkeypatch.setattr(
        "trading_rl.data.preparation.ProcessPoolExecutor", _sync_executor_class()
    )

    ds = build_prepared_dataset(cfg, _TEST_LOGGER)

    assert set(ds.train_df.index.normalize().unique()) == {pd.Timestamp("2026-02-25")}
    assert len(ds.train_df) == 400
    assert ds.train_df.index.max() < ds.val_df.index.min()


def test_per_day_val_half_drops_the_cold_start_warmup(tmp_path, monkeypatch):
    """#1411: each val file starts a cold session, like every training day."""
    from trading_rl.data.preparation import build_prepared_dataset

    n = 400
    bid = 100 + np.arange(n) * 0.01

    def _lob(day: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "bid_px_00": bid,
                "ask_px_00": bid + 0.01,
                "bid_sz_00": np.full(n, 100.0),
                "ask_sz_00": np.full(n, 100.0),
            },
            index=pd.date_range(f"{day} 14:30", periods=n, freq="100ms"),
        )

    (tmp_path / "AAPL").mkdir()
    train_p = tmp_path / "AAPL" / "AAPL_2026-02-25_raw.parquet"
    val_p = tmp_path / "AAPL" / "AAPL_2026-03-02_raw.parquet"
    _lob("2026-02-25").to_parquet(train_p)
    _lob("2026-03-02").to_parquet(val_p)
    feature_yaml = tmp_path / "f.yaml"
    feature_yaml.write_text(
        "features:\n  - name: bp\n    feature_type: book_pressure\n"
        "    params: {level: 0}\n"
    )
    data = types.SimpleNamespace(
        data_paths=[str(train_p)],
        val_data_paths=[str(val_p)],
        feature_config=str(feature_yaml),
        feature_groups=None,
        filter_lob_levels=None,
        filter_lob_keep_trades=False,
        max_rows_per_file=None,
        warmup_rows=20,
        feature_cache_dir=None,
        n_workers=1,
        symbols=None,
        train_size=None,
        validation_size=None,
        test_size=None,
        lazy_load=False,
        prepared_data_dir=None,
        memmap_dir=None,
        eval_symbol_selection="first",
    )
    cfg = types.SimpleNamespace(
        data=data,
        env=types.SimpleNamespace(
            mode="hft", backend="streaming", price_column="close", feature_columns=None
        ),
        logging=types.SimpleNamespace(log_dir=str(tmp_path / "logs")),
        seed=0,
    )
    monkeypatch.setattr(
        "trading_rl.data.preparation.ProcessPoolExecutor", _sync_executor_class()
    )

    ds = build_prepared_dataset(cfg, _TEST_LOGGER)

    # 400 rows -> 200 val / 200 test; the val half loses its 20 warm-up rows.
    assert len(ds.val_df) == 180
    assert len(ds.test_df) == 200


def test_per_day_per_symbol_files_carry_the_dataset_annualization(
    tmp_path, monkeypatch
):
    """#1874: the per-symbol val/test files were written before the dataset
    factor was stamped, so evaluate --per-symbol inferred 3024 from the half
    day of 24/7 hourly data instead of the training-time 8760."""
    from trading_rl.data_loading import save_symbol_memmap
    from trading_rl.evaluation.report import _periods_per_year_from_index

    paths = {
        name: str(tmp_path / f"{name}.parquet") for name in ("BTC_train", "BTC_val")
    }
    for p in paths.values():
        pd.DataFrame({"close": [1.0]}).to_parquet(p)

    def _worker(args):
        train_index = pd.date_range("2026-01-01", periods=24, freq="h", tz="UTC")
        df = pd.DataFrame({"close": np.linspace(100, 101, 24)}, index=train_index)
        mp = save_symbol_memmap(df, Path(args.memmap_dir_str), "0", symbol="BTC")
        entry = {
            "data_path": str(mp.data_path),
            "index_path": str(mp.index_path),
            "n_rows": mp.n_rows,
            "columns": mp.columns,
            "symbol": mp.symbol,
        }
        day = pd.DataFrame(
            {"close": np.linspace(100, 101, 24)},
            index=pd.date_range("2026-01-02", periods=24, freq="h", tz="UTC"),
        )
        vp = Path(args.tmp_dir_str) / f"{args.val_index}_val.parquet"
        tp = Path(args.tmp_dir_str) / f"{args.val_index}_test.parquet"
        day.iloc[:12].to_parquet(vp)
        day.iloc[12:].to_parquet(tp)
        return (
            args.symbol,
            [(0, entry)],
            {"val": str(vp), "test": str(tp)},
            args.val_index,
            None,
        )

    monkeypatch.setattr(
        "trading_rl.data.preparation.ProcessPoolExecutor", _sync_executor_class()
    )
    monkeypatch.setattr("trading_rl.data.preparation._per_symbol_worker", _worker)
    prepared_dir = tmp_path / "prepared"
    _, val_df, test_df, _, _ = _build_per_day_splits(
        _make_config(train_size=24, validation_size=None, test_size=None),
        _TEST_LOGGER,
        train_paths=[paths["BTC_train"]],
        val_paths=[paths["BTC_val"]],
        memmap_dir=tmp_path / "mm",
        prepared_dir=prepared_dir,
    )

    assert _periods_per_year_from_index(val_df) == 8760
    assert _periods_per_year_from_index(test_df) == 8760
    for split in ("val", "test"):
        on_disk = pd.read_parquet(prepared_dir / f"{split}_BTC_prepared.parquet")
        assert _periods_per_year_from_index(on_disk) == 8760


def test_per_day_per_symbol_files_carry_their_own_annualization(tmp_path, monkeypatch):
    """#1946: every per-symbol val/test file was stamped with the building
    run's eval-symbol factor, so a rotated cache hit annualized another
    symbol with it while a fresh build for that symbol inferred its own."""
    from trading_rl.data_loading import save_symbol_memmap
    from trading_rl.evaluation.report import _periods_per_year_from_index

    # Different event rates per symbol give different inferred factors.
    freqs = {"AAA": "h", "BBB": "30min"}
    paths = {
        f"{s}_{kind}": str(tmp_path / f"{s}_{kind}.parquet")
        for s in freqs
        for kind in ("train", "val")
    }
    for p in paths.values():
        pd.DataFrame({"close": [1.0]}).to_parquet(p)

    def _worker(args):
        freq = freqs[args.symbol]
        train_index = pd.date_range("2026-01-01", "2026-01-01 23:59", freq=freq)
        train_index = train_index.tz_localize("UTC")
        df = pd.DataFrame({"close": 100.0}, index=train_index)
        mp = save_symbol_memmap(
            df, Path(args.memmap_dir_str), args.symbol, symbol=args.symbol
        )
        entry = {
            "data_path": str(mp.data_path),
            "index_path": str(mp.index_path),
            "n_rows": mp.n_rows,
            "columns": mp.columns,
            "symbol": mp.symbol,
        }
        day_index = pd.date_range("2026-01-02", "2026-01-02 23:59", freq=freq, tz="UTC")
        day = pd.DataFrame({"close": 100.0}, index=day_index)
        mid = len(day) // 2
        vp = Path(args.tmp_dir_str) / f"{args.val_index}_val.parquet"
        tp = Path(args.tmp_dir_str) / f"{args.val_index}_test.parquet"
        day.iloc[:mid].to_parquet(vp)
        day.iloc[mid:].to_parquet(tp)
        train_idx = 0 if args.symbol == "AAA" else 1
        return (
            args.symbol,
            [(train_idx, entry)],
            {"val": str(vp), "test": str(tp)},
            args.val_index,
            None,
        )

    monkeypatch.setattr(
        "trading_rl.data.preparation.ProcessPoolExecutor", _sync_executor_class()
    )
    monkeypatch.setattr("trading_rl.data.preparation._per_symbol_worker", _worker)

    def _build(symbol_index: int, name: str):
        prepared_dir = tmp_path / f"prepared_{name}"
        _, val_df, _, _, _ = _build_per_day_splits(
            _make_config(train_size=None, validation_size=None, test_size=None),
            _TEST_LOGGER,
            train_paths=[paths["AAA_train"], paths["BBB_train"]],
            val_paths=[paths["AAA_val"], paths["BBB_val"]],
            memmap_dir=tmp_path / f"mm_{name}",
            symbol_index=symbol_index,
            prepared_dir=prepared_dir,
        )
        return prepared_dir, val_df

    built_by_aaa, _ = _build(0, "aaa")
    _, fresh_bbb_val = _build(1, "bbb")

    fresh = _periods_per_year_from_index(fresh_bbb_val)
    assert fresh == 2 * 8760
    for split in ("val", "test"):
        on_disk = pd.read_parquet(built_by_aaa / f"{split}_BBB_prepared.parquet")
        assert _periods_per_year_from_index(on_disk) == fresh
        aaa = pd.read_parquet(built_by_aaa / f"{split}_AAA_prepared.parquet")
        assert _periods_per_year_from_index(aaa) == 8760
