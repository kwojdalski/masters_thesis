"""Regression tests for small fixes in scripts/ (#997, #1025)."""

from pathlib import Path

from scripts import compare_equity_curves, diff_scenarios


def test_diff_scenarios_distinguishes_equal_length_path_lists():
    """Issue #1025."""
    a = diff_scenarios._flatten(
        {"data": {"data_paths": ["a_2026-02-25", "b_2026-02-25"]}}
    )
    b = diff_scenarios._flatten(
        {"data": {"data_paths": ["a_2026-03-09", "b_2026-03-09"]}}
    )
    assert a["data.data_paths"] != b["data.data_paths"]
    assert a["data.data_paths"].startswith("[2 paths")


def test_compare_equity_curves_reads_per_symbol_csv(tmp_path: Path):
    """Issue #997."""
    name = "val_META_portfolio_value_plot.csv"
    assert compare_equity_curves._csv_path(tmp_path, "val", "META") == tmp_path / name
    nested = tmp_path / "per_symbol" / "META" / name
    nested.parent.mkdir(parents=True)
    nested.write_text("Run,Portfolio_Value\n")
    assert compare_equity_curves._csv_path(tmp_path, "val", "META") == nested


def test_downsample_keeps_the_last_whole_book_row(tmp_path: Path):
    """X21: a level emptied late in a bin kept an earlier event's price."""
    import numpy as np
    import pandas as pd

    from scripts import downsample_to_1s

    idx = pd.to_datetime(
        ["2026-03-02 14:30:00.1", "2026-03-02 14:30:00.9", "2026-03-02 14:30:01.5"]
    )
    df = pd.DataFrame(
        {
            "bid_px_00": [100.0, 100.1, 100.2],
            "ask_px_00": [100.2, 100.3, 100.4],
            "bid_px_01": [99.9, np.nan, 100.1],
        },
        index=idx,
    )
    src, dst = tmp_path / "in.parquet", tmp_path / "out.parquet"
    df.to_parquet(src)

    downsample_to_1s._resample_file(src, dst, "1s")
    out = pd.read_parquet(dst)

    assert out["bid_px_00"].tolist() == [100.1, 100.2]
    assert np.isnan(out["bid_px_01"].iloc[0])


def test_downsample_keeps_chronological_events_and_whole_trades(tmp_path: Path):
    import pandas as pd

    from scripts import downsample_to_1s

    idx = pd.to_datetime(
        [
            "2026-03-02 14:30:00.9",
            "2026-03-02 14:30:00.1",
            "2026-03-02 14:30:00.1",
            "2026-03-02 14:30:02.5",
        ]
    )
    df = pd.DataFrame(
        {
            "bid_px_00": [None, 100.0, 100.0, 102.0],
            "ask_px_00": [None, 101.0, 101.0, 103.0],
            "action": ["R", "T", "T", "A"],
            "side": [None, "B", None, "A"],
            "size": [0, 4, 6, 3],
            "price": [None, 100.0, 101.0, 103.0],
        },
        index=idx,
    )
    src, dst = tmp_path / "in.parquet", tmp_path / "out.parquet"
    df.to_parquet(src)

    downsample_to_1s._resample_file(src, dst, "1s")
    out = pd.read_parquet(dst)

    assert out.index.tolist() == idx[[0, 3]].floor("s").tolist()
    first, second = out.iloc[0], out.iloc[1]
    assert pd.isna(first["bid_px_00"]) and pd.isna(first["ask_px_00"])
    assert pd.isna(first["side"])
    assert (first["action"], first["size"], first["price"]) == ("T", 6, 101.0)
    assert first["trade_volume"] == 10
    assert (second["action"], second["side"], second["size"]) == ("A", "A", 3)


def test_split_parquet_picks_widest_range_over_single_day(tmp_path: Path, monkeypatch):
    """X22: a single-day file's "raw" part was read as its end date."""
    from scripts import split_parquet_by_day

    names = [
        "AAPL_2026-02-25_2026-03-03_raw_mbp-10_us_hours.parquet",
        "AAPL_2026-02-25_raw_mbp-10_us_hours.parquet",
    ]
    for name in names:
        (tmp_path / name).touch()
    monkeypatch.setattr(split_parquet_by_day, "SOURCE_DIR", tmp_path)

    assert split_parquet_by_day.find_source("AAPL") == tmp_path / names[0]


def test_compare_equity_curves_keeps_final_step_and_skips_empty(tmp_path: Path):
    """X20: the stride dropped the final step; an empty CSV raised IndexError."""
    import pandas as pd

    name = "test_AAPL_portfolio_value_plot.csv"
    full, empty = tmp_path / "full", tmp_path / "empty"
    full.mkdir()
    empty.mkdir()
    pd.DataFrame(
        {"Steps": range(5), "Run": "Deterministic", "Portfolio_Value": range(5)}
    ).to_csv(full / name, index=False)
    pd.DataFrame(columns=["Steps", "Run", "Portfolio_Value"]).to_csv(
        empty / name, index=False
    )

    merged = compare_equity_curves.build_merged_df(
        [(str(empty), "empty"), (str(full), "agent")], "AAPL", "test", stride=3
    )

    assert sorted(merged["Steps"]) == [0, 3, 4]


def test_validate_per_symbol_formats_only_prices_as_dollars():
    """Issue #1097: size/volume columns were printed as dollar price ranges."""
    import pandas as pd

    from scripts import validate_per_symbol as vps

    df = pd.DataFrame({"symbol": ["A", "A", "B", "B"], "size": [1.0, 3.0, 10.0, 30.0]})
    res = vps.analyze_column_by_symbol(df, "size")
    text = vps.format_per_symbol_analysis(res) + vps.compare_symbol_ranges(res)
    assert "$" not in text
    assert "Price range" not in text

    df["price"] = df["size"]
    text = vps.format_per_symbol_analysis(vps.analyze_column_by_symbol(df, "price"))
    assert "Price range: $" in text


def test_validate_per_symbol_reads_every_symbol_file(tmp_path: Path):
    """Issue #1304: pooled dirs keep one file per symbol next to a bare one."""
    import pandas as pd

    from scripts import validate_per_symbol as vps

    for sym in ("AAPL", "MSFT"):
        pd.DataFrame({"price": [1.0, 2.0]}).to_parquet(
            tmp_path / f"val_{sym}_prepared.parquet"
        )
    pd.DataFrame({"price": [9.0]}).to_parquet(tmp_path / "val_prepared.parquet")

    df = vps.load_split(tmp_path, "val")

    assert sorted(df["symbol"].unique()) == ["AAPL", "MSFT"]
    assert len(df) == 4
    assert vps.load_split(tmp_path, "test") is None


def test_fetch_crypto_reports_the_pickle_gym_trading_env_writes():
    """Issue #1112: the script looked for .parquet; the library writes .pkl."""
    from scripts import fetch_crypto

    assert (
        fetch_crypto.downloaded_filename("binance", "BTC/USDT", "1h")
        == "binance-BTCUSDT-1h.pkl"
    )


def test_fetch_stocks_exits_nonzero_when_a_symbol_fails(monkeypatch, tmp_path):
    """Issue #1113: every symbol could fail and the process still exited 0."""
    from typer.testing import CliRunner

    import trading_rl.data_fetchers as data_fetchers
    import trading_rl.data_fetchers.download_tracker as download_tracker
    from scripts import fetch_stocks

    monkeypatch.setattr(fetch_stocks, "check_api_key", lambda: "key")
    monkeypatch.setattr(data_fetchers, "StockDataFetcher", lambda **_: object())
    monkeypatch.setattr(download_tracker, "DownloadTracker", lambda **_: object())
    monkeypatch.setattr(
        fetch_stocks,
        "download_single_symbol",
        lambda _f, _t, symbol, *a, **k: {
            "symbol": symbol,
            "status": "failed",
            "error": "boom",
            "rows": 0,
        },
    )

    result = CliRunner().invoke(
        fetch_stocks.app,
        [
            "download-stocks",
            "--symbols",
            "AAPL",
            "--sequential",
            "--output",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 1

    cfg = tmp_path / "batch.yaml"
    cfg.write_text("downloads:\n  - symbols: [AAPL]\n    start_date: '2026-01-01'\n")
    result = CliRunner().invoke(fetch_stocks.app, ["batch", "--config", str(cfg)])
    assert result.exit_code == 1


def test_download_thesis_data_splits_per_day_and_checks_daily_files(
    monkeypatch, tmp_path
):
    """Issue #1114: the wrapper never produced the daily files scenarios read."""
    from typer.testing import CliRunner

    from scripts import download_thesis_stock_data as dl

    commands: list[list[str]] = []
    monkeypatch.setattr(dl, "run_command", lambda cmd, *, dry_run: commands.append(cmd))
    result = CliRunner().invoke(dl.app, ["--output", str(tmp_path), "--dry-run"])
    assert result.exit_code == 0, result.output

    split = [c for c in commands if "scripts/split_parquet_by_day.py" in c]
    assert len(split) == 1
    assert split[0][split[0].index("--source-dir") + 1] == str(tmp_path)

    job = dl.THESIS_DOWNLOADS[0]
    daily = job.daily_files(Path("data/raw/stocks"))
    assert (
        Path(
            f"data/raw/stocks/daily/{job.symbol}/"
            f"{job.symbol}_2026-03-02_raw_mbp-10_us_hours.parquet"
        )
        in daily
    )
    assert "missing" in result.output


def test_split_parquet_writes_under_given_dirs(tmp_path: Path):
    """Issue #1114: split_symbol takes the source/output dirs from the caller."""
    import pandas as pd

    from scripts import split_parquet_by_day

    idx = pd.to_datetime(["2026-02-25 15:00", "2026-02-26 15:00"], utc=True)
    pd.DataFrame({"x": [1, 2]}, index=idx).to_parquet(
        tmp_path / "AAPL_2026-02-25_2026-02-26_raw_mbp-10_us_hours.parquet"
    )
    written = split_parquet_by_day.split_symbol(
        "AAPL", source_dir=tmp_path, out_dir=tmp_path / "daily"
    )
    assert [p.name for p in written] == [
        "AAPL_2026-02-25_raw_mbp-10_us_hours.parquet",
        "AAPL_2026-02-26_raw_mbp-10_us_hours.parquet",
    ]
    assert all(p.parent == tmp_path / "daily" / "AAPL" for p in written)


def test_split_parquet_splits_every_source_window(tmp_path: Path):
    """Issue #1353: an earlier window is split even if a later one exists."""
    import pandas as pd

    from scripts import split_parquet_by_day

    for name, day in [
        ("AAPL_2026-02-25_2026-03-03", "2026-03-02 15:00"),
        ("AAPL_2026-01-05_2026-01-09", "2026-01-06 15:00"),
    ]:
        idx = pd.to_datetime([day], utc=True)
        pd.DataFrame({"x": [1]}, index=idx).to_parquet(
            tmp_path / f"{name}_raw_mbp-10_us_hours.parquet"
        )
    written = split_parquet_by_day.split_symbol(
        "AAPL", source_dir=tmp_path, out_dir=tmp_path / "daily"
    )
    assert sorted(p.name[5:15] for p in written) == ["2026-01-06", "2026-03-02"]


def test_filter_us_hours_closes_at_1300_on_early_close_days():
    """Issue #1354: half-day after-hours rows are not regular session."""
    import pandas as pd

    from scripts.filter_us_hours import filter_us_trading_hours

    idx = pd.to_datetime(
        [
            "2026-11-27 17:59",  # 12:59 ET, half day: kept
            "2026-11-27 18:30",  # 13:30 ET, half day: dropped
            "2026-11-30 18:30",  # 13:30 ET, normal day: kept
        ],
        utc=True,
    )
    out = filter_us_trading_hours(pd.DataFrame({"x": [1, 2, 3]}, index=idx))
    assert list(out["x"]) == [1, 3]


def test_failed_drive_download_keeps_the_existing_file(tmp_path: Path, monkeypatch):
    """Issue #1274: a failed transfer must not truncate a good local copy."""
    import sys
    import types

    import pytest

    from scripts import download_stocks_from_gdrive as gd

    class _Failing:
        def __init__(self, fh, request):
            fh.write(b"partial")

        def next_chunk(self):
            raise RuntimeError("HTTP 403")

    http = types.ModuleType("googleapiclient.http")
    http.MediaIoBaseDownload = _Failing
    monkeypatch.setitem(sys.modules, "googleapiclient", types.ModuleType("g"))
    monkeypatch.setitem(sys.modules, "googleapiclient.http", http)
    service = types.SimpleNamespace(
        files=lambda: types.SimpleNamespace(get_media=lambda fileId: None)
    )
    dest = tmp_path / "AAPL.parquet"
    dest.write_bytes(b"good")

    with pytest.raises(RuntimeError):
        gd.download_file_via_api(service, "id", dest)

    assert dest.read_bytes() == b"good"
    assert list(tmp_path.iterdir()) == [dest]


def test_fetch_stocks_empty_result_is_a_failure_and_not_recorded(tmp_path):
    """Issue #1303: no rows means no file; do not report success."""
    import types

    import pandas as pd

    from scripts import fetch_stocks

    recorded = []
    fetcher = types.SimpleNamespace(
        output_dir=str(tmp_path), fetch_stock_data=lambda **kw: pd.DataFrame()
    )
    tracker = types.SimpleNamespace(
        should_download=lambda **kw: (True, "new"),
        record_download=lambda **kw: recorded.append(kw),
    )

    result = fetch_stocks.download_single_symbol(
        fetcher, tracker, "ZZZZ", "2024-01-01", "2024-01-02", "d", "s", "1h", True, "x"
    )

    assert result["status"] == "failed" and not recorded


def test_validate_all_raw_lob_exits_nonzero_on_unreadable_file(
    tmp_path: Path, monkeypatch, capsys
):
    """Issue #1305: a corrupt file must not print the all-clear."""
    import sys

    import pandas as pd
    import pytest

    from scripts import validate_all_raw_lob

    (tmp_path / "AAPL_raw_mbp-10_us_hours.parquet").write_bytes(b"garbage")
    pd.DataFrame(
        {"bid_px_00": [1.0], "ask_px_00": [1.1], "bid_sz_00": [1], "ask_sz_00": [1]}
    ).to_parquet(tmp_path / "META_raw_mbp-10_us_hours.parquet")
    monkeypatch.setattr(sys, "argv", ["validate_all_raw_lob.py", str(tmp_path)])

    with pytest.raises(SystemExit) as exc:
        validate_all_raw_lob.main()

    assert exc.value.code == 1
    assert "NO SYSTEMATIC ISSUES" not in capsys.readouterr().out


def test_fetch_crypto_rejects_exchanges_the_library_lacks():
    """Issue #1308: kraken/coinbasepro raised KeyError inside gym_trading_env."""
    from typer.testing import CliRunner

    from scripts import fetch_crypto

    assert set(fetch_crypto.supported_exchanges()) == {"bitfinex2", "binance", "huobi"}
    result = CliRunner().invoke(fetch_crypto.app, ["--exchange", "kraken"])
    assert result.exit_code == 2


def test_downsample_empty_file_creates_output_directory(tmp_path: Path):
    """Issue #1435: an empty first file for a symbol crashed the run."""
    import pandas as pd

    from scripts import downsample_to_1s

    src = tmp_path / "in" / "AAPL" / "AAPL_2026-01-01_us_hours.parquet"
    src.parent.mkdir(parents=True)
    pd.DataFrame().to_parquet(src)
    dst = tmp_path / "out" / "AAPL" / "AAPL_2026-01-01_1s.parquet"

    stats = downsample_to_1s._resample_file(src, dst, "1s")

    assert dst.exists()
    assert stats["output_rows"] == 0


def test_peek_export_source_matches_data_preview_for_train_yaml():
    """Issue #1437: a train.yaml path must resolve to the scenario directory."""
    import runpy

    root = Path(__file__).resolve().parents[1]
    module = runpy.run_path(str(root / "scripts" / "export_peek_to_thesis.py"))
    name = "td3_hft_lob_state_space_pooled_streaming_selected"
    yaml_path = f"src/configs/scenarios/pooled/{name}/train.yaml"
    resolve = module["_peek_export_name"]

    assert resolve(str(root / yaml_path), root) == name
    assert resolve(f"pooled/{name}", root) == name


def test_compare_equity_curves_keeps_every_benchmark_series(tmp_path: Path):
    """Issue #1438: Short-and-Hold and Max Profit were silently dropped."""
    import pandas as pd

    runs = ["Deterministic", "Buy-and-Hold", "Short-and-Hold"]
    runs += ["Max Profit (Unleveraged)", "TWAP"]
    scenarios = []
    for label in ("TD3", "DDPG"):
        log_dir = tmp_path / label
        log_dir.mkdir()
        pd.DataFrame(
            [
                {"Steps": s, "Portfolio_Value": 1.0, "Run": r}
                for r in runs
                for s in (0, 1)
            ]
        ).to_csv(log_dir / "test_AAPL_portfolio_value_plot.csv", index=False)
        scenarios.append((str(log_dir), label))

    merged = compare_equity_curves.build_merged_df(scenarios, "AAPL", "test", 1)

    assert set(merged["Run"].astype(str)) == {
        "TD3",
        "DDPG",
        "Buy-and-Hold",
        "Short-and-Hold",
        "Max Profit (Unleveraged)",
        "TWAP",
    }


def test_fetch_stocks_null_timeframe_tracks_the_written_1h_file(tmp_path):
    """Issue #1556: aggregate with timeframe=None writes _1h, not _raw_."""
    import types

    import pandas as pd

    from scripts import fetch_stocks

    seen = {}
    fetcher = types.SimpleNamespace(
        output_dir=str(tmp_path),
        fetch_stock_data=lambda **kw: seen.update(kw) or pd.DataFrame({"close": [1.0]}),
    )
    expected = []
    tracker = types.SimpleNamespace(
        should_download=lambda **kw: (
            expected.extend(kw["expected_output_files"]) or True,
            "new",
        ),
        record_download=lambda **kw: None,
    )

    result = fetch_stocks.download_single_symbol(
        fetcher,
        tracker,
        "AAPL",
        "2024-01-02",
        "2024-01-02",
        "d",
        "trades",
        None,
        True,
        "x",
    )

    assert result["file"] == "AAPL_2024-01-02_2024-01-02_1h.parquet"
    assert expected[0].endswith("_1h.parquet")
    assert seen["timeframe"] == "1h"


def test_drive_listing_descends_into_subfolders(tmp_path: Path):
    """Issue #1553: authenticated listing must mirror daily/AAPL/ like gdown."""
    import types

    from scripts import download_stocks_from_gdrive as gd

    folder = "application/vnd.google-apps.folder"
    tree = {
        "root": [
            {"id": "f1", "name": "top.parquet", "mimeType": "x"},
            {"id": "d1", "name": "daily", "mimeType": folder},
        ],
        "d1": [{"id": "d2", "name": "AAPL", "mimeType": folder}],
        "d2": [{"id": "f2", "name": "AAPL_day.parquet", "mimeType": "x"}],
    }

    class _List:
        def __init__(self, q):
            self.parent = q.split("'")[1]

        def execute(self):
            return {"files": tree[self.parent]}

    service = types.SimpleNamespace(
        files=lambda: types.SimpleNamespace(list=lambda q, **kw: _List(q))
    )

    listed = gd.list_folder_files(service, "root")

    assert {f["name"] for f in listed} == {
        "top.parquet",
        "daily/AAPL/AAPL_day.parquet",
    }
    out = gd._destination_path(tmp_path, "daily/AAPL/AAPL_day.parquet")
    assert out.parent.is_dir() and out.parent == tmp_path / "daily" / "AAPL"


def test_fetch_crypto_download_pages_in_milliseconds(tmp_path: Path, monkeypatch):
    """Issue #1717: the library's pandas-2 timedelta math raised under pandas 3."""
    import datetime
    import types

    import pandas as pd
    from gym_trading_env import downloader

    from scripts import fetch_crypto

    calls: list[int] = []

    class FakeExchange:
        def __init__(self, _opts):
            pass

        async def fetch_ohlcv(self, symbol, timeframe, limit, since):
            calls.append(since)
            hour = 3_600_000
            return [[since + i * hour, 1.0, 2.0, 0.5, 1.5, 10.0] for i in range(limit)]

        async def close(self):
            pass

    # check_dependencies rebinds this module global; restore it afterwards.
    monkeypatch.setattr(downloader, "_download_symbol", downloader._download_symbol)
    monkeypatch.setattr(downloader, "ccxt", types.SimpleNamespace(binance=FakeExchange))
    monkeypatch.setattr(
        downloader,
        "EXCHANGE_LIMIT_RATES",
        {"binance": {"limit": 24, "pause_every": 100, "pause": 0}},
    )
    since = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)
    until = since + datetime.timedelta(days=2)

    assert fetch_crypto.timeframe_ms("1h") == 3_600_000
    download = fetch_crypto.check_dependencies()
    download(
        exchange_names=["binance"],
        symbols=["BTC/USDT"],
        timeframe="1h",
        dir=str(tmp_path),
        since=since,
        until=until,
    )

    start_ms = int(since.timestamp() * 1000)
    assert calls == [start_ms, start_ms + 24 * 3_600_000]
    df = pd.read_pickle(tmp_path / "binance-BTCUSDT-1h.pkl")  # noqa: S301
    # Both days in full: the candle opening at `since` is kept (#1795), and the
    # last one closes exactly at `until`.
    assert len(df) == 48
    assert (df["date_close"] - df.index == pd.Timedelta("1h")).all()


def test_validate_all_raw_lob_reports_empty_file(tmp_path: Path, monkeypatch, capsys):
    """Issue #1713: a zero-row file crashed the run instead of being reported."""
    import sys

    import pandas as pd
    import pytest

    from scripts import validate_all_raw_lob

    cols = ["bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"]
    empty = pd.DataFrame(columns=cols, index=pd.DatetimeIndex([]), dtype=float)
    empty.to_parquet(tmp_path / "AAPL_raw_mbp-10_us_hours.parquet")
    full = pd.DataFrame(
        [[1.0, 1.1, 1, 1]] * 3,
        columns=cols,
        index=pd.date_range("2026-03-02 14:30", periods=3, freq="s"),
    )
    full.to_parquet(tmp_path / "META_raw_mbp-10_us_hours.parquet")
    monkeypatch.setattr(sys, "argv", ["validate_all_raw_lob.py", str(tmp_path)])

    with pytest.raises(SystemExit) as exc:
        validate_all_raw_lob.main()

    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "empty file (0 rows)" in out
    assert "META_raw_mbp-10_us_hours.parquet" in out


def test_compare_equity_curves_plots_the_random_baseline(tmp_path: Path):
    """Issue #1715: the RANDOM policy is written as Run "Random"."""
    import pandas as pd

    def write(name: str, policy: str) -> str:
        log_dir = tmp_path / name
        log_dir.mkdir()
        pd.DataFrame(
            [
                {"Steps": s, "Portfolio_Value": 1.0, "Run": r}
                for r in (policy, "Buy-and-Hold")
                for s in (0, 1)
            ]
        ).to_csv(log_dir / "val_META_portfolio_value_plot.csv", index=False)
        return str(log_dir)

    td3, rnd = write("td3", "Deterministic"), write("random", "Random")
    expected = {"TD3", "Random baseline", "Buy-and-Hold"}
    for scenarios in (
        [(td3, "TD3"), (rnd, "Random baseline")],
        [(rnd, "Random baseline"), (td3, "TD3")],
    ):
        merged = compare_equity_curves.build_merged_df(scenarios, "META", "val", 1)
        assert set(merged["Run"].astype(str)) == expected


def test_compare_equity_curves_default_dirs_match_scenario_log_dirs():
    """Issue #1718: the defaults lacked the pooled_ prefix of the log dirs."""
    from trading_rl.config import ExperimentConfig

    root = Path("src/configs/scenarios/pooled")
    expected = [
        Path(ExperimentConfig.from_scenario(root / name, "evaluate").logging.log_dir)
        for name in (
            "td3_hft_lob_state_space_pooled_streaming_selected_dsr",
            "ddpg_hft_lob_state_space_pooled_streaming_selected_dsr",
        )
    ]
    # conftest redirects the output root per test, so compare the dir names.
    assert [Path(d).name for d, _ in compare_equity_curves.SCENARIOS] == [
        p.name for p in expected
    ]


def test_compare_equity_curves_rejects_non_positive_stride(monkeypatch, capsys):
    """Issue #1719: --stride 0 crashed in build_merged_df."""
    import sys

    import pytest

    called = []
    monkeypatch.setattr(
        compare_equity_curves, "build_merged_df", lambda *a, **k: called.append(a)
    )
    for bad in ("0", "-5"):
        monkeypatch.setattr(sys, "argv", ["compare", "--stride", bad])
        with pytest.raises(SystemExit) as exc:
            compare_equity_curves.main()
        assert exc.value.code == 2
        assert "must be >= 1" in capsys.readouterr().err
    assert not called


def test_validate_per_symbol_analyses_top_of_book_prices(capsys):
    """Issue #1716: bid_px_00/ask_px_00 were filtered out of the analysis."""
    import pandas as pd

    from scripts import validate_per_symbol as vps

    df = pd.DataFrame(
        {
            "symbol": ["AAPL", "AAPL", "META", "META"],
            "bid_px_00": [260.0, 2600.0, 600.0, 601.0],
            "ask_px_00": [260.1, 260.2, 600.1, 601.1],
        }
    )
    vps.validate_split_per_symbol(
        df, "val", ["price", "size", "volume", "bid_px_00", "ask_px_00"]
    )
    out = capsys.readouterr().out
    assert "No key numeric columns" not in out
    assert "COLUMN: bid_px_00" in out
    assert "COLUMN: ask_px_00" in out
    assert "$2600.00" in out


def _equity_dir(root: Path, name: str, runs: dict[str, dict[int, float]]) -> str:
    """Write one val_META equity CSV from ``{run: {step: value}}``."""
    import pandas as pd

    (root / name).mkdir()
    pd.DataFrame(
        [
            {"Steps": step, "Run": run, "Portfolio_Value": value}
            for run, path in runs.items()
            for step, value in path.items()
        ]
    ).to_csv(root / name / "val_META_portfolio_value_plot.csv", index=False)
    return str(root / name)


def test_compare_equity_curves_keeps_each_runs_last_step_2043(tmp_path: Path):
    agent = dict.fromkeys(range(10), 1.0)
    bench = dict.fromkeys(range(11), 1.0)
    log_dir = _equity_dir(tmp_path, "a", {"Deterministic": agent, "TWAP": bench})
    merged = compare_equity_curves.build_merged_df([(log_dir, "TD3")], "META", "val", 5)
    assert sorted(merged.loc[merged["Run"] == "TD3", "Steps"]) == [0, 5, 9]
    assert sorted(merged.loc[merged["Run"] == "TWAP", "Steps"]) == [0, 5, 10]


def test_compare_equity_curves_adds_benchmarks_from_later_files_2097(tmp_path: Path):
    path = {0: 1.0, 1: 2.0}
    first = _equity_dir(tmp_path, "a", {"Deterministic": path})
    second = _equity_dir(tmp_path, "b", {"Deterministic": path, "TWAP": path})
    third = _equity_dir(tmp_path, "c", {"Deterministic": path, "TWAP": path})
    merged = compare_equity_curves.build_merged_df(
        [(first, "A"), (second, "B"), (third, "C")], "META", "val", 1
    )
    assert merged["Run"].value_counts().to_dict() == dict.fromkeys(
        ["A", "B", "C", "TWAP"], 2
    )


def test_compare_equity_curves_warns_on_mismatched_data(tmp_path: Path, capsys):
    """#2070 unsorted steps, #2156 NaN benchmark, #2157 equal step counts."""
    bah = "Buy-and-Hold"

    def scenario(name: str, bench: dict[int, float]) -> tuple[str, str]:
        runs = {"Deterministic": dict.fromkeys(bench, 1.0), bah: bench}
        return _equity_dir(tmp_path, name, runs), name

    def warnings(*scenarios: tuple[str, str]) -> str:
        compare_equity_curves.build_merged_df(list(scenarios), "META", "val", 1)
        return capsys.readouterr().out

    nan = scenario("nan", {1: 5.0, 2: float("nan")})
    unsorted = scenario("unsorted", {2: 20.0, 1: 10.0})
    in_order = scenario("in_order", {1: 10.0, 2: 20.0})
    other = scenario("other", {1: 10.0, 2: 30.0})
    shifted = scenario("shifted", {5: 10.0, 6: 20.0})

    assert warnings(unsorted, in_order) == ""
    assert "'other' Buy-and-Hold final=30.00" in warnings(unsorted, other)
    out = warnings(nan, in_order, other)
    assert "'nan' Buy-and-Hold final is nan" in out
    assert "'other' Buy-and-Hold final=30.00" in out
    assert "on another grid" in warnings(in_order, shifted)


def test_compare_equity_curves_rejects_unusable_scenarios(tmp_path: Path):
    """#2115 no agent at all, #2158 ambiguous labels."""
    import pytest

    path = {0: 1.0, 1: 2.0}
    bench_only = _equity_dir(tmp_path, "a", {"TWAP": path})
    full = _equity_dir(tmp_path, "b", {"Deterministic": path, "TWAP": path})
    for scenarios, message in (
        ([(bench_only, "A")], "No agent data"),
        ([(full, "A"), (full, "A")], "must be unique"),
        ([(full, "TWAP")], "clash"),
    ):
        with pytest.raises(SystemExit, match=message):
            compare_equity_curves.build_merged_df(scenarios, "META", "val", 1)


def test_filter_us_hours_keeps_exchange_trading_days_only():
    """Issue #2106: noon ET on a closed day passed as regular session."""
    import pandas as pd

    from scripts.filter_us_hours import filter_us_trading_hours

    closed = [
        "2026-03-07",  # Saturday
        "2026-03-08",  # Sunday
        "2026-04-03",  # Good Friday
        "2026-07-03",  # Independence Day observed
        "2023-01-02",  # New Year's Day observed
        "2025-01-09",  # day of mourning
    ]
    # Columbus Day, Veterans Day, and the Friday before a Saturday New Year's Day.
    trading = ["2026-10-12", "2026-11-11", "2021-12-31", "2026-03-02"]
    days = pd.DatetimeIndex([f"{d} 12:00" for d in closed + trading])
    index = days.tz_localize("America/New_York").tz_convert("UTC")

    out = filter_us_trading_hours(pd.DataFrame({"x": 1}, index=index))

    assert list(out.index) == list(index[len(closed) :])


def test_validate_per_symbol_counts_outliers_among_observed_values():
    """Issue #2049: nulls in the denominator hid the outlier rate."""
    import pandas as pd

    from scripts import validate_per_symbol as vps

    values = [1.0, 1.0, 1.0, 1.0, 100.0] + [None] * 95
    df = pd.DataFrame({"symbol": "A", "size": values})

    result = vps.analyze_column_by_symbol(df, "size")

    assert result["symbols"]["A"]["outliers"]["percentage"] == 20.0


def test_validate_per_symbol_shows_rows_without_a_symbol(capsys):
    """Issue #2116: NaN never equals itself, so these rows formed an empty group."""
    import pandas as pd

    from scripts import validate_per_symbol as vps

    df = pd.DataFrame({"symbol": ["A", None, None], "size": [1.0, 2.0, 3.0]})
    df.index = [0, 0, 0]  # pooled frames repeat timestamps

    symbols = vps.analyze_column_by_symbol(df, "size")["symbols"]
    assert {name: data["count"] for name, data in symbols.items()} == {
        "A": 1,
        vps.MISSING_SYMBOL: 2,
    }
    vps.validate_split_per_symbol(df, "val", ["size"])
    assert "2 rows have no symbol" in capsys.readouterr().out


def test_validate_per_symbol_analyses_nullable_integers():
    """Issue #2117: Int64 columns had no statistics."""
    import pandas as pd

    from scripts import validate_per_symbol as vps

    df = pd.DataFrame(
        {"symbol": ["A", "A", "B"], "size": pd.array([1, None, 5], dtype="Int64")}
    )

    symbols = vps.analyze_column_by_symbol(df, "size")["symbols"]

    assert symbols["A"]["mean"] == 1.0
    assert symbols["B"]["max"] == 5.0
    assert symbols["A"]["dtype"] == "Int64"


def test_validate_per_symbol_reports_the_pooled_outlier_rate():
    """Issue #2159: a fixed 16-17% was claimed whatever the data held."""
    import pandas as pd

    from scripts import validate_per_symbol as vps

    def compare(narrow: list[float], wide: list[float]) -> str:
        df = pd.DataFrame(
            {
                "symbol": ["A"] * len(narrow) + ["B"] * len(wide),
                "size": narrow + wide,
            }
        )
        return vps.compare_symbol_ranges(vps.analyze_column_by_symbol(df, "size"))

    spread = [float(x) for x in range(-90, 91)]
    assert "flags 10.0% of values" in compare([0.0, 1.0] * 45, [100.0, 110.0] * 5)
    assert "OUTLIER EXPLANATION" not in compare([0.0, 1.0], spread)
