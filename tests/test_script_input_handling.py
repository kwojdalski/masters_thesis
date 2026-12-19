"""Regression tests for input handling in the data-download and validation scripts."""

import subprocess
from pathlib import Path

import pandas as pd
import pytest


def _stub_batch(monkeypatch) -> list[dict]:
    """Stub the Databento fetcher and tracker used by ``fetch_stocks batch``."""
    import trading_rl.data_fetchers as data_fetchers
    import trading_rl.data_fetchers.download_tracker as download_tracker
    from scripts import fetch_stocks

    calls: list[dict] = []

    def fake_download(_f, _t, symbol, start_date, end_date, *a, **k):
        calls.append({"symbol": symbol, "start": start_date, "end": end_date})
        return {"symbol": symbol, "status": "success", "rows": 1}

    monkeypatch.setattr(fetch_stocks, "check_api_key", lambda: "key")
    monkeypatch.setattr(data_fetchers, "StockDataFetcher", lambda **_: object())
    monkeypatch.setattr(download_tracker, "DownloadTracker", lambda **_: object())
    monkeypatch.setattr(fetch_stocks, "download_single_symbol", fake_download)
    return calls


@pytest.mark.parametrize(
    ("value", "expected"),
    [("AAPL", ["AAPL"]), ('"aapl, MSFT,aapl"', ["AAPL", "MSFT"])],
)
def test_fetch_stocks_batch_string_symbols_are_split_on_commas(
    monkeypatch, tmp_path: Path, value: str, expected: list[str]
):
    """Issue #1794: ``symbols: AAPL`` downloaded the tickers A, A, P and L."""
    from typer.testing import CliRunner

    from scripts import fetch_stocks

    calls = _stub_batch(monkeypatch)
    cfg = tmp_path / "batch.yaml"
    cfg.write_text(
        "downloads:\n"
        f"  - symbols: {value}\n"
        "    parallel_downloads: false\n"
        "    start_date: '2024-01-01'\n"
        "    end_date: '2024-01-31'\n"
    )
    result = CliRunner().invoke(fetch_stocks.app, ["batch", "--config", str(cfg)])

    assert result.exit_code == 0, result.output
    assert [c["symbol"] for c in calls] == expected


def test_fetch_stocks_batch_rejects_non_list_symbols(monkeypatch, tmp_path: Path):
    """Issue #1794: a mapping or number for ``symbols`` is rejected by job name."""
    from typer.testing import CliRunner

    from scripts import fetch_stocks

    calls = _stub_batch(monkeypatch)
    cfg = tmp_path / "batch.yaml"
    cfg.write_text(
        "downloads:\n  - name: bad\n    symbols: 42\n    start_date: '2024-01-01'\n"
    )
    result = CliRunner().invoke(fetch_stocks.app, ["batch", "--config", str(cfg)])

    assert result.exit_code != 0
    assert "bad" in result.output
    assert not calls


REPO_ROOT = Path(__file__).resolve().parents[1]


def _fake_uv(tmp_path: Path) -> tuple[dict[str, str], Path]:
    """Put a ``uv`` on PATH that records its arguments and exits 0."""
    import os

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "uv_args.txt"
    uv = bin_dir / "uv"
    uv.write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" >> "{log}"\n')
    uv.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    env.pop("EXTRA_ARGS", None)
    return env, log


def _run_script(
    name: str, args: list[str], cwd: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run a script under ``scripts/`` with bash and capture its output."""
    import shutil

    bash = shutil.which("bash")
    assert bash is not None
    return subprocess.run(  # noqa: S603 -- fixed interpreter and repo script
        [bash, str(REPO_ROOT / "scripts" / name), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _overrides(log: Path) -> list[str]:
    """Return the ``--config-override`` values recorded by the fake ``uv``."""
    args = log.read_text().splitlines()
    return [args[i + 1] for i, a in enumerate(args) if a == "--config-override"]


def test_run_random_experiments_only_overrides_the_seed(tmp_path: Path):
    """Issue #1796: every trial cut validation and test to 10,000 rows."""
    env, log = _fake_uv(tmp_path)
    result = _run_script("run_random_experiments.sh", ["1", "pooled/x"], tmp_path, env)
    assert result.returncode == 0, result.stdout + result.stderr
    overrides = _overrides(log)
    assert len(overrides) == 1 and overrides[0].startswith("seed=")

    log.unlink()
    env["EXTRA_ARGS"] = "data.train_size=50000 training.max_steps=10"
    result = _run_script("run_random_experiments.sh", ["1", "pooled/x"], tmp_path, env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _overrides(log)[1:] == ["data.train_size=50000", "training.max_steps=10"]


@pytest.mark.parametrize("num_trials", ["pooled/x", "0", "-1", "2.5"])
def test_run_random_experiments_rejects_bad_trial_count(
    tmp_path: Path, num_trials: str
):
    """Issue #1799: swapped arguments ran no trial and still exited 0."""
    env, log = _fake_uv(tmp_path)
    result = _run_script(
        "run_random_experiments.sh", [num_trials, "pooled/x"], tmp_path, env
    )
    assert result.returncode == 1
    assert "positive integer" in result.stdout
    assert not log.exists()
    assert not (tmp_path / "experiments").exists()


def test_fetch_stocks_batch_accepts_unquoted_yaml_dates(monkeypatch, tmp_path: Path):
    """Issue #1798: an unquoted YAML date failed every symbol in strptime."""
    from typer.testing import CliRunner

    from scripts import fetch_stocks

    calls = _stub_batch(monkeypatch)
    cfg = tmp_path / "batch.yaml"
    cfg.write_text(
        "downloads:\n"
        "  - symbols: [AAPL]\n"
        "    start_date: 2024-01-01\n"
        "    end_date: 2024-01-31\n"
    )
    result = CliRunner().invoke(fetch_stocks.app, ["batch", "--config", str(cfg)])

    assert result.exit_code == 0, result.output
    assert calls == [{"symbol": "AAPL", "start": "2024-01-01", "end": "2024-01-31"}]


def test_fetch_stocks_batch_rejects_missing_start_date(monkeypatch, tmp_path: Path):
    """Issue #1798: a missing start_date was passed on as None."""
    from typer.testing import CliRunner

    from scripts import fetch_stocks

    calls = _stub_batch(monkeypatch)
    cfg = tmp_path / "batch.yaml"
    cfg.write_text("downloads:\n  - name: nodate\n    symbols: [AAPL]\n")
    result = CliRunner().invoke(fetch_stocks.app, ["batch", "--config", str(cfg)])

    assert result.exit_code != 0
    assert "start_date" in result.output
    assert not calls


def _write_lob(path: Path, index: pd.DatetimeIndex) -> None:
    """Write a minimal raw LOB parquet with the four key columns."""
    n = len(index)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "bid_px_00": [1.0] * n,
            "ask_px_00": [1.1] * n,
            "bid_sz_00": [1] * n,
            "ask_sz_00": [1] * n,
        },
        index=pd.DatetimeIndex(index),
    ).to_parquet(path)


def test_validate_all_raw_lob_flags_out_of_order_timestamps(
    tmp_path: Path, monkeypatch, capsys
):
    """Issue #1792: positional span was wrong and disorder passed the summary."""
    import sys

    from scripts import validate_all_raw_lob

    index = pd.date_range("2026-03-02 14:30", periods=100, freq="10ms")
    shuffled = index[[50, *range(50), *range(51, 100)]]
    path = tmp_path / "AAPL_raw_mbp-10_us_hours.parquet"
    _write_lob(path, shuffled)

    result = validate_all_raw_lob.validate_raw_file(path)
    assert result["time_span"] == str(index[-1] - index[0])
    assert result["monotonic"] is False

    monkeypatch.setattr(sys, "argv", ["validate_all_raw_lob.py", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        validate_all_raw_lob.main()
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "Out-of-order timestamps" in out
    assert "NO SYSTEMATIC ISSUES" not in out


def test_validate_all_raw_lob_finds_per_day_files(tmp_path: Path, monkeypatch, capsys):
    """Issue #1793: the non-recursive glob found nothing under daily/{SYMBOL}/."""
    import sys

    from scripts import validate_all_raw_lob

    index = pd.date_range("2026-03-02 14:30", periods=10, freq="1s")
    for symbol in ("AAPL", "MSFT"):
        name = f"{symbol}_2026-03-02_raw_mbp-10_us_hours.parquet"
        _write_lob(tmp_path / "daily" / symbol / name, index)

    monkeypatch.setattr(
        sys, "argv", ["validate_all_raw_lob.py", str(tmp_path / "daily")]
    )
    validate_all_raw_lob.main()

    out = capsys.readouterr().out
    assert "VALIDATING 2 RAW LOB FILES" in out
    assert str(Path("AAPL") / "AAPL_2026-03-02_raw_mbp-10_us_hours.parquet") in out
    assert str(Path("MSFT") / "MSFT_2026-03-02_raw_mbp-10_us_hours.parquet") in out


def test_download_thesis_data_skip_existing_outside_repo_root(
    monkeypatch, tmp_path: Path
):
    """Issue #1797: a relative --output was checked against the caller's cwd."""
    from typer.testing import CliRunner

    from scripts import download_thesis_stock_data as dl

    repo = tmp_path / "repo"
    out = repo / dl.DEFAULT_OUTPUT_DIR
    for job in dl.THESIS_DOWNLOADS:
        for path in [out / job.filtered_filename, *job.daily_files(out)]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    commands: list[list[str]] = []
    monkeypatch.setattr(dl, "REPO_ROOT", repo)
    monkeypatch.setattr(dl, "run_command", lambda cmd, *, dry_run: commands.append(cmd))
    monkeypatch.chdir(elsewhere)
    result = CliRunner().invoke(dl.app, ["--skip-existing", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert not [c for c in commands if "download-stocks" in c]
    assert "missing" not in result.output


@pytest.mark.parametrize(
    ("script", "args"),
    [
        ("quick_tradingenv_test.sh", []),
        ("run_all_scenarios.sh", ["--filter", "sine_wave/ppo_no_trend_tradingenv"]),
    ],
)
def test_training_scripts_do_not_prompt_on_guardrail_warnings(
    tmp_path: Path, script: str, args: list[str]
):
    """Issue #1800: the scripts blocked at the guardrail "Proceed anyway?" prompt."""
    env, log = _fake_uv(tmp_path)
    result = _run_script(script, args, tmp_path, env)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "training.skip_guardrail_prompts=true" in _overrides(log)


def test_skip_guardrail_prompts_override_is_accepted():
    """Issue #1800: the override the scripts pass resolves on a real scenario."""
    from trading_rl.config import ExperimentConfig

    cfg = ExperimentConfig.from_scenario(
        REPO_ROOT / "src/configs/scenarios/sine_wave/ppo_no_trend_tradingenv",
        overrides=["training.skip_guardrail_prompts=true"],
    )
    assert cfg.training.skip_guardrail_prompts is True


def test_fetch_crypto_keeps_first_candle_and_drops_unfinished_one():
    """Issue #1795: the start candle was dropped and the open candle was kept."""
    import asyncio

    from scripts import fetch_crypto

    hour = 3_600_000

    class FakeExchange:
        """Return hourly candles from ``since`` inclusive, as ccxt does."""

        async def fetch_ohlcv(self, symbol, timeframe, limit, since):
            return [[since + i * hour, 1, 2, 0.5, 1.5, 10] for i in range(limit)]

    since = int(pd.Timestamp("2024-01-01", tz="UTC").timestamp() * 1000)
    # "Now" is 30 minutes into the 05:00 candle, which has not closed yet.
    until = since + 5 * hour + hour // 2
    df = asyncio.run(
        fetch_crypto._download_symbol(
            FakeExchange(), "BTC/USDT", "1h", since, until, limit=10
        )
    )

    hours = [ts.hour for ts in df.index]
    assert hours == [0, 1, 2, 3, 4]


def test_fetch_stocks_download_stocks_deduplicates_symbols(monkeypatch):
    """Issue #1885: ``--symbols AAPL,MSFT,aapl,`` bought AAPL twice and sent ""."""
    from typer.testing import CliRunner

    from scripts import fetch_stocks

    _stub_batch(monkeypatch)
    seen: list[list[str]] = []

    def fake_parallel(_f, _t, symbols, *a, **k):
        seen.append(list(symbols))
        return [
            {"symbol": s, "status": "success", "rows": 1, "file": f"{s}.parquet"}
            for s in symbols
        ]

    monkeypatch.setattr(fetch_stocks, "download_symbols_parallel", fake_parallel)
    result = CliRunner().invoke(
        fetch_stocks.app,
        ["download-stocks", "--symbols", "AAPL,MSFT,aapl,"],
    )

    assert result.exit_code == 0, result.output
    assert seen == [["AAPL", "MSFT"]]


def test_fetch_stocks_raw_download_key_ignores_timeframe(tmp_path: Path):
    """Issue #1886: a raw download was re-bought when only --timeframe differed."""
    from types import SimpleNamespace

    from scripts import fetch_stocks
    from trading_rl.data_fetchers.download_tracker import DownloadTracker

    calls: list[str | None] = []

    def fetch_stock_data(symbols, start_date, end_date, schema, timeframe, **_):
        calls.append(timeframe)
        name = f"{symbols[0]}_{start_date}_{end_date}_raw_{schema}.parquet"
        df = pd.DataFrame({"price": [1.0, 2.0]})
        df.to_parquet(tmp_path / name)
        return df

    fetcher = SimpleNamespace(
        output_dir=str(tmp_path), fetch_stock_data=fetch_stock_data
    )
    tracker = DownloadTracker(cache_dir=str(tmp_path / "cache"), rate_limit_hours=24)
    statuses = [
        fetch_stocks.download_single_symbol(
            fetcher,
            tracker,
            "AAPL",
            "2024-01-02",
            "2024-01-03",
            "XNAS.ITCH",
            "trades",
            timeframe,
            False,
            "databento",
        )["status"]
        for timeframe in ("1h", "1d", None)
    ]

    assert statuses == ["success", "skipped", "skipped"]
    assert calls == [None]


def _trained_scenarios(log: Path) -> list[str]:
    """Return the scenario argument of every ``train`` call to the fake ``uv``."""
    args = log.read_text().splitlines()
    return [args[i + 1] for i, a in enumerate(args) if a == "train"]


def test_run_all_scenarios_covers_the_scenario_tree(tmp_path: Path):
    """Issue #2124: a hand-written list ran 15 of 79 scenarios."""
    env, log = _fake_uv(tmp_path)
    result = _run_script("run_all_scenarios.sh", [], tmp_path, env)
    assert result.returncode == 0, result.stdout + result.stderr

    root = REPO_ROOT / "src/configs/scenarios"
    expected = {p.parent.relative_to(root).as_posix() for p in root.rglob("train.yaml")}
    trained = _trained_scenarios(log)
    assert "pooled/td3_h5_events_k8_dsr" in trained
    assert len(trained) == len(expected)
    assert set(trained) == expected


def test_run_all_scenarios_filter_may_start_with_a_dash(tmp_path: Path):
    """Issue #2125: grep read a pattern such as -e as an option."""
    env, _ = _fake_uv(tmp_path)
    result = _run_script("run_all_scenarios.sh", ["--filter", "-e"], tmp_path, env)
    assert result.returncode == 1
    assert "No scenarios match filter pattern: '-e'" in result.stdout
    assert "grep" not in result.stderr


def _fake_command(tmp_path: Path, name: str, body: str) -> None:
    command = tmp_path / "bin" / name
    command.write_text(f"#!/bin/bash\n{body}\n")
    command.chmod(0o755)


def test_run_random_experiments_launches_do_not_share_a_directory(tmp_path: Path):
    """Issue #2098: two launches in one second mixed their logs."""
    env, _ = _fake_uv(tmp_path)
    _fake_command(tmp_path, "date", "echo 20260101_000000")
    _fake_command(tmp_path, "sleep", "exit 0")
    for _ in range(2):
        args = ["1", "pooled/x"]
        result = _run_script("run_random_experiments.sh", args, tmp_path, env)
        assert result.returncode == 0, result.stdout + result.stderr
    runs = list((tmp_path / "experiments").iterdir())
    assert [len(list(run.glob("*.log"))) for run in runs] == [1, 1]


def test_run_random_experiments_draws_distinct_seeds(tmp_path: Path):
    """Issue #2105: seeds were drawn with replacement."""
    script = (REPO_ROOT / "scripts/run_random_experiments.sh").read_text()
    # Run only the draw, over a range small enough that a repeat is certain.
    start = script.index("    # Redraw until")
    draw = script[start : script.index('    echo "', start)]
    draw = draw.replace("$RANDOM\n", "$((RANDOM % 20))\n")
    loop = f'USED_SEEDS=" "\nfor i in {{1..20}}; do\n{draw}\necho $RANDOM_SEED\ndone\n'
    result = subprocess.run(  # noqa: S603 -- fixed interpreter and repo script
        ["/bin/bash", "-uc", loop], capture_output=True, text=True, timeout=60
    )
    assert sorted(map(int, result.stdout.split())) == list(range(20))


@pytest.mark.parametrize("num_trials", ["32769", "99999999999999999999"])
def test_run_random_experiments_rejects_more_trials_than_seeds(
    tmp_path: Path, num_trials: str
):
    """Issue #2105: $RANDOM has only 32768 distinct values."""
    env, log = _fake_uv(tmp_path)
    args = [num_trials, "pooled/x"]
    result = _run_script("run_random_experiments.sh", args, tmp_path, env)
    assert result.returncode == 1
    assert "at most 32768" in result.stdout
    assert not log.exists()


def test_run_random_experiments_fails_a_trial_without_its_log(tmp_path: Path):
    """Issue #2126: a failed tee still counted as a successful trial."""
    env, _ = _fake_uv(tmp_path)
    _fake_command(tmp_path, "tee", "cat; exit 3")
    _fake_command(tmp_path, "sleep", "exit 0")
    args = ["1", "pooled/x"]
    result = _run_script("run_random_experiments.sh", args, tmp_path, env)
    assert result.returncode == 1
    assert "training exit 0, log exit 3" in result.stdout


@pytest.mark.parametrize("has_attrs", [True, False])
def test_downsample_refuses_to_reuse_bars_of_another_frequency(
    tmp_path: Path, monkeypatch, has_attrs: bool
):
    """Issue #2092: 5s bars requested over a 1s tree were skipped silently."""
    import sys

    from scripts import downsample_to_1s

    name = "AAPL_2026-03-02_raw_mbp-10_us_hours.parquet"
    src, dst = tmp_path / "in" / name, tmp_path / "out" / name
    src.parent.mkdir()

    def write_source(n: int) -> None:
        index = pd.date_range("2026-03-02 14:30", periods=n, freq="500ms")
        pd.DataFrame({"bid_px_00": 1.0}, index=index).to_parquet(src)

    def run(*args: str) -> None:
        argv = ["x", "--input", str(src.parent), "--output", str(dst.parent), *args]
        monkeypatch.setattr(sys, "argv", argv)
        downsample_to_1s.main()

    write_source(40)
    run()
    if not has_attrs:
        bars = pd.read_parquet(dst)
        bars.attrs = {}
        bars.to_parquet(dst)
    before = dst.read_bytes()
    run()
    with pytest.raises(SystemExit, match="not 5s"):
        run("--freq", "5s")
    assert dst.read_bytes() == before

    run("--freq", "5s", "--overwrite")
    assert len(pd.read_parquet(dst)) == 4
    run("--freq", "5000ms")
    write_source(60)
    with pytest.raises(SystemExit, match="source had 40 rows, now 60"):
        run("--freq", "5s")


def test_fetch_crypto_suggests_the_written_path(tmp_path: Path, monkeypatch):
    """Issue #2170: an absolute --output became .//path in the suggested YAML."""
    from typer.testing import CliRunner

    from scripts import fetch_crypto

    monkeypatch.setattr(fetch_crypto, "check_dependencies", lambda: lambda **_: None)
    result = CliRunner().invoke(
        fetch_crypto.app, ["download-crypto", "--output", str(tmp_path)]
    )

    assert result.exit_code == 0, result.output
    expected = tmp_path / "bitfinex2-BTCUSDT-1h.pkl"
    assert f"data_path: '{expected}'" in result.output


def test_validate_all_raw_lob_separates_readable_from_valid(
    tmp_path: Path, monkeypatch, capsys
):
    """Issues #2111, #2181: files with no timestamps or no book passed as valid."""
    import sys

    from scripts import validate_all_raw_lob

    index = pd.date_range("2026-03-02 14:30", periods=10, freq="1s")
    suffix = "raw_mbp-10_us_hours.parquet"
    _write_lob(tmp_path / f"GOOD_{suffix}", index)
    _write_lob(tmp_path / f"ROWS_{suffix}", index)
    rows = pd.read_parquet(tmp_path / f"ROWS_{suffix}").reset_index(drop=True)
    rows.to_parquet(tmp_path / f"ROWS_{suffix}")
    pd.DataFrame({"x": range(10)}, index=index).to_parquet(tmp_path / f"X_{suffix}")
    monkeypatch.setattr(sys, "argv", ["validate_all_raw_lob.py", str(tmp_path)])

    with pytest.raises(SystemExit) as exc:
        validate_all_raw_lob.main()

    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert f"No datetime index in: 1 files (ROWS_{suffix})" in out
    assert "Readable files: 3" in out
    assert "Valid files: 1" in out


def test_fetch_stocks_records_the_files_actually_written(tmp_path: Path, monkeypatch):
    """Issue #1998: a renamed symbol was tracked under the requested name."""
    from scripts import fetch_stocks
    from trading_rl.data_fetchers import StockDataFetcher
    from trading_rl.data_fetchers.download_tracker import DownloadTracker

    index = pd.to_datetime(["2024-01-02 15:00"], utc=True)
    frame = pd.DataFrame({"price": [1.0], "size": [1], "symbol": ["META"]}, index=index)
    fetcher = StockDataFetcher(output_dir=str(tmp_path / "out"))
    monkeypatch.setattr(fetcher, "_fetch_databento_data", lambda **_: frame)
    tracker = DownloadTracker(cache_dir=str(tmp_path / "cache"))

    result = fetch_stocks.download_single_symbol(
        fetcher,
        tracker,
        "FB",
        "2024-01-02",
        "2024-01-02",
        "XNAS.ITCH",
        "trades",
        None,
        False,
        "databento",
    )

    name = "META_2024-01-02_2024-01-02_raw_trades.parquet"
    assert result["file"] == name
    (entry,) = tracker.cache.values()
    (recorded,) = entry["output_files"]
    assert recorded["exists"] and recorded["path"].endswith(name)
