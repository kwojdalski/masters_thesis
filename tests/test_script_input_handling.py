"""Regression tests for input handling in the data-download and validation scripts."""

from pathlib import Path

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
