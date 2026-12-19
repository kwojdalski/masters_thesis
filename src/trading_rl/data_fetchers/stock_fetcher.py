"""Stock market data fetcher backed by the Databento SDK."""

from __future__ import annotations

import importlib
import os
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from trading_rl.constants import MBOAction
from trading_rl.data_fetchers.base import BaseMarketDataFetcher


class StockDataFetcher(BaseMarketDataFetcher):
    """Fetch stock market data from Databento.

    The class keeps the public interface used by ``scripts/fetch_stocks.py``:
    data can be saved as raw records or aggregated to OHLCV bars.
    """

    def __init__(
        self,
        output_dir: str = "data/raw/stocks",
        log_level: int | str | None = None,
    ) -> None:
        super().__init__(output_dir=output_dir, log_level=log_level)

    def fetch_market_data(
        self,
        symbols: list[str],
        start_date: str,
        end_date: str | None = None,
        source: str = "databento",
        dataset: str | None = None,
        schema: str = "trades",
        timeframe: str | None = "1h",
        aggregate: bool = True,
        save_to_file: bool = True,
        output_filename: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Fetch stock market data.

        Parameters
        ----------
        symbols
            Stock symbols such as ``["AAPL", "MSFT"]``.
        start_date
            Start timestamp accepted by Databento, commonly ``YYYY-MM-DD``.
        end_date
            End timestamp. Defaults to the current UTC date.
        source
            Data source. Currently only ``"databento"`` is implemented.
        dataset
            Databento dataset such as ``"XNAS.ITCH"``.
        schema
            Databento schema such as ``"trades"``, ``"tbbo"``, ``"mbp-1"``,
            or ``"mbp-10"``.
        timeframe
            Pandas resampling frequency used when ``aggregate=True``.
        aggregate
            If true, convert records to OHLCV bars.
        save_to_file
            Save the fetched frame to parquet files.
        output_filename
            Optional explicit parquet filename for single-file output.
        **kwargs
            Extra Databento request parameters. Commonly ``stype_in``.
        """
        if not symbols:
            raise ValueError("At least one symbol is required")

        source_normalized = source.lower()
        if source_normalized != "databento":
            raise NotImplementedError(
                f"Unsupported stock data source: {source}. "
                "Only the Databento-backed StockDataFetcher is implemented."
            )

        dataset = dataset or "XNAS.ITCH"
        end_date = end_date or datetime.now(tz=UTC).strftime("%Y-%m-%d")
        self.logger.info(
            "Fetching stock data: symbols={}, dates={} to {}, source={}, "
            "dataset={}, schema={}",
            symbols,
            start_date,
            end_date,
            source_normalized,
            dataset,
            schema,
        )

        df = self._fetch_databento_data(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            dataset=dataset,
            schema=schema,
            **kwargs,
        )

        if df.empty:
            self.logger.warning("no data returned from databento")
            return df

        if aggregate:
            if timeframe is None:
                timeframe = "1h"
                self.logger.info("no timeframe specified, defaulting to 1h")
            df = self._convert_to_ohlcv(df, schema=schema, timeframe=timeframe)
        else:
            self.logger.info("keep raw data schema={}", schema)

        if save_to_file:
            suffix = timeframe if aggregate and timeframe else f"raw_{schema}"
            saved = self._save_stock_data(
                df=df,
                symbols=symbols,
                start_date=start_date,
                end_date=end_date,
                file_suffix=suffix,
                output_filename=output_filename,
            )
            # On the frame, not the fetcher, which parallel downloads share.
            df.attrs["output_files"] = [str(path) for path in saved]

        return df

    def fetch_stock_data(
        self,
        symbols: list[str],
        start_date: str,
        end_date: str | None = None,
        source: str = "databento",
        dataset: str | None = None,
        schema: str = "trades",
        timeframe: str | None = "1h",
        aggregate: bool = True,
        save_to_file: bool = True,
        output_filename: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Compatibility wrapper around :meth:`fetch_market_data`."""
        return self.fetch_market_data(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            source=source,
            dataset=dataset,
            schema=schema,
            timeframe=timeframe,
            aggregate=aggregate,
            save_to_file=save_to_file,
            output_filename=output_filename,
            **kwargs,
        )

    def fetch_from_config(
        self,
        config_path: str,
        output_filename: str | None = None,
    ) -> pd.DataFrame:
        """Fetch stock data using a YAML config with a ``stock_data`` section."""
        config = self.load_config(config_path)
        stock_config = config.get("stock_data", {})

        self.logger.info("fetch stock data config={}", config_path)
        return self.fetch_market_data(
            symbols=stock_config.get("symbols", []),
            start_date=stock_config.get("start_date"),
            end_date=stock_config.get("end_date"),
            source=stock_config.get("source", "databento"),
            dataset=stock_config.get("dataset"),
            schema=stock_config.get("schema", "trades"),
            timeframe=stock_config.get("timeframe", "1h"),
            aggregate=stock_config.get("aggregate", True),
            save_to_file=stock_config.get("save_to_file", True),
            output_filename=output_filename or stock_config.get("output_filename"),
            **stock_config.get("additional_params", {}),
        )

    def _fetch_databento_data(
        self,
        symbols: list[str],
        start_date: str,
        end_date: str,
        dataset: str,
        schema: str,
        **kwargs: Any,
    ) -> pd.DataFrame:
        db = self._import_databento()
        api_key = kwargs.pop("api_key", None) or os.getenv("DATABENTO_API_KEY")
        if not api_key:
            raise RuntimeError(
                "DATABENTO_API_KEY environment variable is not set. "
                "Export it before downloading Databento data."
            )

        request = {
            "dataset": dataset,
            "symbols": symbols,
            "schema": schema,
            "start": self._exchange_start(start_date, schema),
            "end": self._inclusive_end(end_date, schema),
            "stype_in": kwargs.pop("stype_in", "raw_symbol"),
        }
        request.update(self._supported_databento_kwargs(kwargs))

        client = db.Historical(api_key)
        store = client.timeseries.get_range(**request)
        if hasattr(store, "to_df"):
            df = store.to_df()
        elif isinstance(store, pd.DataFrame):
            df = store
        else:
            raise TypeError(
                "Databento get_range returned an unsupported object without to_df()."
            )

        return self._normalize_databento_frame(df, symbols=symbols)

    @classmethod
    def _is_day_bar_schema(cls, schema: str | None) -> bool:
        """Whether *schema* holds bars a day or more wide (e.g. ``ohlcv-1d``).

        Databento stamps such bars at 00:00 UTC of their own date, so they are
        selected by UTC date bounds, not by exchange-midnight instants (#1724).
        """
        if not schema or not schema.startswith("ohlcv-"):
            return False
        width = schema.removeprefix("ohlcv-")
        return width == "eod" or cls._spans_exchange_days(width)

    @classmethod
    def _exchange_start(cls, start_date: str, schema: str | None = None) -> str:
        """Convert a bare calendar-date start to exchange midnight in UTC.

        Databento reads bare dates as UTC midnight, which is 19:00/20:00 ET of
        the previous day. Bars are binned on the New York day (#1508), so the
        request window must start at New York midnight or it fetches an extra
        evening of after-hours trades. Day-wide bar schemas keep the bare date:
        their bars sit at UTC midnight, so New York midnight would skip the
        first day (#1724). Timestamps pass through unchanged.
        """
        if cls._is_day_bar_schema(schema):
            return start_date
        try:
            parsed = datetime.strptime(start_date, "%Y-%m-%d")  # noqa: DTZ007 -- bare calendar date, no tz in input format
        except ValueError:
            return start_date
        return pd.Timestamp(parsed, tz=cls._EXCHANGE_TZ).tz_convert("UTC").isoformat()

    @classmethod
    def _inclusive_end(cls, end_date: str, schema: str | None = None) -> str:
        """Shift a bare calendar-date end to the next exchange midnight.

        Databento's ``get_range`` treats ``end`` as exclusive, so a plain
        ``YYYY-MM-DD`` end_date would silently drop that entire day. Callers
        of this fetcher (CLI options, ``THESIS_DOWNLOADS``, filenames) all
        treat start/end as an inclusive calendar-day range, so bare dates are
        advanced by one day and expressed as New York midnight (in UTC) so the
        last session is complete (#1508). Day-wide bar schemas use the next
        bare date instead: their bars sit at UTC midnight, so New York midnight
        would pull in the bar of the day after ``end_date`` (#1724).
        Timestamps with more precision are passed through unchanged.
        """
        try:
            parsed = datetime.strptime(end_date, "%Y-%m-%d")  # noqa: DTZ007 -- bare calendar date, no tz in input format
        except ValueError:
            return end_date
        # Add the day to the naive date so DST days are not 23/25 hours off.
        next_day = parsed + timedelta(days=1)
        if cls._is_day_bar_schema(schema):
            return next_day.strftime("%Y-%m-%d")
        return pd.Timestamp(next_day, tz=cls._EXCHANGE_TZ).tz_convert("UTC").isoformat()

    @staticmethod
    def _supported_databento_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
        supported = {
            "stype_out",
            "limit",
            "path",
        }
        ignored = {"cache_enabled", "cache_ttl_hours", "normalize", "merge_all"}
        unknown = set(kwargs) - supported - ignored
        if unknown:
            raise TypeError(
                "Unsupported Databento request parameter(s): "
                f"{', '.join(sorted(unknown))}"
            )
        return {key: value for key, value in kwargs.items() if key in supported}

    @staticmethod
    def _import_databento() -> Any:
        try:
            return importlib.import_module("databento")
        except ImportError as exc:
            raise ImportError(
                "The 'databento' package is required for stock downloads. "
                "Install project dependencies with: uv sync"
            ) from exc

    @staticmethod
    def _normalize_databento_frame(
        df: pd.DataFrame,
        symbols: list[str],
    ) -> pd.DataFrame:
        normalized = df.copy()
        if isinstance(normalized.index, pd.DatetimeIndex):
            normalized.index.name = normalized.index.name or "timestamp"
        elif "timestamp" in normalized.columns:
            normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], utc=True)
            normalized = normalized.set_index("timestamp")
        elif "ts_event" in normalized.columns:
            normalized["ts_event"] = pd.to_datetime(normalized["ts_event"], utc=True)
            normalized = normalized.set_index("ts_event")

        if "symbol" not in normalized.columns and len(symbols) == 1:
            normalized["symbol"] = symbols[0]

        if "volume" not in normalized.columns and "size" in normalized.columns:
            normalized["volume"] = normalized["size"]

        # Stable: tied trades keep feed order, which decides a bar's open and close.
        return normalized.sort_index(kind="stable")

    def _convert_to_ohlcv(
        self,
        df: pd.DataFrame,
        schema: str,
        timeframe: str,
    ) -> pd.DataFrame:
        if (
            "symbol" not in df.columns
            and "instrument_id" in df.columns
            and df["instrument_id"].nunique() > 1
        ):
            raise ValueError(
                "Cannot aggregate several instruments without a 'symbol' column: "
                "their prices would mix in one bar"
            )

        required_cols = {"open", "high", "low", "close", "volume"}
        if required_cols.issubset(df.columns):
            return self._resample_bars(
                self._ensure_datetime_index(df), timeframe, schema=schema
            )

        working = self._ensure_datetime_index(df)
        if not isinstance(working.index, pd.DatetimeIndex):
            raise ValueError("Data must have a datetime index or timestamp column")

        if schema not in {"trades", "tbbo", "quotes", "mbp-1", "mbp-10"}:
            raise ValueError(f"Cannot aggregate unsupported Databento schema: {schema}")

        if schema in {"mbp-1", "mbp-10"} and "action" in working.columns:
            # Every book event has a price and size; only trades belong in a bar.
            working = working[working["action"].astype(str) == MBOAction.TRADE]
        if working.empty:
            self.logger.warning("no trades to aggregate schema={}", schema)
            return pd.DataFrame(columns=sorted(required_cols), index=working.index)

        working = self._add_price_column(working)
        frames = []
        if "symbol" in working.columns:
            for symbol, symbol_df in working.groupby("symbol", sort=False):
                ohlcv = self._resample_ohlcv(symbol_df, timeframe)
                ohlcv["symbol"] = symbol
                frames.append(ohlcv)
        else:
            frames.append(self._resample_ohlcv(working, timeframe))

        result = pd.concat(frames).sort_index(kind="stable")
        self.logger.info(
            "Converted {} {} records to {} OHLCV bars ({})",
            len(df),
            schema,
            len(result),
            timeframe,
        )
        return result

    @staticmethod
    def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
        working = df.copy()
        if isinstance(working.index, pd.DatetimeIndex):
            return working.sort_index(kind="stable")
        for column in ("timestamp", "ts_event", "time"):
            if column in working.columns:
                working[column] = pd.to_datetime(working[column], utc=True)
                return working.set_index(column).sort_index(kind="stable")
        return working

    @staticmethod
    def _add_price_column(df: pd.DataFrame) -> pd.DataFrame:
        working = df.copy()
        if "price" in working.columns:
            return working

        bid_columns = ("bid_px", "bid_price", "bid")
        ask_columns = ("ask_px", "ask_price", "ask")
        bid_col = next(
            (column for column in bid_columns if column in working.columns), None
        )
        ask_col = next(
            (column for column in ask_columns if column in working.columns), None
        )
        if bid_col and ask_col:
            working["price"] = (working[bid_col] + working[ask_col]) / 2
            return working

        raise ValueError(
            "Cannot aggregate records without a 'price' column or bid/ask columns"
        )

    @staticmethod
    def _pandas_frequency(timeframe: str) -> str:
        """pandas reads "5m" as five month-ends; minutes are "min"."""
        return re.sub(r"^(\d+)m$", r"\1min", timeframe)

    # Databento datasets handled here (XNAS.ITCH, XASE.TRADES, ...) are US
    # equity venues, whose trading day is a New York calendar day.
    _EXCHANGE_TZ = "America/New_York"

    @classmethod
    def _spans_exchange_days(cls, timeframe: str) -> bool:
        """Whether *timeframe* is a day or longer (needs calendar-day bins)."""
        try:
            offset = pd.tseries.frequencies.to_offset(cls._pandas_frequency(timeframe))
        except (ValueError, TypeError):
            return False
        # Calendar offsets (month, quarter, ...) have no fixed Timedelta but
        # are always longer than a day.
        if not isinstance(offset, pd.offsets.Tick):
            return True
        return pd.Timedelta(offset) >= pd.Timedelta(days=1)

    @classmethod
    def _to_exchange_time(cls, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        """Move a UTC index to exchange time for day-or-longer bars.

        UTC midnight falls at 19:00 ET in winter, inside after-hours trading, so
        UTC day bins would open each day at the previous evening's price (#1508).
        """
        index = df.index
        if (
            isinstance(index, pd.DatetimeIndex)
            and index.tz is not None
            and cls._spans_exchange_days(timeframe)
        ):
            return df.tz_convert(cls._EXCHANGE_TZ)
        return df

    @classmethod
    def _needs_wall_clock_bins(cls, index: pd.Index, timeframe: str) -> bool:
        """Whether sub-day bins must follow the exchange wall clock.

        pandas bins a tz-aware index in absolute time, so 2h/3h/4h bins sit
        on the UTC grid and shift by an hour against the session at each DST
        change: winter days got a 3-hour first bar and a 1-hour "4h" stub
        (#1826). Widths that divide one hour land on the same grid in UTC and
        New York time, so they keep the plain resample.
        """
        if not (isinstance(index, pd.DatetimeIndex) and index.tz is not None):
            return False
        if cls._spans_exchange_days(timeframe):
            return False
        try:
            offset = pd.tseries.frequencies.to_offset(cls._pandas_frequency(timeframe))
        except (ValueError, TypeError):
            return False
        if not isinstance(offset, pd.offsets.Tick):
            return False
        return pd.Timedelta(hours=1) % pd.Timedelta(offset) != pd.Timedelta(0)

    @classmethod
    def _to_exchange_wall_clock(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Drop the zone after moving to exchange time (naive local clock)."""
        return df.tz_convert(cls._EXCHANGE_TZ).tz_localize(None)

    @classmethod
    def _from_exchange_wall_clock(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Re-attach the exchange zone to bins labeled on the local clock.

        The ambiguous and missing DST hours (01:00-03:00 ET) are outside every
        US equity session, so their resolution only has to be well defined.
        """
        return df.tz_localize(
            cls._EXCHANGE_TZ, ambiguous=False, nonexistent="shift_forward"
        )

    @staticmethod
    def _bars_span_days(index: pd.Index) -> bool:
        """Whether the input bars are at least one day wide (median spacing)."""
        if not isinstance(index, pd.DatetimeIndex):
            return False
        unique = index.unique().sort_values()
        if len(unique) < 2:
            return False
        return bool(unique.to_series().diff().median() >= pd.Timedelta(days=1))

    @classmethod
    def _resample_bars(
        cls, bars: pd.DataFrame, timeframe: str, schema: str | None = None
    ) -> pd.DataFrame:
        """Combine downloaded bars (e.g. ohlcv-1m) into the requested timeframe.

        Args:
            bars: OHLCV bars with a datetime index.
            timeframe: Target bar width (e.g. ``"1d"``).
            schema: Databento schema of *bars*, if known. When omitted, the bar
                width is inferred from the index spacing.
        """
        original_tz = getattr(bars.index, "tz", None)
        # Bars already a day wide (ohlcv-1d, stamped at UTC midnight) carry
        # their own date; shifting them to New York time would relabel each
        # one as the previous day (#1554). The schema answers this exactly,
        # also for a single day where spacing is undefined (#1749).
        day_bars = (
            cls._is_day_bar_schema(schema)
            if schema is not None
            else cls._bars_span_days(bars.index)
        )
        wall_clock = False
        if not day_bars:
            wall_clock = cls._needs_wall_clock_bins(bars.index, timeframe)
            if wall_clock:
                bars = cls._to_exchange_wall_clock(bars)
            else:
                bars = cls._to_exchange_time(bars, timeframe)
        result = cls._resample_bars_in_index_tz(bars, timeframe)
        if wall_clock:
            result = cls._from_exchange_wall_clock(result)
        if original_tz is not None and result.index.tz is not None:
            result = result.tz_convert(original_tz)
        return result

    @classmethod
    def _resample_bars_in_index_tz(
        cls, bars: pd.DataFrame, timeframe: str
    ) -> pd.DataFrame:
        how = {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
        frequency = cls._pandas_frequency(timeframe)
        if "symbol" not in bars.columns:
            return bars.resample(frequency).agg(how).dropna()
        frames = [
            group.resample(frequency).agg(how).dropna().assign(symbol=symbol)
            for symbol, group in bars.groupby("symbol", sort=False)
        ]
        return pd.concat(frames).sort_index(kind="stable")

    # Empty bins are kept flat only across short gaps. A longer stretch with no
    # trades is a closed market (night, weekend), and flat zero-volume bars
    # there would feed hours of synthetic zero returns to the features.
    _MAX_FLAT_FILL = pd.Timedelta(hours=4)

    @classmethod
    def _resample_ohlcv(
        cls,
        df: pd.DataFrame,
        timeframe: str,
        max_flat_fill: pd.Timedelta | None = None,
    ) -> pd.DataFrame:
        original_tz = getattr(df.index, "tz", None)
        wall_clock = cls._needs_wall_clock_bins(df.index, timeframe)
        if wall_clock:
            df = cls._to_exchange_wall_clock(df)
        else:
            df = cls._to_exchange_time(df, timeframe)
        result = cls._resample_ohlcv_in_index_tz(df, timeframe, max_flat_fill)
        if wall_clock:
            result = cls._from_exchange_wall_clock(result)
        if original_tz is not None and result.index.tz is not None:
            result = result.tz_convert(original_tz)
        return result

    @staticmethod
    def _resample_ohlcv_in_index_tz(
        df: pd.DataFrame, timeframe: str, max_flat_fill: pd.Timedelta | None = None
    ) -> pd.DataFrame:
        if max_flat_fill is None:
            max_flat_fill = StockDataFetcher._MAX_FLAT_FILL
        timeframe = StockDataFetcher._pandas_frequency(timeframe)
        resampler = df["price"].resample(timeframe)
        price_bars = resampler.ohlc()
        traded = resampler.count() > 0
        if "volume" in df.columns:
            volume = df["volume"].resample(timeframe).sum()
        else:
            volume = resampler.count()
        # Nothing traded in an empty bar: it stays at the previous close.
        close = price_bars["close"].ffill()
        price_bars = price_bars.apply(lambda column: column.fillna(close))
        try:
            width = pd.Timedelta(pd.tseries.frequencies.to_offset(timeframe))
        except (ValueError, TypeError):
            return price_bars.assign(volume=volume).dropna()
        run_id = (traded != traded.shift()).cumsum()
        run_length = (~traded).astype(int).groupby(run_id).transform("sum")
        closed = ~traded & (run_length * width >= max_flat_fill)
        return price_bars.assign(volume=volume)[~closed].dropna()

    def _save_stock_data(
        self,
        df: pd.DataFrame,
        symbols: list[str],
        start_date: str,
        end_date: str,
        file_suffix: str,
        output_filename: str | None,
    ) -> list[Path]:
        """Write one parquet file per symbol and return the paths."""
        if "symbol" in df.columns and len(df["symbol"].dropna().unique()) > 1:
            paths = []
            for symbol in df["symbol"].dropna().unique():
                symbol_df = df[df["symbol"] == symbol].copy()
                filename = self._symbol_filename(
                    symbol=symbol,
                    start_date=start_date,
                    end_date=end_date,
                    file_suffix=file_suffix,
                    output_filename=output_filename,
                )
                paths.append(self._write_parquet(symbol_df, filename))
            return paths

        if output_filename is None:
            actual_symbols = (
                sorted(df["symbol"].dropna().unique())
                if "symbol" in df.columns
                else symbols
            )
            if set(actual_symbols) != set(symbols):
                self.logger.warning(
                    "requested symbols={} but data only contains={}",
                    symbols,
                    actual_symbols,
                )
            symbol_label = (
                actual_symbols[0]
                if len(actual_symbols) == 1
                else "_".join(actual_symbols)
            )
            output_filename = (
                f"{symbol_label}_{start_date}_{end_date}_{file_suffix}.parquet"
            )
        return [self._write_parquet(df, output_filename)]

    @staticmethod
    def _symbol_filename(
        symbol: str,
        start_date: str,
        end_date: str,
        file_suffix: str,
        output_filename: str | None,
    ) -> str:
        if output_filename is None:
            return f"{symbol}_{start_date}_{end_date}_{file_suffix}.parquet"
        base_name = output_filename.removesuffix(".parquet")
        return f"{base_name}_{symbol}.parquet"

    def _write_parquet(self, df: pd.DataFrame, filename: str) -> Path:
        output_path = self.output_dir / filename
        df.to_parquet(output_path)
        self.logger.info("save rows={} path={}", len(df), output_path)
        return output_path

    def list_available_datasets(self, source: str = "databento") -> dict[str, str]:
        """List common dataset identifiers."""
        if source.lower() == "databento":
            return {
                "XNAS.ITCH": "NASDAQ TotalView-ITCH",
                "XNYS.TRADES": "NYSE trades",
                "XASE.TRADES": "NYSE American trades",
                "ARCX.TRADES": "NYSE Arca trades and ETFs",
                "IEXG.TOPS": "IEX TOPS",
            }
        if source.lower() == "polygon":
            return {
                "stocks": "US stocks",
                "options": "US options",
                "indices": "Market indices",
                "crypto": "Cryptocurrencies",
            }
        return {}
