"""Market data downloader/cache.

The app updates local CSV files each time it runs. yfinance's daily endpoint uses
an exclusive end date, so the code requests tomorrow to include the latest
available completed daily bar.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd
import yfinance as yf

from .universe import BENCHMARK_SYMBOL, DEFAULT_CANDIDATE_UNIVERSE


@dataclass(frozen=True)
class MarketData:
    close: pd.DataFrame
    volume: pd.DataFrame


CACHE_DIR = Path(__file__).resolve().parents[1] / "data_cache"
CLOSE_CACHE = CACHE_DIR / "close.csv"
VOLUME_CACHE = CACHE_DIR / "volume.csv"
YFINANCE_CACHE = CACHE_DIR / "yfinance"
STALE_TOLERANCE_DAYS = 3


def today_date() -> date:
    return datetime.now().date()


def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _read_cache(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return _normalize_index(df)


def _write_cache(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _normalize_index(df).sort_index().to_csv(path)


def _extract_field(raw: pd.DataFrame, symbols: list[str], field: str) -> pd.DataFrame:
    """Handle both yfinance MultiIndex layouts and single-symbol layout."""
    if raw.empty:
        return pd.DataFrame(columns=symbols)

    if isinstance(raw.columns, pd.MultiIndex):
        first_level = set(raw.columns.get_level_values(0))
        second_level = set(raw.columns.get_level_values(1))

        if field in first_level:
            df = raw[field]
        elif field in second_level:
            df = raw.xs(field, level=1, axis=1)
        else:
            return pd.DataFrame(columns=symbols)
    else:
        if field not in raw.columns:
            return pd.DataFrame(columns=symbols)
        symbol = symbols[0] if len(symbols) == 1 else "UNKNOWN"
        df = raw[[field]].rename(columns={field: symbol})

    df = _normalize_index(df)
    df.columns = [str(c).upper() for c in df.columns]
    return df.reindex(columns=symbols)


def _download(symbols: list[str], start: date, end: date) -> MarketData:
    if not symbols:
        return MarketData(pd.DataFrame(), pd.DataFrame())

    YFINANCE_CACHE.mkdir(parents=True, exist_ok=True)
    yf.cache.set_cache_location(str(YFINANCE_CACHE))

    yf_end = end + timedelta(days=1)
    raw = yf.download(
        tickers=" ".join(symbols),
        start=start.isoformat(),
        end=yf_end.isoformat(),
        group_by="column",
        auto_adjust=False,
        actions=False,
        progress=False,
        threads=True,
    )

    close_field = "Adj Close" if isinstance(raw, pd.DataFrame) and (
        (isinstance(raw.columns, pd.MultiIndex) and "Adj Close" in set(raw.columns.get_level_values(0)))
        or (not isinstance(raw.columns, pd.MultiIndex) and "Adj Close" in raw.columns)
    ) else "Close"

    close = _extract_field(raw, symbols, close_field)
    volume = _extract_field(raw, symbols, "Volume")
    close = close.dropna(axis=1, how="all")
    volume = volume.dropna(axis=1, how="all")
    common = [s for s in symbols if s in close.columns and s in volume.columns]
    return MarketData(close[common], volume[common])


def ensure_market_data(
    symbols: Iterable[str] | None = None,
    start: date | None = None,
    end: date | None = None,
) -> MarketData:
    """Load cached OHLCV data and update it through `end`.

    If the cache is missing, stale, or does not include the requested start date,
    the missing range is downloaded and merged into the cache.
    """
    symbol_list = sorted({s.upper() for s in (symbols or DEFAULT_CANDIDATE_UNIVERSE + [BENCHMARK_SYMBOL])})
    end = min(end or today_date(), today_date())
    start = start or date(end.year - 6, 1, 1)

    close = _read_cache(CLOSE_CACHE)
    volume = _read_cache(VOLUME_CACHE)

    missing_symbols = [s for s in symbol_list if s not in close.columns or s not in volume.columns]
    needs_full_refresh = close.empty or volume.empty

    if not needs_full_refresh:
        earliest = min(close.index.min().date(), volume.index.min().date())
        if earliest > start:
            needs_full_refresh = True

    if needs_full_refresh:
        downloaded = _download(symbol_list, start, end)
        if downloaded.close.empty or downloaded.volume.empty:
            if close.empty or volume.empty:
                raise ValueError(
                    "No market data is available. Check your internet connection, then refresh the app."
                )
        else:
            close, volume = downloaded.close, downloaded.volume
    else:
        if missing_symbols:
            downloaded_missing = _download(missing_symbols, start, end)
            if not downloaded_missing.close.empty and not downloaded_missing.volume.empty:
                close = pd.concat([close, downloaded_missing.close], axis=1)
                volume = pd.concat([volume, downloaded_missing.volume], axis=1)

        latest = min(close.index.max().date(), volume.index.max().date())
        if latest < end - timedelta(days=STALE_TOLERANCE_DAYS):
            update_start = max(start, latest - timedelta(days=7))
            downloaded = _download(symbol_list, update_start, end)
            close = pd.concat([close, downloaded.close]).sort_index()
            volume = pd.concat([volume, downloaded.volume]).sort_index()
            close = close[~close.index.duplicated(keep="last")]
            volume = volume[~volume.index.duplicated(keep="last")]

    close = _normalize_index(close).reindex(columns=symbol_list).dropna(axis=1, how="all")
    volume = _normalize_index(volume).reindex(columns=close.columns).dropna(axis=1, how="all")
    if close.empty or volume.empty:
        raise ValueError("No market data is available for the selected symbols and period.")

    close = close.loc[close.index.date >= start]
    volume = volume.loc[volume.index.date >= start]

    _write_cache(CLOSE_CACHE, close)
    _write_cache(VOLUME_CACHE, volume)
    return MarketData(close=close, volume=volume)
