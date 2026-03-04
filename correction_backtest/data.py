"""
Data fetching layer — Indian market (NSE/BSE) via yfinance.
Supports historical OHLCV for NIFTY stocks with .NS suffix.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import yfinance as yf


def to_nse_symbol(ticker: str) -> str:
    """Ensure ticker has .NS suffix for NSE."""
    ticker = ticker.strip().upper()
    if not ticker.endswith((".NS", ".BO")):
        ticker = f"{ticker}.NS"
    return ticker


def to_bse_symbol(ticker: str) -> str:
    """Ensure ticker has .BO suffix for BSE."""
    ticker = ticker.strip().upper()
    if not ticker.endswith((".NS", ".BO")):
        ticker = f"{ticker}.BO"
    return ticker


def clean_symbol(ticker: str) -> str:
    """Strip exchange suffix to get base symbol."""
    return ticker.replace(".NS", "").replace(".BO", "")


def fetch_ohlcv(
    ticker: str,
    start: str = "2018-01-01",
    end: Optional[str] = None,
    interval: str = "1d",
    exchange: str = "NSE",
) -> pd.DataFrame:
    """
    Download OHLCV data via yfinance for Indian market.

    Args:
        ticker: Stock symbol (e.g. 'RELIANCE', 'RELIANCE.NS', 'TCS')
        start: Start date YYYY-MM-DD
        end: End date YYYY-MM-DD (default: today)
        interval: Data interval (1d, 1wk, 1mo)
        exchange: 'NSE' or 'BSE'

    Returns:
        DataFrame with columns: Date, Open, High, Low, Close, Volume, Symbol
    """
    if exchange.upper() == "BSE":
        symbol = to_bse_symbol(ticker)
    else:
        symbol = to_nse_symbol(ticker)

    data = yf.download(symbol, start=start, end=end, interval=interval, progress=False)

    if data.empty:
        raise ValueError(f"No data returned for '{symbol}'. Check if the symbol is valid on NSE/BSE.")

    # yfinance may return MultiIndex columns; flatten
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data[["Open", "High", "Low", "Close", "Volume"]].copy()
    data = data.dropna()
    data = data.reset_index()

    # Normalise date column
    date_col = [c for c in data.columns if "date" in c.lower()]
    if date_col:
        data = data.rename(columns={date_col[0]: "Date"})
    if "Date" not in data.columns:
        data = data.rename(columns={data.columns[0]: "Date"})

    data["Symbol"] = clean_symbol(symbol)
    data = data.sort_values("Date").reset_index(drop=True)
    return data


def fetch_multiple(
    tickers: list[str],
    start: str = "2018-01-01",
    end: Optional[str] = None,
    exchange: str = "NSE",
) -> dict[str, pd.DataFrame]:
    """Fetch OHLCV for multiple tickers. Returns {symbol: DataFrame}."""
    results = {}
    for ticker in tickers:
        try:
            df = fetch_ohlcv(ticker, start=start, end=end, exchange=exchange)
            results[clean_symbol(ticker)] = df
        except Exception as e:
            print(f"  [SKIP] {ticker}: {e}")
    return results


def get_live_quote(ticker: str, exchange: str = "NSE") -> dict:
    """Get current quote for a ticker using yfinance."""
    symbol = to_nse_symbol(ticker) if exchange == "NSE" else to_bse_symbol(ticker)
    t = yf.Ticker(symbol)
    info = t.info
    return {
        "symbol": clean_symbol(symbol),
        "price": info.get("currentPrice") or info.get("regularMarketPrice", 0),
        "open": info.get("regularMarketOpen", 0),
        "high": info.get("regularMarketDayHigh", 0),
        "low": info.get("regularMarketDayLow", 0),
        "volume": info.get("regularMarketVolume", 0),
        "prev_close": info.get("regularMarketPreviousClose", 0),
        "change_pct": info.get("regularMarketChangePercent", 0),
    }
