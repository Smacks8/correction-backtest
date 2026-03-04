"""
Data fetching layer — wraps yfinance for OHLCV retrieval.
"""

from __future__ import annotations

import pandas as pd
import yfinance as yf


def fetch_ohlcv(
    ticker: str,
    start: str = "2015-01-01",
    end: str | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download OHLCV data for *ticker* via yfinance.

    Returns a DataFrame with columns:
        Date, Open, High, Low, Close, Volume
    sorted by Date ascending with a clean integer index.
    """
    data = yf.download(ticker, start=start, end=end, interval=interval, progress=False)

    if data.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'")

    # yfinance may return MultiIndex columns for single tickers; flatten
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data[["Open", "High", "Low", "Close", "Volume"]].copy()
    data = data.dropna()
    data = data.reset_index()

    # Normalise the date column name
    date_col = [c for c in data.columns if "date" in c.lower()]
    if date_col:
        data = data.rename(columns={date_col[0]: "Date"})
    if "Date" not in data.columns:
        data = data.rename(columns={data.columns[0]: "Date"})

    data = data.sort_values("Date").reset_index(drop=True)
    return data
