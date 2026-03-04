"""
Technical indicators used by the correction detector.

All functions operate on pandas Series / DataFrames and return
Series of the same length (NaN-padded where look-back is insufficient).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ── Trend / Moving Averages ────────────────────────────────────────────────

def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average."""
    return series.ewm(span=period, adjust=False).mean()


# ── Momentum ───────────────────────────────────────────────────────────────

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder smoothing)."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


# ── Volatility ─────────────────────────────────────────────────────────────

def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range."""
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


# ── Swing Detection ───────────────────────────────────────────────────────

def swing_highs(highs: pd.Series, order: int = 5) -> pd.Series:
    """
    Mark local swing highs.  Returns a boolean Series that is True at bars
    where ``highs[i]`` is the highest value in the window
    ``[i-order, i+order]``.
    """
    result = pd.Series(False, index=highs.index)
    values = highs.values
    n = len(values)
    for i in range(order, n - order):
        window = values[i - order : i + order + 1]
        if values[i] == np.nanmax(window) and not np.isnan(values[i]):
            result.iloc[i] = True
    return result


def swing_lows(lows: pd.Series, order: int = 5) -> pd.Series:
    """
    Mark local swing lows.  Returns a boolean Series that is True at bars
    where ``lows[i]`` is the lowest value in the window
    ``[i-order, i+order]``.
    """
    result = pd.Series(False, index=lows.index)
    values = lows.values
    n = len(values)
    for i in range(order, n - order):
        window = values[i - order : i + order + 1]
        if values[i] == np.nanmin(window) and not np.isnan(values[i]):
            result.iloc[i] = True
    return result


# ── Volume helpers ─────────────────────────────────────────────────────────

def volume_sma(volume: pd.Series, period: int) -> pd.Series:
    """Simple moving average of volume."""
    return volume.rolling(window=period, min_periods=1).mean()


# ── Candlestick patterns ──────────────────────────────────────────────────

def is_hammer(df: pd.DataFrame) -> pd.Series:
    """
    Detect hammer candles.
    Body is in the upper third of the range; lower shadow >= 2x body.
    """
    open_, high, low, close = df["Open"], df["High"], df["Low"], df["Close"]
    body = (close - open_).abs()
    full_range = high - low
    lower_shadow = pd.concat([open_, close], axis=1).min(axis=1) - low
    upper_shadow = high - pd.concat([open_, close], axis=1).max(axis=1)

    return (
        (full_range > 0)
        & (lower_shadow >= 2 * body)
        & (upper_shadow <= body * 0.5)
    )


def is_bullish_engulfing(df: pd.DataFrame) -> pd.Series:
    """
    Detect bullish engulfing: current bar is bullish and its body fully
    engulfs the previous bar's body.
    """
    open_, close = df["Open"], df["Close"]
    prev_open = open_.shift(1)
    prev_close = close.shift(1)

    prev_bearish = prev_close < prev_open
    curr_bullish = close > open_
    engulfs = (open_ <= prev_close) & (close >= prev_open)

    return prev_bearish & curr_bullish & engulfs
