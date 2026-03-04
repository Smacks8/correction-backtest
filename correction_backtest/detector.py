"""
Correction detector — identifies price-wise and time-wise corrections
and generates entry signals when corrections end.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import numpy as np
import pandas as pd

from . import indicators as ind


class CorrectionType(Enum):
    PRICE_WISE = auto()
    TIME_WISE = auto()


@dataclass
class CorrectionSignal:
    """A detected end-of-correction entry signal."""

    bar_index: int              # iloc position of signal bar
    date: pd.Timestamp
    correction_type: CorrectionType
    entry_price: float          # close of signal bar
    stop_loss: float
    rally_start_idx: int        # iloc of rally beginning
    rally_end_idx: int          # iloc of swing high (rally top)
    correction_start_idx: int   # iloc where correction began
    fib_level: Optional[float]  # retracement ratio (price-wise only)


# ── Configuration ──────────────────────────────────────────────────────────

@dataclass
class DetectorConfig:
    # Rally detection
    min_rally_pct: float = 15.0     # minimum rally size (%)
    rally_lookback_min: int = 20    # minimum bars for rally
    rally_lookback_max: int = 60    # maximum bars for rally

    # Price-wise correction
    min_correction_pct: float = 8.0       # minimum drop from swing high (%)
    fib_retrace_min: float = 0.30         # minimum Fib retracement
    fib_retrace_max: float = 0.65         # maximum Fib retracement
    correction_vol_ratio: float = 0.70    # avg vol in correction < X * rally vol

    # Price-wise END signals
    rsi_period: int = 14
    ema_period: int = 20
    recovery_vol_multiple: float = 1.5    # volume on recovery bar vs correction avg

    # Time-wise correction
    base_range_pct: float = 7.0           # max price range in base (%)
    base_vol_ratio: float = 0.50          # avg vol < X * rally avg vol
    ema_proximity_pct: float = 3.0        # EMA within X% of price

    # Time-wise END signals
    breakout_vol_multiple: float = 2.0    # volume on breakout bar vs base avg
    breakout_body_ratio: float = 0.60     # body > X% of candle range

    # ATR for stops
    atr_period: int = 14
    swing_order: int = 5  # bars each side for swing detection


def detect_corrections(
    df: pd.DataFrame, cfg: DetectorConfig | None = None
) -> list[CorrectionSignal]:
    """
    Scan an OHLCV DataFrame and return a list of CorrectionSignal objects
    where a correction-end entry trigger fired.
    """
    if cfg is None:
        cfg = DetectorConfig()

    signals: list[CorrectionSignal] = []
    df = df.copy().reset_index(drop=True)

    # Pre-compute indicators
    df["EMA"] = ind.ema(df["Close"], cfg.ema_period)
    df["RSI"] = ind.rsi(df["Close"], cfg.rsi_period)
    df["ATR"] = ind.atr(df, cfg.atr_period)
    df["Hammer"] = ind.is_hammer(df)
    df["BullEngulf"] = ind.is_bullish_engulfing(df)
    df["SwingHigh"] = ind.swing_highs(df["High"], cfg.swing_order)
    df["SwingLow"] = ind.swing_lows(df["Low"], cfg.swing_order)

    # Find all swing highs as potential rally tops
    sh_indices = df.index[df["SwingHigh"]].tolist()

    for sh_idx in sh_indices:
        sh_price = df.at[sh_idx, "High"]

        # ── Step 1: Verify a prior rally exists ──
        rally_start_idx, rally_pct = _find_rally(df, sh_idx, cfg)
        if rally_start_idx is None:
            continue

        rally_low = df.loc[rally_start_idx:sh_idx, "Low"].min()

        # Average volume during the rally
        rally_vol_avg = df.loc[rally_start_idx:sh_idx, "Volume"].mean()

        # ── Step 2a: Look for PRICE-WISE correction after the swing high ──
        pw_signal = _check_price_wise(
            df, sh_idx, sh_price, rally_low, rally_start_idx,
            rally_vol_avg, cfg,
        )
        if pw_signal is not None:
            signals.append(pw_signal)

        # ── Step 2b: Look for TIME-WISE correction after the swing high ──
        tw_signal = _check_time_wise(
            df, sh_idx, sh_price, rally_start_idx,
            rally_vol_avg, cfg,
        )
        if tw_signal is not None:
            signals.append(tw_signal)

    return signals


# ── Internal helpers ───────────────────────────────────────────────────────

def _find_rally(
    df: pd.DataFrame, sh_idx: int, cfg: DetectorConfig
) -> tuple[Optional[int], float]:
    """
    Walk backwards from *sh_idx* to find a swing low that starts a rally
    of at least ``min_rally_pct`` within the look-back window.
    Returns (rally_start_idx, rally_pct) or (None, 0).
    """
    start = max(0, sh_idx - cfg.rally_lookback_max)
    end = max(0, sh_idx - cfg.rally_lookback_min + 1)
    if start >= sh_idx or end <= start:
        return None, 0.0

    window = df.loc[start:sh_idx]
    low_idx = int(window["Low"].idxmin())
    low_price = df.at[low_idx, "Low"]
    high_price = df.at[sh_idx, "High"]

    if low_price <= 0:
        return None, 0.0

    pct = (high_price - low_price) / low_price * 100
    if pct >= cfg.min_rally_pct:
        return low_idx, pct
    return None, 0.0


def _check_price_wise(
    df: pd.DataFrame,
    sh_idx: int,
    sh_price: float,
    rally_low: float,
    rally_start_idx: int,
    rally_vol_avg: float,
    cfg: DetectorConfig,
) -> Optional[CorrectionSignal]:
    """Check for a price-wise correction following the swing high."""
    n = len(df)
    # We need bars after the swing high
    if sh_idx + 2 >= n:
        return None

    # Walk forward to find the correction low
    search_end = min(sh_idx + cfg.rally_lookback_max, n)
    corr_slice = df.iloc[sh_idx:search_end]
    if corr_slice.empty:
        return None

    corr_low_iloc = int(corr_slice["Low"].idxmin())
    corr_low_price = df.at[corr_low_iloc, "Low"]

    # Rule 2: correction must drop > min_correction_pct from swing high
    drop_pct = (sh_price - corr_low_price) / sh_price * 100
    if drop_pct < cfg.min_correction_pct:
        return None

    # Rule 3: Fib retracement between min and max
    rally_range = sh_price - rally_low
    if rally_range <= 0:
        return None
    retrace_ratio = (sh_price - corr_low_price) / rally_range
    if not (cfg.fib_retrace_min <= retrace_ratio <= cfg.fib_retrace_max):
        return None

    # Rule 4: volume during correction < threshold * rally volume
    corr_vol_avg = df.loc[sh_idx:corr_low_iloc, "Volume"].mean()
    if rally_vol_avg > 0 and corr_vol_avg / rally_vol_avg > cfg.correction_vol_ratio:
        return None

    # Rule 5: END signal — scan bars after correction low
    signal_search_end = min(corr_low_iloc + cfg.rally_lookback_max, n)
    for i in range(corr_low_iloc + 1, signal_search_end):
        if _price_wise_trigger(df, i, corr_low_iloc, corr_vol_avg, cfg):
            atr_val = df.at[i, "ATR"] if not np.isnan(df.at[i, "ATR"]) else 0
            return CorrectionSignal(
                bar_index=i,
                date=df.at[i, "Date"] if "Date" in df.columns else pd.Timestamp.now(),
                correction_type=CorrectionType.PRICE_WISE,
                entry_price=df.at[i, "Close"],
                stop_loss=corr_low_price - atr_val,
                rally_start_idx=rally_start_idx,
                rally_end_idx=sh_idx,
                correction_start_idx=sh_idx,
                fib_level=retrace_ratio,
            )
    return None


def _price_wise_trigger(
    df: pd.DataFrame, i: int, corr_low_idx: int,
    corr_vol_avg: float, cfg: DetectorConfig,
) -> bool:
    """
    Return True if bar *i* satisfies at least the core price-wise END
    conditions:
      - Hammer or bullish engulfing candle, OR RSI divergence
      - Price closes above 20 EMA
      - Volume on bar > 1.5x correction average
    """
    row = df.iloc[i]

    # Candlestick pattern present
    candle_ok = row["Hammer"] or row["BullEngulf"]

    # RSI divergence: price made a lower low vs corr_low but RSI is higher
    rsi_div = False
    if i > corr_low_idx:
        rsi_now = row["RSI"]
        rsi_at_low = df.at[corr_low_idx, "RSI"]
        price_lower = row["Low"] <= df.at[corr_low_idx, "Low"]
        if not (np.isnan(rsi_now) or np.isnan(rsi_at_low)):
            rsi_div = price_lower and (rsi_now > rsi_at_low)

    pattern_ok = candle_ok or rsi_div

    # Price above EMA
    ema_ok = row["Close"] > row["EMA"]

    # Volume spike
    vol_ok = corr_vol_avg > 0 and (row["Volume"] > cfg.recovery_vol_multiple * corr_vol_avg)

    return pattern_ok and ema_ok and vol_ok


def _check_time_wise(
    df: pd.DataFrame,
    sh_idx: int,
    sh_price: float,
    rally_start_idx: int,
    rally_vol_avg: float,
    cfg: DetectorConfig,
) -> Optional[CorrectionSignal]:
    """Check for a time-wise (sideways base) correction after the swing high."""
    n = len(df)
    min_base_bars = 10
    if sh_idx + min_base_bars >= n:
        return None

    search_end = min(sh_idx + cfg.rally_lookback_max * 2, n)

    # Slide a window looking for a qualifying base
    for base_end in range(sh_idx + min_base_bars, search_end):
        base = df.iloc[sh_idx:base_end + 1]
        base_high = base["High"].max()
        base_low = base["Low"].min()

        if base_low <= 0:
            continue

        # Rule 2: tight range
        range_pct = (base_high - base_low) / base_low * 100
        if range_pct > cfg.base_range_pct:
            continue

        # Rule 3: volume dry-up
        base_vol_avg = base["Volume"].mean()
        if rally_vol_avg > 0 and base_vol_avg / rally_vol_avg > cfg.base_vol_ratio:
            continue

        # Rule 4: EMA convergence
        last_close = df.at[base_end, "Close"]
        last_ema = df.at[base_end, "EMA"]
        if last_ema <= 0 or np.isnan(last_ema):
            continue
        ema_gap_pct = abs(last_close - last_ema) / last_ema * 100
        if ema_gap_pct > cfg.ema_proximity_pct:
            continue

        # Rule 5: look for breakout bar after base
        for i in range(base_end + 1, min(base_end + 20, n)):
            if _time_wise_trigger(df, i, base_high, base_vol_avg, base_low, cfg):
                return CorrectionSignal(
                    bar_index=i,
                    date=df.at[i, "Date"] if "Date" in df.columns else pd.Timestamp.now(),
                    correction_type=CorrectionType.TIME_WISE,
                    entry_price=df.at[i, "Close"],
                    stop_loss=base_low,
                    rally_start_idx=rally_start_idx,
                    rally_end_idx=sh_idx,
                    correction_start_idx=sh_idx,
                    fib_level=None,
                )

    return None


def _time_wise_trigger(
    df: pd.DataFrame, i: int, base_high: float,
    base_vol_avg: float, base_low: float,
    cfg: DetectorConfig,
) -> bool:
    """
    Return True if bar *i* satisfies the time-wise END conditions:
      - Close above base high (resistance break)
      - Volume > 2x base average
      - Body > 60% of candle range (conviction)
    """
    row = df.iloc[i]
    close, open_ = row["Close"], row["Open"]
    high, low = row["High"], row["Low"]

    breakout = close > base_high

    vol_ok = base_vol_avg > 0 and (row["Volume"] > cfg.breakout_vol_multiple * base_vol_avg)

    candle_range = high - low
    body = abs(close - open_)
    body_ok = candle_range > 0 and (body / candle_range > cfg.breakout_body_ratio)

    return breakout and vol_ok and body_ok
