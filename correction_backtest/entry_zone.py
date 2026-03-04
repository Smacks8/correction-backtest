"""
Entry Zone — computes clear entry, stop-loss, and target levels
from correction signals. All values in INR.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from .detector import CorrectionSignal, CorrectionType


@dataclass
class EntryZone:
    """A fully-defined trade setup with entry zone, SL, and targets."""

    symbol: str
    date: pd.Timestamp
    correction_type: CorrectionType

    # Entry zone (buy between these prices)
    entry_low: float    # conservative entry (lower bound)
    entry_ideal: float  # ideal entry (signal bar close)
    entry_high: float   # aggressive entry (upper bound)

    # Risk management
    stop_loss: float
    risk_per_share: float  # entry_ideal - stop_loss

    # Targets (multiples of risk)
    target_1r: float
    target_1_5r: float
    target_2r: float
    target_3r: float

    # Context
    fib_level: Optional[float] = None
    rally_pct: float = 0.0
    correction_pct: float = 0.0
    signal_strength: str = "Normal"  # "Strong", "Normal", "Weak"

    @property
    def reward_risk_1(self) -> float:
        return 1.0

    @property
    def reward_risk_2(self) -> float:
        return 2.0

    @property
    def reward_risk_3(self) -> float:
        return 3.0

    def position_size(self, capital: float, risk_pct: float = 2.0) -> int:
        """Calculate number of shares based on risk % of capital."""
        if self.risk_per_share <= 0:
            return 0
        risk_amount = capital * (risk_pct / 100)
        shares = int(risk_amount / self.risk_per_share)
        return max(1, shares)

    def investment_amount(self, capital: float, risk_pct: float = 2.0) -> float:
        """Total investment amount in INR."""
        return self.position_size(capital, risk_pct) * self.entry_ideal

    def potential_profit_1r(self, capital: float, risk_pct: float = 2.0) -> float:
        qty = self.position_size(capital, risk_pct)
        return qty * (self.target_1r - self.entry_ideal)

    def potential_loss(self, capital: float, risk_pct: float = 2.0) -> float:
        qty = self.position_size(capital, risk_pct)
        return qty * self.risk_per_share

    def summary(self, capital: float = 100_000) -> str:
        """Human-readable summary of the entry zone."""
        ctype = "PRICE-WISE" if self.correction_type == CorrectionType.PRICE_WISE else "TIME-WISE"
        qty = self.position_size(capital)
        lines = [
            f"{'='*55}",
            f"  ENTRY ZONE — {self.symbol} ({ctype})",
            f"  Signal: {self.date.strftime('%Y-%m-%d')} | Strength: {self.signal_strength}",
            f"{'='*55}",
            f"  Entry Zone:    Rs {self.entry_low:,.2f} — Rs {self.entry_high:,.2f}",
            f"  Ideal Entry:   Rs {self.entry_ideal:,.2f}",
            f"  Stop Loss:     Rs {self.stop_loss:,.2f}",
            f"  Risk/Share:    Rs {self.risk_per_share:,.2f}",
            f"{'─'*55}",
            f"  Target 1R:     Rs {self.target_1r:,.2f}  (+Rs {self.risk_per_share:,.2f})",
            f"  Target 1.5R:   Rs {self.target_1_5r:,.2f}  (+Rs {self.risk_per_share*1.5:,.2f})",
            f"  Target 2R:     Rs {self.target_2r:,.2f}  (+Rs {self.risk_per_share*2:,.2f})",
            f"  Target 3R:     Rs {self.target_3r:,.2f}  (+Rs {self.risk_per_share*3:,.2f})",
            f"{'─'*55}",
            f"  Position Size: {qty} shares (2% risk on Rs {capital:,.0f})",
            f"  Investment:    Rs {self.investment_amount(capital):,.2f}",
            f"  Max Loss:      Rs {self.potential_loss(capital):,.2f}",
            f"  Profit @1R:    Rs {self.potential_profit_1r(capital):,.2f}",
        ]
        if self.fib_level is not None:
            lines.append(f"  Fib Level:     {self.fib_level:.1%}")
        lines.append(f"{'='*55}")
        return "\n".join(lines)


def signal_to_entry_zone(
    signal: CorrectionSignal,
    df: pd.DataFrame,
    symbol: str = "",
) -> EntryZone:
    """Convert a CorrectionSignal into a clear EntryZone with levels."""
    idx = signal.bar_index
    entry_price = signal.entry_price
    sl = signal.stop_loss

    # Entry zone: signal bar close +/- 1% for zone
    zone_margin = entry_price * 0.01
    entry_low = entry_price - zone_margin
    entry_high = entry_price + zone_margin

    risk = entry_price - sl
    if risk <= 0:
        risk = entry_price * 0.02  # fallback 2% risk
        sl = entry_price - risk

    # Targets
    t1 = entry_price + risk * 1.0
    t1_5 = entry_price + risk * 1.5
    t2 = entry_price + risk * 2.0
    t3 = entry_price + risk * 3.0

    # Rally and correction context
    rally_pct = 0.0
    corr_pct = 0.0
    if signal.rally_start_idx < len(df) and signal.rally_end_idx < len(df):
        rally_low = df.at[signal.rally_start_idx, "Low"]
        rally_high = df.at[signal.rally_end_idx, "High"]
        if rally_low > 0:
            rally_pct = (rally_high - rally_low) / rally_low * 100
        if rally_high > 0:
            corr_pct = (rally_high - entry_price) / rally_high * 100

    # Signal strength based on multiple confirmations
    strength = _assess_strength(signal, df)

    return EntryZone(
        symbol=symbol or df.get("Symbol", pd.Series([""]))[0],
        date=signal.date,
        correction_type=signal.correction_type,
        entry_low=round(entry_low, 2),
        entry_ideal=round(entry_price, 2),
        entry_high=round(entry_high, 2),
        stop_loss=round(sl, 2),
        risk_per_share=round(risk, 2),
        target_1r=round(t1, 2),
        target_1_5r=round(t1_5, 2),
        target_2r=round(t2, 2),
        target_3r=round(t3, 2),
        fib_level=signal.fib_level,
        rally_pct=round(rally_pct, 1),
        correction_pct=round(corr_pct, 1),
        signal_strength=strength,
    )


def _assess_strength(signal: CorrectionSignal, df: pd.DataFrame) -> str:
    """Rate signal strength based on available context."""
    score = 0
    idx = signal.bar_index

    if idx >= len(df):
        return "Normal"

    row = df.iloc[idx]

    # Volume confirmation
    if idx > 20:
        avg_vol = df.iloc[idx - 20:idx]["Volume"].mean()
        if avg_vol > 0 and row["Volume"] > 2 * avg_vol:
            score += 2
        elif avg_vol > 0 and row["Volume"] > 1.5 * avg_vol:
            score += 1

    # Close near high of bar (bullish close)
    bar_range = row["High"] - row["Low"]
    if bar_range > 0:
        close_position = (row["Close"] - row["Low"]) / bar_range
        if close_position > 0.75:
            score += 1

    # Fib level quality (0.382 and 0.618 are strongest)
    if signal.fib_level is not None:
        if 0.35 <= signal.fib_level <= 0.42 or 0.58 <= signal.fib_level <= 0.65:
            score += 1

    if score >= 3:
        return "Strong"
    elif score >= 1:
        return "Normal"
    return "Weak"


def find_active_entry_zones(
    df: pd.DataFrame,
    signals: list[CorrectionSignal],
    symbol: str = "",
    lookback_bars: int = 10,
) -> list[EntryZone]:
    """
    Find entry zones from recent signals (within last N bars).
    These are actionable trade setups.
    """
    if not signals:
        return []

    n = len(df)
    cutoff = max(0, n - lookback_bars)

    zones = []
    for sig in signals:
        if sig.bar_index >= cutoff:
            zone = signal_to_entry_zone(sig, df, symbol)
            zones.append(zone)

    return zones
