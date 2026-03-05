"""
Streamlit Dashboard — web UI for monitoring, backtesting, paper trading, and live trading.

Run with: streamlit run correction_backtest/dashboard.py
"""

from __future__ import annotations

import sys
import time
import threading
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np

# Ensure package is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from correction_backtest.data import fetch_ohlcv, get_live_quote, clean_symbol
from correction_backtest.detector import DetectorConfig, detect_corrections, CorrectionType
from correction_backtest.entry_zone import signal_to_entry_zone, find_active_entry_zones, EntryZone
from correction_backtest.backtest import BacktestConfig, run_backtest
from correction_backtest.paper_trader import PaperTrader
from correction_backtest.monitor import LiveMonitor, MonitorConfig
from correction_backtest.universe import NIFTY50, NIFTY50_SECTORS, get_all_sectors
from correction_backtest.indicators import ema, rsi, atr, volume_sma


# ── Page Config ────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Correction Backtest — Indian Market",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Session State Init ─────────────────────────────────────────────────────

if "paper_trader" not in st.session_state:
    st.session_state.paper_trader = PaperTrader(capital=100_000)

if "monitor" not in st.session_state:
    st.session_state.monitor = None

if "scan_results" not in st.session_state:
    st.session_state.scan_results = None

if "live_refresh_active" not in st.session_state:
    st.session_state.live_refresh_active = False





# ── Sidebar ─────────────────────────────────────────────────────────────────

st.sidebar.title("Correction Backtest")
st.sidebar.caption("Indian Market (NSE)")

page = st.sidebar.radio(
    "Navigate",
    ["Scanner", "Backtest", "Paper Trading", "Live Monitor", "Settings"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Quick Stats**")
portfolio = st.session_state.paper_trader.get_portfolio()
st.sidebar.metric("Portfolio Value", f"₹{portfolio.total_value:,.0f}", f"{portfolio.total_pnl_pct:+.1f}%")
st.sidebar.metric("Open Positions", len(portfolio.positions))
st.sidebar.metric("Cash Available", f"₹{portfolio.cash:,.0f}")


# ── Helper Functions ────────────────────────────────────────────────────────

def get_detector_config() -> DetectorConfig:
    """Build detector config from session state settings."""
    return DetectorConfig(
        min_rally_pct=st.session_state.get("min_rally_pct", 15.0),
        min_correction_pct=st.session_state.get("min_correction_pct", 8.0),
        fib_retrace_min=st.session_state.get("fib_min", 0.30),
        fib_retrace_max=st.session_state.get("fib_max", 0.65),
        base_range_pct=st.session_state.get("base_range_pct", 7.0),
    )


def plot_candlestick_with_zones(df: pd.DataFrame, zones: list[EntryZone], symbol: str):
    """Plot price chart with entry zones marked."""
    import plotly.graph_objects as go

    fig = go.Figure()

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df["Date"],
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name=symbol,
        increasing_line_color="#26a69a",
        decreasing_line_color="#ef5350",
    ))

    # EMA
    if "EMA" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["Date"], y=df["EMA"],
            mode="lines", name="20 EMA",
            line=dict(color="orange", width=1),
        ))

    # Entry zones
    for zone in zones:
        color = "rgba(76, 175, 80, 0.15)" if zone.signal_strength == "Strong" else "rgba(33, 150, 243, 0.15)"
        border_color = "#4CAF50" if zone.signal_strength == "Strong" else "#2196F3"

        # Entry zone band
        fig.add_hrect(
            y0=zone.entry_low, y1=zone.entry_high,
            fillcolor=color,
            line=dict(color=border_color, width=1, dash="dash"),
            annotation_text=f"Entry Zone",
            annotation_position="top left",
        )

        # Stop loss line
        fig.add_hline(
            y=zone.stop_loss,
            line_color="#F44336", line_dash="dot", line_width=1,
            annotation_text=f"SL: ₹{zone.stop_loss:,.0f}",
            annotation_position="bottom right",
        )

        # Target lines
        for label, target, tcolor in [
            ("T1", zone.target_1r, "#4CAF50"),
            ("T2", zone.target_2r, "#2196F3"),
            ("T3", zone.target_3r, "#9C27B0"),
        ]:
            fig.add_hline(
                y=target,
                line_color=tcolor, line_dash="dot", line_width=1,
                annotation_text=f"{label}: ₹{target:,.0f}",
                annotation_position="top right",
            )

    fig.update_layout(
        title=f"{symbol} — Correction Analysis",
        yaxis_title="Price (₹)",
        xaxis_rangeslider_visible=False,
        height=500,
        template="plotly_dark",
    )

    return fig


def plot_detailed_analysis_chart(df: pd.DataFrame, zone: EntryZone, signal, symbol: str):
    """
    Build a multi-panel interactive chart showing the full correction story:
    - Panel 1: Price with rally, correction, and entry annotations + drawing tools
    - Panel 2: Volume with average line
    - Panel 3: RSI with overbought/oversold
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.55, 0.2, 0.25],
        subplot_titles=[
            f"{symbol} — Correction Setup Analysis",
            "Volume Profile",
            "RSI (14)",
        ],
    )

    # ── Panel 1: Candlestick with annotations ──
    fig.add_trace(go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name=symbol,
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ), row=1, col=1)

    # 20 EMA
    if "EMA" not in df.columns:
        df = df.copy()
        df["EMA"] = ema(df["Close"], 20)
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["EMA"],
        mode="lines", name="20 EMA",
        line=dict(color="orange", width=1.5, dash="solid"),
    ), row=1, col=1)

    # Rally phase highlight (green shaded area)
    rally_start = signal.rally_start_idx
    rally_end = signal.rally_end_idx
    if rally_start < len(df) and rally_end < len(df):
        rally_dates = df["Date"].iloc[rally_start:rally_end + 1]
        rally_highs = df["High"].iloc[rally_start:rally_end + 1]
        rally_lows = df["Low"].iloc[rally_start:rally_end + 1]
        fig.add_trace(go.Scatter(
            x=list(rally_dates) + list(rally_dates[::-1]),
            y=list(rally_highs) + list(rally_lows[::-1]),
            fill="toself", fillcolor="rgba(76,175,80,0.08)",
            line=dict(color="rgba(76,175,80,0.3)", width=1),
            name="Rally Phase", showlegend=True,
        ), row=1, col=1)

        # Rally start marker
        fig.add_trace(go.Scatter(
            x=[df["Date"].iloc[rally_start]],
            y=[df["Low"].iloc[rally_start]],
            mode="markers+text",
            marker=dict(symbol="triangle-up", size=14, color="#4CAF50"),
            text=["Rally Start"], textposition="bottom center",
            textfont=dict(size=10, color="#4CAF50"),
            name="Rally Start", showlegend=False,
        ), row=1, col=1)

        # Swing high marker
        fig.add_trace(go.Scatter(
            x=[df["Date"].iloc[rally_end]],
            y=[df["High"].iloc[rally_end]],
            mode="markers+text",
            marker=dict(symbol="triangle-down", size=14, color="#FF9800"),
            text=["Swing High"], textposition="top center",
            textfont=dict(size=10, color="#FF9800"),
            name="Swing High", showlegend=False,
        ), row=1, col=1)

    # Correction phase highlight (red shaded area)
    corr_start = signal.correction_start_idx
    signal_bar = signal.bar_index
    if corr_start < len(df) and signal_bar < len(df):
        corr_dates = df["Date"].iloc[corr_start:signal_bar + 1]
        corr_highs = df["High"].iloc[corr_start:signal_bar + 1]
        corr_lows = df["Low"].iloc[corr_start:signal_bar + 1]
        if len(corr_dates) > 1:
            fig.add_trace(go.Scatter(
                x=list(corr_dates) + list(corr_dates[::-1]),
                y=list(corr_highs) + list(corr_lows[::-1]),
                fill="toself", fillcolor="rgba(244,67,54,0.08)",
                line=dict(color="rgba(244,67,54,0.3)", width=1),
                name="Correction Phase", showlegend=True,
            ), row=1, col=1)

    # Entry signal marker
    if signal_bar < len(df):
        fig.add_trace(go.Scatter(
            x=[df["Date"].iloc[signal_bar]],
            y=[df["Close"].iloc[signal_bar]],
            mode="markers+text",
            marker=dict(symbol="star", size=16, color="#FFD700", line=dict(width=1, color="#000")),
            text=["BUY SIGNAL"], textposition="top center",
            textfont=dict(size=11, color="#FFD700", family="Arial Black"),
            name="Entry Signal", showlegend=False,
        ), row=1, col=1)

    # Entry zone band
    entry_color = "rgba(76,175,80,0.15)" if zone.signal_strength == "Strong" else "rgba(33,150,243,0.15)"
    fig.add_hrect(
        y0=zone.entry_low, y1=zone.entry_high,
        fillcolor=entry_color,
        line=dict(color="#4CAF50" if zone.signal_strength == "Strong" else "#2196F3", width=1, dash="dash"),
        annotation_text="Entry Zone", annotation_position="top left",
        row=1, col=1,
    )

    # Stop loss
    fig.add_hline(
        y=zone.stop_loss, line_color="#F44336", line_dash="dash", line_width=2,
        annotation_text=f"Stop Loss: ₹{zone.stop_loss:,.0f}",
        annotation_position="bottom right",
        row=1, col=1,
    )

    # Targets
    for label, target, tcolor, dash in [
        ("T1 (1R)", zone.target_1r, "#4CAF50", "dot"),
        ("T2 (2R)", zone.target_2r, "#2196F3", "dashdot"),
        ("T3 (3R)", zone.target_3r, "#9C27B0", "dash"),
    ]:
        fig.add_hline(
            y=target, line_color=tcolor, line_dash=dash, line_width=1.5,
            annotation_text=f"{label}: ₹{target:,.0f}",
            annotation_position="top right",
            row=1, col=1,
        )

    # Fibonacci level line (if price-wise)
    if zone.fib_level is not None and rally_start < len(df) and rally_end < len(df):
        rally_high_price = df["High"].iloc[rally_end]
        rally_low_price = df["Low"].iloc[rally_start]
        fib_price = rally_high_price - zone.fib_level * (rally_high_price - rally_low_price)
        fig.add_hline(
            y=fib_price, line_color="#FF9800", line_dash="dot", line_width=1,
            annotation_text=f"Fib {zone.fib_level:.1%}: ₹{fib_price:,.0f}",
            annotation_position="bottom left",
            row=1, col=1,
        )

    # ── Panel 2: Volume ──
    colors = ["#26a69a" if c >= o else "#ef5350" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df["Date"], y=df["Volume"], marker_color=colors,
        name="Volume", showlegend=False,
    ), row=2, col=1)

    # Volume average line
    vol_avg = volume_sma(df["Volume"], 20)
    fig.add_trace(go.Scatter(
        x=df["Date"], y=vol_avg,
        mode="lines", name="Vol 20 SMA",
        line=dict(color="#FFD700", width=1),
    ), row=2, col=1)

    # ── Panel 3: RSI ──
    rsi_series = rsi(df["Close"], 14)
    fig.add_trace(go.Scatter(
        x=df["Date"], y=rsi_series,
        mode="lines", name="RSI (14)",
        line=dict(color="#AB47BC", width=1.5),
    ), row=3, col=1)
    fig.add_hline(y=70, line_color="rgba(244,67,54,0.5)", line_dash="dot", row=3, col=1)
    fig.add_hline(y=30, line_color="rgba(76,175,80,0.5)", line_dash="dot", row=3, col=1)
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(244,67,54,0.05)", line_width=0, row=3, col=1)
    fig.add_hrect(y0=0, y1=30, fillcolor="rgba(76,175,80,0.05)", line_width=0, row=3, col=1)

    # Mark RSI at signal bar
    if signal_bar < len(rsi_series):
        rsi_at_signal = rsi_series.iloc[signal_bar]
        if not np.isnan(rsi_at_signal):
            fig.add_trace(go.Scatter(
                x=[df["Date"].iloc[signal_bar]],
                y=[rsi_at_signal],
                mode="markers",
                marker=dict(symbol="star", size=12, color="#FFD700"),
                name="RSI at Signal", showlegend=False,
            ), row=3, col=1)

    # ── Layout with drawing tools ──
    fig.update_layout(
        height=750,
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        # Enable drawing tools
        dragmode="drawline",
        newshape=dict(
            line=dict(color="#FFD700", width=2),
            fillcolor="rgba(255,215,0,0.1)",
        ),
        modebar_add=[
            "drawline", "drawcircle", "drawrect",
            "drawopenpath", "eraseshape",
        ],
    )
    fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)

    return fig


def build_signal_rationale(zone: EntryZone, signal, df: pd.DataFrame) -> dict:
    """
    Build a detailed explanation of WHY this stock was picked,
    including all the detection rules that were satisfied.
    """
    idx = signal.bar_index
    rally_start = signal.rally_start_idx
    rally_end = signal.rally_end_idx

    rationale = {
        "correction_type": "Price-Wise Correction" if signal.correction_type == CorrectionType.PRICE_WISE else "Time-Wise Correction (Sideways Base)",
        "rules_satisfied": [],
        "entry_logic": [],
        "target_logic": [],
        "risk_assessment": [],
    }

    # Rally info
    if rally_start < len(df) and rally_end < len(df):
        rally_low = df["Low"].iloc[rally_start]
        rally_high = df["High"].iloc[rally_end]
        rally_pct = (rally_high - rally_low) / rally_low * 100 if rally_low > 0 else 0
        rally_bars = rally_end - rally_start

        rationale["rules_satisfied"].append(
            f"Prior rally of **{rally_pct:.1f}%** detected over {rally_bars} bars "
            f"(₹{rally_low:,.0f} to ₹{rally_high:,.0f}) — meets >=15% threshold"
        )

    if signal.correction_type == CorrectionType.PRICE_WISE:
        # Price-wise rules
        if zone.correction_pct > 0:
            rationale["rules_satisfied"].append(
                f"Correction drop of **{zone.correction_pct:.1f}%** from swing high — meets >=8% threshold"
            )
        if zone.fib_level is not None:
            rationale["rules_satisfied"].append(
                f"Fibonacci retracement at **{zone.fib_level:.1%}** — within 30%-65% golden zone"
            )
        rationale["rules_satisfied"].append(
            "Volume during correction lower than rally average — confirms healthy pullback"
        )

        # Entry trigger
        if idx < len(df):
            row = df.iloc[idx]
            triggers = []
            try:
                if "Hammer" in df.columns and bool(row["Hammer"]):
                    triggers.append("Hammer candlestick pattern")
            except (KeyError, ValueError):
                pass
            try:
                if "BullEngulf" in df.columns and bool(row["BullEngulf"]):
                    triggers.append("Bullish engulfing pattern")
            except (KeyError, ValueError):
                pass
            try:
                if "EMA" in df.columns and float(row["Close"]) > float(row["EMA"]):
                    triggers.append("Price closed above 20 EMA")
            except (KeyError, ValueError, TypeError):
                pass
            if triggers:
                rationale["entry_logic"].append("Bullish reversal confirmed by: " + ", ".join(triggers))
            else:
                rationale["entry_logic"].append("Entry triggered by bullish price action + EMA reclaim + volume spike")

            rationale["entry_logic"].append(
                "Signal bar volume spike confirms institutional buying interest"
            )
    else:
        # Time-wise rules
        rationale["rules_satisfied"].append(
            "Tight sideways range detected — base formation (<=7% range)"
        )
        rationale["rules_satisfied"].append(
            "Volume dry-up during base — sellers exhausted"
        )
        rationale["rules_satisfied"].append(
            "EMA convergence — price consolidating around moving average"
        )
        rationale["entry_logic"].append(
            "Breakout above base resistance with strong volume (>2x base average)"
        )
        rationale["entry_logic"].append(
            "Conviction candle — body >60% of range confirms genuine breakout"
        )

    # Target logic
    risk = zone.risk_per_share
    rationale["target_logic"] = [
        f"Risk per share: **₹{risk:,.2f}** (entry ₹{zone.entry_ideal:,.2f} - SL ₹{zone.stop_loss:,.2f})",
        f"T1 (1R): ₹{zone.target_1r:,.2f} — conservative target, 1x risk reward",
        f"T2 (2R): ₹{zone.target_2r:,.2f} — primary target, 2x risk reward",
        f"T3 (3R): ₹{zone.target_3r:,.2f} — stretch target, 3x risk reward",
    ]

    # Risk assessment
    strength_color = "green" if zone.signal_strength == "Strong" else ("blue" if zone.signal_strength == "Normal" else "orange")
    rationale["risk_assessment"] = [
        f"Signal strength: **{zone.signal_strength}** :{strength_color}[{zone.signal_strength}]",
        f"Risk/Reward at T2: **1:{zone.reward_risk_2:.1f}**",
    ]
    if zone.rally_pct > 20:
        rationale["risk_assessment"].append("Strong prior trend supports continuation")
    if zone.fib_level and 0.35 <= zone.fib_level <= 0.42:
        rationale["risk_assessment"].append("Fibonacci 38.2% — strongest reversal level")
    elif zone.fib_level and 0.58 <= zone.fib_level <= 0.65:
        rationale["risk_assessment"].append("Fibonacci 61.8% — deep value entry, higher risk/reward")

    return rationale


def plot_backtest_results(df: pd.DataFrame, result, symbol: str):
    """Plot backtest results with trades."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.5, 0.2, 0.3],
        subplot_titles=[f"{symbol} Price + Trades", "Volume", "Equity Curve"],
    )

    # Price
    fig.add_trace(go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name=symbol,
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ), row=1, col=1)

    # Trade markers
    for trade in result.trades:
        color = "#4CAF50" if trade.outcome == "win" else "#F44336"
        if trade.signal.bar_index < len(df):
            fig.add_trace(go.Scatter(
                x=[df.at[trade.signal.bar_index, "Date"]],
                y=[trade.entry_price],
                mode="markers",
                marker=dict(symbol="triangle-up", size=10, color=color),
                name=f"{'Win' if trade.outcome == 'win' else 'Loss'} Entry",
                showlegend=False,
            ), row=1, col=1)

    # Volume
    colors = ["#26a69a" if c >= o else "#ef5350" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df["Date"], y=df["Volume"], marker_color=colors, name="Volume",
        showlegend=False,
    ), row=2, col=1)

    # Equity
    if not result.equity_curve.empty:
        fig.add_trace(go.Scatter(
            y=result.equity_curve.values,
            mode="lines", fill="tozeroy",
            line=dict(color="#9C27B0"), name="Equity",
        ), row=3, col=1)

    fig.update_layout(
        height=800, template="plotly_dark",
        xaxis_rangeslider_visible=False,
    )

    return fig


# ── PAGES ──────────────────────────────────────────────────────────────────

def page_scanner():
    st.header("Correction Scanner")
    st.caption("Scan NIFTY 50 stocks for active correction entry zones")

    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        scan_scope = st.selectbox(
            "Scan Scope",
            ["NIFTY 50 (All)", "Custom Symbols"] + [f"Sector: {s}" for s in get_all_sectors()],
        )

    with col2:
        lookback = st.selectbox("Lookback Period", ["1 Year", "2 Years", "3 Years", "6 Months"], index=0)
        lookback_map = {"6 Months": 180, "1 Year": 365, "2 Years": 730, "3 Years": 1095}
        lookback_days = lookback_map[lookback]

    with col3:
        signal_filter = st.selectbox("Signal Filter", ["All", "Price-Wise Only", "Time-Wise Only", "Strong Only"])

    # Custom symbols input
    custom_symbols = []
    if scan_scope == "Custom Symbols":
        custom_input = st.text_input("Enter symbols (comma-separated)", "RELIANCE, TCS, INFY, HDFCBANK")
        custom_symbols = [s.strip().upper() for s in custom_input.split(",") if s.strip()]

    if st.button("Scan Now", type="primary", use_container_width=True):
        # Determine watchlist
        if scan_scope == "NIFTY 50 (All)":
            watchlist = NIFTY50
        elif scan_scope == "Custom Symbols":
            watchlist = custom_symbols
        else:
            sector = scan_scope.replace("Sector: ", "")
            watchlist = NIFTY50_SECTORS.get(sector, [])

        if not watchlist:
            st.warning("No symbols to scan.")
            return

        cfg = get_detector_config()
        progress = st.progress(0, text="Scanning...")
        results = []

        for i, symbol in enumerate(watchlist):
            progress.progress((i + 1) / len(watchlist), text=f"Scanning {symbol}...")
            try:
                start_date = (pd.Timestamp.now() - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
                df = fetch_ohlcv(symbol, start=start_date)
                signals = detect_corrections(df, cfg)

                if signals:
                    zones = [signal_to_entry_zone(s, df, symbol) for s in signals]
                    active = find_active_entry_zones(df, signals, symbol, lookback_bars=15)

                    # Apply filter
                    if signal_filter == "Price-Wise Only":
                        active = [z for z in active if z.correction_type == CorrectionType.PRICE_WISE]
                        zones = [z for z in zones if z.correction_type == CorrectionType.PRICE_WISE]
                    elif signal_filter == "Time-Wise Only":
                        active = [z for z in active if z.correction_type == CorrectionType.TIME_WISE]
                        zones = [z for z in zones if z.correction_type == CorrectionType.TIME_WISE]
                    elif signal_filter == "Strong Only":
                        active = [z for z in active if z.signal_strength == "Strong"]

                    results.append({
                        "symbol": symbol,
                        "df": df,
                        "signals": signals,
                        "zones": zones,
                        "active_zones": active,
                        "total_signals": len(signals),
                        "active_count": len(active),
                    })
            except Exception:
                pass  # skip failed symbols

        progress.empty()
        st.session_state.scan_results = results

    # Display results
    if st.session_state.scan_results:
        results = st.session_state.scan_results

        # Summary metrics
        total_signals = sum(r["total_signals"] for r in results)
        active_signals_count = sum(r["active_count"] for r in results)
        stocks_with_signals = sum(1 for r in results if r["total_signals"] > 0)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Stocks Scanned", len(results))
        c2.metric("With Signals", stocks_with_signals)
        c3.metric("Total Signals", total_signals)
        c4.metric("Active Zones", active_signals_count)

        # ── Active Entry Zones ──
        active_results = [r for r in results if r["active_count"] > 0]
        if active_results:
            st.subheader("Active Entry Zones")

            # Get existing positions
            portfolio = st.session_state.paper_trader.get_portfolio()
            existing_symbols = {p.symbol for p in portfolio.positions}

            # Build flat list of all active zones
            all_active = []
            for r in active_results:
                for zone in r["active_zones"]:
                    matching_signal = None
                    for sig in r["signals"]:
                        if sig.date == zone.date and sig.correction_type == zone.correction_type:
                            matching_signal = sig
                            break
                    all_active.append({
                        "zone": zone,
                        "signal": matching_signal,
                        "df": r["df"],
                        "already_held": zone.symbol in existing_symbols,
                    })

            # ── SELECTION TABLE: editable dataframe with Select column ──
            select_data = []
            for i, item in enumerate(all_active):
                zone = item["zone"]
                ctype = "Price-Wise" if zone.correction_type == CorrectionType.PRICE_WISE else "Time-Wise"
                select_data.append({
                    "Select": False,
                    "Symbol": zone.symbol,
                    "Type": ctype,
                    "Strength": zone.signal_strength,
                    "Entry": zone.entry_ideal,
                    "Stop Loss": zone.stop_loss,
                    "Target (T2)": zone.target_2r,
                    "Risk/Share": zone.risk_per_share,
                    "Status": "Held" if item["already_held"] else "New",
                })

            select_df = pd.DataFrame(select_data)

            st.markdown("**Select stocks to paper trade:**")
            edited_df = st.data_editor(
                select_df,
                use_container_width=True,
                hide_index=True,
                disabled=["Symbol", "Type", "Strength", "Entry", "Stop Loss", "Target (T2)", "Risk/Share", "Status"],
                column_config={
                    "Select": st.column_config.CheckboxColumn("Select", default=False),
                    "Entry": st.column_config.NumberColumn("Entry (Rs)", format="%.2f"),
                    "Stop Loss": st.column_config.NumberColumn("SL (Rs)", format="%.2f"),
                    "Target (T2)": st.column_config.NumberColumn("T2 (Rs)", format="%.2f"),
                    "Risk/Share": st.column_config.NumberColumn("Risk (Rs)", format="%.2f"),
                },
                key="zone_selector",
            )

            # Get selected rows
            selected_rows = edited_df[edited_df["Select"] == True]
            selected_indices = list(selected_rows.index)
            # Filter out already-held stocks
            tradeable_selected = [i for i in selected_indices if not all_active[i]["already_held"]]

            # ── Trade buttons ──
            btn_col1, btn_col2, btn_col3 = st.columns([2, 1, 1])
            with btn_col1:
                if tradeable_selected:
                    names = [all_active[i]["zone"].symbol for i in tradeable_selected]
                    st.success(f"Selected: {', '.join(names)}")
                else:
                    st.caption("Tick 'Select' column for the stocks you want, then click a button below.")

            with btn_col2:
                if st.button(
                    f"Trade Selected ({len(tradeable_selected)})",
                    type="primary",
                    use_container_width=True,
                    disabled=len(tradeable_selected) == 0,
                ):
                    traded = []
                    for idx in tradeable_selected:
                        zone = all_active[idx]["zone"]
                        try:
                            order = st.session_state.paper_trader.place_order(zone)
                            traded.append(f"{zone.symbol} ({order.quantity} @ Rs{order.price:,.2f})")
                        except Exception as e:
                            st.warning(f"Could not trade {zone.symbol}: {e}")
                    if traded:
                        st.success(f"Placed {len(traded)} paper trade(s): {', '.join(traded)}")
                        st.rerun()

            with btn_col3:
                tradeable_count = sum(1 for item in all_active if not item["already_held"])
                if st.button(
                    f"Trade All New ({tradeable_count})",
                    use_container_width=True,
                    disabled=tradeable_count == 0,
                ):
                    traded = []
                    for item in all_active:
                        if item["already_held"]:
                            continue
                        try:
                            order = st.session_state.paper_trader.place_order(item["zone"])
                            traded.append(item["zone"].symbol)
                        except Exception:
                            pass
                    if traded:
                        st.success(f"Placed {len(traded)} paper trade(s): {', '.join(traded)}")
                        st.rerun()

            # ── DETAILED ANALYSIS: expandable per stock ──
            st.markdown("---")
            st.subheader("Detailed Analysis Per Stock")
            st.caption("Click on any stock below to see technical chart, reasoning, and trade setup")

            for i, item in enumerate(all_active):
                zone = item["zone"]
                ctype_label = "Price-Wise" if zone.correction_type == CorrectionType.PRICE_WISE else "Time-Wise"
                strength_icon = {"Strong": "🟢", "Normal": "🔵", "Weak": "🟡"}.get(zone.signal_strength, "⚪")
                held_tag = " [HELD]" if item["already_held"] else ""

                with st.expander(
                    f"{strength_icon} {zone.symbol} — {ctype_label} | "
                    f"Entry: Rs{zone.entry_ideal:,.2f} | SL: Rs{zone.stop_loss:,.2f} | "
                    f"T2: Rs{zone.target_2r:,.2f} | {zone.signal_strength}{held_tag}"
                ):
                    # Three tabs inside
                    tab_chart, tab_why, tab_trade = st.tabs(
                        ["Technical Chart", "Why This Stock?", "Trade Setup"]
                    )

                    with tab_chart:
                        try:
                            if item["signal"] is not None:
                                fig = plot_detailed_analysis_chart(
                                    item["df"].copy(), zone, item["signal"], zone.symbol
                                )
                                st.plotly_chart(fig, use_container_width=True, config={
                                    "modeBarButtonsToAdd": [
                                        "drawline", "drawcircle", "drawrect",
                                        "drawopenpath", "eraseshape",
                                    ],
                                    "displayModeBar": True,
                                    "scrollZoom": True,
                                })
                                st.caption(
                                    "Toolbar: use Draw Line, Rectangle, Circle, Freehand to annotate. "
                                    "Use Eraser to remove. Scroll to zoom."
                                )
                            else:
                                fig = plot_candlestick_with_zones(
                                    item["df"].tail(120), [zone], zone.symbol
                                )
                                st.plotly_chart(fig, use_container_width=True)
                        except Exception as chart_err:
                            st.error(f"Chart error: {chart_err}")
                            try:
                                fig = plot_candlestick_with_zones(
                                    item["df"].tail(120), [zone], zone.symbol
                                )
                                st.plotly_chart(fig, use_container_width=True)
                            except Exception:
                                st.warning("Could not render chart.")

                    with tab_why:
                        try:
                            if item["signal"] is not None:
                                rationale = build_signal_rationale(
                                    zone, item["signal"], item["df"]
                                )
                                st.markdown(f"### {rationale['correction_type']}")
                                st.markdown("---")

                                st.markdown("#### Detection Rules Satisfied")
                                for rule in rationale["rules_satisfied"]:
                                    st.markdown(f"- {rule}")

                                st.markdown("#### Entry Trigger Logic")
                                for logic in rationale["entry_logic"]:
                                    st.markdown(f"- {logic}")

                                st.markdown("#### Target Calculation")
                                for tgt in rationale["target_logic"]:
                                    st.markdown(f"- {tgt}")

                                st.markdown("#### Risk Assessment")
                                for risk_item in rationale["risk_assessment"]:
                                    st.markdown(f"- {risk_item}")
                            else:
                                ctype_name = ("Price-Wise Correction"
                                              if zone.correction_type == CorrectionType.PRICE_WISE
                                              else "Time-Wise Correction (Sideways Base)")
                                st.markdown(f"### {ctype_name}")
                                st.markdown("---")
                                st.markdown("#### Why This Stock?")
                                if zone.rally_pct > 0:
                                    st.markdown(
                                        f"- Prior rally of **{zone.rally_pct:.1f}%** — "
                                        f"meets >=15% threshold"
                                    )
                                if zone.correction_pct > 0:
                                    st.markdown(
                                        f"- Correction of **{zone.correction_pct:.1f}%** "
                                        f"from swing high"
                                    )
                                if zone.fib_level is not None:
                                    st.markdown(
                                        f"- Fibonacci retracement at "
                                        f"**{zone.fib_level:.1%}** — within golden zone"
                                    )
                                st.markdown(
                                    f"- Signal strength: **{zone.signal_strength}**"
                                )
                                st.markdown("#### Target Calculation")
                                st.markdown(
                                    f"- Risk per share: **Rs{zone.risk_per_share:,.2f}**"
                                )
                                st.markdown(
                                    f"- T1: Rs{zone.target_1r:,.2f} | "
                                    f"T2: Rs{zone.target_2r:,.2f} | "
                                    f"T3: Rs{zone.target_3r:,.2f}"
                                )
                        except Exception as why_err:
                            st.error(f"Analysis error: {why_err}")

                    with tab_trade:
                        tc1, tc2 = st.columns([1, 1])
                        with tc1:
                            st.markdown(f"""
**Entry Zone**
- Buy Range: Rs{zone.entry_low:,.2f} — Rs{zone.entry_high:,.2f}
- Ideal Entry: **Rs{zone.entry_ideal:,.2f}**
- Stop Loss: Rs{zone.stop_loss:,.2f}
- Risk/Share: Rs{zone.risk_per_share:,.2f}

**Targets**
| Target | Price | R:R |
|--------|-------|-----|
| T1 (1R) | Rs{zone.target_1r:,.2f} | 1:1 |
| T1.5 | Rs{zone.target_1_5r:,.2f} | 1.5:1 |
| T2 (2R) | Rs{zone.target_2r:,.2f} | 2:1 |
| T3 (3R) | Rs{zone.target_3r:,.2f} | 3:1 |
""")
                        with tc2:
                            p = st.session_state.paper_trader.get_portfolio()
                            qty = zone.position_size(p.cash)
                            inv = zone.investment_amount(p.cash)
                            max_loss = zone.potential_loss(p.cash)
                            profit_1r = zone.potential_profit_1r(p.cash)
                            st.markdown(f"""
**Position Sizing** (2% risk)
- Available Cash: Rs{p.cash:,.0f}
- Qty: **{qty} shares**
- Investment: Rs{inv:,.2f}
- Max Loss: Rs{max_loss:,.2f}
- Profit @T1: Rs{profit_1r:,.2f}
""")
                            if item["already_held"]:
                                st.warning(f"Already holding {zone.symbol}")
                            else:
                                if st.button(
                                    f"Paper Trade {zone.symbol}",
                                    key=f"pt_{zone.symbol}_{zone.date}_{i}",
                                    type="primary",
                                    use_container_width=True,
                                ):
                                    try:
                                        order = st.session_state.paper_trader.place_order(zone)
                                        st.success(
                                            f"Placed: {order.quantity} shares of "
                                            f"{zone.symbol} @ Rs{order.price:,.2f}"
                                        )
                                        st.rerun()
                                    except Exception as e:
                                        st.error(str(e))

        # All signals table
        st.subheader("All Detected Signals")
        table_data = []
        for r in results:
            for zone in r["zones"]:
                table_data.append({
                    "Symbol": zone.symbol,
                    "Date": zone.date.strftime("%Y-%m-%d"),
                    "Type": zone.correction_type.name.replace("_", "-"),
                    "Entry": f"{zone.entry_ideal:,.2f}",
                    "SL": f"{zone.stop_loss:,.2f}",
                    "T1": f"{zone.target_1r:,.2f}",
                    "T2": f"{zone.target_2r:,.2f}",
                    "Risk/Share": f"{zone.risk_per_share:,.2f}",
                    "Strength": zone.signal_strength,
                    "Fib": f"{zone.fib_level:.1%}" if zone.fib_level else "—",
                })

        if table_data:
            st.dataframe(
                pd.DataFrame(table_data),
                use_container_width=True,
                hide_index=True,
            )


def page_backtest():
    st.header("Backtest Engine")
    st.caption("Simulate the correction strategy on historical data")

    col1, col2 = st.columns([1, 1])

    with col1:
        symbol = st.text_input("Symbol", "RELIANCE").strip().upper()
        start_date = st.date_input("Start Date", pd.Timestamp("2020-01-01"))
        end_date = st.date_input("End Date", pd.Timestamp.now())

    with col2:
        initial_capital = st.number_input("Capital (₹)", value=100_000, step=10_000)
        min_rr = st.slider("Min Reward:Risk", 1.0, 4.0, 1.5, 0.5)
        trailing_stop = st.checkbox("Trailing EMA Stop", value=True)

    # Advanced settings
    with st.expander("Advanced Detection Parameters"):
        ac1, ac2, ac3 = st.columns(3)
        with ac1:
            min_rally = st.slider("Min Rally %", 5.0, 30.0, 15.0, 1.0)
            min_correction = st.slider("Min Correction Drop %", 3.0, 15.0, 8.0, 1.0)
        with ac2:
            fib_min = st.slider("Fib Min", 0.20, 0.50, 0.30, 0.05)
            fib_max = st.slider("Fib Max", 0.50, 0.80, 0.65, 0.05)
        with ac3:
            base_range = st.slider("Base Range % (Time-wise)", 3.0, 12.0, 7.0, 0.5)

    if st.button("Run Backtest", type="primary", use_container_width=True):
        with st.spinner(f"Backtesting {symbol}..."):
            try:
                df = fetch_ohlcv(symbol, start=str(start_date), end=str(end_date))
                df["EMA"] = ema(df["Close"], 20)

                dcfg = DetectorConfig(
                    min_rally_pct=min_rally,
                    min_correction_pct=min_correction,
                    fib_retrace_min=fib_min,
                    fib_retrace_max=fib_max,
                    base_range_pct=base_range,
                )
                bcfg = BacktestConfig(
                    min_rr=min_rr,
                    use_trailing_stop=trailing_stop,
                    initial_capital=initial_capital,
                )

                signals = detect_corrections(df, dcfg)
                result = run_backtest(df, signals, bcfg)

                # Metrics
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Total Trades", result.total_trades)
                c2.metric("Win Rate", f"{result.win_rate:.1f}%")
                c3.metric("Avg R:R", f"{result.avg_rr:.2f}")
                c4.metric("Max Drawdown", f"{result.max_drawdown:.1f}%")
                c5.metric("Total Return", f"{result.total_return:.1f}%")

                # Chart
                fig = plot_backtest_results(df, result, symbol)
                st.plotly_chart(fig, use_container_width=True)

                # Trade log
                if result.trades:
                    st.subheader("Trade Log")
                    trade_data = []
                    for i, t in enumerate(result.trades, 1):
                        ctype = "Price" if t.signal.correction_type == CorrectionType.PRICE_WISE else "Time"
                        trade_data.append({
                            "#": i,
                            "Type": ctype,
                            "Entry Date": t.entry_date.strftime("%Y-%m-%d") if isinstance(t.entry_date, pd.Timestamp) else str(t.entry_date),
                            "Entry (₹)": f"{t.entry_price:,.2f}",
                            "Exit Date": t.exit_date.strftime("%Y-%m-%d") if isinstance(t.exit_date, pd.Timestamp) else str(t.exit_date),
                            "Exit (₹)": f"{t.exit_price:,.2f}" if t.exit_price else "—",
                            "P&L (₹)": f"{t.pnl:,.2f}",
                            "R Multiple": f"{t.r_multiple:.2f}",
                            "Result": t.outcome.upper(),
                        })
                    st.dataframe(pd.DataFrame(trade_data), use_container_width=True, hide_index=True)

                    # Additional analysis
                    st.subheader("Analysis")
                    ac1, ac2 = st.columns(2)

                    with ac1:
                        # Win/Loss by type
                        pw = [t for t in result.trades if t.signal.correction_type == CorrectionType.PRICE_WISE]
                        tw = [t for t in result.trades if t.signal.correction_type == CorrectionType.TIME_WISE]
                        st.markdown(f"""
**By Correction Type:**
- Price-Wise: {len(pw)} trades, {sum(1 for t in pw if t.outcome=='win')}/{len(pw)} wins
- Time-Wise: {len(tw)} trades, {sum(1 for t in tw if t.outcome=='win')}/{len(tw)} wins

**Expectancy:** ₹{result.expectancy:,.2f} per trade
""")

                    with ac2:
                        st.markdown(f"""
**Capital:**
- Initial: ₹{initial_capital:,.2f}
- Final: ₹{initial_capital * (1 + result.total_return/100):,.2f}
- P&L: ₹{initial_capital * result.total_return/100:,.2f}
""")

            except Exception as e:
                st.error(f"Error: {e}")


def _refresh_live_prices(trader: PaperTrader) -> dict[str, float]:
    """Fetch live prices for all open positions. Returns {symbol: price}."""
    portfolio = trader.get_portfolio()
    prices = {}
    for pos in portfolio.positions:
        try:
            quote = get_live_quote(pos.symbol)
            price = quote.get("price", 0)
            if price > 0:
                prices[pos.symbol] = price
        except Exception:
            pass
    if prices:
        trader.update_prices(prices)
        trader.log_equity()
    return prices


def page_paper_trading():
    st.header("Paper Trading")
    st.caption("Simulate real trading with virtual capital")

    trader = st.session_state.paper_trader

    # ── Live Refresh Controls ──
    refresh_col1, refresh_col2, refresh_col3 = st.columns([2, 1, 1])
    with refresh_col1:
        auto_refresh = st.toggle(
            "Live Tracking (Auto-refresh prices)",
            value=st.session_state.live_refresh_active,
            help="Automatically refresh live prices every 60 seconds. Uses yfinance live quotes.",
        )
        st.session_state.live_refresh_active = auto_refresh

    with refresh_col2:
        refresh_interval = st.selectbox("Refresh interval", ["30s", "60s", "120s", "300s"], index=1, key="refresh_interval")
        interval_sec = int(refresh_interval.replace("s", ""))

    with refresh_col3:
        manual_refresh = st.button("Refresh Now", type="primary", use_container_width=True)

    # Perform manual refresh
    if manual_refresh:
        with st.spinner("Fetching live prices..."):
            prices = _refresh_live_prices(trader)
            if prices:
                st.success(f"Updated {len(prices)} position(s) with live prices")
            else:
                st.info("No open positions to update or prices unavailable")

    # Auto-refresh: use st.empty and auto_refresh fragment
    if auto_refresh:
        portfolio = trader.get_portfolio()
        if portfolio.positions:
            st.info(f"Live tracking ON — prices refresh every {interval_sec}s. Last update: {pd.Timestamp.now().strftime('%H:%M:%S')}")
            # Use streamlit auto-rerun for live tracking
            time.sleep(0.1)  # small delay to avoid blocking
            _auto_refresh_placeholder = st.empty()
        else:
            st.info("Live tracking ON — will activate once you have open positions.")

    # Reload portfolio after any refresh
    portfolio = trader.get_portfolio()

    # Portfolio overview
    c1, c2, c3, c4, c5 = st.columns(5)
    total_pnl_color = "normal" if portfolio.total_pnl == 0 else ("off" if portfolio.total_pnl < 0 else "normal")
    c1.metric("Total Value", f"₹{portfolio.total_value:,.0f}", f"{portfolio.total_pnl_pct:+.1f}%")
    c2.metric("Cash", f"₹{portfolio.cash:,.0f}")
    c3.metric("Invested", f"₹{portfolio.invested_value:,.0f}")
    c4.metric("Realized P&L", f"₹{portfolio.realized_pnl:,.0f}")
    c5.metric("Win Rate", f"{portfolio.win_rate:.0f}%")

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Open Positions", "Closed Trades", "Place Order", "Equity Curve"])

    with tab1:
        if portfolio.positions:
            # ── Live position cards with progress bars ──
            for pos in portfolio.positions:
                # Calculate position progress toward target / stop loss
                total_range = pos.target_2r - pos.stop_loss
                if total_range > 0:
                    progress_pct = (pos.current_price - pos.stop_loss) / total_range
                    progress_pct = max(0.0, min(1.0, progress_pct))
                else:
                    progress_pct = 0.5

                # Determine color based on P&L
                pnl_color = "#4CAF50" if pos.pnl >= 0 else "#F44336"
                status_icon = "📈" if pos.pnl >= 0 else "📉"

                with st.container():
                    pc1, pc2, pc3, pc4, pc5, pc6 = st.columns([1.5, 1, 1, 1, 1.5, 1])
                    with pc1:
                        st.markdown(f"**{status_icon} {pos.symbol}**")
                        st.caption(f"{pos.correction_type.replace('_', '-')} | Qty: {pos.quantity}")
                    with pc2:
                        st.metric("Entry", f"₹{pos.entry_price:,.1f}")
                    with pc3:
                        delta = f"{pos.pnl_pct:+.1f}%" if pos.current_price != pos.entry_price else None
                        st.metric("CMP", f"₹{pos.current_price:,.1f}", delta)
                    with pc4:
                        st.metric("P&L", f"₹{pos.pnl:,.0f}", f"{pos.pnl_pct:+.1f}%")
                    with pc5:
                        # Progress bar: SL ← current → T2
                        st.caption(f"SL: ₹{pos.stop_loss:,.0f} → T2: ₹{pos.target_2r:,.0f}")
                        st.progress(progress_pct)
                    with pc6:
                        if st.button("Close", key=f"close_live_{pos.id}", use_container_width=True):
                            try:
                                live_price = pos.current_price
                                try:
                                    quote = get_live_quote(pos.symbol)
                                    live_price = quote.get("price", pos.current_price) or pos.current_price
                                except Exception:
                                    pass
                                trader.close_position_manual(pos.id, live_price)
                                st.success(f"Closed {pos.symbol} @ ₹{live_price:,.2f}")
                                st.rerun()
                            except Exception as e:
                                st.error(str(e))

                    st.markdown("---")

            # Position summary table (collapsible)
            with st.expander("Detailed Position Table"):
                pos_data = []
                for pos in portfolio.positions:
                    pos_data.append({
                        "ID": pos.id,
                        "Symbol": pos.symbol,
                        "Qty": pos.quantity,
                        "Entry (₹)": f"{pos.entry_price:,.2f}",
                        "CMP (₹)": f"{pos.current_price:,.2f}",
                        "SL (₹)": f"{pos.stop_loss:,.2f}",
                        "T1 (₹)": f"{pos.target_1r:,.2f}",
                        "T2 (₹)": f"{pos.target_2r:,.2f}",
                        "T3 (₹)": f"{pos.target_3r:,.2f}",
                        "P&L (₹)": f"{pos.pnl:,.2f}",
                        "P&L %": f"{pos.pnl_pct:+.1f}%",
                        "Type": pos.correction_type.replace("_", "-"),
                        "Opened": pos.opened_at[:10] if pos.opened_at else "—",
                    })
                st.dataframe(pd.DataFrame(pos_data), use_container_width=True, hide_index=True)

        else:
            st.info("No open positions. Use the Scanner to find entry zones and place paper trades.")

    with tab2:
        if portfolio.closed_trades:
            ct_data = []
            for t in portfolio.closed_trades:
                ct_data.append({
                    "Symbol": t.symbol,
                    "Qty": t.quantity,
                    "Entry (₹)": f"{t.entry_price:,.2f}",
                    "Exit (₹)": f"{t.exit_price:,.2f}" if t.exit_price else "—",
                    "P&L (₹)": f"{t.pnl:,.2f}",
                    "P&L %": f"{t.pnl_pct:+.1f}%",
                    "Exit Reason": t.exit_reason or "—",
                    "Closed": t.closed_at[:10] if t.closed_at else "—",
                })
            st.dataframe(pd.DataFrame(ct_data), use_container_width=True, hide_index=True)
        else:
            st.info("No closed trades yet.")

    with tab3:
        st.subheader("Manual Paper Order")
        mc1, mc2 = st.columns(2)
        with mc1:
            order_symbol = st.text_input("Symbol", "RELIANCE", key="order_sym").strip().upper()
            order_qty = st.number_input("Quantity", value=1, min_value=1, step=1)
            order_price = st.number_input("Entry Price (₹)", value=0.0, step=0.5)
        with mc2:
            order_sl = st.number_input("Stop Loss (₹)", value=0.0, step=0.5)
            order_target = st.number_input("Target (₹)", value=0.0, step=0.5)

        if st.button("Place Paper Order", type="primary"):
            if order_price > 0 and order_sl > 0 and order_target > 0:
                # Create a synthetic entry zone
                risk = order_price - order_sl
                zone = EntryZone(
                    symbol=order_symbol,
                    date=pd.Timestamp.now(),
                    correction_type=CorrectionType.PRICE_WISE,
                    entry_low=order_price * 0.99,
                    entry_ideal=order_price,
                    entry_high=order_price * 1.01,
                    stop_loss=order_sl,
                    risk_per_share=risk,
                    target_1r=order_price + risk,
                    target_1_5r=order_price + risk * 1.5,
                    target_2r=order_target,
                    target_3r=order_price + risk * 3,
                )
                try:
                    order = trader.place_order(zone, capital=portfolio.cash)
                    st.success(f"Order placed: {order.quantity} shares of {order_symbol} @ ₹{order_price:,.2f}")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))
            else:
                st.warning("Fill in all price fields.")

    with tab4:
        eq_df = trader.get_equity_curve()
        if not eq_df.empty:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=eq_df["timestamp"], y=eq_df["total_value"],
                mode="lines", fill="tozeroy",
                line=dict(color="#9C27B0"),
            ))
            fig.update_layout(
                title="Paper Trading Equity Curve",
                yaxis_title="Portfolio Value (₹)",
                template="plotly_dark",
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Equity curve data will appear after you start trading and refresh prices.")

    # Reset button
    st.markdown("---")
    if st.button("Reset Paper Trading", type="secondary"):
        trader.reset(capital=100_000)
        st.session_state.live_refresh_active = False
        st.success("Paper trading reset to ₹1,00,000")
        st.rerun()

    # ── Auto-refresh trigger at bottom of page ──
    if auto_refresh and portfolio.positions:
        time.sleep(interval_sec)
        _refresh_live_prices(trader)
        st.rerun()


def page_live_monitor():
    st.header("Live Monitor")
    st.caption("Real-time signal monitoring and auto paper trading")

    # Monitor controls
    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        monitor_scope = st.selectbox(
            "Watchlist",
            ["NIFTY 50 (Top 10)", "NIFTY 50 (All)", "Custom"],
            key="monitor_scope",
        )

    with col2:
        scan_interval = st.selectbox("Scan Interval", ["5 min", "15 min", "30 min", "1 hour"], index=0)
        interval_map = {"5 min": 300, "15 min": 900, "30 min": 1800, "1 hour": 3600}

    with col3:
        auto_trade = st.checkbox("Auto Paper Trade", value=False)

    custom_watchlist = []
    if monitor_scope == "Custom":
        custom_input = st.text_input("Symbols (comma-separated)", "RELIANCE, TCS, INFY")
        custom_watchlist = [s.strip().upper() for s in custom_input.split(",") if s.strip()]

    # Determine watchlist
    if monitor_scope == "NIFTY 50 (Top 10)":
        watchlist = NIFTY50[:10]
    elif monitor_scope == "NIFTY 50 (All)":
        watchlist = NIFTY50
    else:
        watchlist = custom_watchlist

    bc1, bc2 = st.columns(2)
    with bc1:
        if st.button("Run Single Scan", type="primary", use_container_width=True):
            monitor_cfg = MonitorConfig(
                watchlist=watchlist,
                scan_interval_sec=interval_map[scan_interval],
                detector_cfg=get_detector_config(),
                auto_paper_trade=auto_trade,
            )
            monitor = LiveMonitor(monitor_cfg, st.session_state.paper_trader)
            st.session_state.monitor = monitor

            with st.spinner("Scanning..."):
                zones = monitor.scan_once()

            st.success(f"Scan complete. Found {sum(len(v) for v in zones.values())} active zones.")

    with bc2:
        if st.button("Refresh Positions", use_container_width=True):
            portfolio = st.session_state.paper_trader.get_portfolio()
            prices = {}
            for pos in portfolio.positions:
                try:
                    quote = get_live_quote(pos.symbol)
                    prices[pos.symbol] = quote["price"]
                except Exception:
                    pass
            if prices:
                st.session_state.paper_trader.update_prices(prices)
                st.session_state.paper_trader.log_equity()
                st.success("Positions updated!")
                st.rerun()

    # Display results
    if st.session_state.monitor:
        monitor = st.session_state.monitor
        st.markdown("---")

        # Active zones
        if monitor.active_zones:
            st.subheader(f"Active Entry Zones ({sum(len(v) for v in monitor.active_zones.values())})")
            for symbol, zones in monitor.active_zones.items():
                for zone in zones:
                    ctype = "PW" if zone.correction_type == CorrectionType.PRICE_WISE else "TW"
                    strength_color = "green" if zone.signal_strength == "Strong" else "blue"
                    st.markdown(
                        f":{strength_color}[**{symbol}**] {ctype} | "
                        f"Entry: ₹{zone.entry_ideal:,.2f} | SL: ₹{zone.stop_loss:,.2f} | "
                        f"T2: ₹{zone.target_2r:,.2f} | {zone.signal_strength}"
                    )

        # Alerts
        alerts = monitor.get_recent_alerts()
        if alerts:
            st.subheader("Recent Alerts")
            for alert in reversed(alerts[-10:]):
                icon = "🟢" if alert.alert_type == "NEW_SIGNAL" else "📋"
                st.text(f"{icon} [{alert.timestamp[:19]}] {alert.message}")


def page_settings():
    st.header("Settings")

    tab1, tab2, tab3 = st.tabs(["Detection Parameters", "Paper Trading", "Broker Setup"])

    with tab1:
        st.subheader("Correction Detection Parameters")

        st.session_state["min_rally_pct"] = st.slider(
            "Min Rally %", 5.0, 30.0,
            st.session_state.get("min_rally_pct", 15.0), 1.0,
            help="Minimum rally size before a correction is considered",
        )
        st.session_state["min_correction_pct"] = st.slider(
            "Min Correction Drop %", 3.0, 15.0,
            st.session_state.get("min_correction_pct", 8.0), 1.0,
        )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Price-Wise Parameters**")
            st.session_state["fib_min"] = st.slider(
                "Fib Retracement Min", 0.20, 0.50,
                st.session_state.get("fib_min", 0.30), 0.05,
            )
            st.session_state["fib_max"] = st.slider(
                "Fib Retracement Max", 0.50, 0.80,
                st.session_state.get("fib_max", 0.65), 0.05,
            )

        with c2:
            st.markdown("**Time-Wise Parameters**")
            st.session_state["base_range_pct"] = st.slider(
                "Base Range %", 3.0, 12.0,
                st.session_state.get("base_range_pct", 7.0), 0.5,
            )

    with tab2:
        st.subheader("Paper Trading Settings")
        new_capital = st.number_input(
            "Reset Capital (₹)", value=100_000, step=10_000,
        )
        if st.button("Reset Paper Portfolio"):
            st.session_state.paper_trader.reset(capital=new_capital)
            st.success(f"Portfolio reset to ₹{new_capital:,.0f}")

    with tab3:
        st.subheader("Broker Setup (Angel One)")
        st.info(
            "Angel One SmartAPI is free for algo trading. "
            "Open an account at angelone.in and enable SmartAPI."
        )

        api_key = st.text_input("API Key", type="password")
        client_id = st.text_input("Client ID")
        password = st.text_input("Password", type="password")
        totp_secret = st.text_input("TOTP Secret", type="password", help="From your authenticator app setup")

        if st.button("Save Broker Credentials"):
            if api_key and client_id and password and totp_secret:
                from correction_backtest.broker import AngelOneBroker
                AngelOneBroker.save_credentials(api_key, client_id, password, totp_secret)
                st.success("Credentials saved securely!")
            else:
                st.warning("Fill in all fields")

        st.markdown("---")
        st.markdown("""
**To enable real trading later:**
1. Open Angel One account
2. Enable SmartAPI at smartapi.angelone.in
3. Get API Key and TOTP secret
4. Save credentials above
5. Use the Live Monitor with real broker mode
""")


# ── Router ──────────────────────────────────────────────────────────────────

if page == "Scanner":
    page_scanner()
elif page == "Backtest":
    page_backtest()
elif page == "Paper Trading":
    page_paper_trading()
elif page == "Live Monitor":
    page_live_monitor()
elif page == "Settings":
    page_settings()
