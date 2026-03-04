#!/usr/bin/env python3
"""
Correction Backtest — Indian Market Edition

Modes:
    scan        Scan NIFTY50 / custom stocks for correction entry zones
    backtest    Run backtest on a single stock
    paper       Paper trading commands (portfolio, place, close, reset)
    monitor     Live monitoring with signal alerts
    dashboard   Launch Streamlit web dashboard
    setup       Configure broker credentials

Usage:
    python run.py dashboard                          # Launch web UI
    python run.py scan                               # Scan NIFTY 50
    python run.py scan --symbols RELIANCE TCS INFY   # Scan specific stocks
    python run.py backtest RELIANCE --start 2020-01-01
    python run.py paper portfolio                    # View paper portfolio
    python run.py paper reset --capital 200000       # Reset paper trading
    python run.py monitor --watchlist RELIANCE TCS   # Live monitoring
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from correction_backtest.data import fetch_ohlcv
from correction_backtest.detector import DetectorConfig, detect_corrections, CorrectionType
from correction_backtest.entry_zone import signal_to_entry_zone, find_active_entry_zones
from correction_backtest.backtest import BacktestConfig, run_backtest
from correction_backtest.paper_trader import PaperTrader
from correction_backtest.monitor import LiveMonitor, MonitorConfig
from correction_backtest.universe import NIFTY50, NIFTY50_SECTORS
from correction_backtest.indicators import ema
from correction_backtest.visualize import print_summary


def main():
    parser = argparse.ArgumentParser(
        description="Correction Backtest — Indian Market (NSE)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", help="Command to run")

    # ── dashboard ──
    sub.add_parser("dashboard", help="Launch Streamlit web dashboard")

    # ── scan ──
    p_scan = sub.add_parser("scan", help="Scan stocks for correction entry zones")
    p_scan.add_argument("--symbols", nargs="+", help="Stock symbols (default: NIFTY 50)")
    p_scan.add_argument("--sector", help="Scan a specific sector")
    p_scan.add_argument("--start", default="2023-01-01", help="Start date")
    p_scan.add_argument("--min-rally", type=float, default=15.0)
    p_scan.add_argument("--min-correction", type=float, default=8.0)

    # ── backtest ──
    p_bt = sub.add_parser("backtest", help="Backtest on a single stock")
    p_bt.add_argument("symbol", help="Stock symbol (e.g. RELIANCE)")
    p_bt.add_argument("--start", default="2020-01-01")
    p_bt.add_argument("--end", default=None)
    p_bt.add_argument("--capital", type=float, default=100_000)
    p_bt.add_argument("--min-rr", type=float, default=1.5)
    p_bt.add_argument("--min-rally", type=float, default=15.0)
    p_bt.add_argument("--min-correction", type=float, default=8.0)
    p_bt.add_argument("--save-charts", action="store_true")
    p_bt.add_argument("--output-dir", default="results")

    # ── paper ──
    p_paper = sub.add_parser("paper", help="Paper trading commands")
    p_paper.add_argument("action", choices=["portfolio", "reset", "orders", "close"],
                         help="Paper trading action")
    p_paper.add_argument("--capital", type=float, default=100_000)
    p_paper.add_argument("--position-id", type=int, help="Position ID to close")
    p_paper.add_argument("--price", type=float, help="Exit price for closing")

    # ── monitor ──
    p_mon = sub.add_parser("monitor", help="Live signal monitoring")
    p_mon.add_argument("--watchlist", nargs="+", help="Symbols to monitor")
    p_mon.add_argument("--interval", type=int, default=300, help="Scan interval (seconds)")
    p_mon.add_argument("--auto-trade", action="store_true", help="Auto paper trade on signals")

    # ── setup ──
    p_setup = sub.add_parser("setup", help="Configure broker")
    p_setup.add_argument("--broker", default="angelone", help="Broker name")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        print("\nQuick start:")
        print("  python run.py dashboard    # Launch web UI")
        print("  python run.py scan         # Scan NIFTY 50")
        return

    if args.command == "dashboard":
        cmd_dashboard()
    elif args.command == "scan":
        cmd_scan(args)
    elif args.command == "backtest":
        cmd_backtest(args)
    elif args.command == "paper":
        cmd_paper(args)
    elif args.command == "monitor":
        cmd_monitor(args)
    elif args.command == "setup":
        cmd_setup(args)


def cmd_dashboard():
    dashboard_path = Path(__file__).parent / "correction_backtest" / "dashboard.py"
    print("Launching Streamlit dashboard...")
    print("Open http://localhost:8501 in your browser")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(dashboard_path)])


def cmd_scan(args):
    if args.sector:
        symbols = NIFTY50_SECTORS.get(args.sector, [])
        if not symbols:
            print(f"Unknown sector: {args.sector}")
            print(f"Available: {', '.join(NIFTY50_SECTORS.keys())}")
            return
        print(f"\nScanning sector: {args.sector} ({len(symbols)} stocks)")
    elif args.symbols:
        symbols = [s.upper() for s in args.symbols]
        print(f"\nScanning {len(symbols)} stocks: {', '.join(symbols)}")
    else:
        symbols = NIFTY50
        print(f"\nScanning NIFTY 50 ({len(symbols)} stocks)")

    cfg = DetectorConfig(
        min_rally_pct=args.min_rally,
        min_correction_pct=args.min_correction,
    )

    total_signals = 0
    active_zones = []

    for symbol in symbols:
        try:
            df = fetch_ohlcv(symbol, start=args.start)
            signals = detect_corrections(df, cfg)
            zones = find_active_entry_zones(df, signals, symbol, lookback_bars=15)

            if signals:
                total_signals += len(signals)
                print(f"  {symbol:<14} {len(signals):>3} signals, {len(zones):>2} active")

                for zone in zones:
                    active_zones.append(zone)
            else:
                print(f"  {symbol:<14}   0 signals")
        except Exception as e:
            print(f"  {symbol:<14}   ERROR: {e}")

    print(f"\nTotal: {total_signals} signals across {len(symbols)} stocks")

    if active_zones:
        print(f"\n{'='*65}")
        print("  ACTIVE ENTRY ZONES")
        print(f"{'='*65}")
        for zone in active_zones:
            print(zone.summary())
            print()


def cmd_backtest(args):
    symbol = args.symbol.upper()
    print(f"\nBacktesting {symbol} ({args.start} → {args.end or 'now'})")

    df = fetch_ohlcv(symbol, start=args.start, end=args.end)
    df["EMA"] = ema(df["Close"], 20)
    print(f"  {len(df)} bars loaded")

    dcfg = DetectorConfig(
        min_rally_pct=args.min_rally,
        min_correction_pct=args.min_correction,
    )
    bcfg = BacktestConfig(
        min_rr=args.min_rr,
        initial_capital=args.capital,
    )

    signals = detect_corrections(df, dcfg)
    print(f"  {len(signals)} signals detected")

    result = run_backtest(df, signals, bcfg)
    print_summary(result)

    # Show entry zones
    if signals:
        zones = [signal_to_entry_zone(s, df, symbol) for s in signals]
        print(f"\n  Entry zones found: {len(zones)}")
        for zone in zones[-5:]:  # show last 5
            print(zone.summary())

    if args.save_charts:
        from correction_backtest.visualize import plot_price_with_signals, plot_trade_distribution
        out = Path(args.output_dir) / symbol
        plot_price_with_signals(df, result, title=f"{symbol} — Correction Backtest",
                                save_path=str(out / "price_chart.png"))
        plot_trade_distribution(result, save_path=str(out / "trade_dist.png"))


def cmd_paper(args):
    trader = PaperTrader(capital=args.capital)

    if args.action == "portfolio":
        print(trader.portfolio_summary())

    elif args.action == "reset":
        trader.reset(capital=args.capital)
        print(f"Paper trading reset to Rs {args.capital:,.0f}")

    elif args.action == "orders":
        orders = trader.get_order_history()
        if orders:
            print(f"\n{'='*65}")
            print("  ORDER HISTORY")
            print(f"{'='*65}")
            for o in orders[:20]:
                print(f"  {o.created_at[:19]}  {o.symbol:<12} {o.order_type}  "
                      f"{o.quantity} @ Rs {o.price:,.2f}  [{o.status}]")
        else:
            print("No orders yet.")

    elif args.action == "close":
        if args.position_id and args.price:
            trader.close_position_manual(args.position_id, args.price)
            print(f"Position {args.position_id} closed at Rs {args.price:,.2f}")
        else:
            print("Specify --position-id and --price")


def cmd_monitor(args):
    watchlist = [s.upper() for s in (args.watchlist or NIFTY50[:10])]
    print(f"\nStarting monitor for {len(watchlist)} stocks")
    print(f"Scan interval: {args.interval}s | Auto-trade: {args.auto_trade}")
    print("Press Ctrl+C to stop\n")

    def on_alert(alert):
        print(f"  ALERT: {alert.message}")

    cfg = MonitorConfig(
        watchlist=watchlist,
        scan_interval_sec=args.interval,
        auto_paper_trade=args.auto_trade,
        alert_callback=on_alert,
    )
    monitor = LiveMonitor(cfg)

    # Run first scan immediately
    print("Running initial scan...")
    zones = monitor.scan_once()
    print(f"Found {sum(len(v) for v in zones.values())} active zones\n")

    # Start background loop
    try:
        monitor.start()
        while True:
            import time
            time.sleep(1)
    except KeyboardInterrupt:
        monitor.stop()
        print("\nMonitor stopped.")


def cmd_setup(args):
    from correction_backtest.broker import AngelOneBroker

    print(f"\nSetting up {args.broker} broker credentials")
    print("=" * 50)

    if args.broker.lower() in ("angelone", "angel"):
        print("Angel One SmartAPI Setup")
        print("Get your API key at: https://smartapi.angelone.in")
        print()
        api_key = input("API Key: ").strip()
        client_id = input("Client ID: ").strip()
        password = input("Password: ").strip()
        totp_secret = input("TOTP Secret: ").strip()

        if api_key and client_id:
            AngelOneBroker.save_credentials(api_key, client_id, password, totp_secret)
        else:
            print("Cancelled.")
    else:
        print(f"Unknown broker: {args.broker}")


if __name__ == "__main__":
    main()
