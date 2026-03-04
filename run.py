#!/usr/bin/env python3
"""
Correction Backtest — CLI entry point.

Usage:
    # Single ticker
    python run.py --ticker AAPL --start 2018-01-01

    # Multiple tickers (scan mode)
    python run.py --tickers AAPL MSFT NVDA AMZN --start 2018-01-01

    # Custom parameters
    python run.py --ticker AAPL --min-rally 20 --min-correction 10 --min-rr 2.0

    # Save charts
    python run.py --ticker AAPL --save-charts --output-dir results/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from correction_backtest.backtest import BacktestConfig, run_backtest
from correction_backtest.data import fetch_ohlcv
from correction_backtest.detector import DetectorConfig, detect_corrections
from correction_backtest.scanner import print_scan_summary, scan_tickers
from correction_backtest.visualize import (
    plot_price_with_signals,
    plot_trade_distribution,
    print_summary,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Backtest price-wise and time-wise correction strategies.",
    )

    # ── Data ──
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ticker", type=str, help="Single ticker symbol (e.g. AAPL)")
    g.add_argument("--tickers", nargs="+", type=str, help="Multiple tickers for scan mode")
    p.add_argument("--start", default="2018-01-01", help="Start date (YYYY-MM-DD)")
    p.add_argument("--end", default=None, help="End date (YYYY-MM-DD)")

    # ── Detector params ──
    p.add_argument("--min-rally", type=float, default=15.0, help="Min rally %% (default 15)")
    p.add_argument("--min-correction", type=float, default=8.0, help="Min correction drop %% (default 8)")
    p.add_argument("--fib-min", type=float, default=0.30, help="Min Fib retracement (default 0.30)")
    p.add_argument("--fib-max", type=float, default=0.65, help="Max Fib retracement (default 0.65)")
    p.add_argument("--corr-vol-ratio", type=float, default=0.70, help="Correction vol / rally vol threshold")
    p.add_argument("--base-range", type=float, default=7.0, help="Max base range %% for time-wise")
    p.add_argument("--base-vol-ratio", type=float, default=0.50, help="Base vol / rally vol threshold")

    # ── Backtest params ──
    p.add_argument("--min-rr", type=float, default=1.5, help="Minimum reward:risk (default 1.5)")
    p.add_argument("--trailing-stop", action="store_true", default=True, help="Use trailing EMA stop")
    p.add_argument("--no-trailing-stop", action="store_true", help="Disable trailing stop")
    p.add_argument("--capital", type=float, default=100_000, help="Initial capital (default 100000)")

    # ── Output ──
    p.add_argument("--save-charts", action="store_true", help="Save charts to disk")
    p.add_argument("--output-dir", default="results", help="Output directory for charts")

    return p.parse_args()


def build_detector_config(args: argparse.Namespace) -> DetectorConfig:
    return DetectorConfig(
        min_rally_pct=args.min_rally,
        min_correction_pct=args.min_correction,
        fib_retrace_min=args.fib_min,
        fib_retrace_max=args.fib_max,
        correction_vol_ratio=args.corr_vol_ratio,
        base_range_pct=args.base_range,
        base_vol_ratio=args.base_vol_ratio,
    )


def build_backtest_config(args: argparse.Namespace) -> BacktestConfig:
    return BacktestConfig(
        min_rr=args.min_rr,
        use_trailing_stop=not args.no_trailing_stop,
        initial_capital=args.capital,
    )


def run_single(args: argparse.Namespace) -> None:
    """Run backtest on a single ticker."""
    dcfg = build_detector_config(args)
    bcfg = build_backtest_config(args)

    print(f"\nFetching data for {args.ticker} ({args.start} → {args.end or 'now'}) ...")
    df = fetch_ohlcv(args.ticker, start=args.start, end=args.end)
    print(f"  {len(df)} bars loaded.")

    print("Detecting corrections ...")
    signals = detect_corrections(df, dcfg)
    print(f"  {len(signals)} entry signals found.")

    print("Running backtest ...")
    result = run_backtest(df, signals, bcfg)

    # Add EMA column for chart (detector adds it to its copy; re-add here)
    from correction_backtest.indicators import ema
    df["EMA"] = ema(df["Close"], dcfg.ema_period)

    print_summary(result)

    if args.save_charts:
        out = Path(args.output_dir) / args.ticker
        plot_price_with_signals(
            df, result,
            title=f"{args.ticker} — Correction Backtest",
            save_path=str(out / "price_chart.png"),
        )
        plot_trade_distribution(result, save_path=str(out / "trade_distribution.png"))
    else:
        plot_price_with_signals(
            df, result,
            title=f"{args.ticker} — Correction Backtest",
            save_path=str(Path(args.output_dir) / f"{args.ticker}_price_chart.png"),
        )
        plot_trade_distribution(
            result,
            save_path=str(Path(args.output_dir) / f"{args.ticker}_trade_dist.png"),
        )


def run_scan(args: argparse.Namespace) -> None:
    """Run backtest across multiple tickers."""
    dcfg = build_detector_config(args)
    bcfg = build_backtest_config(args)

    print(f"\nScanning {len(args.tickers)} tickers: {', '.join(args.tickers)}")
    summary = scan_tickers(
        args.tickers, start=args.start, end=args.end,
        detector_cfg=dcfg, backtest_cfg=bcfg,
    )

    print_scan_summary(summary)

    # Per-ticker charts
    if args.save_charts:
        from correction_backtest.indicators import ema as ema_fn
        for sr in summary.results:
            if sr.error or sr.result.total_trades == 0:
                continue
            df = fetch_ohlcv(sr.ticker, start=args.start, end=args.end)
            df["EMA"] = ema_fn(df["Close"], dcfg.ema_period)
            out = Path(args.output_dir) / sr.ticker
            plot_price_with_signals(
                df, sr.result,
                title=f"{sr.ticker} — Correction Backtest",
                save_path=str(out / "price_chart.png"),
            )
            plot_trade_distribution(
                sr.result, save_path=str(out / "trade_distribution.png"),
            )


def main() -> None:
    args = parse_args()

    if args.ticker:
        run_single(args)
    else:
        run_scan(args)


if __name__ == "__main__":
    main()
