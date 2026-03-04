"""
Multi-ticker scanner — runs the correction detector and backtest across
multiple symbols and aggregates results for cross-stock/sector validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .backtest import BacktestConfig, BacktestResult, run_backtest
from .data import fetch_ohlcv
from .detector import DetectorConfig, detect_corrections


@dataclass
class ScanResult:
    ticker: str
    result: BacktestResult
    error: str | None = None


@dataclass
class ScanSummary:
    results: list[ScanResult] = field(default_factory=list)
    total_trades: int = 0
    overall_win_rate: float = 0.0
    overall_avg_rr: float = 0.0
    overall_expectancy: float = 0.0
    avg_max_drawdown: float = 0.0


def scan_tickers(
    tickers: list[str],
    start: str = "2015-01-01",
    end: str | None = None,
    detector_cfg: DetectorConfig | None = None,
    backtest_cfg: BacktestConfig | None = None,
) -> ScanSummary:
    """Run detection + backtest for each ticker and compile aggregate stats."""
    summary = ScanSummary()

    for ticker in tickers:
        try:
            df = fetch_ohlcv(ticker, start=start, end=end)
            signals = detect_corrections(df, detector_cfg)
            result = run_backtest(df, signals, backtest_cfg)
            summary.results.append(ScanResult(ticker=ticker, result=result))
        except Exception as e:
            summary.results.append(ScanResult(
                ticker=ticker, result=BacktestResult(), error=str(e),
            ))

    # Aggregate
    valid = [r for r in summary.results if r.error is None and r.result.total_trades > 0]
    if valid:
        summary.total_trades = sum(r.result.total_trades for r in valid)
        total_wins = sum(r.result.wins for r in valid)
        summary.overall_win_rate = total_wins / summary.total_trades * 100
        summary.overall_avg_rr = (
            sum(r.result.avg_rr * r.result.total_trades for r in valid) / summary.total_trades
        )
        summary.overall_expectancy = (
            sum(r.result.expectancy * r.result.total_trades for r in valid) / summary.total_trades
        )
        summary.avg_max_drawdown = (
            sum(r.result.max_drawdown for r in valid) / len(valid)
        )

    return summary


def print_scan_summary(summary: ScanSummary) -> None:
    """Pretty-print multi-ticker scan results."""
    print("\n" + "=" * 72)
    print("  MULTI-TICKER SCAN RESULTS")
    print("=" * 72)
    print(f"  {'Ticker':<8} {'Trades':>7} {'Win%':>7} {'Avg R':>7} {'Expect':>9} {'MaxDD':>8} {'Return':>8}")
    print("  " + "-" * 64)

    for sr in summary.results:
        if sr.error:
            print(f"  {sr.ticker:<8} ERROR: {sr.error}")
            continue
        r = sr.result
        print(
            f"  {sr.ticker:<8} {r.total_trades:>7} {r.win_rate:>6.1f}% "
            f"{r.avg_rr:>7.2f} {r.expectancy:>8.2f} {r.max_drawdown:>7.2f}% "
            f"{r.total_return:>7.2f}%"
        )

    print("  " + "-" * 64)
    print(f"  {'TOTAL':<8} {summary.total_trades:>7} {summary.overall_win_rate:>6.1f}% "
          f"{summary.overall_avg_rr:>7.2f} {summary.overall_expectancy:>8.2f} "
          f"{summary.avg_max_drawdown:>7.2f}%")
    print("=" * 72 + "\n")
