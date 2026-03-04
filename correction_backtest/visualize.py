"""
Visualization helpers — matplotlib charts for backtest results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np

from .backtest import BacktestResult, Trade
from .detector import CorrectionType


def plot_price_with_signals(
    df: pd.DataFrame,
    result: BacktestResult,
    title: str = "Correction Backtest",
    save_path: Optional[str] = None,
) -> None:
    """
    Plot price chart with entry/exit markers and equity curve.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(16, 12), height_ratios=[3, 1, 1.5],
        gridspec_kw={"hspace": 0.3},
    )

    dates = df["Date"] if "Date" in df.columns else df.index

    # ── Price chart ──
    ax1.plot(dates, df["Close"], color="#2196F3", linewidth=0.8, label="Close")

    if "EMA" in df.columns:
        ax1.plot(dates, df["EMA"], color="#FF9800", linewidth=0.6, alpha=0.7, label="20 EMA")

    # Mark entries and exits
    for trade in result.trades:
        color = "#4CAF50" if trade.outcome == "win" else "#F44336"
        marker_size = 8

        # Entry
        if trade.signal.bar_index < len(dates):
            ax1.scatter(
                dates.iloc[trade.signal.bar_index],
                trade.entry_price,
                marker="^", color=color, s=marker_size ** 2, zorder=5,
                edgecolors="black", linewidths=0.5,
            )

        # Exit
        if trade.exit_date is not None and trade.exit_price is not None:
            ax1.scatter(
                trade.exit_date, trade.exit_price,
                marker="v", color=color, s=marker_size ** 2, zorder=5,
                edgecolors="black", linewidths=0.5,
            )

    ax1.set_title(title, fontsize=14, fontweight="bold")
    ax1.set_ylabel("Price")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ── Volume ──
    vol_colors = ["#4CAF50" if c >= o else "#F44336"
                  for c, o in zip(df["Close"], df["Open"])]
    ax2.bar(dates, df["Volume"], color=vol_colors, alpha=0.6, width=1)
    ax2.set_ylabel("Volume")
    ax2.grid(True, alpha=0.3)

    # ── Equity curve ──
    if not result.equity_curve.empty:
        ax3.plot(result.equity_curve.values, color="#9C27B0", linewidth=1)
        ax3.fill_between(
            range(len(result.equity_curve)),
            result.equity_curve.values,
            result.equity_curve.values[0],
            alpha=0.1, color="#9C27B0",
        )
    ax3.set_title("Equity Curve", fontsize=10)
    ax3.set_ylabel("Equity ($)")
    ax3.grid(True, alpha=0.3)

    for ax in (ax1, ax2):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Chart saved to {save_path}")
    else:
        plt.show()

    plt.close(fig)


def plot_trade_distribution(
    result: BacktestResult,
    save_path: Optional[str] = None,
) -> None:
    """Plot R-multiple distribution and win/loss breakdown."""
    if not result.trades:
        print("No trades to visualize.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # ── R-multiple histogram ──
    r_multiples = [t.r_multiple for t in result.trades]
    colors = ["#4CAF50" if r >= 0 else "#F44336" for r in r_multiples]
    axes[0].bar(range(len(r_multiples)), r_multiples, color=colors, alpha=0.8)
    axes[0].axhline(y=0, color="black", linewidth=0.5)
    axes[0].set_title("R-Multiple per Trade")
    axes[0].set_xlabel("Trade #")
    axes[0].set_ylabel("R-Multiple")
    axes[0].grid(True, alpha=0.3)

    # ── Win/Loss pie ──
    pw_wins = sum(1 for t in result.trades
                  if t.outcome == "win" and t.signal.correction_type == CorrectionType.PRICE_WISE)
    pw_losses = sum(1 for t in result.trades
                    if t.outcome == "loss" and t.signal.correction_type == CorrectionType.PRICE_WISE)
    tw_wins = sum(1 for t in result.trades
                  if t.outcome == "win" and t.signal.correction_type == CorrectionType.TIME_WISE)
    tw_losses = sum(1 for t in result.trades
                    if t.outcome == "loss" and t.signal.correction_type == CorrectionType.TIME_WISE)

    labels = []
    sizes = []
    pie_colors = []
    for label, count, color in [
        ("PW Win", pw_wins, "#4CAF50"),
        ("PW Loss", pw_losses, "#F44336"),
        ("TW Win", tw_wins, "#2196F3"),
        ("TW Loss", tw_losses, "#FF9800"),
    ]:
        if count > 0:
            labels.append(label)
            sizes.append(count)
            pie_colors.append(color)

    if sizes:
        axes[1].pie(sizes, labels=labels, colors=pie_colors, autopct="%1.0f%%",
                     startangle=90)
    axes[1].set_title("Win/Loss by Correction Type")

    # ── Summary stats text ──
    axes[2].axis("off")
    stats_text = (
        f"Total Trades:    {result.total_trades}\n"
        f"Win Rate:        {result.win_rate:.1f}%\n"
        f"Avg R:R:         {result.avg_rr:.2f}\n"
        f"Avg Win:         ${result.avg_win:.2f}\n"
        f"Avg Loss:        ${result.avg_loss:.2f}\n"
        f"Expectancy:      ${result.expectancy:.2f}\n"
        f"Max Drawdown:    {result.max_drawdown:.2f}%\n"
        f"Total Return:    {result.total_return:.2f}%"
    )
    axes[2].text(
        0.1, 0.5, stats_text, fontsize=12, fontfamily="monospace",
        verticalalignment="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f5f5f5", alpha=0.8),
    )
    axes[2].set_title("Performance Summary")

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Distribution chart saved to {save_path}")
    else:
        plt.show()

    plt.close(fig)


def print_summary(result: BacktestResult) -> None:
    """Print a text summary of backtest results to the console."""
    print("\n" + "=" * 60)
    print("  BACKTEST RESULTS")
    print("=" * 60)
    print(f"  Total Trades:      {result.total_trades}")
    print(f"  Wins:              {result.wins}")
    print(f"  Losses:            {result.losses}")
    print(f"  Win Rate:          {result.win_rate:.1f}%")
    print(f"  Avg Win:           ${result.avg_win:.2f}")
    print(f"  Avg Loss:          ${result.avg_loss:.2f}")
    print(f"  Avg R:R:           {result.avg_rr:.2f}")
    print(f"  Expectancy:        ${result.expectancy:.2f}")
    print(f"  Max Drawdown:      {result.max_drawdown:.2f}%")
    print(f"  Total Return:      {result.total_return:.2f}%")
    print("=" * 60)

    if result.trades:
        print("\n  TRADE LOG:")
        print(f"  {'#':<4} {'Type':<10} {'Entry':<12} {'Exit':<12} {'P&L':>8} {'R':>6} {'Result':<6}")
        print("  " + "-" * 62)
        for idx, t in enumerate(result.trades, 1):
            ctype = "Price" if t.signal.correction_type == CorrectionType.PRICE_WISE else "Time"
            entry_d = t.entry_date.strftime("%Y-%m-%d") if isinstance(t.entry_date, pd.Timestamp) else str(t.entry_date)
            exit_d = t.exit_date.strftime("%Y-%m-%d") if isinstance(t.exit_date, pd.Timestamp) else str(t.exit_date)
            print(f"  {idx:<4} {ctype:<10} {entry_d:<12} {exit_d:<12} {t.pnl:>8.2f} {t.r_multiple:>6.2f} {t.outcome:<6}")
    print()
