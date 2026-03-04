"""Unit tests for the backtesting engine."""

import pandas as pd
import pytest

from correction_backtest.backtest import BacktestConfig, BacktestResult, run_backtest
from correction_backtest.detector import CorrectionSignal, CorrectionType


def _make_simple_df(n=100):
    """Simple uptrending OHLCV data."""
    import numpy as np
    np.random.seed(0)
    prices = 100 + np.cumsum(np.random.randn(n) * 0.5)
    return pd.DataFrame({
        "Date": pd.date_range("2020-01-01", periods=n, freq="B"),
        "Open": prices - 0.3,
        "High": prices + 1.0,
        "Low": prices - 1.0,
        "Close": prices,
        "Volume": [2_000_000] * n,
    })


def test_empty_signals():
    df = _make_simple_df()
    result = run_backtest(df, [])
    assert result.total_trades == 0


def test_single_trade():
    df = _make_simple_df(n=50)
    sig = CorrectionSignal(
        bar_index=10,
        date=df.at[10, "Date"],
        correction_type=CorrectionType.PRICE_WISE,
        entry_price=df.at[10, "Close"],
        stop_loss=df.at[10, "Close"] - 3.0,
        rally_start_idx=0,
        rally_end_idx=8,
        correction_start_idx=8,
        fib_level=0.5,
    )
    result = run_backtest(df, [sig])
    assert result.total_trades == 1


def test_result_has_equity_curve():
    df = _make_simple_df()
    result = run_backtest(df, [])
    assert len(result.equity_curve) == len(df)
