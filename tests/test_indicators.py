"""Unit tests for the indicators module."""

import numpy as np
import pandas as pd
import pytest

from correction_backtest.indicators import (
    atr,
    ema,
    is_bullish_engulfing,
    is_hammer,
    rsi,
    swing_highs,
    swing_lows,
)


@pytest.fixture
def sample_series():
    """A simple price series for testing."""
    return pd.Series([10, 11, 12, 11, 10, 9, 10, 11, 12, 13, 14, 13, 12, 11, 12, 13, 14, 15, 14, 13])


@pytest.fixture
def sample_ohlcv():
    np.random.seed(42)
    n = 50
    close = 100 + np.cumsum(np.random.randn(n))
    return pd.DataFrame({
        "Open": close - np.random.uniform(0, 1, n),
        "High": close + np.random.uniform(0, 2, n),
        "Low": close - np.random.uniform(0, 2, n),
        "Close": close,
        "Volume": np.random.randint(1_000_000, 5_000_000, n),
    })


def test_ema_length(sample_series):
    result = ema(sample_series, 5)
    assert len(result) == len(sample_series)


def test_ema_values(sample_series):
    result = ema(sample_series, 5)
    # EMA should start close to the first value
    assert abs(result.iloc[0] - sample_series.iloc[0]) < 1e-10


def test_rsi_range(sample_series):
    result = rsi(sample_series, 14)
    valid = result.dropna()
    assert (valid >= 0).all() and (valid <= 100).all()


def test_atr_positive(sample_ohlcv):
    result = atr(sample_ohlcv, 14)
    valid = result.dropna()
    assert (valid >= 0).all()


def test_swing_highs_detect(sample_series):
    result = swing_highs(sample_series, order=2)
    assert result.any(), "Should find at least one swing high"


def test_swing_lows_detect(sample_series):
    result = swing_lows(sample_series, order=2)
    assert result.any(), "Should find at least one swing low"


def test_hammer_returns_bool(sample_ohlcv):
    result = is_hammer(sample_ohlcv)
    assert result.dtype == bool


def test_bullish_engulfing_returns_bool(sample_ohlcv):
    result = is_bullish_engulfing(sample_ohlcv)
    assert result.dtype == bool
