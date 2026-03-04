"""Unit tests for the correction detector."""

import numpy as np
import pandas as pd
import pytest

from correction_backtest.detector import (
    CorrectionType,
    DetectorConfig,
    detect_corrections,
)


def _make_rally_and_correction(n_rally=40, n_correction=30, n_recovery=20):
    """
    Synthesise a price series with a clear rally followed by a price-wise
    correction and recovery — enough structure for the detector to fire.
    """
    np.random.seed(123)

    # Rally phase: price from 100 → ~125 (>15%)
    rally_prices = np.linspace(100, 126, n_rally) + np.random.randn(n_rally) * 0.3
    rally_vol = np.random.randint(3_000_000, 6_000_000, n_rally)

    # Correction phase: price drops from ~125 → ~112 (~10% drop, ~50% retrace)
    corr_prices = np.linspace(126, 112, n_correction) + np.random.randn(n_correction) * 0.3
    corr_vol = np.random.randint(500_000, 2_000_000, n_correction)  # low volume

    # Recovery: sharp bounce with volume
    rec_prices = np.linspace(112, 122, n_recovery) + np.random.randn(n_recovery) * 0.3
    rec_vol = np.random.randint(4_000_000, 8_000_000, n_recovery)

    prices = np.concatenate([rally_prices, corr_prices, rec_prices])
    volumes = np.concatenate([rally_vol, corr_vol, rec_vol])

    dates = pd.date_range("2020-01-01", periods=len(prices), freq="B")
    df = pd.DataFrame({
        "Date": dates,
        "Open": prices - np.random.uniform(0, 0.5, len(prices)),
        "High": prices + np.random.uniform(0, 1, len(prices)),
        "Low": prices - np.random.uniform(0, 1, len(prices)),
        "Close": prices,
        "Volume": volumes,
    })
    return df


def test_detect_returns_list():
    df = _make_rally_and_correction()
    signals = detect_corrections(df)
    assert isinstance(signals, list)


def test_detect_on_flat_data():
    """Flat price should produce no signals."""
    n = 100
    flat = pd.DataFrame({
        "Date": pd.date_range("2020-01-01", periods=n, freq="B"),
        "Open": [100.0] * n,
        "High": [101.0] * n,
        "Low": [99.0] * n,
        "Close": [100.0] * n,
        "Volume": [1_000_000] * n,
    })
    signals = detect_corrections(flat)
    assert len(signals) == 0


def test_signal_fields():
    df = _make_rally_and_correction()
    signals = detect_corrections(df)
    for s in signals:
        assert s.entry_price > 0
        assert s.stop_loss < s.entry_price
        assert s.correction_type in (CorrectionType.PRICE_WISE, CorrectionType.TIME_WISE)
