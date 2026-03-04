# Correction Backtest — Indian Market Edition

Algorithmic detection and backtesting of **price-wise** and **time-wise** corrections in **NSE/BSE** stocks, with **paper trading** and **live execution** via Angel One.

## Features

- **Correction Detection**: Algorithmic identification of price-wise and time-wise corrections
- **Entry Zones**: Clear entry price, stop-loss, and target levels in INR
- **Backtesting**: Full trade simulation with equity curve and performance metrics
- **Paper Trading**: Virtual trading with ₹1L capital, SQLite persistence
- **Live Monitor**: Real-time scanning of NIFTY 50 for new signals
- **Streamlit Dashboard**: Web UI for all operations
- **Broker Integration**: Angel One SmartAPI for real trade execution (when ready)

## Quick Start

```bash
git clone https://github.com/Smacks8/correction-backtest.git
cd correction-backtest
pip install -r requirements.txt

# Launch web dashboard
python run.py dashboard
```

Open http://localhost:8501 in your browser.

## CLI Usage

```bash
# Scan NIFTY 50 for entry zones
python run.py scan

# Scan specific stocks
python run.py scan --symbols RELIANCE TCS INFY HDFCBANK

# Scan a sector
python run.py scan --sector "Banking & Finance"

# Backtest a stock
python run.py backtest RELIANCE --start 2020-01-01

# Paper trading
python run.py paper portfolio        # View portfolio
python run.py paper reset --capital 200000  # Reset with ₹2L

# Live monitoring
python run.py monitor --watchlist RELIANCE TCS INFY

# Setup broker (when ready for real trading)
python run.py setup --broker angelone
```

## How It Works

### Price-Wise Correction
1. Prior rally > 15% over 20-60 bars
2. Drop > 8% from swing high
3. Fib retracement 30%-65% of rally
4. Volume during correction < 70% of rally average
5. **Entry trigger**: hammer/engulfing candle + RSI divergence + close above 20 EMA + volume spike

### Time-Wise Correction
1. Prior rally (same criteria)
2. Tight sideways base: range < 7%
3. Volume dry-up: < 50% of rally average
4. EMA convergence: 20 EMA within 3% of price
5. **Entry trigger**: close above range high + volume > 2x base average + conviction candle

### Entry Zone Output
```
=======================================================
  ENTRY ZONE — RELIANCE (PRICE-WISE)
  Signal: 2024-11-15 | Strength: Strong
=======================================================
  Entry Zone:    Rs 2,450.00 — Rs 2,500.00
  Ideal Entry:   Rs 2,475.00
  Stop Loss:     Rs 2,380.00
  Risk/Share:    Rs 95.00
───────────────────────────────────────────────────────
  Target 1R:     Rs 2,570.00  (+Rs 95.00)
  Target 1.5R:   Rs 2,617.50  (+Rs 142.50)
  Target 2R:     Rs 2,665.00  (+Rs 190.00)
  Target 3R:     Rs 2,760.00  (+Rs 285.00)
───────────────────────────────────────────────────────
  Position Size: 21 shares (2% risk on Rs 1,00,000)
  Investment:    Rs 51,975.00
  Max Loss:      Rs 1,995.00
  Profit @1R:    Rs 1,995.00
=======================================================
```

## Project Structure

```
correction-backtest/
├── correction_backtest/
│   ├── __init__.py
│   ├── data.py           # Indian market data (yfinance with .NS suffix)
│   ├── universe.py       # NIFTY 50 stock list, sector mapping
│   ├── indicators.py     # EMA, RSI, ATR, swing detection, candlesticks
│   ├── detector.py       # Price-wise & time-wise correction detector
│   ├── entry_zone.py     # Entry zone with SL, targets, position sizing
│   ├── backtest.py       # Historical trade simulation
│   ├── paper_trader.py   # Paper trading engine (SQLite)
│   ├── monitor.py        # Live signal monitoring
│   ├── broker.py         # Angel One SmartAPI integration
│   ├── scanner.py        # Multi-ticker scanner
│   ├── visualize.py      # Matplotlib charts
│   └── dashboard.py      # Streamlit web dashboard
├── tests/
├── run.py                # CLI entry point
└── requirements.txt
```

## Workflow

1. **Scan** → Find stocks with active correction entry zones
2. **Backtest** → Validate the strategy on historical data
3. **Paper Trade** → Test with virtual money until confident
4. **Go Live** → Execute real trades via Angel One

## Broker Setup (When Ready)

1. Open Angel One account at [angelone.in](https://www.angelone.in)
2. Enable SmartAPI at [smartapi.angelone.in](https://smartapi.angelone.in)
3. Run `python run.py setup --broker angelone`
4. Enter API Key, Client ID, Password, TOTP Secret

## Key Metrics

| Metric | Target |
|--------|--------|
| Win Rate | > 50% |
| Average R:R | > 1.5 |
| Expectancy | Positive |
| Max Drawdown | < 15% |

## Data Source

Uses **yfinance** (free) for NSE/BSE data. Symbols are auto-suffixed with `.NS` for NSE.
Supports daily, weekly, and monthly intervals going back to 2000+.
