# Correction Backtest

Algorithmic detection and backtesting of **price-wise** and **time-wise** corrections in equity markets.

## What It Does

This tool implements a systematic 3-step framework:

1. **Define rules algorithmically** — no discretion, only quantifiable rules
2. **Backtest in Python** — simulate trades on historical data
3. **Validate & refine** — measure win rate, R:R, expectancy, drawdown across stocks/sectors

### Price-Wise Correction Detection
- Prior rally > 15% over 20–60 bars
- Drop > 8% from swing high
- Retracement between 30%–65% of rally (Fibonacci zone)
- Volume in correction < 70% of rally average
- **Entry trigger**: hammer/bullish engulfing candle, RSI divergence, close above 20 EMA, volume spike

### Time-Wise Correction Detection
- Prior rally (same criteria)
- Tight sideways base: range < 7%
- Volume dry-up: < 50% of rally average
- EMA convergence: 20 EMA within 3% of price
- **Entry trigger**: close above range high, volume > 2x base average, conviction candle (body > 60% of range)

## Installation

```bash
git clone https://github.com/Smacks8/correction-backtest.git
cd correction-backtest
pip install -r requirements.txt
```

## Usage

### Single Ticker
```bash
python run.py --ticker AAPL --start 2018-01-01
```

### Multi-Ticker Scan
```bash
python run.py --tickers AAPL MSFT NVDA AMZN GOOGL --start 2018-01-01
```

### Custom Parameters
```bash
python run.py --ticker AAPL \
    --min-rally 20 \
    --min-correction 10 \
    --fib-min 0.30 --fib-max 0.65 \
    --min-rr 2.0 \
    --save-charts --output-dir results/
```

### Save Charts
```bash
python run.py --ticker AAPL --save-charts --output-dir results/
```

## Output

The tool produces:
- **Console summary**: win rate, avg R:R, expectancy, max drawdown, total return
- **Trade log**: every entry/exit with P&L and R-multiple
- **Price chart**: close price with entry/exit markers and equity curve
- **Trade distribution**: R-multiple histogram, win/loss pie chart, stats panel

## Project Structure

```
correction-backtest/
├── correction_backtest/
│   ├── __init__.py
│   ├── indicators.py    # EMA, RSI, ATR, swing detection, candlestick patterns
│   ├── detector.py      # Price-wise & time-wise correction detector
│   ├── backtest.py      # Trade simulation engine
│   ├── scanner.py       # Multi-ticker scanner with aggregation
│   ├── visualize.py     # Matplotlib charts
│   └── data.py          # yfinance data fetching
├── tests/
│   ├── test_indicators.py
│   ├── test_detector.py
│   └── test_backtest.py
├── run.py               # CLI entry point
├── requirements.txt
└── pyproject.toml
```

## Key Metrics

| Metric | Target |
|--------|--------|
| Win Rate | > 50% |
| Average R:R | > 1.5 |
| Expectancy | Positive |
| Max Drawdown | Minimized |

## Stop Loss & Target Rules

- **Price-wise**: Stop = 1 ATR below the correction low
- **Time-wise**: Stop = below the base low
- **Target**: 1.5R minimum (risk-reward), optional trailing stop with 20 EMA
