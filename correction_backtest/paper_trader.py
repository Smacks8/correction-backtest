"""
Paper Trading Engine — simulates live trading with virtual capital.
Persists state in SQLite so positions survive restarts.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from .entry_zone import EntryZone
from .detector import CorrectionType

DB_PATH = Path.home() / ".correction_backtest" / "paper_trades.db"


@dataclass
class PaperOrder:
    """A paper trade order."""
    id: Optional[int] = None
    symbol: str = ""
    order_type: str = "BUY"       # BUY or SELL
    quantity: int = 0
    price: float = 0.0
    stop_loss: float = 0.0
    target: float = 0.0
    status: str = "PENDING"       # PENDING, FILLED, CANCELLED
    created_at: str = ""
    filled_at: Optional[str] = None
    correction_type: str = ""
    entry_zone_json: str = ""


@dataclass
class PaperPosition:
    """An open paper position."""
    id: Optional[int] = None
    symbol: str = ""
    quantity: int = 0
    entry_price: float = 0.0
    current_price: float = 0.0
    stop_loss: float = 0.0
    target_1r: float = 0.0
    target_2r: float = 0.0
    target_3r: float = 0.0
    pnl: float = 0.0
    pnl_pct: float = 0.0
    status: str = "OPEN"          # OPEN, CLOSED
    opened_at: str = ""
    closed_at: Optional[str] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None  # TARGET_1R, TARGET_2R, STOP_LOSS, MANUAL
    correction_type: str = ""


@dataclass
class PaperPortfolio:
    """Overall paper trading portfolio state."""
    initial_capital: float = 100_000.0
    cash: float = 100_000.0
    positions: list[PaperPosition] = field(default_factory=list)
    closed_trades: list[PaperPosition] = field(default_factory=list)

    @property
    def invested_value(self) -> float:
        return sum(p.quantity * p.current_price for p in self.positions)

    @property
    def total_value(self) -> float:
        return self.cash + self.invested_value

    @property
    def total_pnl(self) -> float:
        return self.total_value - self.initial_capital

    @property
    def total_pnl_pct(self) -> float:
        if self.initial_capital <= 0:
            return 0
        return (self.total_pnl / self.initial_capital) * 100

    @property
    def realized_pnl(self) -> float:
        return sum(t.pnl for t in self.closed_trades)

    @property
    def unrealized_pnl(self) -> float:
        return sum(p.pnl for p in self.positions)

    @property
    def win_rate(self) -> float:
        if not self.closed_trades:
            return 0
        wins = sum(1 for t in self.closed_trades if t.pnl > 0)
        return (wins / len(self.closed_trades)) * 100


class PaperTrader:
    """Paper trading engine with SQLite persistence."""

    def __init__(self, capital: float = 100_000.0, db_path: Optional[Path] = None):
        self.db_path = db_path or DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._ensure_portfolio(capital)

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS portfolio (
                    id INTEGER PRIMARY KEY,
                    initial_capital REAL,
                    cash REAL,
                    created_at TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    order_type TEXT,
                    quantity INTEGER,
                    price REAL,
                    stop_loss REAL,
                    target REAL,
                    status TEXT,
                    created_at TEXT,
                    filled_at TEXT,
                    correction_type TEXT,
                    entry_zone_json TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    quantity INTEGER,
                    entry_price REAL,
                    current_price REAL,
                    stop_loss REAL,
                    target_1r REAL,
                    target_2r REAL,
                    target_3r REAL,
                    pnl REAL,
                    pnl_pct REAL,
                    status TEXT,
                    opened_at TEXT,
                    closed_at TEXT,
                    exit_price REAL,
                    exit_reason TEXT,
                    correction_type TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS equity_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    total_value REAL,
                    cash REAL,
                    invested REAL,
                    pnl REAL
                )
            """)

    def _ensure_portfolio(self, capital: float):
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT id FROM portfolio LIMIT 1").fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO portfolio (initial_capital, cash, created_at) VALUES (?, ?, ?)",
                    (capital, capital, datetime.now().isoformat()),
                )

    def get_portfolio(self) -> PaperPortfolio:
        """Load current portfolio state from DB."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT initial_capital, cash FROM portfolio LIMIT 1").fetchone()
            portfolio = PaperPortfolio(
                initial_capital=row[0],
                cash=row[1],
            )

            # Open positions
            for r in conn.execute(
                "SELECT * FROM positions WHERE status = 'OPEN'"
            ).fetchall():
                portfolio.positions.append(PaperPosition(
                    id=r[0], symbol=r[1], quantity=r[2], entry_price=r[3],
                    current_price=r[4], stop_loss=r[5], target_1r=r[6],
                    target_2r=r[7], target_3r=r[8], pnl=r[9], pnl_pct=r[10],
                    status=r[11], opened_at=r[12], closed_at=r[13],
                    exit_price=r[14], exit_reason=r[15], correction_type=r[16],
                ))

            # Closed trades
            for r in conn.execute(
                "SELECT * FROM positions WHERE status = 'CLOSED' ORDER BY closed_at DESC LIMIT 50"
            ).fetchall():
                portfolio.closed_trades.append(PaperPosition(
                    id=r[0], symbol=r[1], quantity=r[2], entry_price=r[3],
                    current_price=r[4], stop_loss=r[5], target_1r=r[6],
                    target_2r=r[7], target_3r=r[8], pnl=r[9], pnl_pct=r[10],
                    status=r[11], opened_at=r[12], closed_at=r[13],
                    exit_price=r[14], exit_reason=r[15], correction_type=r[16],
                ))

        return portfolio

    def place_order(self, zone: EntryZone, capital: float = 0) -> PaperOrder:
        """Place a paper buy order from an entry zone."""
        portfolio = self.get_portfolio()
        if capital <= 0:
            capital = portfolio.cash

        qty = zone.position_size(capital)
        cost = qty * zone.entry_ideal

        if cost > portfolio.cash:
            qty = int(portfolio.cash / zone.entry_ideal)
            if qty <= 0:
                raise ValueError(f"Insufficient cash. Need Rs {cost:,.2f}, have Rs {portfolio.cash:,.2f}")
            cost = qty * zone.entry_ideal

        ctype = "PRICE_WISE" if zone.correction_type == CorrectionType.PRICE_WISE else "TIME_WISE"
        now = datetime.now().isoformat()

        order = PaperOrder(
            symbol=zone.symbol,
            order_type="BUY",
            quantity=qty,
            price=zone.entry_ideal,
            stop_loss=zone.stop_loss,
            target=zone.target_2r,
            status="FILLED",
            created_at=now,
            filled_at=now,
            correction_type=ctype,
        )

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """INSERT INTO orders (symbol, order_type, quantity, price, stop_loss,
                   target, status, created_at, filled_at, correction_type, entry_zone_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (order.symbol, order.order_type, order.quantity, order.price,
                 order.stop_loss, order.target, order.status, order.created_at,
                 order.filled_at, order.correction_type, ""),
            )
            order.id = cursor.lastrowid

            # Create position
            conn.execute(
                """INSERT INTO positions (symbol, quantity, entry_price, current_price,
                   stop_loss, target_1r, target_2r, target_3r, pnl, pnl_pct,
                   status, opened_at, correction_type)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (zone.symbol, qty, zone.entry_ideal, zone.entry_ideal,
                 zone.stop_loss, zone.target_1r, zone.target_2r, zone.target_3r,
                 0.0, 0.0, "OPEN", now, ctype),
            )

            # Deduct cash
            conn.execute(
                "UPDATE portfolio SET cash = cash - ?", (cost,),
            )

        return order

    def update_prices(self, prices: dict[str, float]):
        """Update current prices for all open positions and check SL/targets."""
        with sqlite3.connect(self.db_path) as conn:
            positions = conn.execute(
                "SELECT id, symbol, quantity, entry_price, stop_loss, target_1r, target_2r, target_3r FROM positions WHERE status = 'OPEN'"
            ).fetchall()

            for pos in positions:
                pos_id, symbol, qty, entry, sl, t1r, t2r, t3r = pos
                price = prices.get(symbol)
                if price is None:
                    continue

                pnl = (price - entry) * qty
                pnl_pct = ((price - entry) / entry) * 100 if entry > 0 else 0

                # Check stop loss
                if price <= sl:
                    self._close_position(conn, pos_id, sl, "STOP_LOSS", qty, entry)
                    continue

                # Check target (use 2R as default target)
                if price >= t2r:
                    self._close_position(conn, pos_id, t2r, "TARGET_2R", qty, entry)
                    continue

                # Update current price and P&L
                conn.execute(
                    "UPDATE positions SET current_price = ?, pnl = ?, pnl_pct = ? WHERE id = ?",
                    (price, pnl, pnl_pct, pos_id),
                )

    def _close_position(self, conn, pos_id: int, exit_price: float,
                        reason: str, qty: int, entry_price: float):
        """Close a position at the given price."""
        now = datetime.now().isoformat()
        pnl = (exit_price - entry_price) * qty
        pnl_pct = ((exit_price - entry_price) / entry_price) * 100 if entry_price > 0 else 0

        conn.execute(
            """UPDATE positions SET status = 'CLOSED', closed_at = ?,
               exit_price = ?, exit_reason = ?, current_price = ?,
               pnl = ?, pnl_pct = ? WHERE id = ?""",
            (now, exit_price, reason, exit_price, pnl, pnl_pct, pos_id),
        )

        # Add cash back
        proceeds = exit_price * qty
        conn.execute("UPDATE portfolio SET cash = cash + ?", (proceeds,))

    def close_position_manual(self, position_id: int, exit_price: float):
        """Manually close a position at market price."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT quantity, entry_price FROM positions WHERE id = ? AND status = 'OPEN'",
                (position_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"No open position with ID {position_id}")
            qty, entry = row
            self._close_position(conn, position_id, exit_price, "MANUAL", qty, entry)

    def log_equity(self):
        """Log current portfolio value for equity curve."""
        portfolio = self.get_portfolio()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO equity_log (timestamp, total_value, cash, invested, pnl) VALUES (?, ?, ?, ?, ?)",
                (datetime.now().isoformat(), portfolio.total_value, portfolio.cash,
                 portfolio.invested_value, portfolio.total_pnl),
            )

    def get_equity_curve(self) -> pd.DataFrame:
        """Get equity curve as DataFrame."""
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql("SELECT * FROM equity_log ORDER BY timestamp", conn)
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def get_order_history(self) -> list[PaperOrder]:
        """Get all orders."""
        orders = []
        with sqlite3.connect(self.db_path) as conn:
            for r in conn.execute("SELECT * FROM orders ORDER BY created_at DESC").fetchall():
                orders.append(PaperOrder(
                    id=r[0], symbol=r[1], order_type=r[2], quantity=r[3],
                    price=r[4], stop_loss=r[5], target=r[6], status=r[7],
                    created_at=r[8], filled_at=r[9], correction_type=r[10],
                    entry_zone_json=r[11],
                ))
        return orders

    def reset(self, capital: float = 100_000.0):
        """Reset paper trading — clears all data."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM orders")
            conn.execute("DELETE FROM positions")
            conn.execute("DELETE FROM equity_log")
            conn.execute("DELETE FROM portfolio")
            conn.execute(
                "INSERT INTO portfolio (initial_capital, cash, created_at) VALUES (?, ?, ?)",
                (capital, capital, datetime.now().isoformat()),
            )

    def portfolio_summary(self) -> str:
        """Human-readable portfolio summary."""
        p = self.get_portfolio()
        lines = [
            f"{'='*55}",
            f"  PAPER TRADING PORTFOLIO",
            f"{'='*55}",
            f"  Initial Capital:   Rs {p.initial_capital:>12,.2f}",
            f"  Cash Available:    Rs {p.cash:>12,.2f}",
            f"  Invested Value:    Rs {p.invested_value:>12,.2f}",
            f"  Total Value:       Rs {p.total_value:>12,.2f}",
            f"{'─'*55}",
            f"  Total P&L:         Rs {p.total_pnl:>12,.2f} ({p.total_pnl_pct:+.2f}%)",
            f"  Realized P&L:      Rs {p.realized_pnl:>12,.2f}",
            f"  Unrealized P&L:    Rs {p.unrealized_pnl:>12,.2f}",
            f"  Win Rate:          {p.win_rate:.1f}%",
            f"{'─'*55}",
            f"  Open Positions:    {len(p.positions)}",
            f"  Closed Trades:     {len(p.closed_trades)}",
        ]

        if p.positions:
            lines.append(f"{'─'*55}")
            lines.append(f"  {'Symbol':<12} {'Qty':>5} {'Entry':>10} {'CMP':>10} {'P&L':>12} {'%':>7}")
            lines.append(f"  {'─'*52}")
            for pos in p.positions:
                lines.append(
                    f"  {pos.symbol:<12} {pos.quantity:>5} "
                    f"Rs{pos.entry_price:>8,.1f} Rs{pos.current_price:>8,.1f} "
                    f"Rs{pos.pnl:>10,.1f} {pos.pnl_pct:>+6.1f}%"
                )

        lines.append(f"{'='*55}")
        return "\n".join(lines)
