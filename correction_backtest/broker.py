"""
Broker Integration — Abstract interface + Angel One SmartAPI implementation.

Angel One SmartAPI is free and widely used for algo trading in India.
When you're ready for real trading, open an Angel One account and get API credentials.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from .entry_zone import EntryZone


@dataclass
class BrokerOrder:
    """Broker order response."""
    order_id: str
    symbol: str
    order_type: str      # BUY / SELL
    product: str         # CNC (delivery) / MIS (intraday) / NRML
    quantity: int
    price: float
    trigger_price: float  # for SL orders
    status: str
    message: str = ""


@dataclass
class BrokerPosition:
    """Live broker position."""
    symbol: str
    quantity: int
    avg_price: float
    ltp: float
    pnl: float
    product: str


@dataclass
class BrokerCredentials:
    """Broker API credentials."""
    api_key: str = ""
    client_id: str = ""
    password: str = ""
    totp_secret: str = ""  # for 2FA


CREDS_PATH = Path.home() / ".correction_backtest" / "broker_creds.json"


class BaseBroker(ABC):
    """Abstract broker interface. Implement for any broker."""

    @abstractmethod
    def connect(self) -> bool:
        """Authenticate and connect to broker."""
        ...

    @abstractmethod
    def disconnect(self):
        """Logout from broker."""
        ...

    @abstractmethod
    def place_buy_order(
        self, symbol: str, qty: int, price: float,
        stop_loss: float, product: str = "CNC",
    ) -> BrokerOrder:
        """Place a buy order."""
        ...

    @abstractmethod
    def place_sell_order(
        self, symbol: str, qty: int, price: float,
        product: str = "CNC",
    ) -> BrokerOrder:
        """Place a sell order."""
        ...

    @abstractmethod
    def get_positions(self) -> list[BrokerPosition]:
        """Get current positions."""
        ...

    @abstractmethod
    def get_ltp(self, symbol: str) -> float:
        """Get last traded price."""
        ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order."""
        ...

    def place_entry_zone_order(self, zone: EntryZone, capital: float, product: str = "CNC") -> BrokerOrder:
        """Place an order from an EntryZone."""
        qty = zone.position_size(capital)
        return self.place_buy_order(
            symbol=zone.symbol,
            qty=qty,
            price=zone.entry_ideal,
            stop_loss=zone.stop_loss,
            product=product,
        )


class AngelOneBroker(BaseBroker):
    """
    Angel One SmartAPI implementation.

    Setup:
        1. Open Angel One account: https://www.angelone.in
        2. Enable SmartAPI: https://smartapi.angelone.in
        3. Get API Key, Client ID
        4. Set up TOTP for 2FA
        5. Save credentials using save_credentials()

    Install: pip install smartapi-python pyotp
    """

    def __init__(self, credentials: Optional[BrokerCredentials] = None):
        self.credentials = credentials
        self.session = None
        self.auth_token = None
        self.feed_token = None
        self._connected = False

    def connect(self) -> bool:
        """Connect to Angel One SmartAPI."""
        creds = self.credentials or self._load_credentials()
        if not creds or not creds.api_key:
            print("Angel One credentials not configured.")
            print("Run: python run.py setup-broker --broker angelone")
            return False

        try:
            from SmartApi import SmartConnect
            import pyotp

            self.session = SmartConnect(api_key=creds.api_key)
            totp = pyotp.TOTP(creds.totp_secret).now()

            data = self.session.generateSession(
                clientCode=creds.client_id,
                password=creds.password,
                totp=totp,
            )

            if data.get("status"):
                self.auth_token = data["data"]["jwtToken"]
                self.feed_token = self.session.getfeedToken()
                self._connected = True
                print(f"Connected to Angel One as {creds.client_id}")
                return True
            else:
                print(f"Angel One login failed: {data.get('message', 'Unknown error')}")
                return False

        except ImportError:
            print("SmartAPI not installed. Run: pip install smartapi-python pyotp")
            return False
        except Exception as e:
            print(f"Angel One connection error: {e}")
            return False

    def disconnect(self):
        if self.session and self._connected:
            try:
                self.session.terminateSession(self.credentials.client_id)
            except Exception:
                pass
            self._connected = False
            print("Disconnected from Angel One.")

    def place_buy_order(
        self, symbol: str, qty: int, price: float,
        stop_loss: float, product: str = "CNC",
    ) -> BrokerOrder:
        if not self._connected:
            raise ConnectionError("Not connected to Angel One. Call connect() first.")

        # Angel One uses token-based symbol lookup
        token = self._get_token(symbol)

        order_params = {
            "variety": "NORMAL",
            "tradingsymbol": f"{symbol}-EQ",
            "symboltoken": token,
            "transactiontype": "BUY",
            "exchange": "NSE",
            "ordertype": "LIMIT",
            "producttype": product,
            "duration": "DAY",
            "price": str(price),
            "quantity": str(qty),
        }

        try:
            result = self.session.placeOrder(order_params)
            order_id = result if isinstance(result, str) else str(result)

            # Place SL order
            sl_params = {
                "variety": "STOPLOSS",
                "tradingsymbol": f"{symbol}-EQ",
                "symboltoken": token,
                "transactiontype": "SELL",
                "exchange": "NSE",
                "ordertype": "STOPLOSS_LIMIT",
                "producttype": product,
                "duration": "DAY",
                "price": str(stop_loss - 0.5),  # limit price slightly below trigger
                "triggerprice": str(stop_loss),
                "quantity": str(qty),
            }
            self.session.placeOrder(sl_params)

            return BrokerOrder(
                order_id=order_id,
                symbol=symbol,
                order_type="BUY",
                product=product,
                quantity=qty,
                price=price,
                trigger_price=0,
                status="PLACED",
                message=f"Buy order + SL order placed for {symbol}",
            )
        except Exception as e:
            return BrokerOrder(
                order_id="",
                symbol=symbol,
                order_type="BUY",
                product=product,
                quantity=qty,
                price=price,
                trigger_price=0,
                status="FAILED",
                message=str(e),
            )

    def place_sell_order(
        self, symbol: str, qty: int, price: float,
        product: str = "CNC",
    ) -> BrokerOrder:
        if not self._connected:
            raise ConnectionError("Not connected to Angel One.")

        token = self._get_token(symbol)

        order_params = {
            "variety": "NORMAL",
            "tradingsymbol": f"{symbol}-EQ",
            "symboltoken": token,
            "transactiontype": "SELL",
            "exchange": "NSE",
            "ordertype": "LIMIT",
            "producttype": product,
            "duration": "DAY",
            "price": str(price),
            "quantity": str(qty),
        }

        try:
            result = self.session.placeOrder(order_params)
            order_id = result if isinstance(result, str) else str(result)
            return BrokerOrder(
                order_id=order_id,
                symbol=symbol,
                order_type="SELL",
                product=product,
                quantity=qty,
                price=price,
                trigger_price=0,
                status="PLACED",
            )
        except Exception as e:
            return BrokerOrder(
                order_id="",
                symbol=symbol,
                order_type="SELL",
                product=product,
                quantity=qty,
                price=price,
                trigger_price=0,
                status="FAILED",
                message=str(e),
            )

    def get_positions(self) -> list[BrokerPosition]:
        if not self._connected:
            return []
        try:
            data = self.session.position()
            positions = []
            if data.get("data"):
                for p in data["data"]:
                    positions.append(BrokerPosition(
                        symbol=p.get("tradingsymbol", "").replace("-EQ", ""),
                        quantity=int(p.get("netqty", 0)),
                        avg_price=float(p.get("avgnetprice", 0)),
                        ltp=float(p.get("ltp", 0)),
                        pnl=float(p.get("pnl", 0)),
                        product=p.get("producttype", ""),
                    ))
            return positions
        except Exception:
            return []

    def get_ltp(self, symbol: str) -> float:
        if not self._connected:
            return 0
        try:
            token = self._get_token(symbol)
            data = self.session.ltpData("NSE", f"{symbol}-EQ", token)
            if data.get("data"):
                return float(data["data"]["ltp"])
        except Exception:
            pass
        return 0

    def cancel_order(self, order_id: str) -> bool:
        if not self._connected:
            return False
        try:
            self.session.cancelOrder(order_id, "NORMAL")
            return True
        except Exception:
            return False

    def _get_token(self, symbol: str) -> str:
        """Get Angel One symbol token. Uses a basic lookup."""
        # In production, load from Angel One's symbol master file
        # For now, return empty — will be resolved by SmartAPI internally
        return ""

    def _load_credentials(self) -> Optional[BrokerCredentials]:
        if CREDS_PATH.exists():
            data = json.loads(CREDS_PATH.read_text())
            return BrokerCredentials(**data.get("angelone", {}))
        return None

    @staticmethod
    def save_credentials(api_key: str, client_id: str, password: str, totp_secret: str):
        """Save Angel One credentials securely."""
        CREDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if CREDS_PATH.exists():
            existing = json.loads(CREDS_PATH.read_text())

        existing["angelone"] = {
            "api_key": api_key,
            "client_id": client_id,
            "password": password,
            "totp_secret": totp_secret,
        }

        CREDS_PATH.write_text(json.dumps(existing, indent=2))
        CREDS_PATH.chmod(0o600)  # owner-only read/write
        print(f"Credentials saved to {CREDS_PATH}")


def get_broker(broker_name: str = "angelone") -> BaseBroker:
    """Factory to get a broker instance."""
    if broker_name.lower() in ("angelone", "angel"):
        return AngelOneBroker()
    raise ValueError(f"Unknown broker: {broker_name}. Supported: angelone")
