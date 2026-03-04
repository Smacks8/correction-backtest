"""
Stock universe definitions — NIFTY 50 and other Indian market indices.
"""

from __future__ import annotations


# NIFTY 50 constituents (as of 2024-25)
NIFTY50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BPCL",
    "BHARTIARTL", "BRITANNIA", "CIPLA", "COALINDIA", "DRREDDY",
    "EICHERMOT", "ETERNAL", "GRASIM", "HCLTECH", "HDFCBANK",
    "HDFCLIFE", "HEROMOTOCO", "HINDALCO", "HINDUNILVR", "ICICIBANK",
    "ITC", "INDUSINDBK", "INFY", "JSWSTEEL", "KOTAKBANK",
    "LT", "M&M", "MARUTI", "NESTLEIND", "NTPC",
    "ONGC", "POWERGRID", "RELIANCE", "SBILIFE", "SBIN",
    "SHRIRAMFIN", "SUNPHARMA", "TCS", "TATACONSUM", "TATAMOTORS",
    "TATASTEEL", "TECHM", "TITAN", "TRENT", "ULTRACEMCO",
    "WIPRO",
]

# Sector-wise grouping for NIFTY 50
NIFTY50_SECTORS = {
    "Banking & Finance": [
        "HDFCBANK", "ICICIBANK", "KOTAKBANK", "AXISBANK", "SBIN",
        "INDUSINDBK", "BAJFINANCE", "BAJAJFINSV", "HDFCLIFE", "SBILIFE",
        "SHRIRAMFIN",
    ],
    "IT": ["TCS", "INFY", "HCLTECH", "WIPRO", "TECHM"],
    "Oil & Gas": ["RELIANCE", "ONGC", "BPCL"],
    "Auto": ["TATAMOTORS", "MARUTI", "M&M", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO"],
    "Pharma & Health": ["SUNPHARMA", "DRREDDY", "CIPLA", "APOLLOHOSP"],
    "FMCG": ["HINDUNILVR", "ITC", "NESTLEIND", "TATACONSUM", "BRITANNIA"],
    "Metals & Mining": ["TATASTEEL", "JSWSTEEL", "HINDALCO", "COALINDIA"],
    "Infrastructure": ["LT", "ADANIENT", "ADANIPORTS", "ULTRACEMCO", "GRASIM"],
    "Power & Energy": ["NTPC", "POWERGRID"],
    "Consumer": ["TITAN", "TRENT", "ASIANPAINT", "ETERNAL"],
    "Defence": ["BEL"],
    "Telecom": ["BHARTIARTL"],
}

# Popular indices
INDICES = {
    "NIFTY50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
}


def get_nifty50() -> list[str]:
    """Return NIFTY 50 stock symbols."""
    return NIFTY50.copy()


def get_sector(sector: str) -> list[str]:
    """Return stocks for a given sector."""
    return NIFTY50_SECTORS.get(sector, [])


def get_all_sectors() -> list[str]:
    """Return list of available sectors."""
    return list(NIFTY50_SECTORS.keys())
