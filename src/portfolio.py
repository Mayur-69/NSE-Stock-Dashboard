"""
portfolio.py
============
Holdings model, P&L computation, and JSON persistence for the Portfolio
Tracker page.

The portfolio is just a list of {ticker, shares, avg_price} records. The
dashboard enriches each row with the live price, weight, and P&L on every
render. State is held in `st.session_state` and serialised to a JSON file
the user uploads / downloads from the sidebar.
"""
from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .data_loader import get_ticker_mapping
from .metrics import daily_returns, annualized_vol, sharpe_ratio, max_drawdown, cagr

REQUIRED_FIELDS = {"ticker", "shares", "avg_price"}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class Holding:
    ticker: str
    shares: float
    avg_price: float
    sector: Optional[str] = None
    buy_date: Optional[str] = None  # ISO date string
    note: str = ""

    @classmethod
    def from_dict(cls, d: Dict) -> "Holding":
        missing = REQUIRED_FIELDS - d.keys()
        if missing:
            raise ValueError(f"Holding missing fields: {missing}")
        return cls(
            ticker=str(d["ticker"]).upper().strip(),
            shares=float(d["shares"]),
            avg_price=float(d["avg_price"]),
            sector=d.get("sector"),
            buy_date=d.get("buy_date"),
            note=d.get("note", ""),
        )


@dataclass
class Portfolio:
    name: str = "My Portfolio"
    base_currency: str = "INR"
    holdings: List[Holding] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "base_currency": self.base_currency,
            "created_at": self.created_at,
            "updated_at": datetime.utcnow().isoformat(),
            "holdings": [
                {k: v for k, v in asdict(h).items() if v is not None or k == "note"}
                for h in self.holdings
            ],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_json(cls, raw: str) -> "Portfolio":
        data = json.loads(raw)
        if "holdings" not in data:
            raise ValueError("Portfolio JSON must contain 'holdings' key.")
        holdings = [Holding.from_dict(h) for h in data["holdings"]]
        return cls(
            name=data.get("name", "My Portfolio"),
            base_currency=data.get("base_currency", "INR"),
            holdings=holdings,
            created_at=data.get("created_at", datetime.utcnow().isoformat()),
            updated_at=data.get("updated_at", datetime.utcnow().isoformat()),
        )

    # ------------------------------------------------------------------
    # Mutators
    # ------------------------------------------------------------------
    def add_holding(self, holding: Holding) -> None:
        # Replace if ticker already exists
        self.holdings = [h for h in self.holdings if h.ticker != holding.ticker]
        self.holdings.append(holding)
        self.updated_at = datetime.utcnow().isoformat()

    def remove_holding(self, ticker: str) -> None:
        self.holdings = [h for h in self.holdings if h.ticker != ticker]
        self.updated_at = datetime.utcnow().isoformat()

    def update_holding(self, holding: Holding) -> None:
        self.add_holding(holding)

    def clear(self) -> None:
        self.holdings = []
        self.updated_at = datetime.utcnow().isoformat()


# ---------------------------------------------------------------------------
# Pricing & P&L
# ---------------------------------------------------------------------------
def enrich_holdings(
    portfolio: Portfolio,
    prices: pd.DataFrame,
    sector_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Build a tidy DataFrame with live valuation columns.

    Required inputs: latest adjusted close per ticker + previous close for
    day-change. Tickers not present in `prices` are surfaced with NaNs.
    """
    if sector_map is None:
        sector_map = get_ticker_mapping()
    rows: List[Dict] = []
    for h in portfolio.holdings:
        if h.ticker in prices.columns:
            series = prices[h.ticker].dropna()
            if series.empty:
                last_price = np.nan
                prev_price = np.nan
            else:
                last_price = float(series.iloc[-1])
                prev_price = float(series.iloc[-2]) if len(series) > 1 else last_price
        else:
            last_price = np.nan
            prev_price = np.nan
        cost = h.shares * h.avg_price
        market_value = h.shares * last_price if not np.isnan(last_price) else np.nan
        unrealized_pnl = (
            (last_price - h.avg_price) * h.shares
            if not np.isnan(last_price)
            else np.nan
        )
        unrealized_pct = (
            (last_price / h.avg_price - 1.0) if h.avg_price and not np.isnan(last_price) else np.nan
        )
        day_pnl = (
            (last_price - prev_price) * h.shares
            if not np.isnan(last_price) and not np.isnan(prev_price)
            else 0.0
        )
        day_pct = (
            (last_price / prev_price - 1.0)
            if prev_price and not np.isnan(last_price) and not np.isnan(prev_price)
            else 0.0
        )
        rows.append(
            {
                "ticker": h.ticker,
                "sector": h.sector or sector_map.get(h.ticker, "Unknown"),
                "shares": h.shares,
                "avg_price": h.avg_price,
                "cost": cost,
                "last_price": last_price,
                "market_value": market_value,
                "unrealized_pnl": unrealized_pnl,
                "unrealized_pct": unrealized_pct,
                "day_pnl": day_pnl,
                "day_pct": day_pct,
                "buy_date": h.buy_date,
                "note": h.note,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    total_value = df["market_value"].sum(skipna=True)
    if total_value and not np.isnan(total_value):
        df["weight"] = df["market_value"] / total_value
    else:
        df["weight"] = np.nan
    return df


def portfolio_returns(
    prices: pd.DataFrame,
    enriched: pd.DataFrame,
) -> pd.Series:
    """Compute a daily return series for the portfolio.

    Uses *current* weights to back-weight historical returns, which is the
    standard simplification for a long-only equity portfolio without
    cash-flow history. Good enough for demo purposes.
    """
    if prices.empty or enriched.empty:
        return pd.Series(dtype=float)
    weights = enriched.set_index("ticker")["weight"]
    weights = weights.dropna()
    if weights.empty:
        return pd.Series(dtype=float)
    tickers = [t for t in weights.index if t in prices.columns]
    if not tickers:
        return pd.Series(dtype=float)
    rets = daily_returns(prices[tickers])
    w = weights.reindex(tickers).fillna(0.0)
    w = w / w.sum() if w.sum() else w
    return (rets * w).sum(axis=1)


def portfolio_metrics(
    portfolio_returns: pd.Series, risk_free: float = 0.07
) -> Dict[str, float]:
    """Top-level portfolio metrics: CAGR, vol, Sharpe, max DD."""
    if portfolio_returns.dropna().empty:
        return {
            "cagr": float("nan"),
            "vol": float("nan"),
            "sharpe": float("nan"),
            "max_dd": float("nan"),
        }
    nav = 100 * (1 + portfolio_returns.dropna()).cumprod()
    return {
        "cagr": cagr(nav),
        "vol": annualized_vol(portfolio_returns),
        "sharpe": sharpe_ratio(portfolio_returns, risk_free=risk_free),
        "max_dd": max_drawdown(nav),
    }


def sector_exposure(enriched: pd.DataFrame) -> pd.DataFrame:
    """Return sector-level weights and counts."""
    if enriched.empty or "sector" not in enriched.columns:
        return pd.DataFrame()
    grp = enriched.groupby("sector", dropna=False).agg(
        weight=("weight", "sum"),
        market_value=("market_value", "sum"),
        tickers=("ticker", "count"),
    )
    return grp.sort_values("weight", ascending=False)


# ---------------------------------------------------------------------------
# Sample portfolio
# ---------------------------------------------------------------------------
def sample_portfolio() -> Portfolio:
    """A sensible default NSE-heavy portfolio for first-time users."""
    samples = [
        ("HDFCBANK.NS", 25, 1620.0),
        ("INFY.NS", 40, 1450.0),
        ("RELIANCE.NS", 15, 2480.0),
        ("TCS.NS", 10, 3900.0),
        ("ITC.NS", 200, 410.0),
        ("SUNPHARMA.NS", 30, 1620.0),
        ("MARUTI.NS", 4, 9800.0),
        ("TATASTEEL.NS", 100, 130.0),
        ("LT.NS", 12, 3450.0),
        ("HINDUNILVR.NS", 8, 2380.0),
    ]
    p = Portfolio(name="Sample NSE Portfolio")
    for t, s, p_ in samples:
        p.add_holding(
            Holding(ticker=t, shares=s, avg_price=p_, buy_date="2024-01-15")
        )
    return p
