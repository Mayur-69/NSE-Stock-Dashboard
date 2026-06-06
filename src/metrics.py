"""
metrics.py
==========
Pure-Pandas financial metrics used throughout the dashboard.

All functions operate on a wide DataFrame of adjusted close prices
(index = dates, columns = tickers) and return a long-form DataFrame
or scalar metric per ticker. No external state, easy to unit test.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------
def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily percentage returns, dropping the first row."""
    if prices.empty or len(prices) < 2:
        return pd.DataFrame(index=prices.index, columns=prices.columns, dtype=float)
    return prices.pct_change().dropna(how="all")


def cumulative_return(prices: pd.Series) -> float:
    """Total cumulative return over the series."""
    if prices.dropna().empty:
        return float("nan")
    return float(prices.dropna().iloc[-1] / prices.dropna().iloc[0] - 1.0)


def cagr(prices: pd.Series) -> float:
    """Compound annual growth rate (geometric)."""
    s = prices.dropna()
    if s.empty or len(s) < 2:
        return float("nan")
    years = (s.index[-1] - s.index[0]).days / 365.25
    if years <= 0:
        return float("nan")
    total = s.iloc[-1] / s.iloc[0]
    if total <= 0:
        return float("nan")
    return float(total ** (1 / years) - 1)


# ---------------------------------------------------------------------------
# Risk
# ---------------------------------------------------------------------------
def annualized_vol(returns: pd.Series) -> float:
    """Annualized standard deviation of daily returns."""
    r = returns.dropna()
    if r.empty:
        return float("nan")
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))


def downside_deviation(returns: pd.Series, floor: float = 0.0) -> float:
    """Annualized downside deviation (only negative excess returns)."""
    r = returns.dropna()
    if r.empty:
        return float("nan")
    excess = r - floor / TRADING_DAYS
    downside = excess[excess < 0]
    if downside.empty:
        return 0.0
    return float(np.sqrt((downside ** 2).mean()) * np.sqrt(TRADING_DAYS))


def max_drawdown(prices: pd.Series) -> float:
    """Maximum peak-to-trough drawdown, returned as a negative fraction."""
    s = prices.dropna()
    if s.empty:
        return float("nan")
    running_max = s.cummax()
    drawdown = s / running_max - 1.0
    return float(drawdown.min())


# ---------------------------------------------------------------------------
# Risk-adjusted performance
# ---------------------------------------------------------------------------
def sharpe_ratio(returns: pd.Series, risk_free: float = 0.07) -> float:
    """Annualized Sharpe ratio. `risk_free` is in decimal p.a. (e.g. 0.07)."""
    r = returns.dropna()
    if r.empty:
        return float("nan")
    daily_rf = risk_free / TRADING_DAYS
    excess = r - daily_rf
    std = excess.std(ddof=1)
    if std == 0 or np.isnan(std):
        return float("nan")
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))


def sortino_ratio(returns: pd.Series, risk_free: float = 0.07) -> float:
    """Annualized Sortino ratio using downside deviation."""
    r = returns.dropna()
    if r.empty:
        return float("nan")
    daily_rf = risk_free / TRADING_DAYS
    excess = r - daily_rf
    dd = downside_deviation(r, floor=risk_free)
    if dd == 0 or np.isnan(dd):
        return float("nan")
    return float(excess.mean() * TRADING_DAYS / dd)


def calmar_ratio(prices: pd.Series) -> float:
    """Calmar = CAGR / |max drawdown|."""
    c = cagr(prices)
    mdd = abs(max_drawdown(prices))
    if mdd == 0 or np.isnan(c) or np.isnan(mdd):
        return float("nan")
    return float(c / mdd)


def var_historical(returns: pd.Series, alpha: float = 0.05) -> float:
    """Historical Value-at-Risk (loss) at the given confidence level.

    Returns a *positive* number representing the loss (e.g. 0.03 = 3% loss).
    """
    r = returns.dropna()
    if r.empty:
        return float("nan")
    return float(-np.quantile(r, alpha))


def cvar_historical(returns: pd.Series, alpha: float = 0.05) -> float:
    """Expected Shortfall (CVaR) - the mean of returns worse than VaR.

    Returned as a *positive* loss number.
    """
    r = returns.dropna()
    if r.empty:
        return float("nan")
    threshold = np.quantile(r, alpha)
    tail = r[r <= threshold]
    if tail.empty:
        return var_historical(r, alpha)
    return float(-tail.mean())


# ---------------------------------------------------------------------------
# Aggregated metric table
# ---------------------------------------------------------------------------
def summary_table(
    prices: pd.DataFrame,
    risk_free: float = 0.07,
    tickers: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Compute a tidy metrics frame for every column in `prices`.

    Returns a DataFrame with columns:
        ticker, cagr, vol, sharpe, sortino, max_dd, calmar, var95, cvar95,
        cum_return, n_obs, last_price
    """
    if prices.empty:
        return pd.DataFrame()
    cols = list(tickers) if tickers is not None else list(prices.columns)
    cols = [c for c in cols if c in prices.columns]
    rows: List[Dict] = []
    rets = daily_returns(prices)
    for t in cols:
        p = prices[t].dropna()
        r = rets[t] if t in rets.columns else pd.Series(dtype=float)
        rows.append(
            {
                "ticker": t,
                "last_price": float(p.iloc[-1]) if not p.empty else float("nan"),
                "cum_return": cumulative_return(p),
                "cagr": cagr(p),
                "vol": annualized_vol(r),
                "sharpe": sharpe_ratio(r, risk_free=risk_free),
                "sortino": sortino_ratio(r, risk_free=risk_free),
                "max_dd": max_drawdown(p),
                "calmar": calmar_ratio(p),
                "var95": var_historical(r, 0.05),
                "cvar95": cvar_historical(r, 0.05),
                "n_obs": int(len(p)),
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


def sector_aggregates(
    prices: pd.DataFrame,
    sector_map: Dict[str, str],
    risk_free: float = 0.07,
    method: str = "equal_weight",
) -> pd.DataFrame:
    """Build an equally-weighted (or other) sector index and summarize.

    Parameters
    ----------
    prices : wide price DataFrame (ticker columns).
    sector_map : {ticker: sector} mapping.
    risk_free : annual risk-free rate.
    method : 'equal_weight' (default) or 'price_weight'.
    """
    if prices.empty or not sector_map:
        return pd.DataFrame()
    rets = daily_returns(prices)
    records: List[pd.DataFrame] = []
    for sector, members in (
        pd.Series(sector_map).groupby(pd.Series(sector_map)).groups.items()
    ):
        # `members` is a set of tickers in this sector that exist in prices
        sector_tickers = [t for t in members if t in prices.columns]
        if not sector_tickers:
            continue
        sub_prices = prices[sector_tickers]
        if method == "price_weight":
            # Weight by latest price (proxy for market cap when cap is unavailable)
            w = sub_prices.iloc[-1].fillna(0)
        else:
            w = pd.Series(1.0, index=sub_prices.columns)
        w = w / w.sum()
        sector_returns = (rets[sector_tickers] * w).sum(axis=1).dropna()
        if sector_returns.empty:
            continue
        # Rebuild a synthetic price series starting at 100
        nav = 100 * (1 + sector_returns).cumprod()
        records.append(
            pd.DataFrame(
                {
                    "sector": sector,
                    "date": nav.index,
                    "index": nav.values,
                    "return": sector_returns.values,
                }
            )
        )
    if not records:
        return pd.DataFrame()
    long = pd.concat(records, ignore_index=True)
    # Build per-sector price series and metrics
    metrics_rows: List[Dict] = []
    for sector, grp in long.groupby("sector"):
        price_series = pd.Series(grp["index"].values, index=grp["date"].values, name=sector)
        return_series = pd.Series(grp["return"].values, index=grp["date"].values, name=sector)
        metrics_rows.append(
            {
                "sector": sector,
                "cagr": cagr(price_series),
                "vol": annualized_vol(return_series),
                "sharpe": sharpe_ratio(return_series, risk_free=risk_free),
                "sortino": sortino_ratio(return_series, risk_free=risk_free),
                "max_dd": max_drawdown(price_series),
                "calmar": calmar_ratio(price_series),
                "cum_return": cumulative_return(price_series),
                "n_stocks": int(grp.shape[0] and len(price_series) > 0),
            }
        )
    return pd.DataFrame(metrics_rows).set_index("sector")


def rolling_volatility(returns: pd.Series, window: int = 30) -> pd.Series:
    """Rolling annualized volatility."""
    r = returns.dropna()
    if r.empty:
        return pd.Series(dtype=float)
    return r.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS)


def rolling_sharpe(
    returns: pd.Series,
    window: int = 60,
    risk_free: float = 0.07,
) -> pd.Series:
    """Rolling annualized Sharpe ratio."""
    r = returns.dropna()
    if r.empty:
        return pd.Series(dtype=float)
    daily_rf = risk_free / TRADING_DAYS
    excess = r - daily_rf
    return excess.rolling(window).mean() / excess.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS)
