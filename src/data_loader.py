"""
data_loader.py
==============
Robust yfinance data layer for the Stock Market Sector Analysis & Portfolio
Dashboard.

Responsibilities
----------------
* Load the canonical NSE sector universe from `data/sector_universe.json`.
* Bulk-download adjusted close prices via `yfinance.download`.
* Fetch the NIFTY 50 benchmark (`^NSEI`) on demand.
* Provide a Streamlit-cached fetcher (1-hour TTL) that survives ticker
  delistings and rate-limit failures by falling back to per-ticker downloads.
* Validate the result, dropping tickers with excessive missing data and
  returning a clean forward-filled wide DataFrame plus a status report.

The module is intentionally framework-aware (uses `streamlit.cache_data`
when available) but stays usable in plain scripts.
"""
from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
UNIVERSE_FILE = DATA_DIR / "sector_universe.json"
EXCHANGE_SUFFIX = ".NS"
BENCHMARK_TICKER = "^NSEI"
BENCHMARK_NAME = "NIFTY 50"

PERIOD_MAP: Dict[str, str] = {
    "1Y": "1y",
    "3Y": "3y",
    "5Y": "5y",
    "Max": "max",
}

# ---------------------------------------------------------------------------
# Universe loading
# ---------------------------------------------------------------------------

@dataclass
class Universe:
    """Strongly-typed view of the sector universe JSON."""
    metadata: Dict
    sectors: Dict[str, Dict]

    def ticker_to_sector(self) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        for sector, payload in self.sectors.items():
            for ticker in payload["tickers"]:
                mapping[f"{ticker}{EXCHANGE_SUFFIX}"] = sector
        return mapping

    def all_tickers(self) -> List[str]:
        out: List[str] = []
        for payload in self.sectors.values():
            out.extend(f"{t}{EXCHANGE_SUFFIX}" for t in payload["tickers"])
        return out

    def sector_count(self) -> int:
        return len(self.sectors)

    def stock_count(self) -> int:
        return sum(len(p["tickers"]) for p in self.sectors.values())


def load_universe(path: Optional[Path] = None) -> Universe:
    """Load and validate the sector universe JSON file."""
    p = path or UNIVERSE_FILE
    if not p.exists():
        raise FileNotFoundError(
            f"Sector universe file not found at {p}. "
            "Ensure data/sector_universe.json exists."
        )
    with p.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if "sectors" not in raw:
        raise ValueError("sector_universe.json must contain a 'sectors' key.")
    return Universe(metadata=raw.get("metadata", {}), sectors=raw["sectors"])


def get_ticker_mapping(universe: Optional[Universe] = None) -> Dict[str, str]:
    """Return {yfinance_ticker: sector_name}."""
    u = universe or load_universe()
    return u.ticker_to_sector()


def get_all_tickers(universe: Optional[Universe] = None) -> List[str]:
    """Return the flat list of yfinance tickers in the universe."""
    u = universe or load_universe()
    return u.all_tickers()

# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

@dataclass
class FetchResult:
    """Container for fetched price data plus validation metadata."""
    prices: pd.DataFrame
    dropped: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    fetch_seconds: float = 0.0
    as_of: Optional[pd.Timestamp] = None


def _extract_close_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance's possibly-multi-level columns to a single Adj Close frame."""
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        # Modern yfinance returns columns like ('Close', 'TCS.NS')
        if "Close" in raw.columns.get_level_values(0):
            df = raw["Close"].copy()
        elif "Adj Close" in raw.columns.get_level_values(0):
            df = raw["Adj Close"].copy()
        else:
            df = raw.copy()
    else:
        # Single ticker, columns are OHLCV
        if "Adj Close" in raw.columns:
            df = raw[["Adj Close"]].copy()
            df.columns = ["__single__"]
        elif "Close" in raw.columns:
            df = raw[["Close"]].copy()
            df.columns = ["__single__"]
        else:
            df = raw.copy()
    # Flatten any remaining tuples
    df.columns = [
        c[-1] if isinstance(c, tuple) else c for c in df.columns
    ]
    return df


def _bulk_download(tickers: List[str], period: str) -> pd.DataFrame:
    """Attempt a single bulk download, then fall back to per-ticker if needed.

    Per-ticker path includes up to 2 retries with exponential backoff to
    survive transient yfinance errors like 'database is locked'.
    """
    if not tickers:
        return pd.DataFrame()
    try:
        raw = yf.download(
            tickers=tickers,
            period=period,
            interval="1d",
            auto_adjust=True,
            group_by="column",
            progress=False,
            threads=True,
        )
        if raw is None or raw.empty:
            raise RuntimeError("Empty bulk response")
        cols = _extract_close_columns(raw)
        if not cols.empty:
            return cols
        # If bulk returned a frame but our extractor couldn't find prices,
        # fall through to per-ticker to avoid dropping the universe.
    except Exception as exc:  # pragma: no cover - network path
        print(f"[data_loader] bulk download failed ({exc!r}); falling back to per-ticker")

    frames: Dict[str, pd.Series] = {}
    for t in tickers:
        series = _fetch_one_with_retry(t, period, retries=2)
        if series is not None:
            frames[t] = series
        time.sleep(0.05)  # be polite
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames.values(), axis=1)


def _fetch_one_with_retry(ticker: str, period: str, retries: int = 2) -> Optional[pd.Series]:
    """Fetch a single ticker with exponential backoff on transient errors."""
    for attempt in range(retries + 1):
        try:
            single = yf.download(
                tickers=ticker,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            cols = _extract_close_columns(single)
            if not cols.empty:
                return cols.iloc[:, 0].rename(ticker)
            # Empty response — try once more before giving up
            if attempt < retries:
                time.sleep(0.4 * (attempt + 1))
                continue
            return None
        except Exception as exc2:  # pragma: no cover
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            print(f"[data_loader]   {ticker}: {exc2!r}")
            return None
    return None


def fetch_price_data(
    tickers: Optional[List[str]] = None,
    period: str = "5y",
    max_missing_pct: float = 0.20,
) -> FetchResult:
    """Fetch adjusted close prices for the universe (or a subset).

    Parameters
    ----------
    tickers : list of str, optional
        Subset of yfinance tickers. If None, uses the full universe.
    period : str
        yfinance period string: '1y', '3y', '5y', 'max'.
    max_missing_pct : float
        Tickers with more than this fraction of missing days are dropped.
    """
    if period not in PERIOD_MAP.values():
        raise ValueError(f"Unsupported period '{period}'. Use one of {list(PERIOD_MAP.values())}.")

    uni = load_universe()
    wanted = tickers or uni.all_tickers()
    t0 = time.perf_counter()
    raw = _bulk_download(wanted, period)
    elapsed = time.perf_counter() - t0

    if raw.empty:
        return FetchResult(prices=pd.DataFrame(), fetch_seconds=elapsed)

    # Ensure we have exactly the columns we asked for, in order
    cols = [c for c in wanted if c in raw.columns]
    raw = raw[cols]

    # Drop fully empty columns, drop columns that exceed missing threshold
    dropped: List[str] = []
    warnings_list: List[str] = []
    keep: List[str] = []
    n_rows = len(raw)
    for c in raw.columns:
        series = raw[c]
        missing_pct = series.isna().sum() / max(n_rows, 1)
        if series.dropna().empty:
            dropped.append(c)
            warnings_list.append(f"{c}: no data returned (delisted or invalid ticker)")
            continue
        if missing_pct > max_missing_pct:
            dropped.append(c)
            warnings_list.append(
                f"{c}: dropped ({missing_pct:.0%} missing days exceeds {max_missing_pct:.0%})"
            )
            continue
        keep.append(c)

    prices = raw[keep].copy() if keep else pd.DataFrame()
    if not prices.empty:
        # Forward-fill small gaps (≤ 5 trading days), then drop remaining leading NaNs
        prices = prices.ffill(limit=5).dropna(how="all")

    return FetchResult(
        prices=prices,
        dropped=dropped,
        warnings=warnings_list,
        fetch_seconds=elapsed,
        as_of=prices.index.max() if not prices.empty else None,
    )


def fetch_benchmark(period: str = "5y") -> pd.Series:
    """Fetch the NIFTY 50 benchmark as a single adjusted-close Series."""
    raw = yf.download(
        tickers=BENCHMARK_TICKER,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    cols = _extract_close_columns(raw)
    if cols.empty:
        return pd.Series(dtype=float, name=BENCHMARK_NAME)
    s = cols.iloc[:, 0].rename(BENCHMARK_NAME)
    s = s.ffill(limit=5).dropna()
    return s


def slice_by_period(prices: pd.DataFrame, period_key: str) -> pd.DataFrame:
    """Slice a price DataFrame to the most recent N years based on a UI key."""
    if period_key == "Max" or prices.empty:
        return prices
    years = int(period_key.replace("Y", ""))
    cutoff = prices.index.max() - pd.DateOffset(years=years)
    return prices.loc[prices.index >= cutoff]


def validate_prices(prices: pd.DataFrame) -> Dict[str, float]:
    """Return basic sanity statistics about the price frame."""
    if prices.empty:
        return {"rows": 0, "cols": 0, "missing_pct": 0.0, "first_date": None, "last_date": None}
    total = prices.size
    missing = int(prices.isna().sum().sum())
    return {
        "rows": int(len(prices)),
        "cols": int(prices.shape[1]),
        "missing_pct": (missing / total) if total else 0.0,
        "first_date": prices.index.min(),
        "last_date": prices.index.max(),
    }


# ---------------------------------------------------------------------------
# Optional Streamlit-aware cache (no-op outside Streamlit)
# ---------------------------------------------------------------------------
def cached_fetch(period: str):
    """Return a cached price DataFrame keyed by period.

    Uses Streamlit's cache_data when running inside a Streamlit app, otherwise
    falls back to a plain function call. This keeps unit tests and CLI usage
    free of Streamlit dependencies.
    """
    try:
        import streamlit as st  # type: ignore
    except Exception:
        st = None

    if st is None:  # pragma: no cover - script context
        return fetch_price_data(period=period).prices

    @st.cache_data(ttl=60 * 60, show_spinner=False)
    def _inner(period: str) -> Tuple[pd.DataFrame, List[str], List[str]]:
        result = fetch_price_data(period=period)
        return result.prices, result.dropped, result.warnings

    prices, dropped, warnings = _inner(period)
    return prices, dropped, warnings
