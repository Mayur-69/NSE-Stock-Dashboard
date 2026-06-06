"""
Page 2 — Stock Deep-Dive
========================
Single-stock analysis: candlestick, rolling volatility, drawdown,
monthly returns heatmap, and a comparison against the NIFTY 50 benchmark.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.charts import (  # noqa: E402
    candlestick,
    drawdown_underwater,
    line_single_price,
    monthly_returns_heatmap,
    rolling_vol,
)
from src.metrics import (  # noqa: E402
    annualized_vol,
    cagr,
    daily_returns,
    max_drawdown,
    rolling_volatility,
    sharpe_ratio,
    sortino_ratio,
)

st.set_page_config(page_title="Stock Deep-Dive · NSE Dashboard", page_icon="🔍", layout="wide")
st.title("🔍 Stock Deep-Dive")
st.caption("OHLC, rolling vol, drawdowns, and monthly seasonality for any NSE stock.")

prices: pd.DataFrame = st.session_state.get("prices", pd.DataFrame())
benchmark: pd.Series = st.session_state.get("benchmark", pd.Series(dtype=float))
sector_map: dict = st.session_state.get("sector_map", {})
risk_free: float = st.session_state.get("risk_free", 0.07)
ticker_to_name: dict = st.session_state.get("ticker_to_name", {})

if prices.empty:
    st.warning("No data loaded yet — visit the home page first.")
    st.stop()

# ---------------------------------------------------------------------------
# Ticker selector
# ---------------------------------------------------------------------------
sorted_tickers = sorted(prices.columns, key=lambda t: (sector_map.get(t, "ZZ"), ticker_to_name.get(t, t)))
labels = [f"{ticker_to_name.get(t, t)}  ·  {sector_map.get(t, 'Unknown')}" for t in sorted_tickers]
label_to_ticker = dict(zip(labels, sorted_tickers))
choice = st.selectbox("Pick a stock", options=labels, index=labels.index(next((l for l in labels if l.startswith("RELIANCE")), labels[0])))
ticker = label_to_ticker[choice]

# Custom-ticker escape hatch
custom = st.text_input("…or type any NSE ticker (with or without .NS)", value="", placeholder="e.g. DMART or DMART.NS")
if custom.strip():
    candidate = custom.strip().upper()
    if not candidate.endswith(".NS"):
        candidate += ".NS"
    if candidate not in prices.columns:
        with st.spinner(f"Fetching {candidate}…"):
            try:
                raw = yf.download(candidate, period="5y", interval="1d", auto_adjust=True, progress=False)
                if raw is not None and not raw.empty:
                    if isinstance(raw.columns, pd.MultiIndex):
                        close = raw["Close"][candidate] if ("Close", candidate) in raw.columns else raw.iloc[:, 0]
                    else:
                        close = raw["Close"] if "Close" in raw.columns else raw.iloc[:, 0]
                    close = close.dropna()
                    if not close.empty:
                        prices[candidate] = close.reindex(prices.index).ffill(limit=5)
                        st.session_state["prices"] = prices
                        ticker = candidate
            except Exception as exc:
                st.error(f"Could not load {candidate}: {exc}")
    else:
        ticker = candidate

sector = sector_map.get(ticker, "Unknown")
series = prices[ticker].dropna()
returns = daily_returns(series.to_frame())[ticker]
last_price = float(series.iloc[-1])
prev_price = float(series.iloc[-2]) if len(series) > 1 else last_price
day_change = (last_price / prev_price - 1.0) if prev_price else 0.0

# ---------------------------------------------------------------------------
# KPI strip
# ---------------------------------------------------------------------------
cagr_v = cagr(series)
vol_v = annualized_vol(returns)
sharpe_v = sharpe_ratio(returns, risk_free=risk_free)
sortino_v = sortino_ratio(returns, risk_free=risk_free)
mdd_v = max_drawdown(series)

cols = st.columns(6)
cols[0].metric("Last price", f"₹{last_price:,.2f}", f"{day_change:+.2%}")
cols[1].metric("CAGR", f"{cagr_v:.2%}" if pd.notna(cagr_v) else "—")
cols[2].metric("Volatility", f"{vol_v:.2%}" if pd.notna(vol_v) else "—")
cols[3].metric("Sharpe", f"{sharpe_v:.2f}" if pd.notna(sharpe_v) else "—")
cols[4].metric("Sortino", f"{sortino_v:.2f}" if pd.notna(sortino_v) else "—")
cols[5].metric("Max drawdown", f"{mdd_v:.2%}" if pd.notna(mdd_v) else "—")

st.markdown(
    f"<span class='sector-pill' style='background:{('#EEF2FF')}; color:#3730A3'>Sector: {sector}</span>"
    f"<span class='sector-pill'>Observations: {len(series):,}</span>"
    f"<span class='sector-pill'>From: {series.index.min().strftime('%d %b %Y')}</span>"
    f"<span class='sector-pill'>To: {series.index.max().strftime('%d %b %Y')}</span>",
    unsafe_allow_html=True,
)

st.markdown("---")

# ---------------------------------------------------------------------------
# Price & drawdown
# ---------------------------------------------------------------------------
left, right = st.columns([3, 2])
with left:
    show_bench = st.toggle("Overlay NIFTY 50", value=True)
    st.plotly_chart(
        line_single_price(
            series.rename(ticker),
            benchmark=benchmark if show_bench else None,
            title=f"{ticker_to_name.get(ticker, ticker)} — Price",
        ),
        use_container_width=True,
    )
with right:
    st.plotly_chart(
        drawdown_underwater(series, title=f"Drawdown (peak-to-trough)"),
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# Rolling vol + monthly heatmap
# ---------------------------------------------------------------------------
left, right = st.columns(2)
with left:
    window = st.slider("Rolling vol window (days)", min_value=10, max_value=120, value=30, step=5)
    rv = rolling_volatility(returns, window=window)
    st.plotly_chart(rolling_vol(rv, title=f"{window}-Day Rolling Annualised Volatility"), use_container_width=True)
with right:
    st.plotly_chart(
        monthly_returns_heatmap(returns, title="Monthly Returns Heatmap"),
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# Candlestick on demand
# ---------------------------------------------------------------------------
with st.expander("📊 Candlestick (last 6 months)", expanded=False):
    try:
        raw = yf.download(
            ticker, period="6mo", interval="1d", auto_adjust=True, progress=False
        )
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0] for c in raw.columns]
        if not raw.empty and {"Open", "High", "Low", "Close"}.issubset(raw.columns):
            st.plotly_chart(candlestick(raw, title=f"{ticker} — 6M OHLC"), use_container_width=True)
        else:
            st.info("OHLC data unavailable for this ticker.")
    except Exception as exc:
        st.info(f"Candlestick fetch failed: {exc}")
