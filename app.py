"""
app.py
======
Landing page and global sidebar for the Stock Market Sector Analysis &
Portfolio Dashboard.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

# Make `src` importable when launched via `streamlit run app.py` from the project root
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import (  # noqa: E402
    EXCHANGE_SUFFIX,
    PERIOD_MAP,
    fetch_benchmark,
    load_universe,
    slice_by_period,
    validate_prices,
)
from src.portfolio import Portfolio  # noqa: E402

# ---------------------------------------------------------------------------
# Page config & global CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NSE Sector Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    .sector-pill {
        display: inline-block; padding: 0.15rem 0.6rem; margin-right: 0.35rem;
        border-radius: 999px; background: #eef2f7; color: #1f2937; font-size: 0.78rem;
        border: 1px solid #d1d5db;
    }
    .footer-note { color: #6b7280; font-size: 0.78rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached fetch helpers
# ---------------------------------------------------------------------------
@st.cache_data(ttl=60 * 60, show_spinner=False)
def _cached_prices(period: str):
    from src.data_loader import fetch_price_data

    result = fetch_price_data(period=period)
    return result


@st.cache_data(ttl=60 * 60, show_spinner=False)
def _cached_benchmark(period: str) -> pd.Series:
    return fetch_benchmark(period=period)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar() -> dict:
    universe = load_universe()

    st.sidebar.markdown("## ⚙️ Global Settings")
    period_label = st.sidebar.select_slider(
        "Lookback period",
        options=list(PERIOD_MAP.keys()),
        value="5Y",
        help="How much history to load from yfinance.",
    )
    risk_free = st.sidebar.number_input(
        "Risk-free rate (annual, %)",
        min_value=0.0,
        max_value=20.0,
        value=7.0,
        step=0.25,
        help="Used for Sharpe / Sortino. India 10Y G-Sec is typically 6-8%.",
    ) / 100.0
    refresh = st.sidebar.button("🔄 Refresh data", use_container_width=True)
    if refresh:
        st.cache_data.clear()
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.markdown("## 📦 Portfolio")
    if "portfolio" not in st.session_state:
        st.session_state.portfolio = Portfolio(name="My Portfolio")

    uploaded = st.sidebar.file_uploader(
        "Upload holdings JSON",
        type=["json"],
        help="Schema: { holdings: [{ ticker, shares, avg_price, sector?, buy_date?, note? }] }",
    )
    if uploaded is not None:
        try:
            st.session_state.portfolio = Portfolio.from_json(uploaded.read().decode("utf-8"))
            st.sidebar.success(f"Loaded {len(st.session_state.portfolio.holdings)} holdings.")
        except Exception as exc:  # pragma: no cover
            st.sidebar.error(f"Invalid portfolio JSON: {exc}")

    if st.session_state.portfolio.holdings:
        st.sidebar.download_button(
            "⬇️ Download holdings JSON",
            data=st.session_state.portfolio.to_json(),
            file_name=f"portfolio_{datetime.now():%Y%m%d}.json",
            mime="application/json",
            use_container_width=True,
        )

    st.sidebar.markdown("---")
    with st.sidebar.expander("ℹ️ Universe", expanded=False):
        st.markdown(
            f"**Sectors:** {universe.sector_count()}  \n"
            f"**Stocks:** {universe.stock_count()}  \n"
            f"**Exchange:** NSE (`{EXCHANGE_SUFFIX}`)  \n"
            f"**Benchmark:** NIFTY 50"
        )

    return {
        "period": PERIOD_MAP[period_label],
        "period_label": period_label,
        "risk_free": risk_free,
    }


cfg = render_sidebar()


# ---------------------------------------------------------------------------
# Data fetch with spinner & graceful errors
# ---------------------------------------------------------------------------
@st.cache_data(ttl=60 * 60, show_spinner=False)
def _full_data_bundle(period: str):
    """Fetch prices + benchmark + universe metadata in a single bundle."""
    uni = load_universe()
    res = _cached_prices(period)
    bench = _cached_benchmark(period)
    return uni, res, bench


with st.spinner("Loading live NSE data from yfinance…"):
    try:
        universe, fetch_result, benchmark = _full_data_bundle(cfg["period"])
    except Exception as exc:  # pragma: no cover
        st.error(
            "Failed to load market data. yfinance may be rate-limiting or offline. "
            f"Details: {exc}"
        )
        st.stop()

prices_full = fetch_result.prices
dropped = fetch_result.dropped
data_warnings = fetch_result.warnings
sector_map = universe.ticker_to_sector()
ticker_to_name = {t: t.replace(EXCHANGE_SUFFIX, "") for t in prices_full.columns}

# Re-slice to the chosen period (defensive in case cache returned a wider range)
prices = slice_by_period(prices_full, cfg["period_label"]) if cfg["period_label"] != "Max" else prices_full
benchmark = benchmark.loc[benchmark.index.isin(prices.index)] if not benchmark.empty else benchmark

if dropped:
    with st.expander(f"⚠️ {len(dropped)} ticker(s) excluded from this run", expanded=False):
        for w in data_warnings:
            st.markdown(f"- {w}")

if prices.empty:
    st.error("No price data was returned. Try a different period or refresh.")
    st.stop()

# Stash shared objects in session_state so child pages can grab them
st.session_state["prices"] = prices
st.session_state["benchmark"] = benchmark
st.session_state["sector_map"] = sector_map
st.session_state["risk_free"] = cfg["risk_free"]
st.session_state["period_label"] = cfg["period_label"]
st.session_state["universe"] = universe
st.session_state["ticker_to_name"] = ticker_to_name

# ---------------------------------------------------------------------------
# Landing page
# ---------------------------------------------------------------------------
st.title("📈 NSE Sector Intelligence & Portfolio Dashboard")
st.caption(
    f"Live data via yfinance • {len(prices.columns)} stocks across "
    f"{universe.sector_count()} sectors • {cfg['period_label']} lookback"
)

stats = validate_prices(prices)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Trading days", f"{stats['rows']:,}")
c2.metric("Stocks loaded", f"{stats['cols']}")
c3.metric("Coverage", f"{(1 - stats['missing_pct']) * 100:.1f}%")
c4.metric("As of", stats["last_date"].strftime("%d %b %Y") if stats["last_date"] else "—")

st.markdown("### 🚀 What you can do")
cols = st.columns(5)
pages = [
    ("1️⃣", "Sector Overview", "CAGR, vol, sector index vs NIFTY 50."),
    ("2️⃣", "Stock Deep-Dive", "Candles, rolling vol, drawdowns, monthly heatmap."),
    ("3️⃣", "Correlation Map", "Full correlation matrix with clustering."),
    ("4️⃣", "Portfolio Tracker", "Holdings, P&L, allocation vs benchmark."),
    ("5️⃣", "Risk Analytics", "Efficient frontier, Sharpe ranking, VaR."),
]
for col, (emoji, title, desc) in zip(cols, pages):
    with col:
        st.markdown(f"**{emoji} {title}**")
        st.caption(desc)

st.info(
    "👈 Use the sidebar to change the lookback period, set the risk-free rate, "
    "and load your portfolio JSON. Pick a page from the left to begin."
)

st.markdown("---")
st.markdown(
    "<span class='footer-note'>Data: Yahoo Finance via yfinance. "
    "For research and education only — not investment advice.</span>",
    unsafe_allow_html=True,
)
