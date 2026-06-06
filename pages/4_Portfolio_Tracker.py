"""
Page 4 — Portfolio Tracker
==========================
Live portfolio management: holdings CRUD, P&L, sector exposure,
performance vs NIFTY 50, drawdown overlay.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.charts import (  # noqa: E402
    drawdown_underwater,
    pie_allocation,
    portfolio_vs_benchmark,
)
from src.metrics import daily_returns  # noqa: E402
from src.portfolio import (  # noqa: E402
    Holding,
    Portfolio,
    enrich_holdings,
    portfolio_metrics,
    portfolio_returns,
    sample_portfolio,
    sector_exposure,
)

st.set_page_config(page_title="Portfolio Tracker · NSE Dashboard", page_icon="💼", layout="wide")
st.title("💼 Portfolio Tracker")
st.caption("Live P&L, allocation, and performance benchmarked against the NIFTY 50.")

prices: pd.DataFrame = st.session_state.get("prices", pd.DataFrame())
benchmark: pd.Series = st.session_state.get("benchmark", pd.Series(dtype=float))
sector_map: dict = st.session_state.get("sector_map", {})
risk_free: float = st.session_state.get("risk_free", 0.07)
ticker_to_name: dict = st.session_state.get("ticker_to_name", {})

if prices.empty:
    st.warning("No data loaded yet — visit the home page first.")
    st.stop()

if "portfolio" not in st.session_state:
    st.session_state.portfolio = Portfolio(name="My Portfolio")
portfolio: Portfolio = st.session_state.portfolio

# ---------------------------------------------------------------------------
# Sidebar-style controls (rendered as a row in the page)
# ---------------------------------------------------------------------------
top = st.columns([2, 1, 1, 1])
with top[0]:
    portfolio.name = st.text_input("Portfolio name", value=portfolio.name, label_visibility="collapsed")
with top[1]:
    if st.button("📋 Load sample", use_container_width=True):
        st.session_state.portfolio = sample_portfolio()
        st.rerun()
with top[2]:
    if st.button("🧹 Clear all", use_container_width=True):
        st.session_state.portfolio.clear()
        st.rerun()
with top[3]:
    st.download_button(
        "⬇️ Export JSON",
        data=portfolio.to_json(),
        file_name=f"portfolio_{datetime.now():%Y%m%d_%H%M}.json",
        mime="application/json",
        use_container_width=True,
    )

st.markdown("---")

# ---------------------------------------------------------------------------
# Add / Edit form
# ---------------------------------------------------------------------------
with st.expander("➕ Add or update a holding", expanded=False):
    add_cols = st.columns([2, 1, 1, 1, 1, 3])
    default_ticker = portfolio.holdings[0].ticker if portfolio.holdings else "RELIANCE.NS"
    ticker_in = add_cols[0].text_input("Ticker", value=default_ticker, placeholder="e.g. RELIANCE.NS")
    shares_in = add_cols[1].number_input("Shares", min_value=0.0, value=10.0, step=1.0)
    avg_in = add_cols[2].number_input("Avg buy price (₹)", min_value=0.0, value=1000.0, step=1.0)
    buy_date_in = add_cols[3].date_input("Buy date", value=datetime(2024, 1, 15))
    note_in = add_cols[4].text_input("Note (optional)", value="")
    submitted = add_cols[5].form_submit_button("💾 Save holding") if False else None
    save = st.button("💾 Save holding", use_container_width=False)
    if save:
        try:
            t = ticker_in.strip().upper()
            if not t.endswith(".NS"):
                t += ".NS"
            holding = Holding(
                ticker=t,
                shares=float(shares_in),
                avg_price=float(avg_in),
                sector=sector_map.get(t),
                buy_date=buy_date_in.isoformat() if hasattr(buy_date_in, "isoformat") else str(buy_date_in),
                note=note_in,
            )
            portfolio.add_holding(holding)
            st.success(f"Saved {t} — {shares_in} @ ₹{avg_in:,.2f}")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save: {exc}")

# ---------------------------------------------------------------------------
# Holdings table
# ---------------------------------------------------------------------------
enriched = enrich_holdings(portfolio, prices, sector_map=sector_map)
if enriched.empty:
    st.info("Your portfolio is empty. Use **Load sample** or add a holding above to begin.")
    st.stop()

# KPIs
total_cost = float(enriched["cost"].sum())
total_value = float(enriched["market_value"].sum(skipna=True))
unrealized = total_value - total_cost
unrealized_pct = (unrealized / total_cost) if total_cost else 0.0
day_pnl = float(enriched["day_pnl"].sum())

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Holdings", f"{len(enriched)}")
k2.metric("Market value", f"₹{total_value:,.0f}")
k3.metric("Cost basis", f"₹{total_cost:,.0f}")
k4.metric("Unrealized P&L", f"₹{unrealized:,.0f}", f"{unrealized_pct:+.2%}")
k5.metric("Today", f"₹{day_pnl:,.0f}")

st.markdown("---")

# ---------------------------------------------------------------------------
# Holdings table
# ---------------------------------------------------------------------------
st.subheader("📋 Holdings")
display = enriched.copy()
display["ticker"] = display["ticker"].map(lambda t: ticker_to_name.get(t, t))
for col in ["avg_price", "last_price", "cost", "market_value", "unrealized_pnl", "day_pnl"]:
    display[col] = display[col].map(lambda v: f"₹{v:,.2f}" if pd.notna(v) else "—")
for col in ["unrealized_pct", "day_pct", "weight"]:
    display[col] = display[col].map(lambda v: f"{v:.2%}" if pd.notna(v) else "—")
display = display.rename(
    columns={
        "ticker": "Ticker",
        "sector": "Sector",
        "shares": "Shares",
        "avg_price": "Avg Price",
        "last_price": "Last Price",
        "cost": "Cost",
        "market_value": "Market Value",
        "unrealized_pnl": "Unrealized P&L",
        "unrealized_pct": "Return %",
        "day_pnl": "Day P&L",
        "day_pct": "Day %",
        "weight": "Weight",
        "buy_date": "Buy Date",
        "note": "Note",
    }
)
st.dataframe(
    display[
        [
            "Ticker",
            "Sector",
            "Shares",
            "Avg Price",
            "Last Price",
            "Market Value",
            "Weight",
            "Unrealized P&L",
            "Return %",
            "Day P&L",
            "Buy Date",
            "Note",
        ]
    ],
    use_container_width=True,
    hide_index=True,
)

with st.expander("🗑️ Remove a holding"):
    rm_cols = st.columns([3, 1])
    rm_ticker = rm_cols[0].selectbox(
        "Ticker to remove",
        options=portfolio.holdings,
        format_func=lambda h: f"{h.ticker}  ·  {h.shares:.0f} shares",
    )
    if rm_cols[1].button("Remove", use_container_width=True):
        if rm_ticker is not None:
            portfolio.remove_holding(rm_ticker.ticker)
            st.success(f"Removed {rm_ticker.ticker}")
            st.rerun()

# ---------------------------------------------------------------------------
# Allocation
# ---------------------------------------------------------------------------
left, right = st.columns(2)
with left:
    st.plotly_chart(
        pie_allocation(enriched, title="Allocation by Stock"),
        use_container_width=True,
    )
with right:
    sec = sector_exposure(enriched).reset_index()
    if not sec.empty:
        st.plotly_chart(
            pie_allocation(
                sec,
                values_col="market_value",
                names_col="sector",
                title="Allocation by Sector",
            ),
            use_container_width=True,
        )
    else:
        st.info("No sector breakdown available.")

# ---------------------------------------------------------------------------
# Performance vs benchmark
# ---------------------------------------------------------------------------
port_ret = portfolio_returns(prices, enriched)
bench_ret = daily_returns(benchmark.to_frame())[benchmark.name] if not benchmark.empty else pd.Series(dtype=float)
metrics = portfolio_metrics(port_ret, risk_free=risk_free)

pm1, pm2, pm3, pm4 = st.columns(4)
pm1.metric("Portfolio CAGR", f"{metrics['cagr']:.2%}" if pd.notna(metrics['cagr']) else "—")
pm2.metric("Portfolio Vol", f"{metrics['vol']:.2%}" if pd.notna(metrics['vol']) else "—")
pm3.metric("Portfolio Sharpe", f"{metrics['sharpe']:.2f}" if pd.notna(metrics['sharpe']) else "—")
pm4.metric("Portfolio Max DD", f"{metrics['max_dd']:.2%}" if pd.notna(metrics['max_dd']) else "—")

st.plotly_chart(
    portfolio_vs_benchmark(port_ret, bench_ret, title="Portfolio vs NIFTY 50 (rebased to 100)"),
    use_container_width=True,
)

# Drawdown comparison
with st.expander("🌊 Drawdowns — Portfolio vs NIFTY 50", expanded=False):
    if not port_ret.dropna().empty:
        port_nav = 100 * (1 + port_ret.dropna()).cumprod()
        bench_nav = 100 * (1 + bench_ret.reindex(port_nav.index).fillna(0)).cumprod()
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(drawdown_underwater(port_nav, title="Portfolio Drawdown"), use_container_width=True)
        with c2:
            st.plotly_chart(drawdown_underwater(bench_nav, title="NIFTY 50 Drawdown"), use_container_width=True)
