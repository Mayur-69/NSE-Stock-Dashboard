"""
Page 5 — Risk Analytics
=======================
Sharpe-based ranking, efficient frontier, and historical VaR/CVaR.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.charts import efficient_frontier  # noqa: E402
from src.metrics import (  # noqa: E402
    cvar_historical,
    daily_returns,
    summary_table,
    var_historical,
)
from src.portfolio import enrich_holdings, portfolio_returns  # noqa: E402

st.set_page_config(page_title="Risk Analytics · NSE Dashboard", page_icon="🛡️", layout="wide")
st.title("🛡️ Risk Analytics")
st.caption("Sharpe ranking, efficient frontier, and Value-at-Risk across the universe.")

prices: pd.DataFrame = st.session_state.get("prices", pd.DataFrame())
benchmark: pd.Series = st.session_state.get("benchmark", pd.Series(dtype=float))
sector_map: dict = st.session_state.get("sector_map", {})
risk_free: float = st.session_state.get("risk_free", 0.07)
ticker_to_name: dict = st.session_state.get("ticker_to_name", {})

if prices.empty:
    st.warning("No data loaded yet — visit the home page first.")
    st.stop()

# ---------------------------------------------------------------------------
# Build per-stock summary
# ---------------------------------------------------------------------------
with st.spinner("Computing per-stock metrics…"):
    summary = summary_table(prices, risk_free=risk_free)
    if not summary.empty:
        # summary.index is the yfinance ticker. Add a friendly-name column and
        # a sector column, then set the friendly name as the index so leaderboard
        # rows show "RELIANCE" instead of "RELIANCE.NS".
        summary = summary.reset_index()
        summary["sector"] = summary["ticker"].map(lambda t: sector_map.get(t, "Unknown"))
        summary["name"] = summary["ticker"].map(lambda t: ticker_to_name.get(t, t))
        summary = summary.set_index("name")

# ---------------------------------------------------------------------------
# Sharpe ranking
# ---------------------------------------------------------------------------
st.subheader("🏅 Sharpe Ratio Leaderboard")
top_n = st.slider("Top N", 5, 30, 15)
rank_cols = ["cagr", "vol", "sharpe", "sortino", "max_dd", "calmar", "var95", "cvar95"]
rank = summary[rank_cols].sort_values("sharpe", ascending=False).head(top_n)
display_rank = rank.copy()
for col in ["cagr", "vol", "max_dd", "var95", "cvar95"]:
    display_rank[col] = display_rank[col].map(lambda v: f"{v:.2%}" if pd.notna(v) else "—")
for col in ["sharpe", "sortino", "calmar"]:
    display_rank[col] = display_rank[col].map(lambda v: f"{v:.2f}" if pd.notna(v) else "—")
display_rank = display_rank.rename(
    columns={
        "cagr": "CAGR",
        "vol": "Vol",
        "sharpe": "Sharpe",
        "sortino": "Sortino",
        "max_dd": "Max DD",
        "calmar": "Calmar",
        "var95": "VaR(95%)",
        "cvar95": "CVaR(95%)",
    }
)
st.dataframe(display_rank, use_container_width=True)

# ---------------------------------------------------------------------------
# Efficient frontier
# ---------------------------------------------------------------------------
st.subheader("🌌 Efficient Frontier (single assets)")
st.caption("Each bubble is a single stock. Bubble size scales with |Sharpe|; gold star marks the best Sharpe.")
# `summary` has "name" as index and a "ticker" column. The efficient_frontier
# factory expects a single label column called "ticker", so promote the index
# and drop the original "ticker" column to avoid duplicates.
frontier_df = (
    summary.reset_index()
    .drop(columns=["ticker"], errors="ignore")
    .rename(columns={"name": "ticker"})
)
st.plotly_chart(
    efficient_frontier(frontier_df, title="Risk vs Return — universe"),
    use_container_width=True,
)

# ---------------------------------------------------------------------------
# VaR / CVaR detail
# ---------------------------------------------------------------------------
st.subheader("📉 Value-at-Risk (Historical)")
col_a, col_b = st.columns(2)
with col_a:
    alpha = st.slider("Confidence level", min_value=0.90, max_value=0.99, value=0.95, step=0.01)
with col_b:
    show_sectors = st.multiselect(
        "Filter by sector",
        options=sorted(summary["sector"].unique()),
        default=sorted(summary["sector"].unique()),
    )
filtered = summary[summary["sector"].isin(show_sectors)].copy()
# `summary` index is the friendly name; the "ticker" column holds the yfinance symbol
# that matches the columns of `prices`. Map VaR/CVaR per ticker, not per friendly name.
filtered["var"] = filtered["ticker"].map(
    lambda t: var_historical(daily_returns(prices[t].to_frame())[t], alpha=1 - alpha)
)
filtered["cvar"] = filtered["ticker"].map(
    lambda t: cvar_historical(daily_returns(prices[t].to_frame())[t], alpha=1 - alpha)
)
filtered = filtered.sort_values("var", ascending=False).head(top_n)
fig_var = go.Figure()
fig_var.add_trace(
    go.Bar(
        x=filtered.index,
        y=filtered["var"] * 100,
        name="VaR",
        marker_color="#EF553B",
        hovertemplate="%{x}<br>VaR: %{y:.2f}%<extra></extra>",
    )
)
fig_var.add_trace(
    go.Bar(
        x=filtered.index,
        y=filtered["cvar"] * 100,
        name="CVaR",
        marker_color="#FFA15A",
        hovertemplate="%{x}<br>CVaR: %{y:.2f}%<extra></extra>",
    )
)
fig_var.update_layout(
    barmode="group",
    title=f"Worst {int((1 - alpha) * 100)}% daily loss — top {top_n} most exposed stocks",
    template="plotly_white",
    height=420,
    yaxis=dict(title="Loss (%)", ticksuffix="%"),
    xaxis=dict(tickangle=-45),
)
st.plotly_chart(fig_var, use_container_width=True)

# ---------------------------------------------------------------------------
# Portfolio risk (if a portfolio is loaded)
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("🧮 Portfolio Risk (if loaded)")
portfolio = st.session_state.get("portfolio")
if portfolio is None or not portfolio.holdings:
    st.info("Load a portfolio on the **Portfolio Tracker** page to see your personalised risk numbers.")
else:
    enriched = enrich_holdings(portfolio, prices, sector_map=sector_map)
    valid = enriched.dropna(subset=["weight"])
    if valid.empty:
        st.info("No holdings have live prices — cannot compute portfolio risk.")
    else:
        port_ret = portfolio_returns(prices, enriched)
        var_p = var_historical(port_ret, alpha=0.05)
        cvar_p = cvar_historical(port_ret, alpha=0.05)
        vol_p = float(port_ret.std(ddof=1) * np.sqrt(252))
        bench_ret = daily_returns(benchmark.to_frame())[benchmark.name] if not benchmark.empty else pd.Series(dtype=float)
        beta_p = float(np.nan)
        if not bench_ret.dropna().empty:
            aligned = pd.concat([port_ret, bench_ret], axis=1).dropna()
            aligned.columns = ["p", "b"]
            if aligned["b"].var() > 0:
                beta_p = float(aligned["p"].cov(aligned["b"]) / aligned["b"].var())

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Annualised vol", f"{vol_p:.2%}" if pd.notna(vol_p) else "—")
        r2.metric("VaR (95%)", f"{var_p:.2%}" if pd.notna(var_p) else "—")
        r3.metric("CVaR (95%)", f"{cvar_p:.2%}" if pd.notna(cvar_p) else "—")
        r4.metric("Beta vs NIFTY 50", f"{beta_p:.2f}" if pd.notna(beta_p) else "—")
