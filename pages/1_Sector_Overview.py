"""
Page 1 — Sector Overview
========================
Top-down view of NSE sectors: CAGR, vol/return scatter, normalised
sector indices vs NIFTY 50, and a sortable metrics table.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.charts import (  # noqa: E402
    SECTOR_COLORS,
    bar_cagr,
    line_sector_indices,
    scatter_risk_return,
)
from src.metrics import (  # noqa: E402
    daily_returns,
    sector_aggregates,
)

st.set_page_config(page_title="Sector Overview · NSE Dashboard", page_icon="📊", layout="wide")
st.title("📊 Sector Overview")
st.caption("Top-down comparison of NSE sectors: returns, risk, and benchmark-relative strength.")

prices: pd.DataFrame = st.session_state.get("prices", pd.DataFrame())
benchmark: pd.Series = st.session_state.get("benchmark", pd.Series(dtype=float))
sector_map: dict = st.session_state.get("sector_map", {})
risk_free: float = st.session_state.get("risk_free", 0.07)
period_label: str = st.session_state.get("period_label", "5Y")

if prices.empty:
    st.warning("No data loaded yet — visit the home page first.")
    st.stop()

method = st.radio(
    "Sector index weighting",
    options=["equal_weight", "price_weight"],
    format_func=lambda x: "Equal weight" if x == "equal_weight" else "Price-weighted",
    horizontal=True,
    help="Equal weight treats every stock as 1/N. Price-weight approximates a market-cap index when caps are unavailable.",
)

with st.spinner("Computing sector aggregates…"):
    sector_metrics = sector_aggregates(
        prices, sector_map, risk_free=risk_free, method=method
    )
    # Build a synthetic sector-index frame (rebased to 100)
    rets = daily_returns(prices)
    sector_index_frames: dict[str, pd.Series] = {}
    for sector, members in (
        pd.Series(sector_map).groupby(pd.Series(sector_map)).groups.items()
    ):
        members_in = [m for m in members if m in rets.columns]
        if not members_in:
            continue
        sub = rets[members_in]
        if method == "price_weight":
            w = prices[members_in].iloc[-1].fillna(0)
        else:
            w = pd.Series(1.0, index=sub.columns)
        w = w / w.sum() if w.sum() else w
        sec_ret = (sub * w).sum(axis=1).dropna()
        if sec_ret.empty:
            continue
        sector_index_frames[sector] = 100 * (1 + sec_ret).cumprod()
    sector_idx_df = pd.DataFrame(sector_index_frames)

# ---------------------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------------------
best = sector_metrics["cagr"].idxmax() if not sector_metrics.empty else "—"
worst = sector_metrics["cagr"].idxmin() if not sector_metrics.empty else "—"
sharpest = sector_metrics["sharpe"].idxmax() if not sector_metrics.empty else "—"

k1, k2, k3, k4 = st.columns(4)
k1.metric("Best CAGR", f"{best}", f"{sector_metrics.loc[best, 'cagr']:.2%}" if best != "—" else "—")
k2.metric("Worst CAGR", f"{worst}", f"{sector_metrics.loc[worst, 'cagr']:.2%}" if worst != "—" else "—")
k3.metric("Highest Sharpe", f"{sharpest}", f"{sector_metrics.loc[sharpest, 'sharpe']:.2f}" if sharpest != "—" else "—")
k4.metric("Sectors tracked", f"{len(sector_metrics)}")

st.markdown("---")

# ---------------------------------------------------------------------------
# CAGR bar
# ---------------------------------------------------------------------------
left, right = st.columns([3, 2])
with left:
    st.plotly_chart(
        bar_cagr(
            sector_metrics.reset_index().rename(columns={"index": "sector"}),
            value_col="cagr",
            label_col="sector",
            title=f"{period_label} CAGR by Sector",
        ),
        use_container_width=True,
    )
with right:
    st.plotly_chart(
        scatter_risk_return(
            sector_metrics.reset_index().rename(columns={"index": "sector"}),
            x_col="vol",
            y_col="cagr",
            label_col="sector",
            sector_col="sector",
            title="Sector Risk vs Return",
        ),
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# Sector index time series
# ---------------------------------------------------------------------------
st.plotly_chart(
    line_sector_indices(
        sector_idx_df,
        benchmark=benchmark,
        title=f"Sector Indices (rebased to 100) — {period_label}",
    ),
    use_container_width=True,
)

# ---------------------------------------------------------------------------
# Metrics table
# ---------------------------------------------------------------------------
st.subheader("📋 Sector Metrics Table")
display = sector_metrics.copy()
display = display.rename(
    columns={
        "cagr": "CAGR",
        "vol": "Volatility",
        "sharpe": "Sharpe",
        "sortino": "Sortino",
        "max_dd": "Max Drawdown",
        "calmar": "Calmar",
        "cum_return": "Cumulative Return",
    }
)
for col in ["CAGR", "Volatility", "Cumulative Return", "Max Drawdown"]:
    display[col] = display[col].map(lambda v: f"{v:.2%}" if pd.notna(v) else "—")
for col in ["Sharpe", "Sortino", "Calmar"]:
    display[col] = display[col].map(lambda v: f"{v:.2f}" if pd.notna(v) else "—")
st.dataframe(
    display.reset_index().rename(columns={"index": "Sector"}).sort_values("CAGR", ascending=False),
    use_container_width=True,
    hide_index=True,
)
