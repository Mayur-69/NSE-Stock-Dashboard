"""
Page 3 — Correlation Heatmap
============================
Full correlation matrix of daily returns, hierarchical-cluster reorder,
and ranked list of the most-correlated stock pairs.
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

from src.charts import heatmap_correlation  # noqa: E402
from src.correlation import (  # noqa: E402
    clustered_order,
    correlation_matrix,
    rolling_pair_corr,
    sector_average_corr,
    top_pairs,
)
from src.metrics import daily_returns  # noqa: E402

st.set_page_config(page_title="Correlation Map · NSE Dashboard", page_icon="🔗", layout="wide")
st.title("🔗 Correlation Heatmap")
st.caption("Pearson correlation of daily returns, with hierarchical clustering and sector roll-ups.")

prices: pd.DataFrame = st.session_state.get("prices", pd.DataFrame())
sector_map: dict = st.session_state.get("sector_map", {})
ticker_to_name: dict = st.session_state.get("ticker_to_name", {})

if prices.empty:
    st.warning("No data loaded yet — visit the home page first.")
    st.stop()

# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------
col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
with col_ctrl1:
    method = st.radio("Correlation method", options=["pearson", "spearman"], horizontal=True)
with col_ctrl2:
    clustered = st.toggle("Cluster (block-diagonal order)", value=True)
with col_ctrl3:
    sectors_filter = st.multiselect(
        "Restrict to sectors",
        options=sorted(set(sector_map.values())),
        default=sorted(set(sector_map.values())),
    )

tickers_in_scope = [
    t for t in prices.columns
    if sector_map.get(t, "Unknown") in sectors_filter
]

if len(tickers_in_scope) < 2:
    st.info("Pick at least two sectors (or two tickers) to compute correlations.")
    st.stop()

with st.spinner("Computing correlation matrix…"):
    rets = daily_returns(prices[tickers_in_scope])
    corr = correlation_matrix(rets, method=method)
    if clustered:
        order = clustered_order(corr)
        corr = corr.loc[order, order]
    # Friendly labels
    pretty_corr = corr.rename(columns=ticker_to_name, index=ticker_to_name)

# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------
st.plotly_chart(
    heatmap_correlation(pretty_corr, title=f"{method.title()} Correlation ({len(tickers_in_scope)} stocks)"),
    use_container_width=True,
)

# ---------------------------------------------------------------------------
# Sector roll-up
# ---------------------------------------------------------------------------
st.subheader("🧭 Average Correlation Within & Across Sectors")
sector_corr = sector_average_corr(corr, sector_map)
# Replace index/columns with friendly sector names (already are)
st.plotly_chart(
    heatmap_correlation(
        sector_corr,
        title="Mean Correlation by Sector",
        colorscale="RdBu",
    ),
    use_container_width=True,
)
st.caption(
    "Diagonal = average off-diagonal correlation *within* a sector. "
    "Off-diagonal = average correlation *between* two sectors."
)

# ---------------------------------------------------------------------------
# Top pairs
# ---------------------------------------------------------------------------
st.subheader("🏆 Most Correlated Pairs")
top_n = st.slider("How many pairs to show", 5, 30, 10)
pairs = top_pairs(corr, n=top_n)
if pairs.empty:
    st.info("No pair data available.")
else:
    pairs_display = pairs.copy()
    pairs_display["a"] = pairs_display["a"].map(ticker_to_name)
    pairs_display["b"] = pairs_display["b"].map(ticker_to_name)
    pairs_display["correlation"] = pairs_display["correlation"].map(lambda v: f"{v:+.3f}")
    pairs_display = pairs_display.rename(columns={"a": "Stock A", "b": "Stock B", "correlation": "ρ"})
    st.dataframe(pairs_display, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Pair drill-down
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("🔬 Rolling Pair Correlation Drill-Down")
all_pairs = [(ticker_to_name.get(a, a), ticker_to_name.get(b, b), a, b)
             for i, a in enumerate(sorted(corr.columns)) for b in sorted(corr.columns)[i+1:]]
all_pairs_sorted = sorted(all_pairs, key=lambda p: p[0])
pair_labels = [f"{a} ↔ {b}" for a, b, _, _ in all_pairs_sorted]
if pair_labels:
    pick = st.selectbox("Choose a pair", options=pair_labels, index=0)
    chosen = all_pairs_sorted[pair_labels.index(pick)]
    a_t, b_t = chosen[2], chosen[3]
    rc = rolling_pair_corr(rets, a_t, b_t, window=60).dropna()
    if rc.empty:
        st.info("Not enough data to compute rolling correlation for this pair.")
    else:
        import plotly.graph_objects as go  # local import keeps the file lean

        fig = go.Figure(
            go.Scatter(
                x=rc.index,
                y=rc.values,
                mode="lines",
                line=dict(color="#636EFA", width=2),
                fill="tozeroy",
                hovertemplate="%{x|%d %b %Y}<br>ρ = %{y:.3f}<extra></extra>",
            )
        )
        fig.update_layout(
            title=f"60-Day Rolling Correlation: {ticker_to_name.get(a_t, a_t)} ↔ {ticker_to_name.get(b_t, b_t)}",
            template="plotly_white",
            height=380,
            yaxis_title="ρ",
        )
        st.plotly_chart(fig, use_container_width=True)
