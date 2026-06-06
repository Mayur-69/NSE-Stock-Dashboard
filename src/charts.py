"""
charts.py
=========
Reusable Plotly chart factories. Each function returns a fully-themed
``plotly.graph_objects.Figure`` and accepts plain data shapes so they can be
unit-tested without Streamlit.

The factory pattern keeps page code declarative: ``fig = bar_cagr(df)``.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ---------------------------------------------------------------------------
# Theme helpers
# ---------------------------------------------------------------------------
SECTOR_COLORS: Dict[str, str] = {
    "IT": "#636EFA",
    "Bank": "#EF553B",
    "Pharma": "#00CC96",
    "Auto": "#AB63FA",
    "FMCG": "#FFA15A",
    "Metal": "#19D3F3",
    "Energy": "#FF6692",
    "Realty": "#B6E880",
    "Infra": "#FF97FF",
    "Finance": "#FECB52",
    "Unknown": "#BAB0AC",
}

PLOTLY_TEMPLATE = "plotly_white"


def _hex_for_sector(sector: str) -> str:
    return SECTOR_COLORS.get(sector, SECTOR_COLORS["Unknown"])


def _sector_color_map(sectors: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    palette = list(SECTOR_COLORS.values())
    for i, s in enumerate(sorted(set(sectors))):
        if s in SECTOR_COLORS:
            out[s] = SECTOR_COLORS[s]
        else:
            out[s] = palette[i % len(palette)]
    return out


# ---------------------------------------------------------------------------
# Bars & scatters
# ---------------------------------------------------------------------------
def bar_cagr(
    df: pd.DataFrame,
    value_col: str = "cagr",
    label_col: str = "sector",
    title: str = "5-Year CAGR by Sector",
    y_format: str = ".1%",
) -> go.Figure:
    """Horizontal bar chart of CAGR, sorted descending."""
    if df.empty:
        return _empty_figure("No data to display")
    plot_df = df[[label_col, value_col]].dropna().sort_values(value_col)
    colors = [_hex_for_sector(s) for s in plot_df[label_col]]
    fig = go.Figure(
        go.Bar(
            x=plot_df[value_col] * 100,
            y=plot_df[label_col],
            orientation="h",
            marker=dict(color=colors),
            text=[f"{v:.1%}" for v in plot_df[value_col]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>CAGR: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        template=PLOTLY_TEMPLATE,
        xaxis=dict(title="CAGR (%)", ticksuffix="%"),
        yaxis=dict(title=""),
        height=max(420, 28 * len(plot_df) + 120),
        margin=dict(l=120, r=40, t=60, b=40),
    )
    return fig


def scatter_risk_return(
    df: pd.DataFrame,
    x_col: str = "vol",
    y_col: str = "cagr",
    label_col: str = "ticker",
    sector_col: Optional[str] = "sector",
    title: str = "Risk vs Return",
) -> go.Figure:
    """Volatility vs return scatter coloured by sector."""
    if df.empty:
        return _empty_figure("No data to display")
    fig = go.Figure()
    if sector_col and sector_col in df.columns:
        cmap = _sector_color_map(df[sector_col].fillna("Unknown"))
        for sector, sub in df.groupby(df[sector_col].fillna("Unknown")):
            fig.add_trace(
                go.Scatter(
                    x=sub[x_col] * 100,
                    y=sub[y_col] * 100,
                    mode="markers",
                    name=str(sector),
                    marker=dict(
                        color=cmap[sector],
                        size=12,
                        line=dict(color="white", width=1.2),
                        opacity=0.85,
                    ),
                    text=sub[label_col],
                    hovertemplate=(
                        f"<b>%{{text}}</b><br>"
                        f"Vol: %{{x:.1f}}%<br>"
                        f"Return: %{{y:.1f}}%<extra></extra>"
                    ),
                )
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=df[x_col] * 100,
                y=df[y_col] * 100,
                mode="markers",
                text=df[label_col],
                marker=dict(size=12, color="#636EFA", opacity=0.85),
                hovertemplate=(
                    f"<b>%{{text}}</b><br>"
                    f"Vol: %{{x:.1f}}%<br>"
                    f"Return: %{{y:.1f}}%<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        title=title,
        template=PLOTLY_TEMPLATE,
        xaxis=dict(title="Annualised Volatility (%)", ticksuffix="%"),
        yaxis=dict(title="CAGR (%)", ticksuffix="%"),
        legend=dict(title="Sector", orientation="v", x=1.02, y=1),
        height=520,
    )
    return fig


# ---------------------------------------------------------------------------
# Time series
# ---------------------------------------------------------------------------
def line_sector_indices(
    sector_prices: pd.DataFrame,
    benchmark: Optional[pd.Series] = None,
    title: str = "Sector Indices (rebased to 100)",
) -> go.Figure:
    """Multi-line plot of normalised sector indices, optional benchmark."""
    if sector_prices.empty:
        return _empty_figure("No data to display")
    fig = go.Figure()
    for col in sector_prices.columns:
        fig.add_trace(
            go.Scatter(
                x=sector_prices.index,
                y=sector_prices[col],
                mode="lines",
                name=col,
                hovertemplate=f"<b>{col}</b><br>%{{x|%d %b %Y}}<br>Index: %{{y:.1f}}<extra></extra>",
            )
        )
    if benchmark is not None and not benchmark.empty:
        norm = benchmark / benchmark.iloc[0] * 100
        fig.add_trace(
            go.Scatter(
                x=norm.index,
                y=norm.values,
                mode="lines",
                name="NIFTY 50",
                line=dict(color="black", width=2.4, dash="dash"),
                hovertemplate="<b>NIFTY 50</b><br>%{x|%d %b %Y}<br>Index: %{y:.1f}<extra></extra>",
            )
        )
    fig.update_layout(
        title=title,
        template=PLOTLY_TEMPLATE,
        xaxis_title="Date",
        yaxis_title="Index (100 = start)",
        height=520,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def line_single_price(
    prices: pd.Series,
    benchmark: Optional[pd.Series] = None,
    title: str = "Price",
) -> go.Figure:
    """Single-asset line chart with optional benchmark on twin scale."""
    if prices.dropna().empty:
        return _empty_figure("No data to display")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=prices.index,
            y=prices.values,
            mode="lines",
            name=prices.name or "Asset",
            line=dict(color="#636EFA", width=2),
            hovertemplate="<b>%{fullData.name}</b><br>%{x|%d %b %Y}<br>₹%{y:,.2f}<extra></extra>",
        ),
        secondary_y=False,
    )
    if benchmark is not None and not benchmark.empty:
        fig.add_trace(
            go.Scatter(
                x=benchmark.index,
                y=benchmark.values,
                mode="lines",
                name=benchmark.name or "Benchmark",
                line=dict(color="#EF553B", width=1.5, dash="dot"),
                hovertemplate="<b>NIFTY 50</b><br>%{x|%d %b %Y}<br>₹%{y:,.2f}<extra></extra>",
            ),
            secondary_y=True,
        )
    fig.update_layout(
        title=title,
        template=PLOTLY_TEMPLATE,
        height=480,
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Asset Price (₹)", secondary_y=False)
    fig.update_yaxes(title_text="NIFTY 50 (₹)", secondary_y=True)
    return fig


def candlestick(ohlc: pd.DataFrame, title: str = "OHLC") -> go.Figure:
    """Standard candlestick chart with volume subplot."""
    if ohlc.empty:
        return _empty_figure("No data to display")
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.78, 0.22],
    )
    fig.add_trace(
        go.Candlestick(
            x=ohlc.index,
            open=ohlc["Open"],
            high=ohlc["High"],
            low=ohlc["Low"],
            close=ohlc["Close"],
            name="Price",
        ),
        row=1,
        col=1,
    )
    if "Volume" in ohlc.columns:
        fig.add_trace(
            go.Bar(
                x=ohlc.index,
                y=ohlc["Volume"],
                name="Volume",
                marker_color="rgba(99,110,250,0.5)",
            ),
            row=2,
            col=1,
        )
    fig.update_layout(
        title=title,
        template=PLOTLY_TEMPLATE,
        height=560,
        xaxis_rangeslider_visible=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Drawdown & rolling
# ---------------------------------------------------------------------------
def drawdown_underwater(prices: pd.Series, title: str = "Drawdown") -> go.Figure:
    """Underwater (negative-only) drawdown chart."""
    s = prices.dropna()
    if s.empty:
        return _empty_figure("No data to display")
    running_max = s.cummax()
    dd = s / running_max - 1.0
    fig = go.Figure(
        go.Scatter(
            x=dd.index,
            y=dd.values * 100,
            mode="lines",
            fill="tozeroy",
            line=dict(color="#EF553B", width=1.5),
            hovertemplate="%{x|%d %b %Y}<br>DD: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        template=PLOTLY_TEMPLATE,
        yaxis_title="Drawdown (%)",
        xaxis_title="Date",
        height=360,
    )
    return fig


def rolling_vol(rolling: pd.Series, title: str = "30-Day Rolling Volatility") -> go.Figure:
    if rolling.dropna().empty:
        return _empty_figure("No data to display")
    fig = go.Figure(
        go.Scatter(
            x=rolling.index,
            y=rolling.values * 100,
            mode="lines",
            line=dict(color="#FFA15A", width=1.8),
            fill="tozeroy",
            hovertemplate="%{x|%d %b %Y}<br>Vol: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        template=PLOTLY_TEMPLATE,
        yaxis_title="Annualised Vol (%)",
        height=340,
    )
    return fig


# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------
def heatmap_correlation(
    corr: pd.DataFrame,
    title: str = "Correlation Matrix",
    colorscale: str = "RdBu",
) -> go.Figure:
    if corr.empty:
        return _empty_figure("No data to display")
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale=colorscale,
            zmin=-1,
            zmax=1,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=9),
            hovertemplate="%{y} ↔ %{x}<br>ρ = %{z:.3f}<extra></extra>",
            colorbar=dict(title="ρ"),
        )
    )
    fig.update_layout(
        title=title,
        template=PLOTLY_TEMPLATE,
        height=620,
        xaxis=dict(tickangle=-45, side="bottom"),
        yaxis=dict(autorange="reversed"),
        margin=dict(l=80, r=40, t=60, b=80),
    )
    return fig


# ---------------------------------------------------------------------------
# Monthly returns heatmap (calendar style)
# ---------------------------------------------------------------------------
def monthly_returns_heatmap(returns: pd.Series, title: str = "Monthly Returns") -> go.Figure:
    s = returns.dropna()
    if s.empty:
        return _empty_figure("No data to display")
    monthly = (1 + s).resample("ME").prod() - 1
    if monthly.empty:
        return _empty_figure("Not enough data")
    df = pd.DataFrame({"year": monthly.index.year, "month": monthly.index.month, "ret": monthly.values})
    pivot = df.pivot(index="year", columns="month", values="ret").sort_index()
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    pivot.columns = [month_labels[m - 1] for m in pivot.columns]
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values * 100,
            x=pivot.columns,
            y=[str(y) for y in pivot.index],
            colorscale="RdYlGn",
            zmid=0,
            text=np.round(pivot.values * 100, 1),
            texttemplate="%{text:.1f}%",
            textfont=dict(size=10),
            colorbar=dict(title="%"),
            hovertemplate="%{y} %{x}<br>%{z:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        template=PLOTLY_TEMPLATE,
        height=320,
        xaxis_title="",
        yaxis_title="",
        yaxis=dict(autorange="reversed"),
    )
    return fig


# ---------------------------------------------------------------------------
# Pies & bars for portfolio
# ---------------------------------------------------------------------------
def pie_allocation(
    df: pd.DataFrame,
    values_col: str = "market_value",
    names_col: str = "ticker",
    title: str = "Allocation",
    color_map: Optional[Dict[str, str]] = None,
) -> go.Figure:
    plot = df.dropna(subset=[values_col])
    if plot.empty:
        return _empty_figure("Portfolio is empty")
    if color_map is None and "sector" in df.columns:
        color_map = _sector_color_map(plot["sector"].fillna("Unknown"))
    fig = go.Figure(
        go.Pie(
            labels=plot[names_col],
            values=plot[values_col],
            hole=0.45,
            marker=dict(colors=[color_map.get(t, "#636EFA") for t in plot[names_col]] if color_map else None),
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>₹%{value:,.0f}<br>%{percent}<extra></extra>",
        )
    )
    fig.update_layout(title=title, template=PLOTLY_TEMPLATE, height=420)
    return fig


def portfolio_vs_benchmark(
    port_ret: pd.Series,
    bench_ret: pd.Series,
    title: str = "Portfolio vs NIFTY 50",
) -> go.Figure:
    if port_ret.dropna().empty:
        return _empty_figure("Portfolio is empty")
    port_nav = 100 * (1 + port_ret.dropna()).cumprod()
    bench_nav = 100 * (1 + bench_ret.reindex(port_nav.index).fillna(0)).cumprod()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=port_nav.index,
            y=port_nav.values,
            mode="lines",
            name="Portfolio",
            line=dict(color="#636EFA", width=2.4),
            hovertemplate="%{x|%d %b %Y}<br>₹%{y:,.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bench_nav.index,
            y=bench_nav.values,
            mode="lines",
            name="NIFTY 50",
            line=dict(color="#EF553B", width=1.8, dash="dash"),
            hovertemplate="%{x|%d %b %Y}<br>₹%{y:,.1f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        template=PLOTLY_TEMPLATE,
        yaxis_title="NAV (100 = start)",
        height=480,
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------------------
# Efficient frontier
# ---------------------------------------------------------------------------
def efficient_frontier(
    metrics: pd.DataFrame,
    highlight_sharpe: bool = True,
    title: str = "Efficient Frontier (single assets)",
) -> go.Figure:
    if metrics.empty:
        return _empty_figure("No data to display")
    df = metrics.dropna(subset=["vol", "cagr", "sharpe"]).copy()
    fig = go.Figure()
    cmap = (
        _sector_color_map(df["sector"].fillna("Unknown"))
        if "sector" in df.columns
        else None
    )
    if cmap:
        for sector, sub in df.groupby(df["sector"].fillna("Unknown")):
            fig.add_trace(
                go.Scatter(
                    x=sub["vol"] * 100,
                    y=sub["cagr"] * 100,
                    mode="markers",
                    name=str(sector),
                    marker=dict(
                        color=cmap[sector],
                        size=sub["sharpe"].abs().clip(0.2, 3) * 6,
                        sizemode="diameter",
                        line=dict(color="white", width=1.2),
                        opacity=0.8,
                    ),
                    text=sub["ticker"],
                    customdata=np.stack([sub["sharpe"].values], axis=-1),
                    hovertemplate=(
                        "<b>%{text}</b><br>"
                        f"Sector: {sector}<br>"
                        "Vol: %{x:.2f}%<br>"
                        "CAGR: %{y:.2f}%<br>"
                        "Sharpe: %{customdata[0]:.2f}<extra></extra>"
                    ),
                )
            )
    if highlight_sharpe and not df.empty:
        best = df.loc[df["sharpe"].idxmax()]
        fig.add_trace(
            go.Scatter(
                x=[best["vol"] * 100],
                y=[best["cagr"] * 100],
                mode="markers+text",
                marker=dict(color="gold", size=18, symbol="star", line=dict(color="black", width=1.2)),
                text=["★"],
                textposition="top center",
                showlegend=False,
                hovertemplate=(
                    f"<b>{best['ticker']} (Best Sharpe)</b><br>"
                    f"Vol: {best['vol']:.2%}<br>"
                    f"CAGR: {best['cagr']:.2%}<br>"
                    f"Sharpe: {best['sharpe']:.2f}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        title=title,
        template=PLOTLY_TEMPLATE,
        xaxis=dict(title="Annualised Volatility (%)", ticksuffix="%"),
        yaxis=dict(title="CAGR (%)", ticksuffix="%"),
        height=560,
        legend=dict(title="Sector", orientation="v", x=1.02, y=1),
    )
    return fig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=16, color="#888"),
    )
    fig.update_layout(template=PLOTLY_TEMPLATE, height=320)
    return fig


def kpi_card(value, fmt: str = "{:.2%}"):
    """Return a formatted string for a KPI tile."""
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "—"
    try:
        return fmt.format(value)
    except Exception:
        return str(value)
