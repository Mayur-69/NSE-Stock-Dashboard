# 📈 NSE Sector Intelligence & Portfolio Dashboard

A production-grade Streamlit dashboard that pulls **live NSE data** through
`yfinance`, computes risk and return metrics for 50+ Indian equities across
9 sectors, and tracks a custom portfolio against the **NIFTY 50** benchmark.

> Resume line:
> *Built a live NSE sector performance dashboard using yfinance and Streamlit;
> analyzed 5-year returns, Sharpe ratios, and sector correlations across 50+
> stocks.*

---

## Features

| Page | What you get |
|---|---|
| **Sector Overview** | CAGR / volatility / Sharpe by sector, risk-return scatter, normalised sector index vs NIFTY 50 |
| **Stock Deep-Dive** | Candlestick, rolling vol, drawdown underwater, monthly returns heatmap, vs NIFTY 50 |
| **Correlation Map** | Full 50+ stock Pearson/Spearman matrix, hierarchical-cluster reorder, sector roll-up, rolling pair drill-down |
| **Portfolio Tracker** | Holdings CRUD with JSON upload/download, live P&L, sector & stock allocation, performance vs NIFTY 50, drawdown overlay |
| **Risk Analytics** | Sharpe / Sortino / Calmar leaderboard, single-asset efficient frontier, VaR & CVaR, portfolio beta |

### Global controls (sidebar)
- Lookback period: **1Y / 3Y / 5Y / Max** (default 5Y)
- Risk-free rate (drives Sharpe / Sortino)
- One-click data refresh (clears Streamlit cache)
- Portfolio JSON upload / download

---

## Tech Stack

- **Python 3.10+**
- **yfinance** — live adjusted close prices, NIFTY 50 benchmark
- **pandas / numpy** — data wrangling & vectorised metrics
- **SciPy** — hierarchical clustering for the correlation heatmap
- **Plotly** — interactive charts
- **Streamlit** — multi-page UI with `st.cache_data` (1-hour TTL)

No paid data feeds, no Kaggle downloads, no API keys.

---

## Project Structure

```
.
├── app.py                      # Landing page + global sidebar
├── requirements.txt
├── README.md
├── data/
│   └── sector_universe.json    # 9 sectors · 52 NSE tickers
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # yfinance fetch, cache, validation
│   ├── metrics.py              # CAGR, vol, Sharpe, Sortino, max DD, Calmar, VaR
│   ├── correlation.py          # Pearson + clustering + sector roll-up
│   ├── portfolio.py            # Holdings model, P&L, JSON I/O
│   └── charts.py               # Reusable Plotly factories
└── pages/
    ├── 1_Sector_Overview.py
    ├── 2_Stock_Deep_Dive.py
    ├── 3_Correlation_Heatmap.py
    ├── 4_Portfolio_Tracker.py
    └── 5_Risk_Analytics.py
```

---

## Quick Start

```powershell
# 1. Clone or download this folder, then:
cd "E:\Data Science 3"

# 2. Create a virtual environment (optional but recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the dashboard
streamlit run app.py
```

The dashboard opens at `http://localhost:8501`. First load pulls ~5 years of
NSE data (≈ 1,300 trading days × 52 tickers) and caches it for an hour.

---

## Portfolio JSON Format

```json
{
  "name": "My NSE Portfolio",
  "base_currency": "INR",
  "holdings": [
    {
      "ticker": "HDFCBANK.NS",
      "shares": 25,
      "avg_price": 1620.0,
      "buy_date": "2024-01-15",
      "note": "Long-term core"
    }
  ]
}
```

- `ticker` must be the yfinance form (`SYMBOL.NS` for NSE).
- The dashboard ships with a **Load sample** button for a quick demo.

---

## Notes & Limitations

- **Price-weighted sector indices** are a stand-in for cap-weighted indices
  (yfinance does not provide market caps for every stock). The UI exposes
  this choice so you can switch to equal-weight at any time.
- **Historical VaR / CVaR** use a non-parametric empirical-quantile method —
  fine for a 5-year daily window, not a substitute for a full risk system.
- **Portfolio returns** are computed using *current* weights for the entire
  back-test. This is the standard simplification when cash-flow history is
  not available and is accurate for buy-and-hold portfolios.
- **Beta** is computed against the NIFTY 50 over the selected period.
- The dashboard is for **research and education only** — not investment advice.

---

## License

MIT — do whatever you want, just don't blame the dashboard for market losses.
