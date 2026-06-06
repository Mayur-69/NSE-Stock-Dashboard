"""
Smoke test for the dashboard's data and analytics layer.

Run with:
    python smoke_test.py

Exits 0 on success, prints a per-module status report.  Avoids the
Streamlit server so it works in headless CI.
"""
from __future__ import annotations

import io
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

# Force UTF-8 on Windows consoles (cp1252 chokes on the rupee glyph).
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def main() -> int:
    overall_ok = True

    # ------------------------------------------------------------------
    # 1. Universe JSON
    # ------------------------------------------------------------------
    _section("1. Sector universe")
    try:
        from src.data_loader import load_universe, get_ticker_mapping, get_all_tickers

        uni = load_universe()
        print(f"  sectors      : {uni.sector_count()}")
        print(f"  stocks       : {uni.stock_count()}")
        print(f"  tickers[0:3] : {get_all_tickers()[:3]}")
        assert uni.sector_count() >= 9, "expected >= 9 sectors"
        assert uni.stock_count() >= 50, "expected >= 50 stocks"
        print("  OK")
    except Exception:
        overall_ok = False
        traceback.print_exc()

    # ------------------------------------------------------------------
    # 2. Data loader (live yfinance; uses a small subset to keep the test fast)
    # ------------------------------------------------------------------
    _section("2. Data loader (5y, 6-ticker subset)")
    try:
        from src.data_loader import (
            fetch_price_data,
            fetch_benchmark,
            validate_prices,
        )

        sample = [
            "RELIANCE.NS",
            "TCS.NS",
            "HDFCBANK.NS",
            "INFY.NS",
            "ITC.NS",
            "MARUTI.NS",
        ]
        t0 = time.perf_counter()
        result = fetch_price_data(tickers=sample, period="5y")
        elapsed = time.perf_counter() - t0
        stats = validate_prices(result.prices)
        print(f"  fetch seconds: {elapsed:.2f}")
        print(f"  rows         : {stats['rows']}")
        print(f"  cols         : {stats['cols']}")
        print(f"  first        : {stats['first_date']}")
        print(f"  last         : {stats['last_date']}")
        print(f"  dropped      : {result.dropped}")
        if result.warnings:
            for w in result.warnings:
                print(f"   ! {w}")
        assert stats["rows"] > 200, "expected > 200 trading days"
        assert stats["cols"] >= 4, "expected at least 4/6 tickers to succeed"
        print("  OK")

        t0 = time.perf_counter()
        bench = fetch_benchmark(period="5y")
        print(f"  benchmark    : {len(bench)} obs in {time.perf_counter() - t0:.2f}s, last={bench.iloc[-1]:.2f}")
        assert len(bench) > 200, "benchmark should have > 200 obs"
        print("  OK")
    except Exception:
        overall_ok = False
        traceback.print_exc()

    # ------------------------------------------------------------------
    # 3. Metrics
    # ------------------------------------------------------------------
    _section("3. Metrics module")
    try:
        from src.data_loader import fetch_price_data
        from src.metrics import (
            annualized_vol,
            cagr,
            daily_returns,
            max_drawdown,
            sharpe_ratio,
            sortino_ratio,
            summary_table,
            sector_aggregates,
        )

        result = fetch_price_data(
            tickers=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"], period="5y"
        )
        prices = result.prices
        rets = daily_returns(prices)
        for col in prices.columns:
            s = prices[col]
            r = rets[col]
            c = cagr(s)
            v = annualized_vol(r)
            sh = sharpe_ratio(r)
            so = sortino_ratio(r)
            mdd = max_drawdown(s)
            print(
                f"  {col:14s}  CAGR={c:6.2%}  Vol={v:6.2%}  "
                f"Sharpe={sh:5.2f}  Sortino={so:5.2f}  MaxDD={mdd:6.2%}"
            )
            assert -1 < c < 5, f"CAGR out of range for {col}: {c}"
            assert 0 < v < 5, f"Vol out of range for {col}: {v}"
            assert -1 < mdd < 0, f"MaxDD out of range for {col}: {mdd}"

        table = summary_table(prices)
        assert not table.empty, "summary table should not be empty"
        assert {"cagr", "vol", "sharpe", "max_dd", "calmar"}.issubset(table.columns)
        print(f"  summary cols : {list(table.columns)}")

        sector_map = get_ticker_mapping()
        agg = sector_aggregates(prices, sector_map)
        print(f"  sectors agg  : {list(agg.index)}")
        assert not agg.empty
        print("  OK")
    except Exception:
        overall_ok = False
        traceback.print_exc()

    # ------------------------------------------------------------------
    # 4. Correlation
    # ------------------------------------------------------------------
    _section("4. Correlation module")
    try:
        from src.correlation import (
            clustered_order,
            correlation_matrix,
            sector_average_corr,
            top_pairs,
        )
        from src.data_loader import get_ticker_mapping, fetch_price_data
        from src.metrics import daily_returns

        result = fetch_price_data(
            tickers=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ITC.NS"],
            period="5y",
        )
        rets = daily_returns(result.prices)
        corr = correlation_matrix(rets)
        order = clustered_order(corr)
        top = top_pairs(corr, n=5)
        sec = sector_average_corr(corr, get_ticker_mapping())
        print(f"  matrix shape : {corr.shape}")
        print(f"  clustered    : {order}")
        print(f"  top pairs    :\n{top.to_string(index=False)}")
        print(f"  sector avg   :\n{sec.round(3).to_string()}")
        assert corr.shape == (5, 5)
        print("  OK")
    except Exception:
        overall_ok = False
        traceback.print_exc()

    # ------------------------------------------------------------------
    # 5. Portfolio
    # ------------------------------------------------------------------
    _section("5. Portfolio module")
    try:
        from src.portfolio import (
            Holding,
            Portfolio,
            enrich_holdings,
            portfolio_metrics,
            portfolio_returns,
            sample_portfolio,
            sector_exposure,
        )
        from src.data_loader import fetch_price_data, get_ticker_mapping
        from src.metrics import daily_returns

        p = sample_portfolio()
        print(f"  sample name  : {p.name}")
        print(f"  holdings     : {len(p.holdings)}")

        # Round-trip JSON
        raw = p.to_json()
        p2 = Portfolio.from_json(raw)
        assert len(p2.holdings) == len(p.holdings)
        print(f"  json roundtrip OK ({len(raw)} bytes)")

        result = fetch_price_data(
            tickers=[h.ticker for h in p.holdings], period="5y"
        )
        prices = result.prices
        enriched = enrich_holdings(p, prices, sector_map=get_ticker_mapping())
        print(f"  enriched cols: {list(enriched.columns)}")
        print(f"  total value  : ₹{enriched['market_value'].sum():,.0f}")
        print(f"  total pnl    : ₹{enriched['unrealized_pnl'].sum():,.0f}")
        print(f"  sector exp   :\n{sector_exposure(enriched).round(3).to_string()}")

        port_ret = portfolio_returns(prices, enriched)
        m = portfolio_metrics(port_ret)
        print(f"  port metrics : {m}")
        assert "cagr" in m and "sharpe" in m
        print("  OK")
    except Exception:
        overall_ok = False
        traceback.print_exc()

    # ------------------------------------------------------------------
    # 6. Charts (just construct figures; no rendering)
    # ------------------------------------------------------------------
    _section("6. Chart factories")
    try:
        from src.charts import (
            bar_cagr,
            candlestick,
            drawdown_underwater,
            efficient_frontier,
            heatmap_correlation,
            line_sector_indices,
            line_single_price,
            monthly_returns_heatmap,
            pie_allocation,
            portfolio_vs_benchmark,
            rolling_vol,
            scatter_risk_return,
        )
        from src.data_loader import fetch_price_data, get_ticker_mapping
        from src.metrics import daily_returns, summary_table

        result = fetch_price_data(
            tickers=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ITC.NS"],
            period="5y",
        )
        prices = result.prices
        table = summary_table(prices).reset_index().rename(columns={"index": "ticker"})
        sector_map = get_ticker_mapping()
        table["sector"] = table["ticker"].map(sector_map)

        rets = daily_returns(prices)
        roll_series = rets["RELIANCE.NS"].rolling(30).std(ddof=1) * (252 ** 0.5)

        # Build a self-contained allocation frame
        alloc = pd.DataFrame(
            {
                "ticker": ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ITC.NS"],
                "sector": ["Energy", "IT", "Bank", "IT", "FMCG"],
                "market_value": [1.0, 0.8, 0.7, 0.6, 0.4],
            }
        )

        # Build a self-contained synthetic sector index frame
        sector_frames: dict = {}
        for s in ["IT", "Bank", "Energy", "FMCG"]:
            cols = [c for c in rets.columns if sector_map.get(c) == s]
            if cols:
                sector_frames[s] = (1 + rets[cols].mean(axis=1)).cumprod() * 100
        sector_idx = pd.DataFrame(sector_frames).dropna(how="all") if sector_frames else pd.DataFrame()

        figs = {
            "bar_cagr": bar_cagr(
                table.groupby("sector", as_index=False)["cagr"].mean(),
                value_col="cagr",
                label_col="sector",
            ),
            "scatter": scatter_risk_return(table),
            "rolling": rolling_vol(roll_series),
            "drawdown": drawdown_underwater(prices["RELIANCE.NS"]),
            "heatmap": heatmap_correlation(rets.corr()),
            "monthly": monthly_returns_heatmap(rets["RELIANCE.NS"]),
            "line_single": line_single_price(prices["RELIANCE.NS"]),
            "frontier": efficient_frontier(table),
            "pie": pie_allocation(alloc),
            "line_sector": line_sector_indices(sector_idx),
        }
        for name, fig in figs.items():
            assert hasattr(fig, "update_layout"), f"{name} did not return a Figure"
        print(f"  factories    : {len(figs)} figures built")
        print("  OK")
    except Exception:
        overall_ok = False
        traceback.print_exc()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    _section("Summary")
    print("  RESULT:", "ALL OK" if overall_ok else "FAILURES")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
