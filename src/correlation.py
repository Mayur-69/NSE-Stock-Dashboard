"""
correlation.py
==============
Correlation analysis: full Pearson matrix, hierarchical-cluster reorder,
and a ranked list of the most-correlated stock pairs.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def correlation_matrix(returns: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Pairwise correlation of daily returns (drops NaNs pairwise)."""
    if returns.empty or returns.shape[1] < 2:
        return pd.DataFrame()
    return returns.dropna(how="any").corr(method=method)


def clustered_order(corr: pd.DataFrame) -> List[str]:
    """Reorder tickers using hierarchical clustering of correlation distances.

    Uses average-linkage clustering on distance = 1 - correlation. Returns the
    row/column order that maximises block-diagonal structure in the heatmap.
    """
    if corr.empty or corr.shape[0] < 2:
        return list(corr.index)
    # Distance matrix must be symmetric, non-negative, with zero diagonal
    dist = (1 - corr).clip(lower=0)
    np.fill_diagonal(dist.values, 0.0)
    dist = (dist + dist.T) / 2
    condensed = squareform(dist.values, checks=False)
    Z = linkage(condensed, method="average")
    order_idx = leaves_list(Z)
    return [corr.index[i] for i in order_idx]


def top_pairs(corr: pd.DataFrame, n: int = 10, abs_rank: bool = True) -> pd.DataFrame:
    """Return the most-correlated (or most-correlated-abs) unique pairs."""
    if corr.empty or corr.shape[0] < 2:
        return pd.DataFrame(columns=["a", "b", "correlation"])
    pairs: List[Dict] = []
    cols = corr.columns
    for a, b in combinations(cols, 2):
        val = corr.loc[a, b]
        if pd.isna(val):
            continue
        pairs.append(
            {
                "a": a,
                "b": b,
                "correlation": float(val),
                "abs_corr": float(abs(val)),
            }
        )
    df = pd.DataFrame(pairs)
    if df.empty:
        return df
    df = df.sort_values(
        "abs_corr" if abs_rank else "correlation", ascending=False
    ).head(n)
    return df.drop(columns=["abs_corr"]).reset_index(drop=True)


def rolling_pair_corr(
    returns: pd.DataFrame, a: str, b: str, window: int = 60
) -> pd.Series:
    """Rolling correlation between two tickers."""
    if a not in returns.columns or b not in returns.columns:
        return pd.Series(dtype=float)
    return returns[a].rolling(window).corr(returns[b])


def sector_average_corr(
    corr: pd.DataFrame, sector_map: Dict[str, str]
) -> pd.DataFrame:
    """Average off-diagonal correlation within and across sectors."""
    if corr.empty or not sector_map:
        return pd.DataFrame()
    sectors = sorted(set(sector_map.values()))
    matrix = pd.DataFrame(np.nan, index=sectors, columns=sectors)
    for s1 in sectors:
        for s2 in sectors:
            tickers_s1 = [t for t, s in sector_map.items() if s == s1 and t in corr.columns]
            tickers_s2 = [t for t, s in sector_map.items() if s == s2 and t in corr.columns]
            if not tickers_s1 or not tickers_s2:
                continue
            if s1 == s2:
                # Average of off-diagonal entries only
                vals = []
                for i, a in enumerate(tickers_s1):
                    for b in tickers_s1[i + 1 :]:
                        v = corr.loc[a, b]
                        if not pd.isna(v):
                            vals.append(v)
                matrix.loc[s1, s2] = float(np.mean(vals)) if vals else np.nan
            else:
                vals = [
                    corr.loc[a, b]
                    for a in tickers_s1
                    for b in tickers_s2
                    if a != b
                ]
                vals = [v for v in vals if not pd.isna(v)]
                matrix.loc[s1, s2] = float(np.mean(vals)) if vals else np.nan
    return matrix
