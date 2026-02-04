"""Portfolio sampling for efficient frontier approximation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from returns_calc import portfolio_stats


def sample_portfolios(exp_ret: pd.Series, cov: pd.DataFrame, n: int = 10000, seed: int | None = 0):
    rng = np.random.default_rng(seed)
    tickers = exp_ret.index.to_list()
    weights = rng.dirichlet(np.ones(len(tickers)), size=n)
    records = []
    for w in weights:
        r, v, s = portfolio_stats(w, exp_ret, cov)
        records.append((r, v, s, w))
    df = pd.DataFrame(records, columns=["return", "variance", "std", "weights"])
    return tickers, df


def tangent_portfolio(portfolios: pd.DataFrame, risk_free: float):
    """
    Pick portfolio maximizing Sharpe ratio given risk-free rate.
    """
    sharpe = (portfolios["return"] - risk_free) / portfolios["std"]
    idx = sharpe.idxmax()
    return idx, sharpe[idx]
