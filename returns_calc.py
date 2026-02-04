"""Return and covariance calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd


def expected_returns(returns: pd.DataFrame) -> pd.Series:
    """Mean daily returns per ticker."""
    return returns.mean()


def covariance_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Sample covariance of returns."""
    return returns.cov()


def portfolio_stats(weights: np.ndarray, exp_ret: pd.Series, cov: pd.DataFrame):
    """
    Compute expected portfolio return, variance, std and Sharpe ratio (risk-free omitted).
    """
    w = np.array(weights)
    port_ret = float(np.dot(w, exp_ret.values))
    port_var = float(w @ cov.values @ w.T)
    port_std = np.sqrt(port_var)
    return port_ret, port_var, port_std
