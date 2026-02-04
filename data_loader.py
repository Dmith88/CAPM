"""Data loading utilities for CAPM app."""

from __future__ import annotations

import pandas as pd


def load_trade_data(csv_path: str):
    """
    Load historical trade data and return price and return tables.

    Returns
    -------
    prices : pd.DataFrame
        Wide table indexed by date with tickers as columns containing close prices.
    returns : pd.DataFrame
        Wide table indexed by date with tickers as columns containing daily returns.
    """

    raw = pd.read_csv(csv_path, parse_dates=["date"])
    if not {"date", "tic", "close"}.issubset(raw.columns):
        raise ValueError("CSV must include 'date', 'tic', 'close' columns")

    prices = raw.pivot_table(index="date", columns="tic", values="close").sort_index()
    returns = prices.pct_change().dropna(how="all")
    return prices, returns
