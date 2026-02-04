"""Simple interactive UI using matplotlib widgets."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.widgets import Slider, TextBox
from scipy import optimize, interpolate

from sampler import sample_portfolios, tangent_portfolio
from returns_calc import expected_returns, covariance_matrix, portfolio_stats
from data_loader import load_trade_data


def efficient_frontier(mu: np.ndarray, sigma_mat: np.ndarray, n_points: int = 120):
    """
    Compute long-only Markowitz efficient frontier using SLSQP.
    mu: expected returns (annualized), shape (n,)
    sigma_mat: covariance matrix (annualized), shape (n, n)
    Returns arrays of (risk_std, ret)
    """
    n = len(mu)
    w0 = np.ones(n) / n
    bounds = [(0.0, 1.0)] * n
    frontier_r = []
    frontier_s = []
    targets = np.linspace(mu.min(), mu.max(), n_points)

    for R in targets:
        cons = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, R=R: np.dot(w, mu) - R},
        )

        def obj(w):
            return float(w @ sigma_mat @ w)

        res = optimize.minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons)
        if res.success and np.all(res.x >= -1e-6):
            var = obj(res.x)
            frontier_r.append(R)
            frontier_s.append(np.sqrt(var))

    if len(frontier_r) < 2:
        return np.array([]), np.array([])

    # sort by risk
    frontier_s = np.array(frontier_s)
    frontier_r = np.array(frontier_r)
    order = np.argsort(frontier_s)
    frontier_s = frontier_s[order]
    frontier_r = frontier_r[order]

    # smooth with spline if enough points
    if len(frontier_s) >= 5:
        spline = interpolate.make_interp_spline(frontier_s, frontier_r, k=3)
        grid_s = np.linspace(frontier_s.min(), frontier_s.max(), 400)
        grid_r = spline(grid_s)
        return grid_s, grid_r

    return frontier_s, frontier_r


# Matplotlib backend is default; UI is minimal for CLI usage.
def launch_ui(default_path: str = "DATA/median_trade_data_800.csv"):
    prices, returns = load_trade_data(default_path)
    tickers = returns.columns.to_list()
    exp_ret = expected_returns(returns)
    cov = covariance_matrix(returns)

    # default even weights
    w0 = np.ones(len(tickers)) / len(tickers)

    # Sample portfolios (daily returns/variance)
    tickers_list, pf = sample_portfolios(exp_ret, cov, n=10000)

    # Scaling constants
    TRADING_DAYS = 252
    SP500_DAILY_VAR = 1e-4  # rough daily variance proxy for S&P 500
    SP500_ANNUAL_VAR = SP500_DAILY_VAR * TRADING_DAYS
    SP500_ANNUAL_STD = np.sqrt(SP500_ANNUAL_VAR)

    # Annualized expected returns / covariance
    mu_ann = exp_ret.values * TRADING_DAYS
    cov_ann = cov.values * TRADING_DAYS

    # Efficient frontier (std, ret)
    frontier_s, frontier_r = efficient_frontier(mu_ann, cov_ann, n_points=150)

    # figure setup
    fig, ax = plt.subplots(figsize=(8, 6))
    plt.subplots_adjust(left=0.25, bottom=0.35)

    pf["std_ann"] = pf["std"] * np.sqrt(TRADING_DAYS)
    pf["ret_ann"] = pf["return"] * TRADING_DAYS

    ax.scatter(
        pf["std_ann"] / SP500_ANNUAL_STD,
        pf["ret_ann"] * 100,
        s=5,
        alpha=0.4,
        label="Portfolios",
    )
    sel_pt, = ax.plot([], [], "bo", markersize=10, label="Manual allocation")
    ef_line, = ax.plot([], [], "r-", linewidth=2, label="Efficient frontier")
    cml_line, = ax.plot([], [], color="green", linewidth=1.5, label="Capital Market Line")
    ax.set_xlabel("Risk (Std Dev / S&P500 proxy)")
    ax.set_ylabel("Expected Return (%)")
    ax.legend(loc="lower right")

    # Radar plot (use polar axes)
    rad_fig = plt.figure(figsize=(5, 5))
    rad_ax = rad_fig.add_subplot(111, polar=True)
    angles = np.linspace(0, 2 * np.pi, len(tickers), endpoint=False)
    angle_close = np.concatenate((angles, [angles[0]]))

    def update_radar(weights: np.ndarray):
        vals = np.concatenate((weights, [weights[0]]))
        rad_ax.clear()
        rad_ax.set_xticks(angles)
        rad_ax.set_xticklabels(tickers, fontsize=8)
        rad_ax.plot(angle_close, vals, color="C0")
        rad_ax.fill(angle_close, vals, alpha=0.25, color="C0")
        rad_ax.set_ylim(0, max(0.3, float(weights.max()) * 1.1))
        rad_ax.set_title("Allocations")
        rad_fig.canvas.draw_idle()

    update_radar(w0)

    # sliders for weights
    sliders: list[Slider] = []
    for i, t in enumerate(tickers):
        ax_slider = plt.axes((0.25, 0.05 + i * 0.03, 0.55, 0.02))
        slider = Slider(ax_slider, t, 0.0, 1.0, valinit=float(w0[i]))
        sliders.append(slider)
    sum_ax = plt.axes((0.25, 0.05 + len(tickers) * 0.03, 0.2, 0.03))
    sum_text = TextBox(sum_ax, "Sum", initial=f"{w0.sum():.2f}")

    rf_ax = plt.axes((0.25, 0.01, 0.2, 0.03))
    rf_box = TextBox(rf_ax, "Risk Free", initial="0.0")

    def normalize_weights(vals: np.ndarray) -> np.ndarray:
        total = float(np.sum(vals))
        if total == 0:
            return np.ones_like(vals) / len(vals)
        return vals / total

    is_updating = False

    def recompute(event=None):
        nonlocal is_updating
        if is_updating:
            return
        is_updating = True
        weights = normalize_weights(np.array([float(s.val) for s in sliders]))
        for s, w in zip(sliders, weights):
            s.set_val(w)
        sum_text.set_val(f"{weights.sum():.2f}")
        update_radar(weights)
        pr, pv, ps = portfolio_stats(weights, exp_ret, cov)
        sel_pt.set_data(
            np.array([ps * np.sqrt(TRADING_DAYS) / SP500_ANNUAL_STD]),
            np.array([pr * TRADING_DAYS * 100.0]),
        )

        # efficient frontier from optimization (std space)
        if frontier_s.size > 0:
            ef_line.set_data(frontier_s / SP500_ANNUAL_STD, frontier_r * 100.0)

        try:
            rf = float(rf_box.text)
        except ValueError:
            rf = 0.0
        idx, sh = tangent_portfolio(pf, rf)
        tan_var = float(pf.loc[idx, "variance"]) * TRADING_DAYS
        tan_ret = float(pf.loc[idx, "return"]) * TRADING_DAYS
        cml_line.set_data(
            np.array([0.0, np.sqrt(tan_var) / SP500_ANNUAL_STD], dtype=float),
            np.array([rf * 100.0, tan_ret * 100.0], dtype=float),
        )
        ax.relim()
        ax.autoscale_view()
        fig.canvas.draw_idle()
        is_updating = False

    for s in sliders:
        s.on_changed(recompute)
    rf_box.on_submit(recompute)

    recompute()
    plt.show()
