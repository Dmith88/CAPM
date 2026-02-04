"""Simple interactive UI using matplotlib widgets."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.widgets import Slider, TextBox

from sampler import sample_portfolios, tangent_portfolio
from returns_calc import expected_returns, covariance_matrix, portfolio_stats
from data_loader import load_trade_data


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

    # figure setup
    fig, ax = plt.subplots(figsize=(8, 6))
    plt.subplots_adjust(left=0.25, bottom=0.35)

    ax.scatter(
        pf["variance"] * TRADING_DAYS / SP500_ANNUAL_VAR,
        pf["return"] * TRADING_DAYS * 100,
        s=5,
        alpha=0.4,
        label="Portfolios",
    )
    sel_pt, = ax.plot([], [], "bo", markersize=10, label="Manual allocation")
    ef_line, = ax.plot([], [], "r-", linewidth=2, label="Efficient frontier")
    cml_line, = ax.plot([], [], color="green", linewidth=1.5, label="Capital Market Line")
    ax.set_xlabel("Risk (Variance / S&P500 proxy)")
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
            np.array([pv * TRADING_DAYS / SP500_ANNUAL_VAR]),
            np.array([pr * TRADING_DAYS * 100.0]),
        )

        # efficient frontier: upper envelope smoothed into "horseshoe" parabola
        frontier = pf.sort_values("variance")
        env_x: list[float] = []
        env_y: list[float] = []
        current_max = -np.inf
        for x, y in zip(frontier["variance"], frontier["return"]):
            if y > current_max:
                env_x.append(x)
                env_y.append(y)
                current_max = y
        if len(env_x) >= 5:
            xs = np.asarray(env_x, dtype=float) * TRADING_DAYS
            ys = np.asarray(env_y, dtype=float) * TRADING_DAYS
            coeffs = np.polyfit(xs, ys, deg=2)
            poly = np.poly1d(coeffs)
            grid_x = np.linspace(xs.min(), xs.max(), 200)
            grid_y = poly(grid_x)
            ef_line.set_data(grid_x / SP500_ANNUAL_VAR, grid_y * 100.0)
        else:
            ef_line.set_data(
                np.asarray(env_x, dtype=float) * TRADING_DAYS / SP500_ANNUAL_VAR,
                np.asarray(env_y, dtype=float) * TRADING_DAYS * 100.0,
            )

        try:
            rf = float(rf_box.text)
        except ValueError:
            rf = 0.0
        idx, sh = tangent_portfolio(pf, rf)
        tan_var = float(pf.loc[idx, "variance"]) * TRADING_DAYS
        tan_ret = float(pf.loc[idx, "return"]) * TRADING_DAYS
        cml_line.set_data(
            np.array([0.0, tan_var / SP500_ANNUAL_VAR], dtype=float),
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

