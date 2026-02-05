"""Simple interactive UI using matplotlib widgets."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.widgets import Slider, TextBox, Button
try:
    import tkinter as tk
    from tkinter import filedialog
except Exception:
    tk = None
    filedialog = None

from sampler import sample_portfolios, tangent_portfolio
from returns_calc import expected_returns, covariance_matrix, portfolio_stats
from data_loader import load_trade_data


# Matplotlib backend is default; UI is minimal for CLI usage.
def launch_ui(default_path: str = "DATA/median_trade_data_800.csv"):
    data_paths = [default_path]

    def load_paths(paths):
        if len(paths) == 1:
            prices, returns = load_trade_data(paths[0])
        else:
            frames = [pd.read_csv(p, parse_dates=["date"]) for p in paths]
            raw = pd.concat(frames, ignore_index=True)
            prices = raw.pivot_table(index="date", columns="tic", values="close").sort_index()
            returns = prices.pct_change().dropna(how="all")
        return prices, returns

    prices, returns = load_paths(data_paths)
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

    # figure setup
    fig, ax = plt.subplots(figsize=(9, 7))
    plt.subplots_adjust(left=0.25, bottom=0.42, top=0.92)

    ax.scatter(
        np.sqrt(pf["variance"] * TRADING_DAYS) / SP500_ANNUAL_STD,
        pf["return"] * TRADING_DAYS * 100,
        s=5,
        alpha=0.4,
        label="Portfolios",
    )
    ax.axvline(0, color="gray", linewidth=1, alpha=0.5)
    sel_pt, = ax.plot([], [], "bo", markersize=10, label="Manual allocation")
    ef_line, = ax.plot([], [], "r-", linewidth=2, label="Efficient frontier")
    cml_line, = ax.plot([], [], color="green", linewidth=1.5, label="Capital Market Line")
    cml_intercept, = ax.plot([], [], "go", markersize=10, label="Risk-free intercept")
    market_pt, = ax.plot([], [], "o", color="green", markersize=12, label="Market Portfolio")
    lever_pt = ax.scatter([], [], s=120, facecolors="none", edgecolors="green", label="Leveraged Market")
    rf_text = ax.text(0, 0, "", color="green", fontsize=8, ha="left", va="bottom")
    mp_text = ax.text(0, 0, "", color="green", fontsize=9, weight="bold", ha="left", va="bottom")
    lev_text = ax.text(0, 0, "", color="green", fontsize=9, style="italic", ha="left", va="bottom")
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
    rf_box = TextBox(rf_ax, "Risk Free (%)", initial="4.0")

    # file selection + margin controls
    path_ax = plt.axes((0.05, 0.9, 0.55, 0.035))
    path_box = TextBox(path_ax, "Data paths", initial="; ".join(data_paths))
    browse_ax = plt.axes((0.62, 0.9, 0.1, 0.035))
    browse_btn = Button(browse_ax, "Browse")
    load_ax = plt.axes((0.74, 0.9, 0.1, 0.035))
    load_btn = Button(load_ax, "Load")

    # ell represents the fraction allocated to the market portfolio (can exceed 1 for leverage)
    margin_ax = plt.axes((0.62, 0.85, 0.22, 0.035))
    # Leverage is percent borrowed relative to own capital (0% = market, 100% = 2x market, borrow at rf)
    margin_box = TextBox(margin_ax, "Leverage (%)", initial="0.0")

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
            np.array([np.sqrt(pv * TRADING_DAYS) / SP500_ANNUAL_STD]),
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
        env_x = np.asarray(env_x, dtype=float)
        env_y = np.asarray(env_y, dtype=float)
        env_var_ann = env_x * TRADING_DAYS
        env_ret_ann = env_y * TRADING_DAYS
        env_std_ann = np.sqrt(env_var_ann)
        env_norm = env_std_ann / SP500_ANNUAL_STD
        if len(env_x) >= 5:
            coeffs = np.polyfit(env_norm, env_ret_ann, deg=2)
            poly = np.poly1d(coeffs)
            grid_x = np.linspace(env_norm.min(), env_norm.max(), 200)
            grid_y = poly(grid_x)
            ef_line.set_data(grid_x, grid_y * 100.0)
            env_norm_plot = grid_x
            env_ret_plot = grid_y
            env_std_ann_plot = grid_x * SP500_ANNUAL_STD
        else:
            ef_line.set_data(env_norm, env_ret_ann * 100.0)
            env_norm_plot = env_norm
            env_ret_plot = env_ret_ann
            env_std_ann_plot = env_std_ann

        try:
            rf = float(rf_box.text) / 100.0
        except ValueError:
            rf = 0.0
        # Tangency on efficient frontier (unique tangency) - compute after frontier is ready
        tan_std = 0.0
        tan_ret = rf
        tan_norm = 0.0
        tan_var = 0.0
        cml_slope = 0.0
        if len(env_ret_plot) > 0:
            sharpe_env = (env_ret_plot - rf) / env_std_ann_plot
            tan_idx = int(np.argmax(sharpe_env))
            tan_std = float(env_std_ann_plot[tan_idx])
            tan_var = tan_std ** 2
            tan_ret = float(env_ret_plot[tan_idx])
            tan_norm = tan_std / SP500_ANNUAL_STD
            cml_slope = (tan_ret - rf) / tan_norm if tan_norm > 0 else 0.0
        cml_intercept.set_data(np.array([0.0]), np.array([rf * 100.0]))
        rf_text.set_position((0.0, rf * 100.0))
        rf_text.set_text(f"Risk-free {rf*100:.2f}%")
        market_pt.set_data(np.array([tan_norm]), np.array([tan_ret * 100.0]))
        mp_text.set_position((tan_norm, tan_ret * 100.0))
        mp_text.set_text(f"Market Portfolio\nE(r)={tan_ret*100:.2f}%\nRisk={tan_norm:.3f}")

        # leveraged market portfolio stays on the CML by construction
        # leverage_pct is % borrowed relative to equity; L=0 -> market portfolio, L=100 -> 2x market financed at rf
        try:
            leverage_pct = float(margin_box.text)
        except ValueError:
            leverage_pct = 0.0
        L = leverage_pct / 100.0
        market_weight = 1.0 + L  # capital deployed into market
        # variance and return scale with exposure; borrowing is at rf so only mean shifts
        lev_var = (market_weight ** 2) * tan_var
        lev_std = abs(market_weight) * tan_std
        lev_ret = rf + market_weight * (tan_ret - rf)
        lev_norm = lev_std / SP500_ANNUAL_STD if tan_std > 0 else 0.0
        lever_pt.set_offsets(np.column_stack(([lev_norm], [lev_ret * 100.0])))
        lev_text.set_position((lev_norm, lev_ret * 100.0))
        lev_text.set_text(
            f"Leverage {leverage_pct:.0f}%\nE(r)={lev_ret*100:.2f}%\nRisk={lev_norm:.3f}"
        )

        # scale plot: keep portfolio cluster in middle 50% and reserve rightmost 25% for CML extrapolation
        pf_norm = np.sqrt(pf["variance"] * TRADING_DAYS) / SP500_ANNUAL_STD
        cluster_min = float(np.nanmin(pf_norm))
        cluster_max = float(np.nanmax(pf_norm))
        cluster_span = max(cluster_max - cluster_min, 1e-6)
        x_min = 0.0  # keep y-axis visible at risk-free intercept
        x_max = cluster_max + 0.5 * cluster_span
        if tan_norm > x_max:
            # ensure CML tangency stays inside visible range
            extra = tan_norm - cluster_max
            x_max = tan_norm + max(0.25 * cluster_span, extra)
        if lev_norm > x_max:
            extra = lev_norm - cluster_max
            x_max = lev_norm + max(0.25 * cluster_span, extra)
        cml_x = np.array([0.0, x_max], dtype=float)
        cml_y = (rf + cml_slope * cml_x) * 100.0
        cml_line.set_data(cml_x, cml_y)

        # y-limits include CML extrapolation and levered point
        pf_ret_pct = pf["return"] * TRADING_DAYS * 100.0
        y_candidates = [pf_ret_pct.min(), pf_ret_pct.max(), cml_y.min(), cml_y.max(), lev_ret * 100.0, rf * 100.0]
        y_min = float(np.nanmin(y_candidates))
        y_max = float(np.nanmax(y_candidates))
        y_span = max(y_max - y_min, 1e-6)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min - 0.1 * y_span, y_max + 0.1 * y_span)

        fig.canvas.draw_idle()
        is_updating = False

    for s in sliders:
        s.on_changed(recompute)
    rf_box.on_submit(recompute)
    margin_box.on_submit(recompute)

    def on_browse(event):
        nonlocal data_paths
        if tk is None or filedialog is None:
            print("File dialog not available in this environment.")
            return
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            files = filedialog.askopenfilenames(title="Select CSV files", filetypes=[("CSV files", "*.csv")])
            root.destroy()
            if files:
                data_paths = list(files)
                path_box.set_val("; ".join(data_paths))
        except Exception as e:
            print(f"Browse failed: {e}")

    def on_load(event):
        nonlocal prices, returns, tickers, exp_ret, cov, pf, w0
        prices, returns = load_paths(data_paths)
        tickers_new = returns.columns.to_list()
        if len(tickers_new) != len(sliders):
            print("Ticker count changed; please restart app to refresh sliders.")
            return
        tickers = tickers_new
        exp_ret = expected_returns(returns)
        cov = covariance_matrix(returns)
        pf = sample_portfolios(exp_ret, cov, n=10000)[1]
        w0 = np.ones(len(tickers)) / len(tickers)
        for s, w in zip(sliders, w0):
            s.set_val(w)
        recompute()

    browse_btn.on_clicked(on_browse)
    load_btn.on_clicked(on_load)

    recompute()
    plt.show()
