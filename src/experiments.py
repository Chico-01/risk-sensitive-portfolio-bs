"""Monte Carlo benchmark experiments and publication-grade figure generation.

Run from the repository root:
    python -m src.experiments
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy.stats import gaussian_kde

from .analytical import (
    empirical_certainty_equivalent,
    optimal_weight,
    theta_sensitivity,
)
from .hjb_solver import solve_hjb
from .market import BlackScholesParams, simulate_gbm_paths, simulate_wealth

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})


def compute_max_drawdown(wealth_paths: np.ndarray) -> np.ndarray:
    """Compute pathwise maximum drawdown (as a positive fraction) for each path."""
    running_max = np.maximum.accumulate(wealth_paths, axis=1)
    drawdowns = (running_max - wealth_paths) / running_max
    return np.max(drawdowns, axis=1)


def summarize_strategy(
    name: str,
    wealth_paths: np.ndarray,
    params: BlackScholesParams,
    theta_eval: float,
    T: float = 1.0,
) -> dict[str, float | str]:
    """Compute portfolio summary metrics on simulated wealth paths."""
    v0 = wealth_paths[0, 0]
    v_T = wealth_paths[:, -1]
    total_ret = (v_T / v0) - 1.0
    mdd = compute_max_drawdown(wealth_paths)

    step_returns = wealth_paths[:, 1:] / wealth_paths[:, :-1] - 1.0
    dt = T / step_returns.shape[1]
    ann_mean = float(np.mean(step_returns) / dt)
    ann_vol = float(np.std(step_returns) / np.sqrt(dt))
    sharpe = (ann_mean - params.r) / ann_vol if ann_vol > 1e-12 else 0.0

    return {
        "Strategy": name,
        "Mean V_T": float(np.mean(v_T)),
        "Median V_T": float(np.median(v_T)),
        "5th Pct V_T": float(np.percentile(v_T, 5)),
        "CE Log-Wealth": empirical_certainty_equivalent(v_T, theta_eval),
        "Sharpe": sharpe,
        "Mean Max DD (%)": float(100.0 * np.mean(mdd)),
        "Mean Return (%)": float(100.0 * np.mean(total_ret)),
    }


def run_strategy_comparison(
    params: BlackScholesParams,
    theta_true: float = -1.0,
    v0: float = 100.0,
    T: float = 1.0,
    n_steps: int = 252,
    n_paths: int = 10_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    """Compare optimal risk-sensitive strategy vs. benchmarks on shared Brownian paths."""
    mkt = simulate_gbm_paths(params, s0=100.0, T=T, n_steps=n_steps, n_paths=n_paths, seed=seed)

    pi_opt = optimal_weight(params, theta_true)
    pi_misspec = optimal_weight(params, theta=0.4)  # Over-aggressive misspecified theta

    strategies = {
        f"Optimal (theta={theta_true:g}, pi*={pi_opt:.2f})": pi_opt,
        "50/50 Constant Mix (pi=0.50)": 0.50,
        "Pure Risk-Free Bond (pi=0.00)": 0.00,
        f"Misspecified (theta=0.4, pi={pi_misspec:.2f})": pi_misspec,
    }

    rows = []
    paths_dict: dict[str, np.ndarray] = {}
    for label, pi_val in strategies.items():
        sim = simulate_wealth(
            params, strategy=pi_val, v0=v0, T=T, n_steps=n_steps, n_paths=n_paths, dW=mkt.dW
        )
        paths_dict[label] = sim.V
        rows.append(summarize_strategy(label, sim.V, params, theta_eval=theta_true, T=T))

    return pd.DataFrame(rows), paths_dict, mkt.t


def plot_monte_carlo_paths(
    t: np.ndarray,
    wealth_paths: np.ndarray,
    params: BlackScholesParams,
    theta: float,
    out_path: Path,
    n_sample: int = 45,
) -> None:
    """Save Monte Carlo wealth fan chart with a right-side marginal V_T distribution."""
    v0 = wealth_paths[0, 0]
    p05, p50, p95 = np.percentile(wealth_paths, [5, 50, 95], axis=0)
    bond = v0 * np.exp(params.r * t)
    v_T = wealth_paths[:, -1]

    fig = plt.figure(figsize=(10.2, 5.0), constrained_layout=True)
    gs = GridSpec(1, 2, width_ratios=[4.0, 1.15], figure=fig, wspace=0.04)
    ax = fig.add_subplot(gs[0])
    ax_dist = fig.add_subplot(gs[1], sharey=ax)

    # Crisper sample paths + subtle 5th-95th band
    ax.plot(t, wealth_paths[:n_sample].T, color="#3B7EA1", alpha=0.35, linewidth=0.95, zorder=2)
    ax.fill_between(t, p05, p95, color="#4C78A8", alpha=0.14, zorder=1, label="5th-95th Percentile")
    ax.plot(t, p05, color="#4C78A8", linestyle=":", linewidth=1.1, alpha=0.75, zorder=3)
    ax.plot(t, p95, color="#4C78A8", linestyle=":", linewidth=1.1, alpha=0.75, zorder=3)
    ax.plot(t, p50, color="#122B4A", linewidth=2.4, zorder=4, label="Median Wealth")
    ax.plot(
        t, bond, color="#D62728", linestyle="--", linewidth=1.9, zorder=4, label=f"Risk-Free Bond (r = {params.r:.0%})"
    )

    ax.set_title(
        rf"Monte Carlo Wealth Paths — Optimal Risk-Sensitive Policy ($\theta = {theta:g}$, $N = {len(wealth_paths):,}$)"
    )
    ax.set_xlabel("Time $t$ (Years)")
    ax.set_ylabel("Portfolio Wealth $V_t$")
    ax.set_xlim(t[0], t[-1])
    ax.legend(frameon=False, loc="upper left")

    # Rotated terminal wealth histogram + KDE docked on the right
    y_lo, y_hi = np.percentile(v_T, [0.3, 99.7])
    v_T_clip = v_T[(v_T >= y_lo) & (v_T <= y_hi)]
    ax_dist.hist(
        v_T_clip,
        bins=45,
        density=True,
        orientation="horizontal",
        color="#4C78A8",
        alpha=0.38,
        edgecolor="white",
        linewidth=0.4,
    )
    y_grid = np.linspace(y_lo, y_hi, 300)
    ax_dist.plot(gaussian_kde(v_T_clip)(y_grid), y_grid, color="#122B4A", linewidth=1.8)
    ax_dist.axhline(p50[-1], color="#122B4A", linewidth=1.6, linestyle="-")
    ax_dist.axhline(bond[-1], color="#D62728", linewidth=1.5, linestyle="--")

    ax_dist.set_xlabel("Density")
    ax_dist.set_title(r"$V_T$ Dist.", fontsize=10)
    plt.setp(ax_dist.get_yticklabels(), visible=False)
    ax_dist.tick_params(axis="y", length=0)
    ax_dist.spines["top"].set_visible(False)
    ax_dist.spines["right"].set_visible(False)

    fig.savefig(out_path)
    plt.close(fig)


def plot_wealth_distributions(
    paths_dict: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Save overlaid terminal wealth distributions with smooth KDE outlines."""
    colors = ["#183E70", "#2CA02C", "#555555", "#D62728"]
    x_grid = np.linspace(35.0, 225.0, 400)
    fig, ax = plt.subplots(figsize=(9.0, 4.8))

    for (label, V), color in zip(paths_dict.items(), colors):
        v_T = V[:, -1]
        if np.std(v_T) < 1e-9:
            ax.axvline(
                v_T[0], color=color, linestyle="--", linewidth=2.0, label=f"{label} ({v_T[0]:.2f})"
            )
        else:
            in_range = v_T[(v_T >= 35.0) & (v_T <= 225.0)]
            ax.hist(in_range, bins=55, density=True, alpha=0.18, color=color, edgecolor="none")
            ax.plot(x_grid, gaussian_kde(in_range)(x_grid), color=color, linewidth=2.2, label=label)

    ax.set_xlim(35.0, 225.0)
    ax.set_title(r"Terminal Wealth Distributions $V_T$ Across 10,000 Shared Market Paths")
    ax.set_xlabel(r"Terminal Wealth $V_T$")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_theta_sensitivity(
    params: BlackScholesParams,
    out_path: Path,
    v0: float = 100.0,
    T: float = 1.0,
    n_paths: int = 10_000,
    seed: int = 42,
) -> None:
    """Save two-panel sensitivity plot: (1) pi*(theta) regimes, (2) return vs. drawdown."""
    thetas_dense = np.linspace(-5.0, 0.5, 150)
    pi_dense, _ = theta_sensitivity(params, thetas_dense)

    thetas_mc = np.array([-4.0, -2.0, -1.0, -0.5, 0.0, 0.3, 0.5])
    mkt = simulate_gbm_paths(params, T=T, n_steps=252, n_paths=n_paths, seed=seed)
    mean_ret, mean_mdd = [], []
    for th in thetas_mc:
        sim = simulate_wealth(
            params, optimal_weight(params, float(th)), v0=v0, T=T, n_steps=252, n_paths=n_paths, dW=mkt.dW
        )
        mean_ret.append(100.0 * (sim.V[:, -1].mean() / v0 - 1.0))
        mean_mdd.append(100.0 * compute_max_drawdown(sim.V).mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6))

    ax1.axvspan(-5.0, 0.0, color="#4C78A8", alpha=0.07, label=r"Risk-Averse ($\theta < 0$)")
    ax1.axvspan(0.0, 0.5, color="#E45756", alpha=0.08, label=r"Risk-Tolerant ($0 < \theta < 1$)")
    ax1.plot(thetas_dense, pi_dense, color="#183E70", linewidth=2.4, label=r"Optimal Weight $\pi^*(\theta)$")
    ax1.axvline(0.0, color="#555555", linestyle=":", linewidth=1.3, label=r"Kelly ($\theta = 0$)")
    ax1.axhline(1.0, color="#888888", linestyle="--", linewidth=1.1, label=r"100% Equity ($\pi = 1$)")
    ax1.set_xlim(-5.0, 0.55)
    ax1.set_xlabel(r"Risk-Sensitivity Parameter $\theta$")
    ax1.set_ylabel(r"Optimal Risky Weight $\pi^*$")
    ax1.set_title(r"Optimal Allocation $\pi^*(\theta)$ Across Risk Regimes")
    ax1.legend(frameon=False, loc="upper left", fontsize=8.5)

    ax2.plot(mean_mdd, mean_ret, marker="o", color="#183E70", linewidth=2.2)
    for th, dd, ret in zip(thetas_mc, mean_mdd, mean_ret):
        ax2.annotate(rf"$\theta={th:g}$", (dd, ret), textcoords="offset points", xytext=(7, -4), fontsize=8.5)
    ax2.set_xlim(0.0, max(mean_mdd) * 1.16)
    ax2.set_xlabel("Mean Maximum Drawdown (%)")
    ax2.set_ylabel("Mean 1-Year Return (%)")
    ax2.set_title(r"Return vs. Drawdown Frontier Across $\theta$")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_hjb_convergence(
    params: BlackScholesParams,
    out_path: Path,
    v0: float = 100.0,
    T: float = 1.0,
) -> None:
    """Save log-log convergence plot of Crank-Nicolson HJB policy error vs. grid size N."""
    grid_sizes = np.array([50, 100, 200, 400])
    thetas = [-2.0, -1.0, 0.0, 0.5]
    colors = ["#183E70", "#2CA02C", "#F58518", "#D62728"]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for th, color in zip(thetas, colors):
        pi_ex = optimal_weight(params, th)
        errs = []
        for n in grid_sizes:
            res = solve_hjb(params, theta=th, T=T, n_v=int(n), n_t=int(n), scheme="crank_nicolson")
            errs.append(abs(res.policy_at(v0) - pi_ex))
        ax.loglog(grid_sizes, errs, marker="o", linewidth=2.2, color=color, label=rf"$\theta = {th:g}$")

    ref = 2.0e-3 * (grid_sizes / grid_sizes[0]) ** (-2.0)
    ax.loglog(grid_sizes, ref, linestyle="--", color="black", alpha=0.65, label=r"Reference $O(N^{-2})$")

    ax.set_xticks(grid_sizes)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.minorticks_off()
    ax.set_title(r"Crank-Nicolson HJB Solver Convergence (Policy Error at $v_0 = 100$)")
    ax.set_xlabel(r"Grid Size $N$ ($N_v = N_t = N$)")
    ax.set_ylabel(r"$|\pi^*_{\mathrm{FD}}(0, v_0) - \pi^*_{\mathrm{exact}}|$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    """Run all benchmark experiments and save figures to figures/."""
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    params = BlackScholesParams(r=0.03, mu=0.08, sigma=0.20)
    theta_true = -1.0

    summary_df, paths_dict, t = run_strategy_comparison(params, theta_true=theta_true)
    print("\n=== Monte Carlo Strategy Comparison (10,000 Shared Paths, theta = -1.0) ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    opt_key = next(iter(paths_dict))
    plot_monte_carlo_paths(t, paths_dict[opt_key], params, theta_true, fig_dir / "monte_carlo_paths.png")
    plot_wealth_distributions(paths_dict, fig_dir / "wealth_distributions.png")
    plot_theta_sensitivity(params, fig_dir / "theta_sensitivity.png")
    plot_hjb_convergence(params, fig_dir / "hjb_convergence.png")
    print(f"\nSaved 4 figures to {fig_dir.resolve()}")


if __name__ == "__main__":
    main()
