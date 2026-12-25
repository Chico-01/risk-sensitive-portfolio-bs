"""Black-Scholes market and portfolio wealth simulation.

Simulates a frictionless Black-Scholes market under the physical measure P:
    dB_t = r * B_t dt
    dS_t = mu * S_t dt + sigma * S_t dW_t

and tracks self-financing portfolio wealth V_t under an arbitrary allocation
strategy pi_t (fraction of wealth invested in the risky asset).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

StrategyInput = float | np.ndarray | Callable[[float, np.ndarray], float | np.ndarray]


@dataclass(frozen=True)
class BlackScholesParams:
    """Parameters of a single-risky-asset Black-Scholes market under P."""

    r: float = 0.03
    mu: float = 0.08
    sigma: float = 0.20

    def __post_init__(self) -> None:
        if self.sigma <= 0.0:
            raise ValueError(f"Volatility sigma must be positive, got {self.sigma}.")

    @property
    def excess_return(self) -> float:
        """Risk premium"""
        return self.mu - self.r

    @property
    def sharpe_ratio(self) -> float:
        """Instantaneous Sharpe ratio"""
        return self.excess_return / self.sigma


@dataclass(frozen=True)
class MarketSimulation:
    """Container for simulated Black-Scholes asset paths."""

    t: np.ndarray   # Shape: (n_steps + 1,)
    S: np.ndarray   # Shape: (n_paths, n_steps + 1)
    B: np.ndarray   # Shape: (n_steps + 1,)
    dW: np.ndarray  # Shape: (n_paths, n_steps)
    dt: float


@dataclass(frozen=True)
class WealthSimulation:
    """Container for simulated portfolio wealth paths."""

    t: np.ndarray        # Shape: (n_steps + 1,)
    V: np.ndarray        # Shape: (n_paths, n_steps + 1)
    log_V: np.ndarray    # Shape: (n_paths, n_steps + 1)
    weights: np.ndarray  # Shape: (n_paths, n_steps)
    dt: float


def simulate_gbm_paths(
    params: BlackScholesParams,
    s0: float = 100.0,
    T: float = 1.0,
    n_steps: int = 252,
    n_paths: int = 10_000,
    method: Literal["euler", "exact"] = "euler",
    seed: int | None = None,
    dW: np.ndarray | None = None,
) -> MarketSimulation:
    """Simulate risky asset S_t and risk-free bond B_t on [0, T].

    Parameters
    ----------
    params : BlackScholesParams
        Market parameters (r, mu, sigma).
    s0 : float
        Initial risky asset price (must be positive).
    T : float
        Investment horizon in years (must be positive).
    n_steps : int
        Number of uniform time steps.
    n_paths : int
        Number of Monte Carlo paths.
    method : {"euler", "exact"}
        "euler" uses Euler-Maruyama discretization; 
        "exact" uses the exact log-normal transition of Geometric Brownian Motion.
    seed : int | None
        Optional random seed for reproducibility (ignored if dW is provided).
    dW : np.ndarray | None
        Optional pre-generated Brownian increments of shape (n_paths, n_steps).

    Returns
    -------
    MarketSimulation
        Time grid, risky asset paths, bond curve, increments, and dt.
    """
    if s0 <= 0.0:
        raise ValueError(f"Initial price s0 must be positive, got {s0}.")
    if T <= 0.0 or n_steps <= 0 or n_paths <= 0:
        raise ValueError("T, n_steps, and n_paths must all be positive.")

    dt = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)

    if dW is None:
        rng = np.random.default_rng(seed)
        dW = rng.normal(loc=0.0, scale=np.sqrt(dt), size=(n_paths, n_steps))
    else:
        dW = np.asarray(dW, dtype=float)
        if dW.shape != (n_paths, n_steps):
            raise ValueError(f"dW must have shape {(n_paths, n_steps)}, got {dW.shape}.")

    S = np.empty((n_paths, n_steps + 1), dtype=float)
    S[:, 0] = s0

    if method == "euler":
        for k in range(n_steps):
            S[:, k + 1] = S[:, k] * (1.0 + params.mu * dt + params.sigma * dW[:, k])
    elif method == "exact":
        log_increments = (params.mu - 0.5 * params.sigma**2) * dt + params.sigma * dW
        S[:, 1:] = s0 * np.exp(np.cumsum(log_increments, axis=1))
    else:
        raise ValueError(f"Unknown method '{method}'. Expected 'euler' or 'exact'.")

    B = np.exp(params.r * t)
    return MarketSimulation(t=t, S=S, B=B, dW=dW, dt=dt)


def _evaluate_strategy(
    strategy: StrategyInput,
    step_idx: int,
    t_k: float,
    v_k: np.ndarray,
    n_paths: int,
) -> np.ndarray:
    """Resolve scalar, time-indexed, or state-feedback strategy into shape (n_paths,)."""
    if callable(strategy):
        pi = np.asarray(strategy(t_k, v_k), dtype=float)
    elif isinstance(strategy, np.ndarray):
        pi = np.asarray(strategy[step_idx], dtype=float)
    else:
        pi = np.asarray(strategy, dtype=float)

    return np.broadcast_to(pi, (n_paths,)).copy()


def simulate_wealth(
    params: BlackScholesParams,
    strategy: StrategyInput,
    v0: float = 1.0,
    T: float = 1.0,
    n_steps: int = 252,
    n_paths: int = 10_000,
    method: Literal["log_euler", "euler"] = "log_euler",
    seed: int | None = None,
    dW: np.ndarray | None = None,
) -> WealthSimulation:
    """Simulate self-financing portfolio wealth V_t under strategy pi_t.

    Parameters
    ----------
    params : BlackScholesParams
        Market parameters (r, mu, sigma).
    strategy : float | np.ndarray | Callable[[float, np.ndarray], float | np.ndarray]
        Constant weight, 1D schedule of length n_steps, or feedback policy pi(t, V_t) returning a scalar or array of shape (n_paths,).
    v0 : float
        Initial wealth (must be positive).
    T : float
        Investment horizon in years.
    n_steps : int
        Number of uniform time steps.
    n_paths : int
        Number of Monte Carlo paths.
    method : {"log_euler", "euler"}
        "log_euler" discretizes d(ln V_t) (guarantees V_t > 0 and is exact for constant pi); 
        "euler" applies Euler-Maruyama directly to dV_t.
    seed : int | None
        Optional random seed (ignored if dW is provided).
    dW : np.ndarray | None
        Optional shared Brownian increments of shape (n_paths, n_steps) for variance-reduced strategy comparisons (common random numbers).

    Returns
    -------
    WealthSimulation
        Time grid, wealth paths V_t, log-wealth paths ln(V_t), weights, and dt.
    """
    if v0 <= 0.0:
        raise ValueError(f"Initial wealth v0 must be positive, got {v0}.")
    if T <= 0.0 or n_steps <= 0 or n_paths <= 0:
        raise ValueError("T, n_steps, and n_paths must all be positive.")

    dt = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)

    if dW is None:
        rng = np.random.default_rng(seed)
        dW = rng.normal(loc=0.0, scale=np.sqrt(dt), size=(n_paths, n_steps))
    else:
        dW = np.asarray(dW, dtype=float)
        if dW.shape != (n_paths, n_steps):
            raise ValueError(f"dW must have shape {(n_paths, n_steps)}, got {dW.shape}.")

    V = np.empty((n_paths, n_steps + 1), dtype=float)
    log_V = np.empty((n_paths, n_steps + 1), dtype=float)
    weights = np.empty((n_paths, n_steps), dtype=float)

    V[:, 0] = v0
    log_V[:, 0] = np.log(v0)

    excess = params.excess_return
    sigma = params.sigma
    sigma_sq = sigma**2

    if method == "log_euler":
        for k in range(n_steps):
            pi_k = _evaluate_strategy(strategy, k, t[k], V[:, k], n_paths)
            weights[:, k] = pi_k
            drift = params.r + pi_k * excess - 0.5 * (pi_k**2) * sigma_sq
            log_V[:, k + 1] = log_V[:, k] + drift * dt + pi_k * sigma * dW[:, k]
            V[:, k + 1] = np.exp(log_V[:, k + 1])
    elif method == "euler":
        for k in range(n_steps):
            pi_k = _evaluate_strategy(strategy, k, t[k], V[:, k], n_paths)
            weights[:, k] = pi_k
            growth = 1.0 + (params.r + pi_k * excess) * dt + pi_k * sigma * dW[:, k]
            V[:, k + 1] = np.maximum(V[:, k] * growth, 1e-12)
            log_V[:, k + 1] = np.log(V[:, k + 1])
    else:
        raise ValueError(f"Unknown method '{method}'. Expected 'log_euler' or 'euler'.")

    return WealthSimulation(t=t, V=V, log_V=log_V, weights=weights, dt=dt)
