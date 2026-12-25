from __future__ import annotations

from dataclasses import dataclass
from typing import Literal 

import numpy as np

@dataclass(frozen=True)
class BlackScholesParams:
    r: float = 0.03
    mu: float = 0.08
    sigma: float = 0.20

    def __post_init(self) -> None:
        if self.sigma <= 0.0:
            raise ValueError(f"Volatility, sigma must be positive, got{self.sigma}")
    @property
    def excess_return(self) -> float:
        return self.mu - self.r
    @property
    def sharpe_ratio(self) -> float:
        return self.excess_return / self.sigma

@dataclass(frozen=True)
class MarketSimulation:
    t: np.ndarray
    S: np.ndarray
    B: np.ndarray
    dW: np.ndarray
    dt: float

def simulate_gbm_paths(
        params: BlackScholesParams,
        s0: float = 100.0,
        T: float = 1.0,
        n_steps : int = 252,
        n_paths: int = 10000,
        method: Literal["euler", "exact"] = "euler",
        seed: int | None = None,
        dW: np.ndarray | None = None,
) -> MarketSimulation:
    if s0 <= 0.0:
        raise ValueError(f"Initial price s0 must be positive, got{s0}.")
    if T <= 0.0 or n_steps <= 0 or n_paths <= 0:
        raise ValueError("T, n_steps, and n_paths must all be positive.")

    dt = T/ n_steps
    t = np.linspace(0.0, T, n_steps+1)

    if dW is None:
        rng = np.random.default_rng(seed)
        dW = rng.normal(loc=0.0, scale=np.sqrt(dt), size=(n_paths,n_steps))
    else:
        dW = np.asarray(dW, dtype=float)
        if dW.shape != (n_paths,n_steps):
            raise ValueError(f"dW must have shape {(n_paths,n_steps)}, got {dW.shape}.")

    S = np.empty((n_paths, n_steps+1), dtype=float)
    S[:,0] = s0

    if method == "euler":
        for k in range(n_steps):
            S[:,k+1] = S[:,k]*(1.0 + params.mu*dt + params.sigma*dW[:,k])
    elif method == "exact":
        log_increments = (params.mu - 0.5*params.sigma**2)*dt + params.sigma*dW
    else:
        raise ValueError(f"Unknow method '{method}'. Expected 'euler' or 'exact'.")

    B = np.exp(params.r*t)
    return MarketSimulation(t=t, S=S, B=B, dW=dW, dt=dt)