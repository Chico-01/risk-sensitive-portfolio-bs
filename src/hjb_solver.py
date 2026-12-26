"""Finite-difference solver for the risk-sensitive HJB PDE in wealth space.

Solves backward from t = T to t = 0:
    u_t + sup_pi { v * (r + pi * (mu - r)) * u_v + 0.5 * v^2 * pi^2 * sigma^2 * u_vv } = 0
with terminal condition:
    u(T, v) = v^theta / theta   (theta < 1, theta != 0)
    u(T, v) = ln(v)             (theta = 0)

recovers the optimal feedback control pi*(t, v) purely from finite-difference
derivatives (without using the closed-form analytical solution), and maps u(t, v)
back to certainty-equivalent log-wealth w(t, ln v).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy.linalg import solve_banded

from .market import BlackScholesParams


@dataclass(frozen=True)
class HJBResult:
    """Container for the numerical HJB PDE solution on a (t, v) grid."""

    t: np.ndarray     # Shape: (n_t + 1,)
    v: np.ndarray     # Shape: (n_v,)
    u: np.ndarray     # Shape: (n_t + 1, n_v) — expected utility value function
    w: np.ndarray     # Shape: (n_t + 1, n_v) — certainty-equivalent log-wealth
    pi: np.ndarray    # Shape: (n_t, n_v)     — optimal feedback control pi*(t_k, v_i)
    theta: float
    scheme: str
    dt: float
    dv: float

    def value_at(self, v0: float, t_idx: int = 0) -> float:
        """Interpolate certainty-equivalent value w(t_k, ln v0)."""
        return float(np.interp(v0, self.v, self.w[t_idx, :]))

    def policy_at(self, v0: float, t_idx: int = 0) -> float:
        """Interpolate numerical optimal weight pi*(t_k, v0)."""
        return float(np.interp(v0, self.v, self.pi[t_idx, :]))

    def policy_callable(self) -> Callable[[float, np.ndarray], np.ndarray]:
        """Return a feedback policy pi(t, V_t) compatible with simulate_wealth."""
        t_steps = self.t[:-1]
        v_grid = self.v
        pi_grid = self.pi

        def _policy(t_val: float, v_arr: np.ndarray) -> np.ndarray:
            idx = int(np.clip(np.searchsorted(t_steps, t_val, side="right") - 1, 0, len(t_steps) - 1))
            return np.interp(v_arr, v_grid, pi_grid[idx, :])

        return _policy


def _policy_from_grid(
    u_curr: np.ndarray,
    v: np.ndarray,
    dv: float,
    excess_return: float,
    sigma_sq: float,
    pi_bounds: tuple[float, float],
) -> np.ndarray:
    """Recover pointwise optimal control pi*(t, v_i) from central FD derivatives."""
    u_v = (u_curr[2:] - u_curr[:-2]) / (2.0 * dv)
    u_vv = (u_curr[2:] - 2.0 * u_curr[1:-1] + u_curr[:-2]) / (dv**2)

    # Enforce strict concavity guard before dividing by u_vv
    u_vv_safe = np.minimum(u_vv, -1e-12)
    pi_int = -excess_return * u_v / (sigma_sq * v[1:-1] * u_vv_safe)
    pi_int = np.clip(pi_int, pi_bounds[0], pi_bounds[1])

    pi_full = np.empty_like(v)
    pi_full[1:-1] = pi_int
    pi_full[0] = pi_int[0]
    pi_full[-1] = pi_int[-1]
    return pi_full


def solve_hjb(
    params: BlackScholesParams,
    theta: float,
    T: float = 1.0,
    v_min: float = 20.0,
    v_max: float = 300.0,
    n_v: int = 200,
    n_t: int = 200,
    scheme: Literal["crank_nicolson", "implicit"] = "crank_nicolson",
    pi_bounds: tuple[float, float] = (-5.0, 5.0),
    tol: float = 1e-10,
) -> HJBResult:
    """Solve the risk-sensitive HJB PDE on a uniform (t, v) finite-difference grid.

    Parameters
    ----------
    params : BlackScholesParams
        Market parameters (r, mu, sigma).
    theta : float
        Risk-sensitivity parameter (must satisfy theta < 1.0).
    T : float
        Investment horizon in years.
    v_min, v_max : float
        Lower and upper wealth boundaries (0 < v_min < v_max).
    n_v : int
        Number of spatial wealth grid points (>= 5).
    n_t : int
        Number of backward time steps (>= 1).
    scheme : {"crank_nicolson", "implicit"}
        Time-discretization scheme ("crank_nicolson" is 2nd-order in time;
        "implicit" is 1st-order fully implicit Euler).
    pi_bounds : tuple[float, float]
        Admissible control interval [pi_min, pi_max] for numerical safety.
    tol : float
        Threshold below which |theta| is treated as the log-utility limit (theta = 0).

    Returns
    -------
    HJBResult
        Solved grids (t, v, u, w, pi) and interpolation helpers.
    """
    if theta >= 1.0:
        raise ValueError(f"theta must be strictly less than 1.0, got {theta}.")
    if v_min <= 0.0 or v_max <= v_min:
        raise ValueError(f"Require 0 < v_min < v_max, got ({v_min}, {v_max}).")
    if n_v < 5 or n_t < 1 or T <= 0.0:
        raise ValueError("Require n_v >= 5, n_t >= 1, and T > 0.")
    if scheme == "crank_nicolson":
        alpha = 0.5
    elif scheme == "implicit":
        alpha = 1.0
    else:
        raise ValueError(f"Unknown scheme '{scheme}'. Expected 'crank_nicolson' or 'implicit'.")

    v = np.linspace(v_min, v_max, n_v)
    dv = float(v[1] - v[0])
    dt = float(T / n_t)
    t_grid = np.linspace(0.0, T, n_t + 1)

    is_log_utility = abs(theta) < tol
    u = np.log(v) if is_log_utility else (v**theta) / theta

    u_grid = np.empty((n_t + 1, n_v), dtype=float)
    pi_grid = np.empty((n_t, n_v), dtype=float)
    u_grid[-1, :] = u

    excess = params.excess_return
    sigma_sq = params.sigma**2

    for k in range(n_t - 1, -1, -1):
        pi_k = _policy_from_grid(u, v, dv, excess, sigma_sq, pi_bounds)
        pi_grid[k, :] = pi_k

        drift = v * (params.r + pi_k * excess)
        diff = 0.5 * (v**2) * (pi_k**2) * sigma_sq

        a = np.zeros(n_v, dtype=float)  # sub-diagonal
        b = np.zeros(n_v, dtype=float)  # main diagonal
        c = np.zeros(n_v, dtype=float)  # super-diagonal

        # Interior nodes: 2nd-order central differences
        a[1:-1] = diff[1:-1] / (dv**2) - drift[1:-1] / (2.0 * dv)
        b[1:-1] = -2.0 * diff[1:-1] / (dv**2)
        c[1:-1] = diff[1:-1] / (dv**2) + drift[1:-1] / (2.0 * dv)

        # Natural homogeneity boundary conditions of the utility function U(v)
        # (uses only theta and current numerical pi_k, never analytical pi* or lambda*)
        if is_log_utility:
            src_0 = params.r + pi_k[0] * excess - 0.5 * (pi_k[0] ** 2) * sigma_sq
            src_N = params.r + pi_k[-1] * excess - 0.5 * (pi_k[-1] ** 2) * sigma_sq
        else:
            b[0] = (
                theta * (params.r + pi_k[0] * excess)
                + 0.5 * (pi_k[0] ** 2) * sigma_sq * theta * (theta - 1.0)
            )
            b[-1] = (
                theta * (params.r + pi_k[-1] * excess)
                + 0.5 * (pi_k[-1] ** 2) * sigma_sq * theta * (theta - 1.0)
            )
            src_0 = 0.0
            src_N = 0.0

        # Assemble RHS: (I + (1 - alpha) * dt * L) u^n + dt * src
        rhs = u.copy()
        if alpha < 1.0:
            Lu = b * u
            Lu[1:] += a[1:] * u[:-1]
            Lu[:-1] += c[:-1] * u[1:]
            rhs += (1.0 - alpha) * dt * Lu
        rhs[0] += dt * src_0
        rhs[-1] += dt * src_N

        # Assemble banded matrix for (I - alpha * dt * L) u^{n+1} = rhs
        ab = np.zeros((3, n_v), dtype=float)
        ab[0, 1:] = -alpha * dt * c[:-1]   # upper diagonal
        ab[1, :] = 1.0 - alpha * dt * b    # main diagonal
        ab[2, :-1] = -alpha * dt * a[1:]   # lower diagonal

        u = solve_banded((1, 1), ab, rhs)
        u_grid[k, :] = u

    w_grid = u_grid.copy() if is_log_utility else np.log(theta * u_grid) / theta

    return HJBResult(
        t=t_grid,
        v=v,
        u=u_grid,
        w=w_grid,
        pi=pi_grid,
        theta=theta,
        scheme=scheme,
        dt=dt,
        dv=dv,
    )
