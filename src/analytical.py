"""Closed-form analytical solutions for risk-sensitive portfolio optimization.

Risk-sensitive objective (for theta < 1):
    J(t, x; pi) = (1 / theta) * ln E_{t, x}[exp(theta * X_T)]
                = (1 / theta) * ln E_{t, x}[V_T^theta]
where X_t = ln(V_t) is log-wealth.

Sign convention:
    theta < 0       : risk-averse (penalizes log-wealth variance; pi* < Kelly)
    theta -> 0      : log-utility / Kelly criterion (pi* = (mu - r) / sigma^2)
    0 < theta < 1   : risk-tolerant relative to Kelly (pi* > Kelly, still concave in V)
    theta >= 1      : ill-posed for unconstrained pi in R (value function blows up)
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from .market import BlackScholesParams


def _validate_theta(theta: float | np.ndarray) -> np.ndarray:
    """Ensure risk-sensitivity parameter satisfies theta < 1."""
    arr = np.asarray(theta, dtype=float)
    if np.any(arr >= 1.0):
        raise ValueError(
            "Risk-sensitivity parameter theta must be strictly less than 1.0 "
            "for the unconstrained problem to remain well-posed."
        )
    return arr


def optimal_weight(params: BlackScholesParams, theta: float) -> float:
    """Closed-form optimal risky-asset weight pi* = (mu - r) / ((1 - theta) * sigma^2)."""
    _validate_theta(theta)
    return float(params.excess_return / ((1.0 - theta) * params.sigma**2))


def optimal_growth_rate(params: BlackScholesParams, theta: float) -> float:
    """Optimal certainty-equivalent growth rate lambda*(theta).

    lambda*(theta) = r + (mu - r)^2 / (2 * (1 - theta) * sigma^2)
    """
    _validate_theta(theta)
    return float(
        params.r + (params.excess_return**2) / (2.0 * (1.0 - theta) * params.sigma**2)
    )


def constant_weight_growth_rate(
    params: BlackScholesParams,
    theta: float,
    pi: float,
) -> float:
    """Exact certainty-equivalent growth rate for any constant allocation pi.

    lambda(pi; theta) = r + pi * (mu - r) - 0.5 * (1 - theta) * pi^2 * sigma^2
    Useful for benchmarking suboptimal or misspecified strategies analytically.
    """
    _validate_theta(theta)
    return float(
        params.r + pi * params.excess_return - 0.5 * (1.0 - theta) * (pi**2) * (params.sigma**2)
    )


def value_function(
    t: float | np.ndarray,
    x: float | np.ndarray,
    T: float,
    params: BlackScholesParams,
    theta: float,
) -> np.ndarray | float:
    """Exact HJB value function w(t, x) = x + lambda*(theta) * (T - t).

    Parameters
    ----------
    t : float | np.ndarray
        Current time (0 <= t <= T).
    x : float | np.ndarray
        Current log-wealth ln(V_t).
    T : float
        Terminal horizon.
    params : BlackScholesParams
        Market parameters.
    theta : float
        Risk-sensitivity parameter (theta < 1).
    """
    lam = optimal_growth_rate(params, theta)
    result = np.asarray(x, dtype=float) + lam * (T - np.asarray(t, dtype=float))
    if np.ndim(result) == 0:
        return float(result)
    return result


def empirical_certainty_equivalent(
    terminal_wealth: np.ndarray,
    theta: float,
    tol: float = 1e-10,
) -> float:
    """Numerically stable Monte Carlo estimate of (1/theta) * ln E[V_T^theta].

    Uses log-sum-exp to avoid floating-point overflow/underflow for large |theta|,
    and smoothly reduces to E[ln V_T] as theta -> 0.
    """
    _validate_theta(theta)
    V_T = np.asarray(terminal_wealth, dtype=float)
    if np.any(V_T <= 0.0):
        raise ValueError("All terminal wealth values must be strictly positive.")

    log_V_T = np.log(V_T)
    if abs(theta) < tol:
        return float(np.mean(log_V_T))

    n = log_V_T.size
    return float((logsumexp(theta * log_V_T) - np.log(n)) / theta)


def theta_sensitivity(
    params: BlackScholesParams,
    thetas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized optimal weights pi*(theta) and growth rates lambda*(theta)."""
    theta_arr = _validate_theta(thetas)
    pi_star = params.excess_return / ((1.0 - theta_arr) * params.sigma**2)
    lam_star = params.r + (params.excess_return**2) / (
        2.0 * (1.0 - theta_arr) * params.sigma**2
    )
    return pi_star, lam_star
