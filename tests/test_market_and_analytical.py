"""Unit tests for the Black-Scholes market simulator and analytical benchmark."""

from __future__ import annotations

import numpy as np
import pytest

from src.analytical import (
    constant_weight_growth_rate,
    empirical_certainty_equivalent,
    optimal_growth_rate,
    optimal_weight,
    theta_sensitivity,
    value_function,
)
from src.market import BlackScholesParams, simulate_gbm_paths, simulate_wealth


@pytest.mark.parametrize("method", ["euler", "exact"])
def test_gbm_moments_match_theory(method: str) -> None:
    params = BlackScholesParams(r=0.03, mu=0.08, sigma=0.20)
    s0, T = 100.0, 1.0
    sim = simulate_gbm_paths(
        params, s0=s0, T=T, n_steps=252, n_paths=20_000, method=method, seed=42
    )

    expected_mean = s0 * np.exp(params.mu * T)
    sample_mean = sim.S[:, -1].mean()
    assert abs(sample_mean - expected_mean) / expected_mean < 0.01

    log_ret = np.log(sim.S[:, -1] / s0)
    assert abs(log_ret.var() - (params.sigma**2) * T) < 0.003


def test_common_random_numbers_and_param_validation() -> None:
    with pytest.raises(ValueError):
        BlackScholesParams(sigma=0.0)
    with pytest.raises(ValueError):
        BlackScholesParams(sigma=-0.1)

    params = BlackScholesParams()
    sim1 = simulate_gbm_paths(params, n_steps=50, n_paths=500, seed=7)
    sim2 = simulate_gbm_paths(params, n_steps=50, n_paths=500, dW=sim1.dW)
    np.testing.assert_allclose(sim1.S, sim2.S)


def test_wealth_positivity_and_strategy_dispatch() -> None:
    params = BlackScholesParams()
    pi = 0.75
    n_steps, n_paths = 100, 1_000

    w_scalar = simulate_wealth(
        params, strategy=pi, v0=100.0, n_steps=n_steps, n_paths=n_paths, seed=123
    )
    w_array = simulate_wealth(
        params, strategy=np.full(n_steps, pi), v0=100.0, n_steps=n_steps, n_paths=n_paths, seed=123
    )
    w_callable = simulate_wealth(
        params, strategy=lambda t, v: pi, v0=100.0, n_steps=n_steps, n_paths=n_paths, seed=123
    )

    assert np.all(w_scalar.V > 0.0)
    np.testing.assert_allclose(w_scalar.V, w_array.V)
    np.testing.assert_allclose(w_scalar.V, w_callable.V)


def test_optimal_weight_and_theta_regimes() -> None:
    params = BlackScholesParams(r=0.03, mu=0.08, sigma=0.20)
    thetas = np.array([-5.0, -2.0, -1.0, 0.0, 0.5])
    pis, lams = theta_sensitivity(params, thetas)

    # More negative theta => lower risky allocation; theta=0 => Kelly weight (mu-r)/sigma^2
    assert np.all(np.diff(pis) > 0.0)
    assert np.all(np.diff(lams) > 0.0)
    assert np.isclose(optimal_weight(params, 0.0), params.excess_return / params.sigma**2)

    with pytest.raises(ValueError):
        optimal_weight(params, 1.0)
    with pytest.raises(ValueError):
        optimal_weight(params, 1.5)


@pytest.mark.parametrize("theta", [-3.0, -1.0, 0.0, 0.4])
def test_optimal_weight_maximizes_growth_rate(theta: float) -> None:
    params = BlackScholesParams()
    pi_star = optimal_weight(params, theta)
    lam_star = optimal_growth_rate(params, theta)

    assert np.isclose(constant_weight_growth_rate(params, theta, pi_star), lam_star)
    assert constant_weight_growth_rate(params, theta, pi_star - 0.1) < lam_star
    assert constant_weight_growth_rate(params, theta, pi_star + 0.1) < lam_star


@pytest.mark.parametrize("theta", [-2.0, -0.5, 0.0, 0.5])
def test_monte_carlo_matches_analytical_value_function(theta: float) -> None:
    params = BlackScholesParams(r=0.03, mu=0.08, sigma=0.20)
    v0, T = 100.0, 1.0
    pi_star = optimal_weight(params, theta)

    sim = simulate_wealth(
        params, strategy=pi_star, v0=v0, T=T, n_steps=252, n_paths=20_000, seed=42
    )
    w_exact = value_function(0.0, np.log(v0), T, params, theta)
    w_mc = empirical_certainty_equivalent(sim.V[:, -1], theta)

    assert abs(w_mc - w_exact) < 0.01


def test_logsumexp_numerical_stability_extreme_theta() -> None:
    # Naive V_T ** (-50) for V_T ~ 1000 underflows float64 to 0.0; logsumexp must stay finite.
    params = BlackScholesParams()
    sim = simulate_wealth(params, strategy=0.05, v0=1_000.0, n_steps=50, n_paths=500, seed=99)
    ce = empirical_certainty_equivalent(sim.V[:, -1], theta=-50.0)
    assert np.isfinite(ce)
