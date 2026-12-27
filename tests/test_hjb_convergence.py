"""Convergence and verification tests for the finite-difference HJB PDE solver."""

from __future__ import annotations

import numpy as np
import pytest

from src.analytical import optimal_weight, value_function
from src.hjb_solver import solve_hjb
from src.market import BlackScholesParams, simulate_wealth


@pytest.mark.parametrize("theta", [-2.0, -1.0, 0.0, 0.5])
def test_crank_nicolson_matches_analytical(theta: float) -> None:
    params = BlackScholesParams(r=0.03, mu=0.08, sigma=0.20)
    v0, T = 100.0, 1.0

    res = solve_hjb(params, theta=theta, T=T, n_v=200, n_t=200, scheme="crank_nicolson")
    w_exact = value_function(0.0, np.log(v0), T, params, theta)
    pi_exact = optimal_weight(params, theta)

    assert abs(res.value_at(v0) - w_exact) < 5e-4
    assert abs(res.policy_at(v0) - pi_exact) < 5e-4


@pytest.mark.parametrize("theta", [-2.0, -1.0, 0.0, 0.5])
def test_second_order_policy_convergence(theta: float) -> None:
    params = BlackScholesParams(r=0.03, mu=0.08, sigma=0.20)
    v0, T = 100.0, 1.0
    pi_exact = optimal_weight(params, theta)

    errors = []
    for n in (50, 100, 200):
        res = solve_hjb(params, theta=theta, T=T, n_v=n, n_t=n, scheme="crank_nicolson")
        errors.append(abs(res.policy_at(v0) - pi_exact))

    # Doubling N should cut error by roughly 4x for a 2nd-order scheme (log2 ratio ~ 2.0)
    ratio_1 = errors[0] / errors[1]
    ratio_2 = errors[1] / errors[2]
    assert ratio_1 > 3.5
    assert ratio_2 > 3.5


def test_implicit_scheme_matches_analytical() -> None:
    params = BlackScholesParams()
    res = solve_hjb(params, theta=-1.0, T=1.0, n_v=200, n_t=200, scheme="implicit")
    assert abs(res.value_at(100.0) - value_function(0.0, np.log(100.0), 1.0, params, -1.0)) < 1e-3
    assert abs(res.policy_at(100.0) - optimal_weight(params, -1.0)) < 5e-4


def test_hjb_policy_callable_in_wealth_simulator() -> None:
    params = BlackScholesParams()
    theta = -1.0
    res = solve_hjb(params, theta=theta, T=1.0, n_v=150, n_t=150)

    w_fd = simulate_wealth(params, strategy=res.policy_callable(), v0=100.0, n_paths=500, n_steps=100, seed=7)
    w_ex = simulate_wealth(params, strategy=optimal_weight(params, theta), v0=100.0, n_paths=500, n_steps=100, seed=7)

    np.testing.assert_allclose(w_fd.V, w_ex.V, rtol=1e-3)


def test_invalid_inputs_raise() -> None:
    params = BlackScholesParams()
    with pytest.raises(ValueError):
        solve_hjb(params, theta=1.0)
    with pytest.raises(ValueError):
        solve_hjb(params, theta=-1.0, v_min=-10.0)
    with pytest.raises(ValueError):
        solve_hjb(params, theta=-1.0, n_v=3)
    with pytest.raises(ValueError):
        solve_hjb(params, theta=-1.0, scheme="invalid")
