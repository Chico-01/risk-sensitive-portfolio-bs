# Risk-Sensitive Portfolio Optimization in a Black–Scholes Market

Continuous-time risk-sensitive portfolio optimization under the physical probability measure $\mathbb{P}$: closed-form analytical benchmarks, an independent Crank–Nicolson finite-difference Hamilton–Jacobi–Bellman (HJB) PDE solver, and 10,000-path Monte Carlo verification.

## Mathematical Formulation

Consider a frictionless Black–Scholes market under $\mathbb{P}$ with a risk-free bond $dB_t = r B_t\,dt$ and a risky asset $dS_t = \mu S_t\,dt + \sigma S_t\,dW_t$. Investing fraction $\pi_t$ of wealth $V_t$ in the risky asset yields the self-financing log-wealth SDE ($X_t = \ln V_t$):

$$dX_t = \left(r + \pi_t(\mu - r) - \frac{1}{2}\pi_t^2\sigma^2\right)dt + \pi_t\sigma\,dW_t$$

Over a finite horizon $T > 0$, we maximize the risk-sensitive certainty-equivalent criterion parameterized by $\theta < 1$:

$$J(t, x; \pi) = \frac{1}{\theta}\ln \mathbb{E}_{t,x}\left[e^{\theta X_T}\right] = \mathbb{E}_{t,x}[X_T] + \frac{\theta}{2}\mathrm{Var}_{t,x}(X_T) + O(\theta^2)$$


- **$\theta < 0$ (Risk-Averse):** penalizes log-wealth variance and left-tail crashes ($\pi^* < \pi_{\text{Kelly}}$).
- **$\theta \to 0$ (Kelly / Log-Utility):** maximizes expected compound log-growth $\mathbb{E}[\ln V_T]$.
- **$0 < \theta < 1$ (Risk-Tolerant):** more aggressive than Kelly while remaining concave in $V_T$.

### Closed-Form Ground Truth vs. Numerical HJB PDE

Solving the HJB PDE yields the exact benchmark:

$$\pi^*(\theta) = \frac{\mu - r}{(1 - \theta)\sigma^2}, \qquad w(t, x) = x + \left(r + \frac{(\mu - r)^2}{2(1 - \theta)\sigma^2}\right)(T - t)$$

Independently, `src/hjb_solver.py` solves the wealth-space HJB PDE backward in time on a uniform $(t, v)$ grid using a **Crank–Nicolson** (or fully implicit) tridiagonal finite-difference scheme—recovering $\pi^*(t, v)$ purely from numerical grid derivatives without using the closed-form formula.

## Key Results

### 1. HJB Finite-Difference Convergence

Doubling grid resolution $N = N_v = N_t \in \{50, 100, 200, 400\}$ cuts policy recovery error $\vert{}\pi^*_{\text{FD}}(0, v_0) - \pi^*\vert{}$ by an exact factor of $4.0$, confirming textbook second-order $O(N^{-2})$ convergence across all $\theta$ regimes:

<img src="figures/hjb_convergence.png" alt="Crank-Nicolson HJB Solver Convergence" width="100%">

### 2. Monte Carlo Benchmarks ($N = 10{,}000$ Shared Paths, $\theta = -1.0$)

Baseline market: $r = 3\%$, $\mu = 8\%$, $\sigma = 20\%$, $V_0 = 100$, $T = 1\text{ yr}$.

| Strategy | Mean $V_T$ | Median $V_T$ | 5th Pct $V_T$ | CE Log-Wealth | Sharpe | Mean Max DD |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Optimal ($\theta = -1$, $\pi^* = 0.625$)** | **106.43** | **105.55** | **85.95** | **4.6519** | **0.2588** | **11.77%** |
| 50/50 Constant Mix ($\pi = 0.50$) | 105.75 | 105.17 | 89.23 | 4.6511 | 0.2588 | 9.34% |
| Pure Risk-Free Bond ($\pi = 0.00$) | 103.05 | 103.05 | 103.05 | 4.6352 | 0.0000 | 0.00% |
| Misspecified ($\theta = 0.4$, $\pi = 2.08$) | 114.82 | 105.04 | 52.96 | 4.5697 | 0.2587 | 36.28% |

> Notice the trap of maximizing raw mean wealth: the misspecified over-levered strategy achieves the highest mean $V_T$ ($114.82$), yet its 5th-percentile tail crashes to $52.96$, mean max drawdown triples to $36.28\%$, and its true certainty-equivalent score ($4.5697$) falls **below** holding 100% risk-free cash ($4.6352$).

<img src="figures/monte_carlo_paths.png" alt="Monte Carlo Wealth Paths" width="100%">

<img src="figures/wealth_distributions.png" alt="Terminal Wealth Distributions" width="100%">

<img src="figures/theta_sensitivity.png" alt="Theta Sensitivity and Drawdown Frontier" width="100%">

## Quickstart

### 1. Clone & Create Virtual Environment

```bash
git clone [https://github.com/Chico-01/risk-sensitive-portfolio-bs.git](https://github.com/Chico-01/risk-sensitive-portfolio-bs.git)
cd risk-sensitive-portfolio-bs
python -m venv .venv
```

### 2. Activate Environment & Install Dependencies


#### Windows Powershell:
```powershell
.\.venv\Scripts\Activate.ps1
```
#### macOS/Linus:
```macOS
source .venv/bin/activate
```
#### Installing dependencies:
```
pip install -r requirements.txt
```

### 3. Run All 25 Unit & HJB Convergence Tests

```bash
python -m pytest -v
```

### 4. Regenerate Summary Table & All 4 Figures

```bash
python -m src.experiments
```

### Using Your Own Market & Portfolio Parameters

```python
from src.market import BlackScholesParams, simulate_wealth
from src.analytical import optimal_weight
from src.hjb_solver import solve_hjb

# Example: custom market (r = 6.5%, mu = 12%, sigma = 16%), 5-year horizon, conservative theta = -2
my_market = BlackScholesParams(r=0.065, mu=0.12, sigma=0.16)
pi_star = optimal_weight(my_market, theta=-2.0)

# Solve HJB PDE numerically and simulate wealth using the recovered feedback policy
hjb = solve_hjb(my_market, theta=-2.0, T=5.0, v_min=1e5, v_max=2e6)
sim = simulate_wealth(my_market, strategy=hjb.policy_callable(), v0=500_000, T=5.0, seed=42)
```

## Repository Structure

```text
risk-sensitive-portfolio-bs/
├── src/
│   ├── market.py                  # Black-Scholes GBM & self-financing wealth simulator
│   ├── analytical.py              # Closed-form pi*(theta), w(t, x), log-sum-exp CE estimator
│   ├── hjb_solver.py              # Crank-Nicolson & implicit finite-difference HJB PDE solver
│   └── experiments.py             # 10,000-path Monte Carlo benchmarks & figure generation
├── tests/
│   ├── test_market_and_analytical.py
│   └── test_hjb_convergence.py    # Automated O(N^-2) HJB convergence & integration tests
├── notebooks/
│   └── results_walkthrough.ipynb  # Interactive results walkthrough
├── docs/
│   └── research_brief.tex         # LaTeX derivations and technical brief
├── figures/                       # Generated publication-grade plots
└── requirements.txt
```

## Scope & Future Extensions

This repository models a single risky asset and risk-free bond with constant $(r, \mu, \sigma)$ and zero transaction costs. The numerical HJB engine in `src/hjb_solver.py` is structured as a foundation for extending to **Markov regime-switching markets** (where closed-form solutions break down) and transaction-cost bands.

## References

- R. C. Merton (1971), *Optimum consumption and portfolio rules in a continuous-time model*, Journal of Economic Theory.
- T. R. Bielecki & S. R. Pliska (2003), *Economic properties of the risk sensitive criterion for portfolio management*, Review of Accounting and Finance.
- W. H. Fleming & S. J. Sheu (2002), *Risk-sensitive control and an optimal investment model II*, Annals of Applied Probability.
- S. E. Shreve (2004), *Stochastic Calculus for Finance II: Continuous-Time Models*, Springer.
- B. Øksendal (2003), *Stochastic Differential Equations: An Introduction with Applications* (6th ed., Ch. 11), Springer.
- P. Kempthorne, V. Strela & J. Xia (2024), *Topics in Mathematics with Applications in Finance (MIT 18.642 Lecture Notes)*.
