# portfolio-lab

Investment portfolio analytics lab built from scratch in Python
(numpy + matplotlib only; tests use the stdlib `unittest`).

It generates **seeded synthetic price histories** for a six-asset universe,
computes portfolio risk metrics, explores the efficient frontier, and
simulates periodic rebalancing with transaction costs.

> **Disclaimer:** all data is synthetic and generated from the model below.
> Parameters are illustrative textbook-style assumptions, not fitted to any
> real security. This project is for education and software practice —
> **not investment advice**, and nothing here is a forecast.

## What it does

| Module | Contents |
|---|---|
| `portfolio_lab/prices.py` | Correlated GBM price generation (Cholesky shocks), asset universe, correlation validation |
| `portfolio_lab/metrics.py` | Returns, annualised return/volatility, Sharpe, Sortino, max drawdown, VaR (historical + parametric), covariance/correlation |
| `portfolio_lab/frontier.py` | Random Dirichlet (long-only) frontier sampling, Pareto frontier, closed-form global minimum-variance weights |
| `portfolio_lab/rebalance.py` | Drift (buy & hold) vs periodic rebalancing with bps transaction costs, turnover accounting |
| `portfolio_lab/plotting.py` | Frontier scatter and equity/drawdown PNG plots (headless Agg) |
| `portfolio_lab/cli.py` | `generate` / `metrics` / `frontier` / `rebalance` / `plot` commands |

The default universe (annual drift `mu`, annual volatility `sigma`, all
starting at 100): US_EQ (0.09, 0.18), EM_EQ (0.11, 0.24), BOND (0.04, 0.06),
GOLD (0.06, 0.15), REIT (0.08, 0.20), COMMOD (0.07, 0.22), with a fixed
correlation matrix (equities/REITs co-move ~0.5–0.65, bonds near 0 vs
equities, gold mildly diversifying). The matrix is validated as symmetric
positive semi-definite with unit diagonal before use.

## Formulas

**Geometric Brownian motion.** With `dt = 1/252` (252 trading days/year):

```
S_{t+1} = S_t * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z),   Z ~ N(0,1)
```

The `-0.5*sigma^2` Ito correction makes `E[S_T] = S_0 * exp(mu*T)`; one-step
log returns have mean `(mu - 0.5*sigma^2)*dt` and variance `sigma^2*dt`
(both checked against simulation in the tests). Correlated shocks come from
the Cholesky factor `L` of the correlation matrix `C = L L^T`:
`Z_corr = L Z` has covariance `C`.

**Portfolio returns.** `R_t = sum_i w_i r_{i,t}` with simple daily returns
`r_{i,t} = P_{i,t}/P_{i,t-1} - 1` and weights normalised to sum to 1.
Annualised return is geometric: `(prod(1+R))^(252/n) - 1`. Annualised
volatility is `std(R, ddof=1) * sqrt(252)`.

**Sharpe ratio.** `(mean(R) - rf/252) / std(R, ddof=1) * sqrt(252)`, i.e.
annualised excess return over annualised volatility (`rf` = annual
risk-free rate, default 2%).

**Sortino ratio.** Same numerator, but the denominator is the downside
deviation `sqrt(mean(min(0, R - rf/252)^2)) * sqrt(252)` — squared
shortfalls below the target averaged over **all** observations, so upside
volatility is not penalised.

**Max drawdown.** Largest peak-to-trough fall of the equity curve
`prod(1+R)`, reported as a positive fraction.

**Value at Risk (daily, positive loss fraction).**

- Historical: `VaR_c = -percentile(R, (1-c)*100)`.
- Parametric (Gaussian): `VaR_c = -(mean(R) + std(R) * z_{1-c})`, where
  `z` is the standard-normal quantile (e.g. `z_0.05 ≈ -1.645`).

So VaR at 99% confidence is at least VaR at 95%.

**Covariance / portfolio variance.** Sample covariance `Sigma` of daily
returns (ddof=1) annualised by `*252`; portfolio variance is `w^T Sigma w`.

**Efficient frontier (sampled).** Long-only weights are drawn uniformly
from the simplex via a Dirichlet(1,…,1) distribution; each sample gives
`(sqrt(w^T Sigma w), w·mu)`. Non-dominated points (no other sample with
both lower volatility and higher return) form the sampled frontier. This
is an approximation that tightens with more samples.

**Global minimum-variance (GMV) portfolio.** Minimising `w^T Sigma w`
subject to `1^T w = 1` gives the closed form

```
w = Sigma^{-1} 1 / (1^T Sigma^{-1} 1)
```

solved here as the linear system `Sigma x = 1`, `w = x / (1^T x)`. This is
the **unconstrained** solution: weights sum to 1 but may be negative
(short positions). They are reported as-is rather than clipped, because
clipping would no longer be the true minimum-variance portfolio; a
long-only GMV would require a quadratic program. Consequently GMV variance
is ≤ equal-weight variance (asserted in tests).

**Rebalancing.** Drift = allocate once, never trade. Periodic = every `N`
trading days, trade back to target weights; cost is `cost_bps` basis points
(1 bp = 0.01%) of traded notional `sum |target$ - current$|`, deducted
from portfolio value at the rebalance close. No cost on the initial
allocation, so the gap vs the zero-cost run is pure cost drag. Taxes,
slippage and fractional-share limits are ignored.

## Run it

Requires Python 3.10+, numpy, matplotlib.

```bash
pip install -r requirements.txt

python -m portfolio_lab generate                 # universe + final prices
python -m portfolio_lab generate --output prices.csv
python -m portfolio_lab metrics                  # equal-weight risk metrics
python -m portfolio_lab metrics --weights 0.4,0.1,0.2,0.1,0.1,0.1 --risk-free 0.03
python -m portfolio_lab frontier --samples 20000 # GMV vs equal vs max-Sharpe sample
python -m portfolio_lab rebalance --every 21 --cost-bps 10
python -m portfolio_lab plot --out-dir plots     # frontier.png + equity_drawdown.png
```

Common options: `--seed` (default 42) and `--days` (default 756 = 3 years)
fully determine the synthetic history, so every run is reproducible.

## Tests

```bash
python -m unittest discover -s tests -v
```

Coverage includes: GBM seeded determinism and log-return moments vs theory,
correlation recovery, Sharpe/Sortino/max-drawdown known cases, VaR ordering
(99% ≥ 95%) and the parametric closed form, covariance symmetry/PSD, GMV
weights summing to 1 with variance ≤ equal-weight (plus a two-asset closed
form), Dirichlet long-only sampling, Pareto non-domination, rebalancing
cost drag and weight reset, and CLI smoke tests (plots/CSVs written to a
temp dir in tests, never left in the repo).
