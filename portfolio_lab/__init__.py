"""portfolio-lab: portfolio analytics on seeded synthetic GBM data.

Educational project. Synthetic data only -- not investment advice.
"""

from .frontier import (
    equal_weights,
    global_minimum_variance_weights,
    pareto_frontier,
    random_portfolios,
)
from .metrics import (
    annualised_return,
    annualised_volatility,
    covariance_matrix,
    max_drawdown,
    metrics_summary,
    portfolio_returns,
    sharpe_ratio,
    simple_returns,
    sortino_ratio,
    var_historical,
    var_parametric,
)
from .prices import AssetSpec, default_correlation, default_universe, generate_prices
from .rebalance import simulate_rebalancing

__version__ = "0.1.0"

__all__ = [
    "AssetSpec",
    "annualised_return",
    "annualised_volatility",
    "covariance_matrix",
    "default_correlation",
    "default_universe",
    "equal_weights",
    "generate_prices",
    "global_minimum_variance_weights",
    "max_drawdown",
    "metrics_summary",
    "pareto_frontier",
    "portfolio_returns",
    "random_portfolios",
    "sharpe_ratio",
    "simple_returns",
    "simulate_rebalancing",
    "sortino_ratio",
    "var_historical",
    "var_parametric",
]
