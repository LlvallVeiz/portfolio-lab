"""Portfolio return and risk metrics.

Conventions (used consistently everywhere, including the README):

* Returns are *simple* daily returns ``r_t = P_t / P_{t-1} - 1`` unless a
  function says "log".
* Annualisation assumes 252 trading days: volatility scales with
  ``sqrt(252)``, mean daily excess return with ``252``.
* Sharpe ratio: ``(mean(r) - rf/252) / std(r, ddof=1) * sqrt(252)``,
  i.e. annualised excess return over annualised volatility.
* Sortino ratio: like Sharpe but the denominator is the *downside
  deviation* ``sqrt(mean(min(0, r - target)^2))`` over **all**
  observations (not only the down days), annualised with ``sqrt(252)``.
  The target defaults to the daily risk-free rate.
* VaR is reported as a *positive loss fraction* at a daily horizon:
  historical VaR at confidence ``c`` is ``-percentile(r, (1-c)*100)``;
  parametric (Gaussian) VaR is ``-(mu_r + sigma_r * z_{1-c})`` where
  ``z`` is the standard-normal quantile.  So VaR(99%) >= VaR(95%).
* Max drawdown is a positive fraction: the largest peak-to-trough fall
  of the equity curve.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

from .prices import TRADING_DAYS

_NORM = NormalDist()


def _as_1d(returns: np.ndarray, name: str = "returns") -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    return arr


def simple_returns(prices: np.ndarray) -> np.ndarray:
    """Daily simple returns from a ``(days, assets)`` price matrix."""
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 2 or prices.shape[0] < 2:
        raise ValueError("prices must be 2-D with at least 2 rows")
    if np.any(prices <= 0):
        raise ValueError("prices must be positive")
    return prices[1:] / prices[:-1] - 1.0


def log_returns(prices: np.ndarray) -> np.ndarray:
    """Daily log returns ``ln(P_t / P_{t-1})`` from a price matrix."""
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 2 or prices.shape[0] < 2:
        raise ValueError("prices must be 2-D with at least 2 rows")
    if np.any(prices <= 0):
        raise ValueError("prices must be positive")
    return np.log(prices[1:] / prices[:-1])


def normalize_weights(weights: np.ndarray, n_assets: int | None = None) -> np.ndarray:
    """Validate weights and scale them to sum to exactly 1."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.size == 0:
        raise ValueError("weights must be a non-empty 1-D array")
    if n_assets is not None and w.size != n_assets:
        raise ValueError(f"expected {n_assets} weights, got {w.size}")
    total = w.sum()
    if total == 0:
        raise ValueError("weights must not sum to zero")
    return w / total


def portfolio_returns(asset_returns: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Daily portfolio returns ``R_t = sum_i w_i r_{i,t}`` (fixed weights)."""
    asset_returns = np.asarray(asset_returns, dtype=float)
    if asset_returns.ndim != 2:
        raise ValueError("asset_returns must be 2-D (days, assets)")
    w = normalize_weights(weights, asset_returns.shape[1])
    return asset_returns @ w


def annualised_return(returns: np.ndarray) -> float:
    """Geometric annualised return: ``(prod(1+r))^(252/n) - 1``."""
    r = _as_1d(returns)
    growth = float(np.prod(1.0 + r))
    if growth <= 0:
        return -1.0
    return growth ** (TRADING_DAYS / r.size) - 1.0


def annualised_volatility(returns: np.ndarray) -> float:
    """``std(r, ddof=1) * sqrt(252)`` (0 for a single observation)."""
    r = _as_1d(returns)
    if r.size < 2:
        return 0.0
    return float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: np.ndarray, risk_free_annual: float = 0.02) -> float:
    """Annualised Sharpe ratio (see module docstring for the formula)."""
    r = _as_1d(returns)
    if r.size < 2:
        return 0.0
    std = float(np.std(r, ddof=1))
    if std == 0.0:
        return 0.0
    excess_daily = float(np.mean(r)) - risk_free_annual / TRADING_DAYS
    return excess_daily / std * np.sqrt(TRADING_DAYS)


def downside_deviation(
    returns: np.ndarray, target_daily: float = 0.0, annualise: bool = True
) -> float:
    """``sqrt(mean(min(0, r - target)^2))`` over all observations."""
    r = _as_1d(returns)
    shortfall = np.minimum(0.0, r - target_daily)
    dd = float(np.sqrt(np.mean(shortfall**2)))
    return dd * np.sqrt(TRADING_DAYS) if annualise else dd


def sortino_ratio(returns: np.ndarray, risk_free_annual: float = 0.02) -> float:
    """Annualised Sortino ratio with target = daily risk-free rate."""
    r = _as_1d(returns)
    target = risk_free_annual / TRADING_DAYS
    dd = downside_deviation(r, target_daily=target, annualise=False)
    if dd == 0.0:
        return 0.0
    return (float(np.mean(r)) - target) / dd * np.sqrt(TRADING_DAYS)


def equity_curve(returns: np.ndarray, initial: float = 1.0) -> np.ndarray:
    """Equity curve including the starting point: length ``len(r) + 1``."""
    r = _as_1d(returns)
    return initial * np.concatenate([[1.0], np.cumprod(1.0 + r)])


def drawdown_series(equity: np.ndarray) -> np.ndarray:
    """Drawdown at each point: ``equity / running_max - 1`` (<= 0)."""
    eq = _as_1d(equity, "equity")
    peaks = np.maximum.accumulate(eq)
    return eq / peaks - 1.0


def max_drawdown(returns: np.ndarray) -> float:
    """Largest peak-to-trough fall, as a positive fraction (0.2 = -20%)."""
    return float(-drawdown_series(equity_curve(returns)).min())


def _check_confidence(confidence: float) -> None:
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")


def var_historical(returns: np.ndarray, confidence: float = 0.95) -> float:
    """Historical daily VaR as a positive loss fraction."""
    _check_confidence(confidence)
    r = _as_1d(returns)
    return float(-np.percentile(r, (1.0 - confidence) * 100.0))


def var_parametric(returns: np.ndarray, confidence: float = 0.95) -> float:
    """Gaussian daily VaR: ``-(mu + sigma * z_{1-confidence})``."""
    _check_confidence(confidence)
    r = _as_1d(returns)
    mu = float(np.mean(r))
    sigma = float(np.std(r, ddof=1)) if r.size > 1 else 0.0
    z = _NORM.inv_cdf(1.0 - confidence)  # negative for confidence > 0.5
    return float(-(mu + sigma * z))


def covariance_matrix(asset_returns: np.ndarray, annualise: bool = True) -> np.ndarray:
    """Sample covariance (ddof=1) of asset returns, annualised by default."""
    arr = np.asarray(asset_returns, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("asset_returns must be 2-D with at least 2 rows")
    cov = np.cov(arr, rowvar=False, ddof=1)
    cov = np.atleast_2d(cov)
    return cov * TRADING_DAYS if annualise else cov


def correlation_matrix(asset_returns: np.ndarray) -> np.ndarray:
    """Sample correlation matrix of asset returns (clipped to [-1, 1])."""
    arr = np.asarray(asset_returns, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("asset_returns must be 2-D with at least 2 rows")
    corr = np.corrcoef(arr, rowvar=False)
    return np.clip(np.atleast_2d(corr), -1.0, 1.0)


def portfolio_variance(weights: np.ndarray, cov: np.ndarray) -> float:
    """``w^T Sigma w`` for covariance matrix ``Sigma``."""
    cov = np.asarray(cov, dtype=float)
    w = normalize_weights(weights, cov.shape[0])
    return float(w @ cov @ w)


def portfolio_volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    """``sqrt(w^T Sigma w)`` (annualised if ``cov`` is annualised)."""
    return float(np.sqrt(max(portfolio_variance(weights, cov), 0.0)))


def metrics_summary(
    returns: np.ndarray, risk_free_annual: float = 0.02
) -> dict[str, float]:
    """All headline metrics for one return series, as a plain dict."""
    r = _as_1d(returns)
    return {
        "annualised_return": annualised_return(r),
        "annualised_volatility": annualised_volatility(r),
        "sharpe_ratio": sharpe_ratio(r, risk_free_annual),
        "sortino_ratio": sortino_ratio(r, risk_free_annual),
        "max_drawdown": max_drawdown(r),
        "var_95_historical": var_historical(r, 0.95),
        "var_99_historical": var_historical(r, 0.99),
        "var_95_parametric": var_parametric(r, 0.95),
        "var_99_parametric": var_parametric(r, 0.99),
    }
