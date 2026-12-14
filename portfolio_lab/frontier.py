"""Efficient frontier: random long-only sampling + closed-form GMV.

Two complementary views:

* **Random Dirichlet sampling** draws long-only weights uniformly from the
  simplex (``w_i >= 0``, ``sum w_i = 1``) and evaluates
  ``return = w . mu`` and ``volatility = sqrt(w^T Sigma w)``.  The
  upper-left envelope of the cloud approximates the long-only efficient
  frontier; :func:`pareto_frontier` extracts the non-dominated points.
  Sampling is an approximation -- with more samples the envelope tightens.

* **Global minimum-variance (GMV) portfolio** has the closed form

      w = Sigma^{-1} 1 / (1^T Sigma^{-1} 1)

  obtained by minimising ``w^T Sigma w`` subject only to ``1^T w = 1``
  (Lagrange multiplier).  This is the *unconstrained* (shorting allowed)
  solution: individual weights can be negative, and we report them as-is
  rather than clipping, because clipping would no longer be the true
  minimum-variance portfolio.  Its variance is therefore <= that of any
  other fully-invested portfolio, including equal weight -- a property
  the tests assert.  A long-only GMV would need a quadratic program,
  which is out of scope here and noted in the README.
"""

from __future__ import annotations

import numpy as np

from .metrics import normalize_weights, portfolio_volatility


def equal_weights(n_assets: int) -> np.ndarray:
    if n_assets < 1:
        raise ValueError("n_assets must be >= 1")
    return np.full(n_assets, 1.0 / n_assets)


def global_minimum_variance_weights(cov: np.ndarray) -> np.ndarray:
    """Closed-form GMV weights ``Sigma^{-1} 1 / (1^T Sigma^{-1} 1)``.

    Solved as a linear system ``Sigma x = 1`` (more stable than forming
    the inverse).  Falls back to the pseudo-inverse if ``Sigma`` is
    singular.  Weights sum to 1 but may be negative (see module docs).
    """
    cov = np.asarray(cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("cov must be a square matrix")
    ones = np.ones(cov.shape[0])
    try:
        x = np.linalg.solve(cov, ones)
    except np.linalg.LinAlgError:
        x = np.linalg.pinv(cov) @ ones
    denom = float(ones @ x)
    if denom == 0.0:
        raise ValueError("degenerate covariance matrix: 1^T Sigma^-1 1 == 0")
    return x / denom


def random_portfolios(
    expected_returns: np.ndarray,
    cov: np.ndarray,
    n_samples: int = 5000,
    seed: int = 42,
    risk_free_annual: float = 0.02,
) -> dict[str, np.ndarray]:
    """Sample long-only portfolios from a uniform Dirichlet distribution.

    ``expected_returns`` and ``cov`` are annualised.  Returns a dict with
    ``weights`` (n_samples, n_assets), ``returns``, ``volatilities`` and
    ``sharpe`` arrays.  Deterministic for a given ``seed``.
    """
    mu = np.asarray(expected_returns, dtype=float)
    cov = np.asarray(cov, dtype=float)
    if mu.ndim != 1 or cov.shape != (mu.size, mu.size):
        raise ValueError("expected_returns (n,) and cov (n, n) shapes disagree")
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")

    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(alpha=np.ones(mu.size), size=n_samples)
    returns = weights @ mu
    # Var of each sample: diag(W Sigma W^T) computed row-wise.
    variances = np.einsum("ij,jk,ik->i", weights, cov, weights)
    volatilities = np.sqrt(np.maximum(variances, 0.0))
    sharpe = np.where(
        volatilities > 0, (returns - risk_free_annual) / np.maximum(volatilities, 1e-300), 0.0
    )
    return {
        "weights": weights,
        "returns": returns,
        "volatilities": volatilities,
        "sharpe": sharpe,
    }


def pareto_frontier(returns: np.ndarray, volatilities: np.ndarray) -> np.ndarray:
    """Indices of non-dominated points (max return for given volatility).

    A point is dominated if another has both <= volatility and >= return
    with at least one strict.  Returned indices are sorted by volatility.
    """
    returns = np.asarray(returns, dtype=float)
    volatilities = np.asarray(volatilities, dtype=float)
    order = np.argsort(volatilities, kind="stable")
    keep: list[int] = []
    best_return_so_far = -np.inf
    for idx in order:
        if returns[idx] > best_return_so_far:
            keep.append(int(idx))
            best_return_so_far = returns[idx]
    return np.array(keep, dtype=int)


def portfolio_point(
    weights: np.ndarray, expected_returns: np.ndarray, cov: np.ndarray
) -> dict[str, float]:
    """Annualised (return, volatility) of one weight vector."""
    w = normalize_weights(weights, len(expected_returns))
    return {
        "return": float(w @ np.asarray(expected_returns, dtype=float)),
        "volatility": portfolio_volatility(w, cov),
    }
