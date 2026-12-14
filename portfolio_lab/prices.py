"""Synthetic price histories via correlated geometric Brownian motion (GBM).

Model
-----
Each asset follows GBM with constant annual drift ``mu`` and annual
volatility ``sigma``.  With ``dt = 1/252`` (one trading day, 252 trading
days per year) the exact discretisation is

    S_{t+1} = S_t * exp((mu - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z)

where ``Z ~ N(0, 1)``.  The ``-0.5 * sigma^2`` term is the Ito correction:
it makes ``E[S_T] = S_0 * exp(mu * T)`` while the *log* return over one
step has mean ``(mu - 0.5 sigma^2) dt`` and variance ``sigma^2 dt``.

Cross-asset dependence is imposed on the shocks: if ``C`` is the target
correlation matrix and ``L`` its Cholesky factor (``C = L L^T``), then
``Z_corr = L Z`` for iid standard-normal ``Z`` has covariance ``C``.
``C`` must therefore be symmetric positive semi-definite with unit
diagonal; this module validates that instead of silently "fixing" it.

All data produced here is synthetic and seeded.  It is for education and
software testing, not a forecast and not investment advice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TRADING_DAYS = 252


@dataclass(frozen=True)
class AssetSpec:
    """One synthetic asset: annual drift/volatility and starting price."""

    name: str
    mu: float       # annual drift (expected continuously-compounded growth)
    sigma: float    # annual volatility (std of log returns, annualised)
    s0: float = 100.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("asset name must not be empty")
        if self.sigma < 0:
            raise ValueError(f"{self.name}: sigma must be >= 0, got {self.sigma}")
        if self.s0 <= 0:
            raise ValueError(f"{self.name}: s0 must be > 0, got {self.s0}")


def default_universe() -> list[AssetSpec]:
    """A small, plausible multi-asset universe (illustrative parameters).

    Drifts/volatilities are round, textbook-style long-run assumptions,
    deliberately *not* fitted to any real security.
    """
    return [
        AssetSpec("US_EQ", mu=0.09, sigma=0.18),
        AssetSpec("EM_EQ", mu=0.11, sigma=0.24),
        AssetSpec("BOND", mu=0.04, sigma=0.06),
        AssetSpec("GOLD", mu=0.06, sigma=0.15),
        AssetSpec("REIT", mu=0.08, sigma=0.20),
        AssetSpec("COMMOD", mu=0.07, sigma=0.22),
    ]


def default_correlation() -> np.ndarray:
    """Correlation matrix matching :func:`default_universe` order.

    Equities/REITs/commodities co-move moderately; bonds are roughly
    uncorrelated with equities; gold is mildly diversifying.  The matrix
    is positive definite (checked in the test suite).
    """
    return np.array(
        [
            [1.00, 0.65, 0.05, 0.10, 0.55, 0.30],
            [0.65, 1.00, -0.05, 0.15, 0.50, 0.35],
            [0.05, -0.05, 1.00, 0.20, 0.10, -0.10],
            [0.10, 0.15, 0.20, 1.00, 0.05, 0.25],
            [0.55, 0.50, 0.10, 0.05, 1.00, 0.25],
            [0.30, 0.35, -0.10, 0.25, 0.25, 1.00],
        ],
        dtype=float,
    )


def validate_correlation(corr: np.ndarray, n_assets: int) -> np.ndarray:
    """Validate shape, symmetry, unit diagonal and positive semi-definiteness."""
    corr = np.asarray(corr, dtype=float)
    if corr.shape != (n_assets, n_assets):
        raise ValueError(
            f"correlation matrix shape {corr.shape} != ({n_assets}, {n_assets})"
        )
    if not np.allclose(corr, corr.T, atol=1e-10):
        raise ValueError("correlation matrix must be symmetric")
    if not np.allclose(np.diag(corr), 1.0, atol=1e-10):
        raise ValueError("correlation matrix must have unit diagonal")
    if np.any(np.abs(corr) > 1.0 + 1e-12):
        raise ValueError("correlations must lie in [-1, 1]")
    min_eig = float(np.linalg.eigvalsh(corr).min())
    if min_eig < -1e-10:
        raise ValueError(
            f"correlation matrix is not positive semi-definite (min eigenvalue {min_eig:.3g})"
        )
    return corr


def generate_prices(
    assets: list[AssetSpec],
    correlation: np.ndarray,
    n_days: int = 756,
    seed: int = 42,
) -> np.ndarray:
    """Generate correlated GBM prices.

    Returns an array of shape ``(n_days + 1, n_assets)`` whose first row is
    the starting prices ``S_0`` and whose remaining rows are successive
    trading days.  The same ``seed`` always reproduces the same history.
    """
    if not assets:
        raise ValueError("at least one asset is required")
    if n_days < 1:
        raise ValueError(f"n_days must be >= 1, got {n_days}")
    corr = validate_correlation(correlation, len(assets))

    rng = np.random.default_rng(seed)
    # Cholesky needs positive *definite*; a PSD-but-singular matrix gets a
    # tiny diagonal jitter (1e-12, far below any meaningful correlation).
    try:
        chol = np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        chol = np.linalg.cholesky(corr + 1e-12 * np.eye(len(assets)))

    mu = np.array([a.mu for a in assets])
    sigma = np.array([a.sigma for a in assets])
    dt = 1.0 / TRADING_DAYS

    iid = rng.standard_normal(size=(n_days, len(assets)))
    shocks = iid @ chol.T  # rows now have covariance corr
    log_steps = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks

    prices = np.empty((n_days + 1, len(assets)), dtype=float)
    prices[0] = [a.s0 for a in assets]
    prices[1:] = prices[0] * np.exp(np.cumsum(log_steps, axis=0))
    return prices
