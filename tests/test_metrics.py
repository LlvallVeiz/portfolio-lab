import math
import unittest

import numpy as np

from portfolio_lab.metrics import (
    annualised_volatility,
    correlation_matrix,
    covariance_matrix,
    downside_deviation,
    max_drawdown,
    metrics_summary,
    normalize_weights,
    portfolio_returns,
    sharpe_ratio,
    simple_returns,
    sortino_ratio,
    var_historical,
    var_parametric,
)
from portfolio_lab.prices import default_correlation, default_universe, generate_prices


class TestMetrics(unittest.TestCase):
    def test_simple_returns_known(self):
        prices = np.array([[100.0, 50.0], [110.0, 45.0], [99.0, 45.0]])
        np.testing.assert_allclose(
            simple_returns(prices), [[0.10, -0.10], [-0.10, 0.0]], atol=1e-12
        )

    def test_portfolio_returns_and_weight_normalisation(self):
        asset_r = np.array([[0.10, -0.10], [0.0, 0.20]])
        # Weights 3:1 normalise to 0.75/0.25.
        np.testing.assert_allclose(normalize_weights([3, 1]), [0.75, 0.25])
        np.testing.assert_allclose(
            portfolio_returns(asset_r, [3, 1]), [0.05, 0.05], atol=1e-12
        )

    def test_sharpe_known_case(self):
        # Alternating +1%/-0.5%: mean 0.25%, std computed by hand below.
        r = np.array([0.01, -0.005] * 50)
        rf = 0.02
        expected = (r.mean() - rf / 252) / r.std(ddof=1) * math.sqrt(252)
        self.assertAlmostEqual(sharpe_ratio(r, rf), expected, places=12)
        # Zero excess return -> Sharpe 0; constant series -> 0 by convention.
        self.assertAlmostEqual(sharpe_ratio(np.full(10, rf / 252), rf), 0.0, places=9)

    def test_annualised_volatility_known(self):
        r = np.array([0.01, -0.01] * 50)
        self.assertAlmostEqual(
            annualised_volatility(r), r.std(ddof=1) * math.sqrt(252), places=12
        )

    def test_max_drawdown_known_case(self):
        # Equity: 1 -> 1.2 -> 0.9 -> 1.08. Peak 1.2, trough 0.9 => 25% DD.
        r = np.array([0.20, -0.25, 0.20])
        self.assertAlmostEqual(max_drawdown(r), 0.25, places=12)
        self.assertAlmostEqual(max_drawdown(np.array([0.01, 0.02])), 0.0, places=12)

    def test_sortino_known_case_and_vs_sharpe(self):
        # Returns: +2%, -1% alternating; target 0.
        r = np.array([0.02, -0.01] * 50)
        dd_daily = math.sqrt(np.mean(np.minimum(0.0, r) ** 2))
        expected = r.mean() / dd_daily * math.sqrt(252)
        self.assertAlmostEqual(sortino_ratio(r, 0.0), expected, places=10)
        self.assertAlmostEqual(
            downside_deviation(r, 0.0), dd_daily * math.sqrt(252), places=12
        )
        # Downside deviation < total std here, so Sortino > Sharpe (same rf).
        self.assertGreater(sortino_ratio(r, 0.0), sharpe_ratio(r, 0.0))

    def test_var_ordering_and_known_parametric(self):
        rng = np.random.default_rng(0)
        r = rng.normal(0.0005, 0.01, size=5000)
        self.assertGreaterEqual(var_historical(r, 0.99), var_historical(r, 0.95))
        self.assertGreater(var_parametric(r, 0.99), var_parametric(r, 0.95))
        # Parametric VaR95 for mu=0, sigma=1% series approx 1.645% - mean.
        z95 = 1.6448536269514722
        expected = -(r.mean() - z95 * r.std(ddof=1))
        self.assertAlmostEqual(var_parametric(r, 0.95), expected, places=10)
        with self.assertRaises(ValueError):
            var_historical(r, 1.0)

    def test_covariance_symmetric_psd_and_correlation(self):
        prices = generate_prices(default_universe(), default_correlation(),
                                 n_days=756, seed=42)
        returns = simple_returns(prices)
        cov = covariance_matrix(returns)
        np.testing.assert_allclose(cov, cov.T, atol=1e-15)
        self.assertGreaterEqual(float(np.linalg.eigvalsh(cov).min()), -1e-12)
        corr = correlation_matrix(returns)
        np.testing.assert_allclose(np.diag(corr), np.ones(len(corr)), atol=1e-12)
        self.assertTrue(np.all(np.abs(corr) <= 1.0))

    def test_metrics_summary_keys(self):
        summary = metrics_summary(np.array([0.01, -0.02, 0.015, -0.005] * 25))
        for key in ("annualised_return", "annualised_volatility", "sharpe_ratio",
                    "sortino_ratio", "max_drawdown", "var_95_historical",
                    "var_99_parametric"):
            self.assertIn(key, summary)
        self.assertGreaterEqual(summary["var_99_historical"],
                                summary["var_95_historical"])


if __name__ == "__main__":
    unittest.main()
