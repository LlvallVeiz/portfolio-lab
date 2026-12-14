import unittest

import numpy as np

from portfolio_lab.frontier import (
    equal_weights,
    global_minimum_variance_weights,
    pareto_frontier,
    portfolio_point,
    random_portfolios,
)
from portfolio_lab.metrics import (
    covariance_matrix,
    portfolio_variance,
    portfolio_volatility,
    simple_returns,
)
from portfolio_lab.prices import default_correlation, default_universe, generate_prices


class TestFrontier(unittest.TestCase):
    def setUp(self):
        self.assets = default_universe()
        prices = generate_prices(self.assets, default_correlation(),
                                 n_days=756, seed=42)
        self.cov = covariance_matrix(simple_returns(prices))
        self.mu = np.array([a.mu for a in self.assets])

    def test_gmv_weights_sum_to_one(self):
        w = global_minimum_variance_weights(self.cov)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=12)

    def test_gmv_variance_beats_equal_weight_and_samples(self):
        w = global_minimum_variance_weights(self.cov)
        gmv_var = portfolio_variance(w, self.cov)
        eq_var = portfolio_variance(equal_weights(len(self.assets)), self.cov)
        self.assertLessEqual(gmv_var, eq_var)
        sampled = random_portfolios(self.mu, self.cov, n_samples=2000, seed=1)
        self.assertLessEqual(gmv_var, float(np.min(sampled["volatilities"] ** 2)) + 1e-12)

    def test_gmv_two_asset_known_case(self):
        # Uncorrelated assets, variances 0.04 and 0.01:
        # w1 = (1/0.04) / (1/0.04 + 1/0.01) = 25/125 = 0.2.
        cov = np.diag([0.04, 0.01])
        np.testing.assert_allclose(
            global_minimum_variance_weights(cov), [0.2, 0.8], atol=1e-12
        )

    def test_random_portfolios_long_only_and_deterministic(self):
        a = random_portfolios(self.mu, self.cov, n_samples=500, seed=9)
        b = random_portfolios(self.mu, self.cov, n_samples=500, seed=9)
        np.testing.assert_array_equal(a["weights"], b["weights"])
        self.assertTrue(np.all(a["weights"] >= 0))
        np.testing.assert_allclose(a["weights"].sum(axis=1), 1.0, atol=1e-12)
        # Spot-check one sample's volatility against w^T Sigma w.
        self.assertAlmostEqual(
            float(a["volatilities"][0]),
            portfolio_volatility(a["weights"][0], self.cov),
            places=12,
        )

    def test_pareto_frontier_non_dominated(self):
        sampled = random_portfolios(self.mu, self.cov, n_samples=3000, seed=5)
        idx = pareto_frontier(sampled["returns"], sampled["volatilities"])
        self.assertGreater(len(idx), 0)
        # Along the frontier, higher volatility must come with higher return.
        vols = sampled["volatilities"][idx]
        rets = sampled["returns"][idx]
        order = np.argsort(vols)
        self.assertTrue(np.all(np.diff(rets[order]) > 0))
        # The max-return sample is always on the frontier.
        self.assertIn(int(np.argmax(sampled["returns"])), set(idx.tolist()))

    def test_portfolio_point_equal_weight(self):
        point = portfolio_point(equal_weights(len(self.assets)), self.mu, self.cov)
        self.assertAlmostEqual(point["return"], float(self.mu.mean()), places=12)
        self.assertGreater(point["volatility"], 0.0)


if __name__ == "__main__":
    unittest.main()
