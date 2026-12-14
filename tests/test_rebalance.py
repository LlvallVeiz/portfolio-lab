import unittest

import numpy as np

from portfolio_lab.frontier import equal_weights
from portfolio_lab.prices import default_correlation, default_universe, generate_prices
from portfolio_lab.rebalance import simulate_rebalancing


class TestRebalance(unittest.TestCase):
    def setUp(self):
        self.assets = default_universe()
        self.prices = generate_prices(self.assets, default_correlation(),
                                      n_days=756, seed=42)
        self.weights = equal_weights(len(self.assets))

    def test_drift_matches_buy_and_hold(self):
        result = simulate_rebalancing(self.prices, self.weights,
                                      rebalance_every=None, initial_value=10_000)
        # Buy & hold final = sum of initial allocations grown by each asset.
        expected = float(np.sum(10_000 * self.weights
                                * self.prices[-1] / self.prices[0]))
        self.assertAlmostEqual(result.final_value, expected, places=6)
        self.assertEqual(result.n_rebalances, 0)
        self.assertEqual(result.total_costs, 0.0)
        self.assertEqual(len(result.equity), len(self.prices))

    def test_costs_reduce_final_value(self):
        free = simulate_rebalancing(self.prices, self.weights, rebalance_every=21,
                                    cost_bps=0.0)
        costly = simulate_rebalancing(self.prices, self.weights, rebalance_every=21,
                                      cost_bps=25.0)
        self.assertGreater(costly.total_costs, 0.0)
        self.assertLess(costly.final_value, free.final_value)
        self.assertEqual(free.total_costs, 0.0)
        self.assertEqual(free.n_rebalances, costly.n_rebalances)
        self.assertGreater(free.n_rebalances, 0)
        self.assertGreater(costly.total_turnover, 0.0)

    def test_rebalance_resets_weights(self):
        # Two assets, one doubles on day 1 then flat: rebalancing daily
        # at zero cost must end at 50/50 weights.
        prices = np.array([[100.0, 100.0], [200.0, 100.0], [200.0, 100.0],
                           [200.0, 100.0]])
        result = simulate_rebalancing(prices, [0.5, 0.5], rebalance_every=1,
                                      cost_bps=0.0, initial_value=1000.0)
        np.testing.assert_allclose(result.final_weights, [0.5, 0.5], atol=1e-12)
        # Drift instead ends 2/3 in the winner.
        drift = simulate_rebalancing(prices, [0.5, 0.5], rebalance_every=None,
                                     initial_value=1000.0)
        np.testing.assert_allclose(drift.final_weights, [2 / 3, 1 / 3], atol=1e-12)
        self.assertAlmostEqual(drift.final_value, 1500.0, places=9)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            simulate_rebalancing(self.prices, self.weights, rebalance_every=0)
        with self.assertRaises(ValueError):
            simulate_rebalancing(self.prices, self.weights, cost_bps=-1)
        with self.assertRaises(ValueError):
            simulate_rebalancing(np.array([[100.0], [-1.0]]), [1.0])


if __name__ == "__main__":
    unittest.main()
