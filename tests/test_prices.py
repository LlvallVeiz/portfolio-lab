import unittest

import numpy as np

from portfolio_lab.metrics import log_returns
from portfolio_lab.prices import (
    TRADING_DAYS,
    AssetSpec,
    default_correlation,
    default_universe,
    generate_prices,
    validate_correlation,
)


class TestPrices(unittest.TestCase):
    def setUp(self):
        self.assets = default_universe()
        self.corr = default_correlation()

    def test_shape_and_start(self):
        prices = generate_prices(self.assets, self.corr, n_days=100, seed=1)
        self.assertEqual(prices.shape, (101, len(self.assets)))
        np.testing.assert_allclose(prices[0], [a.s0 for a in self.assets])
        self.assertTrue(np.all(prices > 0))

    def test_seeded_determinism(self):
        a = generate_prices(self.assets, self.corr, n_days=200, seed=42)
        b = generate_prices(self.assets, self.corr, n_days=200, seed=42)
        c = generate_prices(self.assets, self.corr, n_days=200, seed=43)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_log_return_moments_match_gbm(self):
        # Long single-asset run: log-return mean ~ (mu - sigma^2/2)/252,
        # std ~ sigma/sqrt(252). Tolerances are several standard errors.
        asset = [AssetSpec("X", mu=0.10, sigma=0.20)]
        prices = generate_prices(asset, np.array([[1.0]]), n_days=50_000, seed=7)
        lr = log_returns(prices)[:, 0]
        expected_mean = (0.10 - 0.5 * 0.20**2) / TRADING_DAYS
        expected_std = 0.20 / np.sqrt(TRADING_DAYS)
        self.assertAlmostEqual(float(lr.mean()), expected_mean, delta=5e-4)
        self.assertAlmostEqual(float(lr.std(ddof=1)), expected_std, delta=5e-4)

    def test_correlated_shocks_recover_correlation(self):
        prices = generate_prices(self.assets, self.corr, n_days=20_000, seed=3)
        sample = np.corrcoef(log_returns(prices), rowvar=False)
        np.testing.assert_allclose(sample, self.corr, atol=0.05)

    def test_default_correlation_is_psd(self):
        self.assertGreaterEqual(float(np.linalg.eigvalsh(self.corr).min()), 0.0)

    def test_invalid_correlation_rejected(self):
        bad = np.array([[1.0, 0.9], [0.1, 1.0]])  # asymmetric
        with self.assertRaises(ValueError):
            validate_correlation(bad, 2)
        not_psd = np.array([[1.0, 0.99, 0.99],
                            [0.99, 1.0, -0.99],
                            [0.99, -0.99, 1.0]])
        with self.assertRaises(ValueError):
            validate_correlation(not_psd, 3)

    def test_invalid_asset_rejected(self):
        with self.assertRaises(ValueError):
            AssetSpec("X", mu=0.1, sigma=-0.1)
        with self.assertRaises(ValueError):
            AssetSpec("X", mu=0.1, sigma=0.1, s0=0.0)


if __name__ == "__main__":
    unittest.main()
