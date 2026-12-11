import unittest
from dataclasses import replace
from math import exp, log, sqrt

import numpy as np
from scipy.stats import norm

from kou_mc import Parameters, characteristic_function, random_streams, reference_call, run_mc, sample_terminal


class KouMonteCarloTests(unittest.TestCase):
    def test_paper_price(self):
        self.assertAlmostEqual(reference_call(Parameters()), 9.14732, delta=0.000005)

    def test_no_jumps_matches_black_scholes(self):
        for strike in (70, 98, 130):
            p = replace(Parameters(), intensity=0, strike=strike)
            d1 = (log(p.spot / p.strike) + (p.rate + p.sigma**2 / 2) * p.maturity) / (p.sigma * sqrt(p.maturity))
            expected = p.spot * norm.cdf(d1) - p.strike * exp(-p.rate * p.maturity) * norm.cdf(d1 - p.sigma * sqrt(p.maturity))
            self.assertAlmostEqual(reference_call(p), expected, places=9)

    def test_martingale_characteristic_function(self):
        p = Parameters()
        self.assertAlmostEqual(characteristic_function(-1j, p).real, exp(p.rate * p.maturity), places=13)

    def test_sample_law_and_price(self):
        # Six-SE tolerances test the implementation, not whether one 95% CI covers.
        for probability in (0, 0.4, 1):
            p = replace(Parameters(), up_probability=probability)
            row = run_mc(p, [200_000], seed=123)[0]
            self.assertLess(abs(row["error_vs_reference"]), 6 * row["standard_error"])
            self.assertLess(abs(row["discounted_stock_mean"] - p.spot), 6 * row["discounted_stock_se"])
            self.assertAlmostEqual(row["put_call_parity_residual"], row["discounted_stock_mean"] - p.spot, places=10)

    def test_batch_invariance(self):
        p = Parameters()
        whole = sample_terminal(p, 1000, random_streams(7))
        streams = random_streams(7)
        split = np.concatenate([sample_terminal(p, n, streams) for n in (71, 123, 806)])
        np.testing.assert_array_equal(whole, split)

    def test_log_return_moments(self):
        p = Parameters()
        values = np.log(sample_terminal(p, 400_000, random_streams(84)) / p.spot)
        jump_mean = p.up_probability / p.eta_up - (1 - p.up_probability) / p.eta_down
        jump_second = 2 * (p.up_probability / p.eta_up**2 + (1 - p.up_probability) / p.eta_down**2)
        expected_mean = (p.rate - p.intensity * p.compensator - p.sigma**2 / 2 + p.intensity * jump_mean) * p.maturity
        expected_variance = (p.sigma**2 + p.intensity * jump_second) * p.maturity
        self.assertLess(abs(values.mean() - expected_mean), 6 * sqrt(expected_variance / len(values)))
        variance_se = np.std((values - expected_mean)**2, ddof=1) / sqrt(len(values))
        self.assertLess(abs(values.var() - expected_variance), 6 * variance_se)


if __name__ == "__main__":
    unittest.main()
