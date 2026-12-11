import unittest
from dataclasses import replace

import numpy as np

from kou_mc import Parameters, reference_call
from run_calibration import EvaluationBudgetReached, Objective, fit, sensitivity
from run_misspecification import compare
from surface import BOUNDS, CallSurface, bs_call, from_unit, implied_volatility, parameters, quote_grid, to_unit, vector


class ExtensionTests(unittest.TestCase):
    def test_surface_against_adaptive_reference_and_refinement(self):
        k, t = quote_grid([70, 100, 130], [0.125, 0.5, 2])
        rng = np.random.default_rng(16)
        candidates = [BOUNDS[:, 0], BOUNDS[:, 1], vector(Parameters())]
        candidates.extend(from_unit(rng.uniform(0, 1, (4, 5))))
        for theta in candidates:
            fixed = CallSurface(k, t).prices(theta)
            adaptive = [reference_call(replace(parameters(theta), strike=float(ki), maturity=float(ti)))
                        for ki, ti in zip(k, t)]
            np.testing.assert_allclose(fixed, adaptive, rtol=0, atol=1e-6)
            np.testing.assert_allclose(fixed, CallSurface(k, t, nodes=512).prices(theta), rtol=0, atol=1e-6)
            self.assertTrue(np.all(fixed >= np.maximum(100 - k * np.exp(-0.05 * t), 0) - 1e-6))
            self.assertTrue(np.all(fixed <= 100))

    def test_zero_jump_surface_and_implied_volatility(self):
        k, t = quote_grid([80, 100, 120], [0.125, 1])
        p = replace(Parameters(), intensity=0)
        prices = CallSurface(k, t).prices(vector(p))
        np.testing.assert_allclose(prices, bs_call(100, k, t, 0.05, p.sigma), atol=1e-8, rtol=0)
        for price, strike, maturity in zip(prices, k, t):
            self.assertAlmostEqual(implied_volatility(price, 100, strike, maturity, 0.05), p.sigma, places=7)

    def test_atm_fit_and_no_jump_controls(self):
        k, t = quote_grid([90, 100, 110], [0.25, 0.5])
        for intensity in (0, 1):
            rows = compare(replace(Parameters(), intensity=intensity), k, t, paths=1000, seed=7)
            for row in rows:
                if intensity == 0 or row['method'] == 'ATM_fitted' and row['strike'] == 100:
                    self.assertLess(abs(row['bs_minus_kou']), 1e-8)
                self.assertGreaterEqual(row['bs_minus_mc_ci_upper'], row['bs_minus_mc_ci_lower'])

    def test_hard_objective_budget(self):
        surface = CallSurface([100], [0.5])
        truth = vector(Parameters())
        objective = Objective(surface, surface.prices(truth), 1)
        self.assertAlmostEqual(objective(to_unit(truth)), 0)
        with self.assertRaises(EvaluationBudgetReached):
            objective(to_unit(truth))
        for method in ('L-BFGS-B', 'Differential Evolution'):
            theta, metadata = fit(surface, surface.prices(truth), method, seed=8, budget=40)
            self.assertLessEqual(metadata['nfev'], 40)
            self.assertTrue(np.all((to_unit(theta) >= 0) & (to_unit(theta) <= 1)))

    def test_sparse_identifiability_rank(self):
        _, rank, direction = sensitivity(CallSurface([90, 100, 110], [0.5] * 3), vector(Parameters()))
        self.assertEqual(rank, 3)
        self.assertAlmostEqual(float(np.linalg.norm(direction)), 1)
        k, t = quote_grid([80, 90, 100, 110, 120], [0.25, 0.5, 1])
        _, full_rank, _ = sensitivity(CallSurface(k, t), vector(Parameters()))
        self.assertEqual(full_rank, 5)


if __name__ == '__main__':
    unittest.main()
