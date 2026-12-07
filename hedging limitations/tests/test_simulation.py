import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from configs.simulation import DEFAULT_CONFIG
from hedging.grid_comparison import write_grid_comparisons
from hedging.hedging_episode import HedgeContext, HedgePositions
from hedging.market import MarketSnapshot, Quote
from hedging.metrics import compare_strategies, inference_eligible
from hedging.pnl_accounting import PnLResult
from hedging.strategies.dynamic_hedging_with_transaction_costs import DynamicHedgingWithTransactionCosts
from hedging.strategies.quadratic_hedging import _local_hedge_problem, _return_grid, _settlement_risk
from run_experiment import METRIC_NAMES


class SimulationRegressionTests(unittest.TestCase):
    def test_positions_before_expiry_agree_with_independent_fourier_reference(self):
        config = DEFAULT_CONFIG
        parameters = next(s.parameters for s in config.scenarios() if s.name == "intensity_medium__size_medium__spread_medium")
        futures, target, options = config.contracts()
        times = config.timestamps()
        quotes = {option.contract_id: Quote(1, 1) for option in options}
        cases = [
            (102.01220853347989, [-0.1546, 0.4152, 0.1151, 0.2452, 0.2810, -0.1910], 0.5188314),
            (107.89511582864726, [0.7665, -0.8531, 0.5786, 0.1119, 0.2116, 0.1338], 0.3314197),
        ]
        for price, reference, risk in cases:
            snapshot = MarketSnapshot(times[-3], Quote(price, price), quotes, config.rate)
            ctx = HedgeContext(snapshot, futures, target, options, HedgePositions(), 0, times[-2], times[-1])
            problem = _local_hedge_problem(ctx, parameters, config.integration_power)
            weights = problem.solve_quadratic()
            np.testing.assert_allclose(weights, reference, atol=0.001)
            self.assertAlmostEqual(np.linalg.norm(problem.moves @ weights - problem.target), risk, places=4)
            self.assertEqual(DynamicHedgingWithTransactionCosts(parameters, cost_penalty=50)(ctx), problem.positions(weights))

    def test_trading_schedule_does_not_change_market(self):
        self.assertEqual(DEFAULT_CONFIG.scenarios(), replace(DEFAULT_CONFIG, rebalance_every_days=7).scenarios())

    def test_intermediate_futures_settlements_against_gaussian_bridge(self):
        parameters = replace(DEFAULT_CONFIG.scenarios()[0].parameters, jump_intensity=0)
        times = tuple(np.arange(1, 8) / 365)
        maturity, rate = times[-1], 0.15
        grid = _return_grid(parameters, maturity, 8)
        correction, residual = _settlement_risk(parameters, times, rate, 8)
        discounts = np.exp(-rate * np.array(times))
        expected = np.zeros_like(grid.ratios)
        for t, coefficient in zip(times[:-1], -np.diff(discounts), strict=True):
            fraction = t / maturity
            conditional = grid.ratios**fraction * np.exp(parameters.sigma**2 * t * (1 - fraction) / 2)
            expected += coefficient * (conditional - 1)
        self.assertLess(np.linalg.norm(np.sqrt(grid.weights) * (correction - expected)), 1e-10)
        variance = (discounts - discounts[-1])**2 @ np.diff(np.expm1(parameters.sigma**2 * np.array(times)), prepend=0)
        self.assertAlmostEqual(grid.weights @ correction**2 + residual**2, variance, places=14)

    def test_tail_and_bootstrap_resolution(self):
        self.assertFalse(inference_eligible(4, 1000, 0.95, 0.05, "rmse"))
        self.assertFalse(inference_eligible(100, 1000, 0.95, 0.05, "expected_shortfall"))
        self.assertFalse(inference_eligible(1000, 10, 0.95, 0.05, "mean_pnl"))
        self.assertTrue(inference_eligible(1000, 1000, 0.95, 0.05, "expected_shortfall"))

    def test_paired_spread_contrast_and_equal_regime_weights(self):
        scenarios = DEFAULT_CONFIG.scenarios()[:2]
        comparisons = []
        for drag in (0, 2):
            rows = [{"a": PnLResult(float(x - drag), 0), "b": PnLResult(0.0, 0)} for x in range(40)]
            comparisons.append(compare_strategies(rows, n_bootstrap=200, rng=np.random.default_rng(42)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            write_grid_comparisons(path, scenarios, comparisons, METRIC_NAMES, n_paths=40, n_bootstrap=200,
                                   confidence_level=0.95, tail_probability=0.05)
            with (path / "factor_contrasts.csv").open() as file:
                mean = next(row for row in csv.DictReader(file) if row["metric"] == "mean_pnl")
                np.testing.assert_allclose([float(mean[k]) for k in ("change_high_minus_low", "lower", "upper")], -2)
            with (path / "grid_comparisons.csv").open() as file:
                mean = next(row for row in csv.DictReader(file) if row["metric"] == "mean_pnl")
                self.assertEqual(float(mean["mean_difference_a_minus_b"]), 18.5)
