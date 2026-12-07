import unittest
from dataclasses import replace

import numpy as np

from configs.simulation import DEFAULT_CONFIG
from hedging.hedging_episode import HedgeContext, HedgePositions
from hedging.market import MarketSnapshot, Quote
from hedging.strategies.dynamic_hedging_with_transaction_costs import DynamicHedgingWithTransactionCosts
from hedging.strategies.quadratic_hedging import _local_hedge_problem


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
