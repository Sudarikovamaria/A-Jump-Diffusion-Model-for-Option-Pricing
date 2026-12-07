from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from ..hedging_episode import HedgeContext, HedgePositions
from .quadratic_hedging import QuadraticHedging, _local_hedge_problem


@dataclass(frozen=True, kw_only=True)
class DynamicHedgingWithTransactionCosts(QuadraticHedging):
    cost_penalty: float

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (isfinite(self.cost_penalty) and self.cost_penalty >= 0):
            raise ValueError("The transaction cost penalty must be finite and nonnegative.")

    def __call__(self, context: HedgeContext) -> HedgePositions:
        problem = _local_hedge_problem(context, self.parameters, self.integration_power)
        if self.cost_penalty == 0 or not np.any(problem.unit_costs):
            return problem.positions(problem.solve_quadratic())

        column_norms = np.linalg.norm(problem.moves, axis=0)
        active = column_norms > 1e-8 * column_norms.max()
        if not np.any(active):
            return problem.positions(problem.current)
        current_value = problem.moves @ problem.current
        risk_scale = max(1.0, np.linalg.norm(problem.target), np.linalg.norm(current_value))
        normalized_moves = problem.moves[:, active] / column_norms[active]
        initial_residual = (current_value - problem.target) / risk_scale
        gram = normalized_moves.T @ normalized_moves
        linear_term = normalized_moves.T @ initial_residual
        penalties = self.cost_penalty * problem.unit_costs[active] / (risk_scale * column_norms[active])
        count = penalties.size

        def objective(trades: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            buys, sells = trades[:count], trades[count:]
            changes = buys - sells
            risk_gradient = gram @ changes + linear_term
            loss = changes @ (risk_gradient + linear_term) + penalties @ (buys + sells)
            gradient = 2 * risk_gradient
            return float(loss), np.concatenate((gradient + penalties, penalties - gradient))

        result = minimize(
            objective, np.zeros(2 * count), method="L-BFGS-B", jac=True, bounds=[(0.0, None)] * (2 * count),
            options={"ftol": 1e-12, "gtol": 1e-8},
        )
        if not result.success:
            raise ArithmeticError(f"The cost-aware hedge optimization failed: {result.message}")
        quantities = problem.current.copy()
        quantities[active] += risk_scale * (result.x[:count] - result.x[count:]) / column_norms[active]
        return problem.positions(quantities)
