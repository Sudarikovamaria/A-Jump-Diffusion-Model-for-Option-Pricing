from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear, minimize

from ..hedging_episode import HedgeContext, HedgePositions
from .quadratic_hedging import QuadraticHedging, _local_hedge_problem


@dataclass(frozen=True, kw_only=True)
class DynamicHedgingWithTransactionCosts(QuadraticHedging):
    cost_penalty: float
    position_limit: float | None = None
    trade_limit: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (isfinite(self.cost_penalty) and self.cost_penalty >= 0):
            raise ValueError("The transaction cost penalty must be finite and nonnegative.")
        for limit in (self.position_limit, self.trade_limit):
            if limit is not None and not (isfinite(limit) and limit > 0):
                raise ValueError("Position and trade limits must be finite and positive.")

    def __call__(self, context: HedgeContext) -> HedgePositions:
        problem = _local_hedge_problem(context, self.parameters, self.integration_power)
        with_costs = self.cost_penalty > 0 and np.any(problem.unit_costs)
        with_limits = self.position_limit is not None or self.trade_limit is not None
        if not with_costs and not with_limits:
            return problem.positions(problem.solve_quadratic())

        position_limit = self.position_limit if self.position_limit is not None else np.inf
        trade_limit = self.trade_limit if self.trade_limit is not None else np.inf
        current = problem.current
        if np.any(np.abs(current) > position_limit + 1e-12):
            raise ValueError("Current positions exceed the position limit.")
        max_buys = np.clip(position_limit - current, 0, trade_limit)
        max_sells = np.clip(position_limit + current, 0, trade_limit)
        if not with_costs:
            residual_target = problem.target - problem.moves @ current
            result = lsq_linear(problem.moves, residual_target, bounds=(-max_sells, max_buys))
            if not result.success:
                raise ArithmeticError(f"The bounded hedge optimization failed: {result.message}")
            return problem.positions(current + result.x)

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

        def objective(trades: NDArray[np.float64], direct: bool = False) -> tuple[float, NDArray[np.float64]]:
            buys, sells = trades[:count], trades[count:]
            changes = buys - sells
            if direct:
                residual = initial_residual + normalized_moves @ changes
                risk = residual @ residual
                gradient = 2 * (normalized_moves.T @ residual)
            else:
                risk_gradient = gram @ changes + linear_term
                risk = changes @ (risk_gradient + linear_term)
                gradient = 2 * risk_gradient
            loss = risk + penalties @ (buys + sells)
            return float(loss), np.concatenate((gradient + penalties, penalties - gradient))

        scales = column_norms[active] / risk_scale
        upper = np.concatenate((max_buys[active] * scales, max_sells[active] * scales))
        bounds = [(0.0, bound) for bound in upper]
        def optimal(trades: NDArray[np.float64]) -> bool:
            _, gradient = objective(trades, direct=True)
            projected = np.clip(trades - gradient, 0, upper)
            return np.max(np.abs(trades - projected)) <= 2e-7

        options = {"ftol": 1e-12, "gtol": 1e-8, "maxls": 100}
        result = minimize(
            objective, np.zeros(2 * count), method="L-BFGS-B", jac=True, bounds=bounds, options=options,
        )
        if with_limits:
            if not optimal(result.x):
                result = minimize(
                    objective, result.x, args=(True,), method="SLSQP", jac=True, bounds=bounds,
                    options={"ftol": 1e-14, "maxiter": 300},
                )
            if not optimal(result.x):
                result = minimize(
                    objective, result.x, args=(True,), method="L-BFGS-B", jac=True, bounds=bounds,
                    options={"ftol": 1e-15, "gtol": 1e-9, "maxls": 100, "maxiter": 1_000},
                )
            if not optimal(result.x):
                _, gradient = objective(result.x, direct=True)
                linear_minimizer = np.where(gradient >= 0, 0, upper)
                objective_gap = gradient @ (result.x - linear_minimizer)
                if not 0 <= objective_gap <= 1e-6:
                    raise ArithmeticError(f"The bounded hedge failed the optimality check: gap={objective_gap:g}.")
        else:
            if not result.success:
                result = minimize(
                    objective, result.x, args=(True,), method="L-BFGS-B", jac=True, bounds=bounds, options=options,
                )
            if not result.success:
                raise ArithmeticError(f"The cost-aware hedge optimization failed: {result.message}")
        quantities = problem.current.copy()
        quantities[active] += risk_scale * (result.x[:count] - result.x[count:]) / column_norms[active]
        return problem.positions(quantities)
