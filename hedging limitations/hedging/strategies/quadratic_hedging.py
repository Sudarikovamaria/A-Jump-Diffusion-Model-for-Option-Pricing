from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from math import exp, expm1, pi, sqrt

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.typing import NDArray
from scipy.special import gammaincinv, ndtr, ndtri
from scipy.stats import poisson, qmc

from ..hedging_episode import HedgeContext, HedgePositions
from ..kou import KouParameters
from ..market import OptionContract, Quote


@dataclass(frozen=True)
class _ReturnGrid:
    ratios: NDArray[np.float64]
    weights: NDArray[np.float64]
    jump_probability_below: NDArray[np.float64]
    jump_moment_below: NDArray[np.float64]
    no_jump_probability: float
    no_jump_forward_ratio: float
    diffusion_std: float

    def put_payoff(self, futures: NDArray[np.float64], strike: float) -> NDArray[np.float64]:
        cutoff = np.searchsorted(self.ratios, strike / futures)
        conditional_futures = futures * self.no_jump_forward_ratio
        d2 = np.log(conditional_futures / strike) / self.diffusion_std - self.diffusion_std / 2
        d1 = d2 + self.diffusion_std
        jump_value = strike * self.jump_probability_below[cutoff] - futures * self.jump_moment_below[cutoff]
        gaussian_value = strike * ndtr(-d2) - conditional_futures * ndtr(-d1)
        return np.maximum(jump_value + self.no_jump_probability * gaussian_value, 0)


def _jump_sizes(mean: float, rate: float, count_samples: NDArray[np.float64], size_samples: NDArray[np.float64]) -> NDArray[np.float64]:
    if mean == 0:
        return np.zeros_like(size_samples)
    survival = -expm1(-mean) * (1 - count_samples)
    counts = np.maximum(poisson.isf(np.maximum(survival, np.finfo(float).eps), mean), 1)
    return gammaincinv(counts, size_samples) / rate


@lru_cache(maxsize=256)
def _return_grid(parameters: KouParameters, maturity: float, integration_power: int) -> _ReturnGrid:
    up_mean = parameters.jump_intensity * maturity * parameters.up_probability
    down_mean = parameters.jump_intensity * maturity * (1 - parameters.up_probability)
    diffusion_std = parameters.sigma * sqrt(maturity)
    drift = -(parameters.sigma**2 / 2 + parameters.jump_intensity * parameters.jump_compensator) * maturity
    nodes, gaussian_weights = hermgauss(32)
    no_jump_probability = exp(-up_mean - down_mean)
    ratios = [np.exp(drift + sqrt(2) * diffusion_std * nodes)]
    weights = [gaussian_weights * no_jump_probability / sqrt(pi)]
    if up_mean or down_mean:
        samples = qmc.Sobol(d=5, scramble=True, seed=0).random_base2(integration_power)
        epsilon = np.finfo(float).eps
        normal, up_count, up_size, down_count, down_size = np.clip(samples, epsilon, 1 - epsilon).T
        diffusion = drift + diffusion_std * ndtri(normal)
        upward = _jump_sizes(up_mean, parameters.eta_up, up_count, up_size)
        downward = _jump_sizes(down_mean, parameters.eta_down, down_count, down_size)
        up_probability = -expm1(-up_mean)
        down_probability = -expm1(-down_mean)
        for log_returns, probability in (
            (diffusion + upward, up_probability * exp(-down_mean)),
            (diffusion - downward, exp(-up_mean) * down_probability),
            (diffusion + upward - downward, up_probability * down_probability),
        ):
            if probability > 0:
                ratios.append(np.exp(log_returns))
                weights.append(np.full(log_returns.size, probability / log_returns.size))
    return_ratios = np.concatenate(ratios)
    probabilities = np.concatenate(weights)
    total_probability = probabilities.sum()
    order = np.argsort(return_ratios)
    jump_weights = np.where(order >= nodes.size, probabilities[order] / total_probability, 0.0)
    probabilities = probabilities[order] / total_probability
    return_ratios = return_ratios[order]
    mean_ratio = probabilities @ return_ratios
    return_ratios /= mean_ratio
    moments = jump_weights * return_ratios
    return _ReturnGrid(
        ratios=return_ratios,
        weights=probabilities,
        jump_probability_below=np.concatenate(([0.0], np.cumsum(jump_weights))),
        jump_moment_below=np.concatenate(([0.0], np.cumsum(moments))),
        no_jump_probability=no_jump_probability / total_probability,
        no_jump_forward_ratio=exp(drift + diffusion_std**2 / 2) / mean_ratio,
        diffusion_std=diffusion_std,
    )


@dataclass(frozen=True)
class _LocalHedgeProblem:
    moves: NDArray[np.float64]
    target: NDArray[np.float64]
    current: NDArray[np.float64]
    unit_costs: NDArray[np.float64]
    option_ids: Sequence[str]
    fixed_positions: Mapping[str, float]

    def solve_quadratic(self) -> NDArray[np.float64]:
        return np.linalg.lstsq(self.moves, self.target, rcond=1e-8)[0]

    def positions(self, quantities: NDArray[np.float64]) -> HedgePositions:
        options = dict(self.fixed_positions)
        options.update(zip(self.option_ids, map(float, quantities[1:]), strict=True))
        return HedgePositions(float(quantities[0]), options)


def _half_spread(quote: Quote, multiplier: float) -> float:
    return multiplier * (quote.ask - quote.bid) / 2


def _futures_variance(futures_price: float, step: float, parameters: KouParameters) -> float:
    variance_rate = parameters.sigma**2
    if parameters.jump_intensity:
        upward = 0.0
        if parameters.up_probability:
            upward = 2 * parameters.up_probability / ((parameters.eta_up - 1) * (parameters.eta_up - 2))
        downward = 2 * (1 - parameters.up_probability) / ((parameters.eta_down + 1) * (parameters.eta_down + 2))
        variance_rate += parameters.jump_intensity * (upward + downward)
    return futures_price**2 * expm1(step * variance_rate)


def _local_hedge_problem(context: HedgeContext, parameters: KouParameters, integration_power: int) -> _LocalHedgeProblem:
    snapshot = context.snapshot
    next_time = context.next_trade_time
    step = (next_time - snapshot.timestamp) / timedelta(days=365)
    grid = _return_grid(parameters, step, integration_power)
    futures_price = snapshot.futures_quote.mid
    next_futures = futures_price * grid.ratios
    step_discount = exp(-snapshot.rate * step)
    sqrt_weights = np.sqrt(grid.weights)

    def center(values: NDArray[np.float64]) -> NDArray[np.float64]:
        return (values - grid.weights @ values) * sqrt_weights

    futures_move = center(next_futures - futures_price)
    sampled_variance = futures_move @ futures_move
    variance = _futures_variance(futures_price, step, parameters)
    if sampled_variance > variance:
        futures_move *= sqrt(variance / sampled_variance)
    futures_risk = np.append(futures_move, sqrt(max(variance - sampled_variance, 0.0)))

    def option_move(option: OptionContract) -> NDArray[np.float64]:
        if option.expiration < next_time:
            raise ValueError(f"The next trading date must be no later than expiry for option {option.contract_id}.")
        maturity = option.time_to_expiry(next_time)
        if maturity == 0:
            put_payoff = np.maximum(option.strike - next_futures, 0)
        else:
            remaining = _return_grid(parameters, maturity, integration_power + 2)
            put_payoff = remaining.put_payoff(next_futures, option.strike)
        risk = np.append(center(put_payoff), 0.0)
        if option.option_type == "call":
            risk += futures_risk
        discount = step_discount * exp(-snapshot.rate * maturity)
        return risk * (option.multiplier * discount)

    multiplier = context.futures_contract.multiplier
    moves = [futures_risk * (multiplier * step_discount)]
    target = option_move(context.target_option)
    current = [context.positions.futures]
    costs = [_half_spread(snapshot.futures_quote, multiplier)]
    option_ids = []
    fixed = {}
    for option in context.hedge_options:
        option_id = option.contract_id
        quantity = context.positions.options.get(option_id, 0.0)
        quote = snapshot.option_quotes.get(option_id)
        if quote is None:
            if quantity != 0:
                target -= quantity * option_move(option)
                fixed[option_id] = quantity
            continue
        moves.append(option_move(option))
        current.append(quantity)
        costs.append(_half_spread(quote, option.multiplier))
        option_ids.append(option_id)
    return _LocalHedgeProblem(np.column_stack(moves), target, np.array(current), np.array(costs), option_ids, fixed)


@dataclass(frozen=True)
class QuadraticHedging:
    parameters: KouParameters
    integration_power: int = 8

    def __post_init__(self) -> None:
        if self.integration_power < 1:
            raise ValueError("Integration power must be positive.")
        if self.parameters.jump_intensity > 0 and self.parameters.up_probability > 0 and self.parameters.eta_up <= 2:
            raise ValueError("Quadratic hedging requires a finite second moment of futures prices.")

    def __call__(self, context: HedgeContext) -> HedgePositions:
        problem = _local_hedge_problem(context, self.parameters, self.integration_power)
        return problem.positions(problem.solve_quadratic())
