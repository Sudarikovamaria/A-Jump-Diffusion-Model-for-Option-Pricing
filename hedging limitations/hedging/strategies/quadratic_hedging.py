from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from math import ceil, exp, log, pi, sqrt

import numpy as np
from numpy.typing import NDArray
from scipy.fft import fft, fftfreq, next_fast_len

from ..hedging_episode import HedgeContext, HedgePositions
from ..kou import KouParameters
from ..market import OptionContract, Quote


@dataclass(frozen=True)
class _ReturnGrid:
    ratios: NDArray[np.float64]
    weights: NDArray[np.float64]
    lower_probability: NDArray[np.float64]
    lower_moment: NDArray[np.float64]
    upper_probability: NDArray[np.float64]
    upper_moment: NDArray[np.float64]
    log_start: float
    spacing: float
    keep: NDArray[np.bool_]

    def payoff(self, futures: NDArray[np.float64], option: OptionContract) -> NDArray[np.float64]:
        cutoff = np.searchsorted(self.ratios, option.strike / futures)
        if option.option_type == "call":
            value = futures * self.upper_moment[cutoff] - option.strike * self.upper_probability[cutoff]
        else:
            value = option.strike * self.lower_probability[cutoff] - futures * self.lower_moment[cutoff]
        return np.maximum(value, 0)


def _cumulant(parameters: KouParameters, z):
    intensity, p = parameters.jump_intensity, parameters.up_probability
    up, down = parameters.eta_up, parameters.eta_down
    factor = parameters.sigma**2 / 2
    if intensity and p:
        factor += intensity * p / ((up - 1) * (up - z))
    if intensity and p < 1:
        factor += intensity * (1 - p) / ((down + 1) * (down + z))
    return z * (z - 1) * factor


@lru_cache(maxsize=256)
def _return_grid(parameters: KouParameters, maturity: float, integration_power: int) -> _ReturnGrid:
    diffusion_std = parameters.sigma * sqrt(maturity)
    intensity = parameters.jump_intensity
    up, down = parameters.eta_up, parameters.eta_down
    p = parameters.up_probability

    def cumulant(z):
        return maturity * _cumulant(parameters, z)

    tail_log = -log(1e-14)
    trial_tilts = np.geomspace(0.01, 12, 48) / diffusion_std
    left = np.minimum(trial_tilts, down * 0.9) if intensity and p < 1 else trial_tilts
    right = np.minimum(trial_tilts, (up - 2) * 0.9) if intensity and p else trial_tilts
    lower = -min((tail_log + cumulant(-left)) / left)
    upper = min((tail_log + cumulant(2 + right) - cumulant(2)) / right)
    spacing = diffusion_std / max(16, 2 ** (integration_power / 2 + 1))
    size = next_fast_len(max(64, ceil((upper - lower) / spacing)))
    if size > 1_000_000 or upper > 350 or lower < -700:
        raise ArithmeticError("The Kou tail range exceeds the supported risk grid.")
    spacing = (upper - lower) / size
    x = lower + np.arange(size) * spacing
    frequency = 2j * pi * fftfreq(size, spacing)

    def tilted_mass(tilt: float) -> NDArray[np.float64]:
        transform = np.exp(cumulant(tilt + frequency) - cumulant(tilt) - frequency * lower)
        return fft(transform).real / size

    left_mass = tilted_mass(0)
    right_mass = tilted_mass(2)
    positive = x > 0
    weights = left_mass.copy()
    weights[positive] = right_mass[positive] * np.exp(cumulant(2) - 2 * x[positive])
    threshold = 8 * np.finfo(float).eps
    keep = np.where(positive, right_mass > threshold * max(right_mass), left_mass > threshold * max(left_mass))
    ratios, weights = np.exp(x[keep]), weights[keep]
    expected_variance = np.expm1(cumulant(2))
    if (abs(weights.sum() - 1) > 1e-10 or abs(weights @ ratios - 1) > 1e-10
            or not np.isclose(weights @ (ratios - 1)**2, expected_variance, rtol=1e-7, atol=1e-14)):
        raise ArithmeticError("The Kou risk grid did not reproduce the analytic moments.")
    weights /= weights.sum()
    moments = weights * ratios
    return _ReturnGrid(
        ratios, weights, np.r_[0, np.cumsum(weights)], np.r_[0, np.cumsum(moments)],
        np.r_[np.cumsum(weights[::-1])[::-1], 0], np.r_[np.cumsum(moments[::-1])[::-1], 0], lower, spacing, keep,
    )


@lru_cache(maxsize=256)
def _settlement_risk(parameters: KouParameters, times: tuple, rate: float, integration_power: int):
    maturity = times[-1]
    grid = _return_grid(parameters, maturity, integration_power)
    times = np.asarray(times)
    discounts = np.exp(-rate * times)
    size = grid.keep.size
    frequency = 2j * pi * fftfreq(size, grid.spacing)
    k0 = _cumulant(parameters, frequency)
    k1 = _cumulant(parameters, 1 + frequency)
    phase = maturity * k0 - frequency * grid.log_start
    correction = np.zeros_like(grid.ratios)
    for time, coefficient in zip(times[:-1], -np.diff(discounts), strict=True):
        weighted_mass = fft(np.exp(phase + time * (k1 - k0))).real[grid.keep] / size
        correction += coefficient * (weighted_mass / grid.weights - 1)
    correction -= grid.weights @ correction
    variance_increments = np.diff(np.expm1(_cumulant(parameters, 2) * times), prepend=0)
    variance = (discounts - discounts[-1])**2 @ variance_increments
    residual = max(0.0, variance - grid.weights @ correction**2)
    return correction, sqrt(residual)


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

    futures_risk = step_discount * center(next_futures - futures_price)
    intermediate_settlements = len(context.settlement_times) > 1 and snapshot.rate != 0
    if intermediate_settlements:
        times = tuple((time - snapshot.timestamp) / timedelta(days=365) for time in context.settlement_times)
        correction, residual = _settlement_risk(parameters, times, snapshot.rate, integration_power)
        futures_risk = np.append(futures_risk + futures_price * sqrt_weights * correction, futures_price * residual)

    def option_move(option: OptionContract) -> NDArray[np.float64]:
        if option.expiration < next_time:
            raise ValueError(f"The next trading date must be no later than expiry for option {option.contract_id}.")
        maturity = option.time_to_expiry(next_time)
        if maturity == 0:
            direction = 1 if option.option_type == "call" else -1
            payoff = np.maximum(direction * (next_futures - option.strike), 0)
        else:
            remaining = _return_grid(parameters, maturity, integration_power + 2)
            payoff = remaining.payoff(next_futures, option)
        move = center(payoff) * (option.multiplier * step_discount * exp(-snapshot.rate * maturity))
        return np.append(move, 0) if intermediate_settlements else move

    multiplier = context.futures_contract.multiplier
    moves = [futures_risk * multiplier]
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
