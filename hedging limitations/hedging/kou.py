from cmath import exp as complex_exp
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, exp, expm1, fsum, inf, isfinite, log, nextafter, pi, sqrt, ulp

from numpy import expm1 as complex_expm1
from numpy import geomspace
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import log_ndtr

_FREQUENCY_LIMIT = 10.0
_INTERVAL_RATIO = 4.0
_ABSOLUTE_TOLERANCE = 5e-13
_RELATIVE_TOLERANCE = 1e-12
_SUBDIVISION_LIMIT = 200
_MIN_PRICE_TO_ERROR_RATIO = 100.0
_GAUSSIAN_TAIL_BOUND = exp(-_FREQUENCY_LIMIT**2 / 2) / _FREQUENCY_LIMIT


@dataclass(frozen=True)
class KouParameters:
    sigma: float
    jump_intensity: float
    up_probability: float
    eta_up: float
    eta_down: float

    def __post_init__(self) -> None:
        values = (self.sigma, self.jump_intensity, self.up_probability, self.eta_up, self.eta_down)
        if not all(map(isfinite, values)):
            raise ValueError("Kou parameters must be finite.")
        if self.sigma <= 0 or self.jump_intensity < 0:
            raise ValueError("Diffusion volatility must be positive and jump intensity must be nonnegative.")
        if not 0 <= self.up_probability <= 1:
            raise ValueError("The probability of an upward jump must be between zero and one.")
        if self.eta_up <= 1 or self.eta_down <= 0:
            raise ValueError("The upward jump rate must exceed one and the downward rate must be positive.")

    @property
    def jump_compensator(self) -> float:
        return self.up_probability / (self.eta_up - 1) - (1 - self.up_probability) / (self.eta_down + 1)


def _fourier_integral(transform: Callable[[float], complex], phase: float, first_boundary: float) -> tuple[float, float]:
    first_boundary = min(_FREQUENCY_LIMIT, first_boundary)
    intervals = ceil(log(_FREQUENCY_LIMIT / first_boundary, _INTERVAL_RATIO)) + 1
    boundaries = [0.0, *geomspace(first_boundary, _FREQUENCY_LIMIT, intervals)]
    values, errors = [], []
    for lower, upper in pairwise(boundaries):
        for component, weight in ((lambda u: transform(u).real, "cos"), (lambda u: transform(u).imag, "sin")):
            value, error, _, *messages = quad(
                component, lower, upper, weight=weight, wvar=phase, epsabs=_ABSOLUTE_TOLERANCE / (2 * intervals),
                epsrel=_RELATIVE_TOLERANCE / (2 * intervals), limit=_SUBDIVISION_LIMIT, full_output=1,
            )
            if messages or not (isfinite(value) and isfinite(error)):
                raise ArithmeticError(messages[0] if messages else "Nonfinite Kou Fourier integral.")
            values.append(value)
            errors.append(error)
    value, error = fsum(values), fsum(errors)
    if error > max(_ABSOLUTE_TOLERANCE, _RELATIVE_TOLERANCE * abs(value)):
        raise ArithmeticError(f"Kou Fourier integration exceeded its tolerance: {error:g}.")
    return value, error + _GAUSSIAN_TAIL_BOUND


def _damping(log_moneyness: float, drift: float, variance: float, jumps: list[tuple[float, float]], is_call: bool) -> float:
    edge, direction = (1.0, 1) if is_call else (0.0, -1)
    pole = direction * min((abs(rate) for _, rate in jumps if direction * rate > 0), default=inf)

    def slope(tilt: float) -> float:
        jump_mean = fsum(count * rate / (rate - tilt)**2 for count, rate in jumps)
        return direction * (drift + variance * tilt + jump_mean - log_moneyness)

    edge_slope = slope(edge)
    step = min(abs(pole - edge) / 4, 1 / (1 + abs(edge_slope)))
    near = edge + direction * step
    if near == edge:
        near = nextafter(edge, pole)
    if near == pole:
        raise ArithmeticError("No representable damping contour for this Kou tail.")
    if slope(near) >= 0:
        return near
    far = nextafter(pole, edge) if isfinite(pole) else edge + direction * max(1.0, -edge_slope / variance)
    return brentq(slope, min(near, far), max(near, far))


def _otm_value(futures: float, strike: float, maturity: float, rate: float, parameters: KouParameters, is_call: bool) -> tuple[float, float, float, float]:
    direction = 1 if is_call else -1
    diffusion_std = parameters.sigma * sqrt(maturity)
    variance = diffusion_std**2
    jump_count = parameters.jump_intensity * maturity
    log_moneyness = log(strike) - log(futures)
    drift = -variance / 2 - jump_count * parameters.jump_compensator
    d2 = (drift - log_moneyness) / diffusion_std
    log_no_jump = -rate * maturity - jump_count
    asset = log_no_jump + drift + variance / 2 + log_ndtr(direction * (d2 + diffusion_std))
    strike_leg = log(strike) + log_no_jump + log_ndtr(direction * d2)
    futures_leg = log(futures) + asset
    larger, smaller = (futures_leg, strike_leg) if is_call else (strike_leg, futures_leg)
    price = -exp(larger) * expm1(smaller - larger)
    delta = direction * exp(asset)
    if jump_count == 0:
        return price, delta, ulp(price), ulp(delta)

    up_count = jump_count * parameters.up_probability
    down_count = jump_count * (1 - parameters.up_probability)
    terms = ((up_count, parameters.eta_up), (down_count, -parameters.eta_down))
    jumps = [(count, signed_rate) for count, signed_rate in terms if count > 0]
    tilt = _damping(log_moneyness, drift, variance, jumps, is_call)
    tilted_jumps = [(count * signed_rate / (signed_rate - tilt), signed_rate - tilt) for count, signed_rate in jumps]
    tilted_count = fsum(count for count, _ in tilted_jumps)
    jump_probability = -expm1(-tilted_count)
    phase = (log_moneyness - drift - variance * tilt) / diffusion_std
    boundary = diffusion_std * min(abs(tilt), abs(tilt - 1), *(abs(rate) for _, rate in tilted_jumps))
    log_weight = log(strike) + log_no_jump + tilt * (drift - log_moneyness) + variance * tilt**2 / 2
    log_weight += tilted_count + log(jump_probability) - log(pi * diffusion_std)
    price_scale = exp(log_weight - log(tilt * (tilt - 1)))
    delta_scale = exp(log_weight - log(futures * abs(tilt - 1)))
    if price_scale == 0 and delta_scale == 0:
        return price, delta, ulp(price), ulp(delta)

    def delta_transform(frequency: float) -> complex:
        argument = 1j * frequency / diffusion_std
        moment = sum(count * rate / (rate - argument) for count, rate in tilted_jumps)
        characteristic = -complex_exp(moment - tilted_count - frequency**2 / 2) * complex_expm1(-moment) / jump_probability
        return characteristic * (tilt - 1) / (tilt - 1 + argument)

    def price_transform(frequency: float) -> complex:
        return delta_transform(frequency) * tilt / complex(tilt, frequency / diffusion_std)

    price_integral, price_error = _fourier_integral(price_transform, phase, boundary)
    delta_integral, delta_error = _fourier_integral(delta_transform, phase, boundary)
    if price_integral <= _MIN_PRICE_TO_ERROR_RATIO * price_error:
        raise ArithmeticError("Kou inversion could not resolve the OTM price at the requested accuracy.")
    price += price_scale * price_integral
    delta += direction * delta_scale * delta_integral
    return price, delta, price_scale * price_error + ulp(price), delta_scale * delta_error + ulp(delta)


def _option_value(futures: float, strike: float, maturity: float, rate: float, parameters: KouParameters, is_call: bool) -> tuple[float, float]:
    if not all(map(isfinite, (futures, strike, maturity, rate))) or min(futures, strike) <= 0 or maturity < 0:
        raise ValueError("Inputs must be finite, prices positive and maturity nonnegative.")
    difference = futures - strike
    if maturity == 0:
        direction = 1 if is_call else -1
        intrinsic = direction * difference
        delta = 0.5 if intrinsic == 0 else float(intrinsic > 0)
        return max(intrinsic, 0), direction * delta

    otm_call = difference <= 0
    price, delta, price_error, delta_error = _otm_value(futures, strike, maturity, rate, parameters, otm_call)
    discount = exp(-rate * maturity)
    upper_price = discount * min(futures, strike)
    lower_delta, upper_delta = (0.0, discount) if otm_call else (-discount, 0.0)
    if not 0 <= price <= upper_price + price_error or not lower_delta - delta_error <= delta <= upper_delta + delta_error:
        raise ArithmeticError("Kou price or delta violates its no-arbitrage bound beyond the estimated error.")
    if price > upper_price:
        if abs(delta - upper_delta) > delta_error + ulp(discount):
            raise ArithmeticError("Kou price and delta disagree at the upper price bound.")
        price, delta = upper_price, upper_delta
    delta = min(upper_delta, max(lower_delta, delta))
    if is_call == otm_call:
        return price, delta
    return price + discount * abs(difference), delta + (discount if is_call else -discount)


def call_price_and_delta(futures_price: float, strike: float, maturity: float, rate: float, parameters: KouParameters) -> tuple[float, float]:
    return _option_value(futures_price, strike, maturity, rate, parameters, is_call=True)


def put_price_and_delta(futures_price: float, strike: float, maturity: float, rate: float, parameters: KouParameters) -> tuple[float, float]:
    return _option_value(futures_price, strike, maturity, rate, parameters, is_call=False)


def call_price(futures_price: float, strike: float, maturity: float, rate: float, parameters: KouParameters) -> float:
    return call_price_and_delta(futures_price, strike, maturity, rate, parameters)[0]


def call_delta(futures_price: float, strike: float, maturity: float, rate: float, parameters: KouParameters) -> float:
    return call_price_and_delta(futures_price, strike, maturity, rate, parameters)[1]


def put_price(futures_price: float, strike: float, maturity: float, rate: float, parameters: KouParameters) -> float:
    return put_price_and_delta(futures_price, strike, maturity, rate, parameters)[0]


def put_delta(futures_price: float, strike: float, maturity: float, rate: float, parameters: KouParameters) -> float:
    return put_price_and_delta(futures_price, strike, maturity, rate, parameters)[1]
