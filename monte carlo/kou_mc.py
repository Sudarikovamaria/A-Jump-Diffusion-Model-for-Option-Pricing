"""European stock options under Kou, with annual risk-neutral parameters."""

from dataclasses import dataclass
from math import exp, isfinite, log, pi, sqrt

import numpy as np
from numpy.random import SeedSequence, default_rng
from scipy.integrate import quad
from scipy.stats import norm


@dataclass(frozen=True)
class Parameters:
    spot: float = 100.0
    strike: float = 98.0
    maturity: float = 0.5
    rate: float = 0.05
    sigma: float = 0.16
    intensity: float = 1.0
    up_probability: float = 0.4
    eta_up: float = 10.0
    eta_down: float = 5.0

    def __post_init__(self):
        if not all(isfinite(x) for x in vars(self).values()):
            raise ValueError("All parameters must be finite.")
        if min(self.spot, self.strike, self.maturity, self.sigma) <= 0:
            raise ValueError("Spot, strike, maturity and diffusion volatility must be positive.")
        if self.intensity < 0 or not 0 <= self.up_probability <= 1:
            raise ValueError("Invalid jump intensity or upward probability.")
        # eta_up > 2 ensures finite payoff variance for CLT standard errors.
        if self.eta_up <= 2 or self.eta_down <= 0:
            raise ValueError("MC confidence intervals require eta_up > 2 and eta_down > 0.")

    @property
    def compensator(self):
        return (self.up_probability * self.eta_up / (self.eta_up - 1)
                + (1 - self.up_probability) * self.eta_down / (self.eta_down + 1) - 1)


def sample_terminal(p: Parameters, size: int, streams):
    """Exact terminal law: Poisson thinning and conditional gamma jump sums.

    Independent random streams keep results unchanged when batches are resized.
    """
    if size < 1:
        raise ValueError("Use at least one path.")
    # Each row draws independent upward/downward Poisson counts. Assign gamma
    # draws in the same row order so the stream does not depend on batch size.
    counts = streams[1].poisson(
        p.intensity * p.maturity * np.array([p.up_probability, 1 - p.up_probability]),
        size=(size, 2),
    )
    normal = streams[0].standard_normal(size)
    jump_sums = streams[2].gamma(counts, 1 / np.array([p.eta_up, p.eta_down]))
    drift = p.rate - p.intensity * p.compensator - 0.5 * p.sigma**2
    return p.spot * np.exp(drift * p.maturity + p.sigma * sqrt(p.maturity) * normal
                           + jump_sums[:, 0] - jump_sums[:, 1])


def random_streams(seed: int):
    return tuple(default_rng(child) for child in SeedSequence(seed).spawn(3))


@dataclass
class Moments:
    """Stable pooled sample moments; no need to retain all paths."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, values):
        count = len(values)
        mean = float(np.mean(values))
        delta = mean - self.mean
        total = self.count + count
        self.m2 += float(np.sum((values - mean)**2)) + delta**2 * self.count * count / total
        self.mean += delta * count / total
        self.count = total

    @property
    def standard_error(self):
        if self.count < 2:
            raise ValueError("At least two paths are required for a standard error.")
        return sqrt(self.m2 / (self.count - 1) / self.count)


def characteristic_function(u, p: Parameters):
    """Characteristic function of log(S_T / S_0) under Q."""
    jump_cf = (p.up_probability * p.eta_up / (p.eta_up - 1j * u)
               + (1 - p.up_probability) * p.eta_down / (p.eta_down + 1j * u))
    drift = p.rate - p.intensity * p.compensator - 0.5 * p.sigma**2
    return np.exp(p.maturity * (1j * u * drift - 0.5 * p.sigma**2 * u**2
                                + p.intensity * (jump_cf - 1)))


def reference_call(p: Parameters):
    """Independent numerical Fourier inversion, not Kou's Hh series formula."""
    k = log(p.strike / p.spot)

    def probability(tilt):
        denominator = characteristic_function(-1j * tilt, p)

        def integrand(u):
            return (np.exp(-1j * u * k) * characteristic_function(u - 1j * tilt, p)
                    / (1j * u * denominator)).real

        value, error = quad(integrand, 0, np.inf, epsabs=1e-10, epsrel=1e-10, limit=300)
        if error > 1e-8:
            raise ArithmeticError(f"Fourier integration error too large: {error}")
        return 0.5 + value / pi

    return p.spot * probability(1) - p.strike * exp(-p.rate * p.maturity) * probability(0)


def run_mc(p: Parameters, checkpoints, *, seed=42, batch_size=100_000, confidence=0.95):
    if not 0 < confidence < 1 or batch_size < 1:
        raise ValueError("Invalid confidence level or batch size.")
    checkpoints = list(checkpoints)
    if not checkpoints or any(n < 2 or int(n) != n for n in checkpoints):
        raise ValueError("Each checkpoint must be an integer of at least two paths.")
    if checkpoints != sorted(set(checkpoints)):
        raise ValueError("Checkpoints must be strictly increasing.")
    streams = random_streams(seed)
    call, put, stock = Moments(), Moments(), Moments()
    reference = reference_call(p)
    discount = exp(-p.rate * p.maturity)
    z = norm.ppf((1 + confidence) / 2)
    rows = []
    for checkpoint in checkpoints:
        while call.count < checkpoint:
            terminal = sample_terminal(p, min(batch_size, checkpoint - call.count), streams)
            call.update(discount * np.maximum(terminal - p.strike, 0))
            put.update(discount * np.maximum(p.strike - terminal, 0))
            stock.update(discount * terminal)
        half_width = z * call.standard_error
        rows.append({
            "paths": checkpoint, "call_price": call.mean, "standard_error": call.standard_error,
            "ci_lower": call.mean - half_width, "ci_upper": call.mean + half_width,
            "fourier_reference": reference, "error_vs_reference": call.mean - reference,
            "put_price": put.mean, "discounted_stock_mean": stock.mean,
            "discounted_stock_se": stock.standard_error,
            "put_call_parity_residual": call.mean - put.mean - p.spot + p.strike * discount,
        })
    return rows
