from dataclasses import dataclass
from math import exp, expm1, isfinite, sqrt

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray

from volatility_clustering.models.kou import (
    KouParameters, SimulationGrid, SimulationResult, _jump_sums, _poisson_jump_counts, simulate_kou,
)


@dataclass(frozen=True)
class HestonKouParameters:
    """The base Kou diffusion variance is the long-run Heston variance."""

    kou: KouParameters
    mean_reversion: float
    vol_of_variance: float
    correlation: float
    initial_variance: float | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.mean_reversion) or self.mean_reversion <= 0 or self.long_run_variance <= 0:
            raise ValueError("Mean reversion and long-run variance must be positive.")
        if not isfinite(self.vol_of_variance) or self.vol_of_variance < 0 or not -1 <= self.correlation <= 1:
            raise ValueError("Volatility of variance must be nonnegative and correlation must lie in [-1, 1].")
        if self.initial_variance is not None and (not isfinite(self.initial_variance) or self.initial_variance < 0):
            raise ValueError("Initial variance must be finite and nonnegative.")

    @property
    def long_run_variance(self) -> float:
        return self.kou.diffusion_variance


def _next_variance(
    variance: NDArray[np.float64], width: float, parameters: HestonKouParameters, rng: Generator,
) -> NDArray[np.float64]:
    exponent = -parameters.mean_reversion * width
    variance_scale = parameters.vol_of_variance**2 * -expm1(exponent) / (4 * parameters.mean_reversion)
    degrees = 4 * parameters.mean_reversion * parameters.long_run_variance / parameters.vol_of_variance**2
    noncentrality = variance * exp(exponent) / variance_scale
    return variance_scale * rng.noncentral_chisquare(degrees, noncentrality)


def _deterministic_integrated_variance(
    grid: SimulationGrid, parameters: HestonKouParameters, initial: float, burn_in: float,
) -> NDArray[np.float64]:
    theta = parameters.long_run_variance
    widths = grid.widths
    elapsed = grid.starts - grid.starts[0] + burn_in
    deviations = (initial - theta) * np.exp(-parameters.mean_reversion * elapsed)
    integral = theta * widths - deviations * np.expm1(-parameters.mean_reversion * widths) / parameters.mean_reversion
    return np.maximum(integral, 0)


def simulate_heston_kou(
    grid: SimulationGrid, parameters: HestonKouParameters, rng: Generator, *, n_paths: int = 1,
    substeps: int = 4, burn_in: float | None = None,
) -> SimulationResult:
    """Sample exact CIR transitions and approximate integrated variance by trapezoids."""
    if substeps < 1:
        raise ValueError("Use at least one substep per observation.")
    if burn_in is None:
        burn_in = 10 / parameters.mean_reversion
    if not isfinite(burn_in) or burn_in < 0:
        raise ValueError("Burn-in must be finite and nonnegative.")
    theta = parameters.long_run_variance
    initial = theta if parameters.initial_variance is None else parameters.initial_variance
    vol_of_variance = parameters.vol_of_variance
    if vol_of_variance == 0 and initial == theta:
        return simulate_kou(grid, parameters.kou, rng, n_paths=n_paths)
    widths = grid.widths
    counts = _poisson_jump_counts(widths, parameters.kou.jump_intensity, n_paths, rng)
    returns = parameters.kou.log_drift * widths + _jump_sums(counts, parameters.kou.jumps, rng)
    if vol_of_variance == 0:
        integrated = _deterministic_integrated_variance(grid, parameters, initial, burn_in)
        returns += np.sqrt(integrated) * rng.standard_normal(counts.shape)
        return SimulationResult(returns, counts)
    variance = np.full(n_paths, initial, dtype=float)
    if burn_in:
        variance = _next_variance(variance, burn_in, parameters, rng)
    rho = parameters.correlation
    independent_scale = sqrt(1 - rho**2)
    for index, (gap, width) in enumerate(zip(grid.gaps, widths)):
        if gap:
            variance = _next_variance(variance, gap, parameters, rng)
        step = width / substeps
        for _ in range(substeps):
            next_variance = _next_variance(variance, step, parameters, rng)
            integrated = step * (variance + next_variance) / 2
            variance_shock = (next_variance - variance + parameters.mean_reversion * (integrated - theta * step)) / vol_of_variance
            independent_shock = np.sqrt(integrated) * rng.standard_normal(n_paths)
            returns[:, index] += rho * variance_shock + independent_scale * independent_shock
            variance = next_variance
    return SimulationResult(returns, counts)
