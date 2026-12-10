from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd
from numpy.random import Generator
from numpy.typing import NDArray

from config import INTERVAL_MINUTES


@dataclass(frozen=True)
class SimulationGrid:
    """Interval times in units of one five-minute observation."""

    starts: NDArray[np.float64]
    ends: NDArray[np.float64]

    def __post_init__(self) -> None:
        starts = np.array(self.starts, dtype=float, copy=True)
        ends = np.array(self.ends, dtype=float, copy=True)
        if starts.ndim != 1 or starts.size == 0 or starts.shape != ends.shape:
            raise ValueError("Provide matching one-dimensional arrays of interval starts and ends.")
        if not (np.isfinite(starts).all() and np.isfinite(ends).all()):
            raise ValueError("Interval times must be finite.")
        if np.any(ends <= starts) or np.any(starts[1:] < ends[:-1]):
            raise ValueError("Intervals must have positive widths and be ordered without overlaps.")
        starts.setflags(write=False)
        ends.setflags(write=False)
        object.__setattr__(self, "starts", starts)
        object.__setattr__(self, "ends", ends)

    @classmethod
    def from_interval_ends(cls, timestamps: pd.Series | pd.DatetimeIndex) -> "SimulationGrid":
        times = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
        if len(times) == 0:
            raise ValueError("Provide at least one observation timestamp.")
        step = pd.Timedelta(minutes=INTERVAL_MINUTES)
        starts = np.asarray((times - times[0]) / step, dtype=float)
        return cls(starts, starts + 1)

    @property
    def widths(self) -> NDArray[np.float64]:
        return self.ends - self.starts

    @property
    def gaps(self) -> NDArray[np.float64]:
        return np.r_[0.0, self.starts[1:] - self.ends[:-1]]


@dataclass(frozen=True)
class KouJumpParameters:
    up_probability: float
    up_rate: float
    down_rate: float

    def __post_init__(self) -> None:
        if not 0 <= self.up_probability <= 1:
            raise ValueError("The upward jump probability must be between zero and one.")
        if not all(isfinite(rate) and rate > 0 for rate in (self.up_rate, self.down_rate)):
            raise ValueError("The exponential jump rates must be positive and finite.")


@dataclass(frozen=True)
class KouParameters:
    """Physical-measure parameters with drift specified for log returns."""

    log_drift: float
    diffusion_variance: float
    jump_intensity: float
    jumps: KouJumpParameters

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in (self.log_drift, self.diffusion_variance, self.jump_intensity)):
            raise ValueError("Kou parameters must be finite.")
        if self.diffusion_variance < 0 or self.jump_intensity < 0:
            raise ValueError("Diffusion variance and jump intensity must be nonnegative.")


@dataclass(frozen=True)
class SimulationResult:
    log_returns: NDArray[np.float64]
    jump_counts: NDArray[np.int64]


def _jump_sums(counts: NDArray[np.int64], jumps: KouJumpParameters, rng: Generator) -> NDArray[np.float64]:
    upward_counts = rng.binomial(counts, jumps.up_probability)
    upward = rng.gamma(upward_counts, 1 / jumps.up_rate)
    downward = rng.gamma(counts - upward_counts, 1 / jumps.down_rate)
    return upward - downward


def _poisson_jump_counts(
    widths: NDArray[np.float64], intensity: float, n_paths: int, rng: Generator,
) -> NDArray[np.int64]:
    return rng.poisson(intensity * widths, size=(n_paths, widths.size))


def _with_constant_diffusion(
    widths: NDArray[np.float64], counts: NDArray[np.int64], parameters: KouParameters, rng: Generator,
) -> SimulationResult:
    diffusion = np.sqrt(parameters.diffusion_variance * widths) * rng.standard_normal(counts.shape)
    returns = parameters.log_drift * widths + diffusion + _jump_sums(counts, parameters.jumps, rng)
    return SimulationResult(returns, counts)


def simulate_kou(
    grid: SimulationGrid, parameters: KouParameters, rng: Generator, *, n_paths: int = 1,
) -> SimulationResult:
    widths = grid.widths
    counts = _poisson_jump_counts(widths, parameters.jump_intensity, n_paths, rng)
    return _with_constant_diffusion(widths, counts, parameters, rng)


def to_observed_returns(
    simulation: SimulationResult, observations: pd.DataFrame, intraday_scale: pd.Series, *, path: int = 0,
) -> pd.DataFrame:
    returns = simulation.log_returns[path]
    if returns.size != len(observations):
        raise ValueError("The simulated path and the observation grid must have the same number of intervals.")
    observed = observations["log_return"].notna()
    scale = observations["slot"].map(intraday_scale)
    result = observations[["session_date", "slot", "interval_end_utc"]].copy()
    result["log_return"] = (scale * returns).where(observed)
    result["true_jump"] = pd.Series(simulation.jump_counts[path] > 0, index=result.index, dtype="boolean").where(observed)
    return result
