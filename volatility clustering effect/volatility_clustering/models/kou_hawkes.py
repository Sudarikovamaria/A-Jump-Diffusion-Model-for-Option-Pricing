from dataclasses import dataclass
from math import exp, isfinite

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray

from volatility_clustering.models.kou import KouParameters, SimulationGrid, SimulationResult, _with_constant_diffusion, simulate_kou


@dataclass(frozen=True)
class KouHawkesParameters:
    """The base Kou jump intensity is the baseline Hawkes intensity."""

    kou: KouParameters
    excitation: float
    decay: float

    def __post_init__(self) -> None:
        if not (isfinite(self.decay) and 0 <= self.excitation < self.decay):
            raise ValueError("Stationary exponential Hawkes requires 0 <= excitation < decay.")


def _event_times(
    start: float, stop: float, parameters: KouHawkesParameters, rng: Generator,
) -> NDArray[np.float64]:
    baseline = parameters.kou.jump_intensity
    time, excitation = start, 0.0
    events = []
    while time < stop:
        ceiling = baseline + excitation
        wait = rng.exponential(1 / ceiling)
        time += wait
        if time >= stop:
            break
        excitation *= exp(-parameters.decay * wait)
        if rng.random() * ceiling < baseline + excitation:
            events.append(time)
            excitation += parameters.excitation
    return np.asarray(events, dtype=float)


def _count_events(grid: SimulationGrid, events: NDArray[np.float64]) -> NDArray[np.int64]:
    events = events[events < grid.ends[-1]]
    indices = np.searchsorted(grid.ends, events, side="right")
    observed = events >= grid.starts[indices]
    return np.bincount(indices[observed], minlength=grid.ends.size)


def simulate_kou_hawkes(
    grid: SimulationGrid, parameters: KouHawkesParameters, rng: Generator, *, n_paths: int = 1,
    burn_in: float | None = None,
) -> SimulationResult:
    """Simulate event times by Ogata thinning, including between observations."""
    if burn_in is None:
        burn_in = 10 / (parameters.decay - parameters.excitation)
    if not isfinite(burn_in) or burn_in < 0:
        raise ValueError("Burn-in must be finite and nonnegative.")
    if parameters.excitation == 0 or parameters.kou.jump_intensity == 0:
        return simulate_kou(grid, parameters.kou, rng, n_paths=n_paths)
    start, stop = grid.starts[0] - burn_in, grid.ends[-1]
    counts = np.empty((n_paths, grid.ends.size), dtype=np.int64)
    for path in range(n_paths):
        events = _event_times(start, stop, parameters, rng)
        counts[path] = _count_events(grid, events)
    return _with_constant_diffusion(grid.widths, counts, parameters.kou, rng)
