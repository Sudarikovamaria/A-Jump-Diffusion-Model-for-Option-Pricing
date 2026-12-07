from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import ceil

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray

from .pnl_accounting import PnLResult


@dataclass(frozen=True)
class HedgingMetrics:
    rmse: float
    expected_shortfall: float
    mean_pnl: float


@dataclass(frozen=True)
class MetricDifference:
    estimate: float
    lower: float
    upper: float


@dataclass(frozen=True)
class PairwiseComparison:
    strategy_a: str
    strategy_b: str
    rmse: MetricDifference
    expected_shortfall: MetricDifference
    mean_pnl: MetricDifference


@dataclass(frozen=True)
class ComparisonResult:
    metrics: Mapping[str, HedgingMetrics]
    pairwise: Sequence[PairwiseComparison]
    estimates: NDArray[np.float64]
    bootstrap: NDArray[np.float64]


def _metric_values(pnl: NDArray[np.float64], tail_probability: float) -> NDArray[np.float64]:
    tail_mass = pnl.shape[0] * tail_probability
    tail_count = ceil(tail_mass)
    worst_losses = -np.partition(pnl, tail_count - 1, axis=0)[:tail_count]
    boundary_loss = worst_losses[-1]
    expected_shortfall = boundary_loss + (worst_losses - boundary_loss).sum(axis=0) / tail_mass
    rmse = np.sqrt(np.mean(pnl**2, axis=0))
    return np.column_stack((rmse, expected_shortfall, pnl.mean(axis=0)))


def inference_eligible(n_paths: int, n_bootstrap: int, confidence_level: float, tail_probability: float, metric: str) -> bool:
    enough_draws = n_bootstrap * (1 - confidence_level) >= 10 - 1e-10
    enough_tail = metric != "expected_shortfall" or n_paths * tail_probability >= 20
    return n_paths >= 30 and enough_draws and enough_tail


def simultaneous_half_widths(
    bootstrap: NDArray[np.float64], estimates: NDArray[np.float64], confidence_level: float,
) -> NDArray[np.float64]:
    deviations = np.abs(bootstrap - estimates)
    scales = np.sqrt(np.mean(deviations**2, axis=0))
    standardized = np.divide(deviations, scales, out=np.zeros_like(deviations), where=scales > 0)
    critical = np.quantile(standardized.max(axis=1), confidence_level, axis=0, method="higher")
    return scales * critical


def compare_strategies(
    paired_results: Sequence[Mapping[str, PnLResult]],
    *,
    n_bootstrap: int,
    rng: Generator,
    tail_probability: float = 0.05,
    confidence_level: float = 0.95,
) -> ComparisonResult:
    if len(paired_results) < 2:
        raise ValueError("Provide at least two paired episodes for a bootstrap comparison.")
    if n_bootstrap < 2:
        raise ValueError("Provide at least two bootstrap resamples.")
    if not (0 < tail_probability <= 1 and 0 < confidence_level < 1):
        raise ValueError("Provide valid tail and confidence probabilities.")
    names = tuple(paired_results[0])
    first_keys = paired_results[0].keys()
    if len(names) < 2 or any(row.keys() != first_keys for row in paired_results):
        raise ValueError("Every episode must contain results for the same two or more strategies.")
    pnl = np.array([[row[name].net_pnl for name in names] for row in paired_results], dtype=float)
    if not np.all(np.isfinite(pnl)):
        raise ValueError("All net P&L values must be finite.")

    left, right = np.array(list(combinations(range(len(names)), 2))).T
    values = _metric_values(pnl, tail_probability)
    estimates = values[left] - values[right]
    bootstrap = np.empty((n_bootstrap, *estimates.shape))
    for sample_index in range(n_bootstrap):
        rows = rng.integers(pnl.shape[0], size=pnl.shape[0])
        sample = _metric_values(pnl[rows], tail_probability)
        bootstrap[sample_index] = sample[left] - sample[right]
    half_widths = simultaneous_half_widths(bootstrap, estimates, confidence_level)

    metrics = {name: HedgingMetrics(*map(float, row)) for name, row in zip(names, values, strict=True)}
    pairwise = []
    for first, second, differences, widths in zip(left, right, estimates, half_widths, strict=True):
        intervals = [
            MetricDifference(float(estimate), float(estimate - width), float(estimate + width))
            for estimate, width in zip(differences, widths, strict=True)
        ]
        pairwise.append(PairwiseComparison(names[first], names[second], *intervals))
    return ComparisonResult(metrics, pairwise, estimates, bootstrap)
