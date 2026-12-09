from collections.abc import Sequence
from csv import writer
from pathlib import Path

import numpy as np

from .metrics import METRIC_NAMES, ComparisonResult, inference_eligible, simultaneous_half_widths


def write_grid_comparisons(
    directory: Path, comparisons: Sequence[ComparisonResult], *,
    n_paths: int, n_bootstrap: int, confidence_level: float, tail_probability: float,
) -> None:
    estimates = np.stack([result.estimates for result in comparisons])
    draws = np.stack([result.bootstrap for result in comparisons])
    mean = estimates.mean(axis=0)
    widths = simultaneous_half_widths(draws.mean(axis=0), mean, confidence_level)
    eligible = [inference_eligible(n_paths, n_bootstrap, confidence_level, tail_probability, metric) for metric in METRIC_NAMES]
    with (directory / "grid_comparisons.csv").open("w", newline="", encoding="utf-8") as file:
        output = writer(file)
        output.writerow(("strategy_a", "strategy_b", "metric", "n_scenarios", "mean_difference_a_minus_b", "lower", "upper",
                         "inference_eligible"))
        for j, (first, second) in enumerate(comparisons[0].strategy_pairs):
            for k, metric in enumerate(METRIC_NAMES):
                value, width = mean[j, k], widths[j, k]
                output.writerow((first, second, metric, len(comparisons), value,
                                 value - width if eligible[k] else None, value + width if eligible[k] else None, eligible[k]))
