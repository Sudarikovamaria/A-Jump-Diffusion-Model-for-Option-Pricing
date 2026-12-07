from collections.abc import Sequence
from csv import writer
from pathlib import Path

import numpy as np

from .metrics import ComparisonResult, inference_eligible, simultaneous_half_widths
from .scenarios import Scenario


def write_grid_comparisons(
    directory: Path, scenarios: Sequence[Scenario], comparisons: Sequence[ComparisonResult],
    metric_names: Sequence[str], *, n_paths: int, n_bootstrap: int, confidence_level: float, tail_probability: float,
) -> None:
    estimates = np.stack([result.estimates for result in comparisons])
    draws = np.stack([result.bootstrap for result in comparisons])
    pairs = [(pair.strategy_a, pair.strategy_b) for pair in comparisons[0].pairwise]
    eligible = [inference_eligible(n_paths, n_bootstrap, confidence_level, tail_probability, metric) for metric in metric_names]
    mean = estimates.mean(axis=0)
    widths = simultaneous_half_widths(draws.mean(axis=0), mean, confidence_level)
    joint_draws = draws.swapaxes(0, 1).reshape(n_bootstrap, -1, len(metric_names))
    scenario_widths = simultaneous_half_widths(joint_draws, estimates.reshape(-1, len(metric_names)),
                                               confidence_level).reshape(estimates.shape)
    with (directory / "grid_comparisons.csv").open("w", newline="", encoding="utf-8") as file:
        output = writer(file)
        output.writerow(("strategy_a", "strategy_b", "metric", "n_scenarios", "mean_difference_a_minus_b", "lower", "upper",
                         "inference_eligible", "a_better", "a_worse", "unresolved", "worst_scenario_for_a", "worst_difference_a_minus_b"))
        for j, (first, second) in enumerate(pairs):
            for k, metric in enumerate(metric_names):
                sign = 1 if metric == "mean_pnl" else -1
                advantage = sign * estimates[:, j, k]
                worst = int(np.argmin(advantage))
                better = int(np.sum(advantage > scenario_widths[:, j, k])) if eligible[k] else 0
                worse = int(np.sum(advantage < -scenario_widths[:, j, k])) if eligible[k] else 0
                value, width = mean[j, k], widths[j, k]
                output.writerow((first, second, metric, len(scenarios), value, value - width if eligible[k] else None, value + width if eligible[k] else None, eligible[k],
                                 better, worse, len(scenarios) - better - worse, scenarios[worst].name, estimates[worst, j, k]))
