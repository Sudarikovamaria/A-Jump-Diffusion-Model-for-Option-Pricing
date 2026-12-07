from collections.abc import Mapping, Sequence
from csv import writer
from itertools import combinations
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

    levels: Mapping[str, Sequence] = {
        "jump_intensity": [s.parameters.jump_intensity for s in scenarios],
        "mean_abs_log_jump": [s.parameters.up_probability / s.parameters.eta_up
                              + (1 - s.parameters.up_probability) / s.parameters.eta_down for s in scenarios],
        "spread_bps_futures_options": [(s.spreads.futures_bps, s.spreads.options_bps) for s in scenarios],
    }
    labels, contrasts, contrast_draws = [], [], []
    for factor, values in levels.items():
        unique = sorted(set(values))
        for low, high in combinations(unique, 2):
            low_cells = [i for i, value in enumerate(values) if value == low]
            high_cells = [i for i, value in enumerate(values) if value == high]
            labels.append((factor, low, high))
            contrasts.append(estimates[high_cells].mean(axis=0) - estimates[low_cells].mean(axis=0))
            contrast_draws.append(draws[high_cells].mean(axis=0) - draws[low_cells].mean(axis=0))
    with (directory / "factor_contrasts.csv").open("w", newline="", encoding="utf-8") as file:
        output = writer(file)
        output.writerow(("factor", "low", "high", "strategy_a", "strategy_b", "metric", "change_high_minus_low",
                         "lower", "upper", "inference_eligible"))
        if labels:
            changes = np.stack(contrasts)
            all_draws = np.stack(contrast_draws, axis=1)
            widths = simultaneous_half_widths(all_draws.reshape(n_bootstrap, -1, len(metric_names)),
                                             changes.reshape(-1, len(metric_names)), confidence_level).reshape(changes.shape)
            for i, label in enumerate(labels):
                for j, pair in enumerate(pairs):
                    for k, metric in enumerate(metric_names):
                        value, width = changes[i, j, k], widths[i, j, k]
                        output.writerow((*label, *pair, metric, value, value - width if eligible[k] else None, value + width if eligible[k] else None, eligible[k]))
