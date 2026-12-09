from argparse import ArgumentParser
from collections import Counter
from collections.abc import Mapping, Sequence
from csv import DictReader, writer
from dataclasses import dataclass, field, replace
from math import isclose, isfinite
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

STRATEGIES = {
    "delta_hedging": ("Delta", "#5D9DC9"),
    "quadratic_hedging": ("Quadratic", "#59A790"),
    "quadratic_hedging_with_limits": ("Quadratic with limits", "#59A790"),
    "static_hedging_with_multiple_options": ("Static", "#E6AD57"),
    "dynamic_hedging_with_transaction_costs": ("Dynamic with costs", "#AC91C5"),
}
METRICS = ("rmse", "expected_shortfall")
INK = "#263444"
UNRESOLVED_COLOR = "#D5DAE0"
MISSING_COLOR = "#F2F4F7"


@dataclass(frozen=True)
class ScenarioScores:
    expected_jumps: float
    mean_abs_jump: float
    spreads: tuple[float, float]
    tail_probability: float
    confidence_level: float
    n_paths: int
    values: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def conditions(self) -> tuple[float, float, tuple[float, float]]:
        return self.expected_jumps, self.mean_abs_jump, self.spreads


@dataclass(frozen=True)
class Leader:
    strategies: Sequence[str]
    value: float
    gap: float
    uncertainty: str | None = None

    @property
    def confirmed(self) -> bool:
        return self.uncertainty is None


def _read_scores(path: Path) -> dict[str, ScenarioScores]:
    scenarios = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in DictReader(file):
            name = row["scenario"]
            if name not in scenarios:
                scenarios[name] = ScenarioScores(
                    expected_jumps=float(row["expected_jumps"]),
                    mean_abs_jump=float(row["mean_abs_log_jump"]),
                    spreads=(float(row["futures_spread_bps"]), float(row["option_spread_bps"])),
                    tail_probability=float(row["tail_probability"]),
                    confidence_level=float(row.get("confidence_level", 0.95)),
                    n_paths=int(row["n_paths"]),
                )
            scores = scenarios[name].values
            strategy = row["strategy"]
            values = {metric: float(row[metric]) for metric in METRICS}
            if strategy in scores or not all(map(isfinite, values.values())):
                raise ValueError(f"Duplicate strategy or nonfinite metrics in scenario {name}.")
            scores[strategy] = values
    if not scenarios:
        raise ValueError("No scenario metrics found.")
    names = next(iter(scenarios.values())).values.keys()
    if len(names) < 2 or not names <= STRATEGIES.keys() or any(scenario.values.keys() != names for scenario in scenarios.values()):
        raise ValueError("Each scenario must include the same two or more known strategies.")
    return scenarios


def _read_intervals(path: Path) -> dict[tuple[str, str, str, str], tuple[float, float] | None]:
    intervals = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in DictReader(file):
            scenario, metric = row["scenario"], row["metric"]
            first, second = row["strategy_a"], row["strategy_b"]
            eligible = row.get("inference_eligible") == "True"
            lower, upper = (float(row["lower"]), float(row["upper"])) if eligible else (0.0, 0.0)
            intervals[scenario, metric, first, second] = (lower, upper) if eligible else None
            intervals[scenario, metric, second, first] = (-upper, -lower) if eligible else None
    return intervals


def _rank_strategies(
    scenarios: Mapping[str, ScenarioScores], intervals: Mapping[tuple[str, str, str, str], tuple[float, float] | None],
) -> dict[tuple[str, str], Leader]:
    leaders = {}
    for name, scenario in scenarios.items():
        for metric in METRICS:
            scores = {strategy: values[metric] for strategy, values in scenario.values.items()}
            ranking = sorted(scores, key=scores.__getitem__)
            first, second = ranking[:2]
            tied = [strategy for strategy in ranking if isclose(scores[strategy], scores[first], rel_tol=1e-12, abs_tol=1e-12)]
            bounds = [intervals.get((name, metric, first, other)) for other in ranking[1:]]
            uncertainty = None
            if len(tied) > 1:
                uncertainty = "Tied estimates"
            elif any(bound is not None and bound[0] <= 0 <= bound[1] for bound in bounds):
                uncertainty = "CI includes 0"
            elif any(bound is None for bound in bounds):
                uncertainty = "CI unavailable"
            elif not all(upper < 0 for _, upper in bounds):
                uncertainty = "CI does not favor leader"
            leaders[name, metric] = Leader(tied, scores[first], scores[second] - scores[first], uncertainty)
    return leaders


def _metric_titles(tail_probability: float) -> tuple[str, str]:
    return ("RMSE ↓", f"ES {100 * tail_probability:g}% ↓")


def _baseline_chart(scenario: ScenarioScores, destination: Path, comparison: str) -> None:
    figure = Figure(figsize=(12, 4.2), layout="constrained")
    axes = figure.subplots(1, len(METRICS))
    names = [name for name in STRATEGIES if name in scenario.values]
    labels, colors = zip(*(STRATEGIES[name] for name in names), strict=True)
    titles = _metric_titles(scenario.tail_probability)
    labels_under_titles = ("Deviation from break-even", "Average loss in the worst outcomes")
    for axis, metric, title, caption in zip(axes, METRICS, titles, labels_under_titles, strict=True):
        values = [scenario.values[strategy][metric] for strategy in names]
        magnitudes = [abs(value) for value in values if value]
        if magnitudes and max(magnitudes) >= 100 * min(magnitudes):
            axis.set_yscale("symlog", linthresh=min(magnitudes))
            caption += " · symmetric log scale"
        positions = range(len(names))
        bars = axis.bar(positions, values, color=colors, width=0.68, zorder=3)
        axis.bar_label(bars, labels=[f"{value:,.2f}" for value in values], padding=3, fontsize=9)
        axis.axhline(0, color=INK, linewidth=0.8, zorder=2)
        axis.grid(axis="y", color="#E5E9EF", zorder=0)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xticks(positions, [label.replace(" with ", "\nwith ") for label in labels])
        axis.margins(y=0.20)
        axis.set_title(f"{title}\n{caption}", fontsize=11)
    futures_spread, option_spread = scenario.spreads
    axes[0].set_ylabel("Currency units per episode")
    figure.suptitle(
        f"Hedging performance in the baseline scenario · {comparison}\n"
        f"{scenario.expected_jumps:g} expected jumps · {scenario.mean_abs_jump:.2%} mean absolute log jump · "
        f"{futures_spread:g} / {option_spread:g} bps futures / option spreads · {scenario.n_paths:,} paths",
    )
    figure.savefig(destination, dpi=240)


def _winner_maps(
    scenarios: Mapping[str, ScenarioScores], leaders: Mapping[tuple[str, str], Leader], destination: Path, comparison: str,
) -> None:
    expected_jumps = sorted({scenario.expected_jumps for scenario in scenarios.values()})
    jump_sizes = sorted({scenario.mean_abs_jump for scenario in scenarios.values()})
    spread_levels = sorted({scenario.spreads for scenario in scenarios.values()})
    cells = {scenario.conditions: name for name, scenario in scenarios.items()}
    if len(cells) != len(scenarios):
        raise ValueError("The winner maps require one scenario per combination of market conditions.")
    figure = Figure(figsize=(max(7.5, 4.2 * len(spread_levels) + 1), 8.0), layout="constrained")
    axes = figure.subplots(len(METRICS), len(spread_levels), squeeze=False)
    sample = next(iter(scenarios.values()))
    for row, (metric, title) in enumerate(zip(METRICS, _metric_titles(sample.tail_probability), strict=True)):
        for column, spreads in enumerate(spread_levels):
            axis = axes[row, column]
            for y, count in enumerate(expected_jumps):
                for x, size in enumerate(jump_sizes):
                    name = cells.get((count, size, spreads))
                    leader = leaders[name, metric] if name is not None else None
                    _draw_cell(axis, x, y, leader)
            axis.set_xlim(-0.5, len(jump_sizes) - 0.5)
            axis.set_ylim(-0.5, len(expected_jumps) - 0.5)
            axis.set_xticks(range(len(jump_sizes)), [f"{value:.2%}" for value in jump_sizes])
            axis.set_yticks(range(len(expected_jumps)), [f"{value:g}" for value in expected_jumps])
            axis.tick_params(length=0, labelbottom=row == len(METRICS) - 1, labelleft=column == 0)
            axis.spines[:].set_visible(False)
            if row == 0:
                axis.set_title(f"Spreads · Futures {spreads[0]:g} bps / Options {spreads[1]:g} bps")
            if column == 0:
                axis.set_ylabel(f"{title}\nExpected jumps per hedge")
            if row == len(METRICS) - 1:
                axis.set_xlabel("Mean absolute log jump")
    handles = [
        *(Patch(facecolor=color, label=label) for name, (label, color) in STRATEGIES.items() if name in sample.values),
        Patch(facecolor=UNRESOLVED_COLOR, label="No clear leader"),
        Patch(
            facecolor="white", edgecolor=INK, linewidth=1.6,
            label=f"Confirmed within scenario ({100 * sample.confidence_level:g}% CI)",
        ),
    ]
    if len(cells) < len(expected_jumps) * len(jump_sizes) * len(spread_levels):
        handles.append(Patch(facecolor=MISSING_COLOR, label="Scenario not run"))
    figure.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    figure.suptitle(
        f"Leading hedge by scenario · {comparison}\n"
        "Each cell shows the best estimate and its gap to the second-best estimate (currency units)\n"
        f"A clear leader must beat all three rivals in the pairwise confidence intervals · {sample.n_paths:,} paths per scenario",
    )
    figure.savefig(destination, dpi=240)


def _draw_cell(axis: Axes, x: int, y: int, leader: Leader | None) -> None:
    if leader is None:
        color, lines = MISSING_COLOR, ("Scenario not run",)
    else:
        color = STRATEGIES[leader.strategies[0]][1] if leader.confirmed else UNRESOLVED_COLOR
        lines = (f"{leader.value:,.2f}", f"Gap to #2: {leader.gap:,.2f}")
        if leader.uncertainty is not None:
            lines += ("No clear leader", leader.uncertainty)
    confirmed = leader is not None and leader.confirmed
    axis.add_patch(Rectangle(
        (x - 0.46, y - 0.46), 0.92, 0.92, facecolor=color,
        edgecolor=INK if confirmed else "none", linewidth=1.6,
    ))
    for index, line in enumerate(lines):
        offset = 0.18 * ((len(lines) - 1) / 2 - index)
        emphasized = leader is not None and index == 0
        axis.text(x, y + offset, line, ha="center", va="center", color=INK,
                  fontsize=10 if emphasized else 8, fontweight="bold" if emphasized else "normal")


def _win_table(leaders: Mapping[tuple[str, str], Leader], names: Sequence[str], n_scenarios: int, destination: Path) -> None:
    wins = Counter((metric, name) for (_, metric), leader in leaders.items() for name in leader.strategies)
    confirmed = Counter(
        (metric, leader.strategies[0]) for (_, metric), leader in leaders.items() if leader.confirmed
    )
    columns = [f"{metric}_{field_name}" for metric in METRICS for field_name in ("leads", "confirmed")]
    with destination.open("w", newline="", encoding="utf-8") as file:
        output = writer(file)
        output.writerow(("strategy", "n_scenarios", *columns))
        for name in names:
            counts = [count[metric, name] for metric in METRICS for count in (wins, confirmed)]
            output.writerow((name, n_scenarios, *counts))


def create_figures(
    run_dir: Path, figure_dir: Path, *, baseline_name: str | None = None,
) -> tuple[Path, ...]:
    scenarios = _read_scores(run_dir / "scenario_metrics.csv")
    intervals = _read_intervals(run_dir / "pairwise_comparisons.csv")
    if baseline_name is None:
        baseline_name = "intensity_medium__size_medium__spread_medium"
        if baseline_name not in scenarios:
            baseline_name = next(iter(scenarios))
    if baseline_name not in scenarios:
        raise ValueError(f"Unknown baseline scenario {baseline_name!r}.")

    variants = [
        ("Quadratic", "quadratic_hedging_with_limits", figure_dir, "strategy_win_counts.csv"),
    ]
    if "quadratic_hedging_with_limits" in scenarios[baseline_name].values:
        variants.append(("Quadratic with limits", "quadratic_hedging", figure_dir / "with_limits", "strategy_win_counts_with_limits.csv"))

    saved = []
    for label, omitted, directory, table_name in variants:
        selected = {
            name: replace(scenario, values={key: value for key, value in scenario.values.items() if key != omitted})
            for name, scenario in scenarios.items()
        }
        baseline = selected[baseline_name]
        leaders = _rank_strategies(selected, intervals)
        directory.mkdir(parents=True, exist_ok=True)
        baseline_chart = directory / "baseline_strategy_metrics.png"
        maps = directory / "scenario_winners.png"
        table = run_dir / table_name
        _baseline_chart(baseline, baseline_chart, label)
        _winner_maps(selected, leaders, maps, label)
        _win_table(leaders, [name for name in STRATEGIES if name in baseline.values], len(selected), table)
        saved.extend((baseline_chart, maps, table))
    return tuple(saved)


def main() -> None:
    parser = ArgumentParser(description="Build hedging charts and the win table from a completed simulation run.")
    parser.add_argument("run_dir", type=Path, help="Directory containing the experiment CSV files.")
    parser.add_argument("--figure-dir", type=Path, help="Destination for the figures (default: figures/ inside the run directory).")
    parser.add_argument("--baseline", help="Scenario name to use in the direct comparison.")
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    default_figures = run_dir / "figures"
    try:
        paths = create_figures(run_dir, args.figure_dir or default_figures, baseline_name=args.baseline)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print("Saved " + ", ".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
