from argparse import ArgumentParser
from collections.abc import Mapping
from csv import DictReader
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from matplotlib.figure import Figure

STRATEGIES = {
    "delta_hedging": ("Delta", "#5D9DC9"),
    "quadratic_hedging": ("Quadratic", "#59A790"),
    "static_hedging_with_multiple_options": ("Static", "#E6AD57"),
    "dynamic_hedging_with_transaction_costs": ("Dynamic with costs", "#AC91C5"),
}
METRICS = ("rmse", "expected_shortfall", "mean_pnl")
INK = "#263444"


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
                    confidence_level=float(row["confidence_level"]),
                    n_paths=int(row["n_paths"]),
                )
            scores = scenarios[name].values
            strategy = row["strategy"]
            values = {metric: float(row[metric]) for metric in METRICS}
            if strategy in scores or not all(map(isfinite, values.values())):
                raise ValueError(f"Duplicate strategy or nonfinite metrics in scenario {name}.")
            scores[strategy] = values
    if not scenarios or any(scenario.values.keys() != STRATEGIES.keys() for scenario in scenarios.values()):
        raise ValueError("Each scenario must contain metrics for all four strategies.")
    return scenarios


def _metric_titles(tail_probability: float) -> tuple[str, str, str]:
    return ("RMSE ↓", f"ES {100 * tail_probability:g}% ↓", "Mean net P&L ↑")


def _baseline_chart(scenario: ScenarioScores, destination: Path) -> None:
    figure = Figure(figsize=(12, 4.2), layout="constrained")
    axes = figure.subplots(1, len(METRICS))
    labels, colors = zip(*STRATEGIES.values(), strict=True)
    titles = _metric_titles(scenario.tail_probability)
    for axis, metric, title in zip(axes, METRICS, titles, strict=True):
        values = [scenario.values[strategy][metric] for strategy in STRATEGIES]
        magnitudes = [abs(value) for value in values if value]
        if magnitudes and max(magnitudes) >= 100 * min(magnitudes):
            axis.set_yscale("symlog", linthresh=min(magnitudes))
            title += "\nSymmetric log scale"
        positions = range(len(STRATEGIES))
        bars = axis.bar(positions, values, color=colors, width=0.68, zorder=3)
        axis.bar_label(bars, labels=[f"{value:,.2f}" for value in values], padding=3, fontsize=9)
        axis.axhline(0, color=INK, linewidth=0.8, zorder=2)
        axis.grid(axis="y", color="#E5E9EF", zorder=0)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xticks(positions, (*labels[:-1], "Dynamic\nwith costs"))
        axis.margins(y=0.20)
        axis.set_title(title, fontsize=12)
    futures_spread, option_spread = scenario.spreads
    axes[0].set_ylabel("Currency units per episode")
    figure.suptitle(
        "Hedging performance in the baseline scenario\n"
        f"{scenario.expected_jumps:g} expected jumps · {scenario.mean_abs_jump:.2%} mean absolute log jump · "
        f"{futures_spread:g} / {option_spread:g} bps futures / option spreads · {scenario.n_paths:,} paths",
    )
    figure.savefig(destination, dpi=240)


def create_figures(
    run_dir: Path, figure_dir: Path, *, baseline_name: str | None = None,
) -> tuple[Path]:
    scenarios = _read_scores(run_dir / "scenario_metrics.csv")
    if baseline_name is None:
        baseline_name = "intensity_medium__size_medium__spread_medium"
        if baseline_name not in scenarios:
            baseline_name = next(iter(scenarios))
    if baseline_name not in scenarios:
        raise ValueError(f"Unknown baseline scenario {baseline_name!r}.")
    figure_dir.mkdir(parents=True, exist_ok=True)
    baseline_chart = figure_dir / "baseline_strategy_metrics.png"
    _baseline_chart(scenarios[baseline_name], baseline_chart)
    return (baseline_chart,)


def main() -> None:
    parser = ArgumentParser(description="Build hedging charts from a completed simulation run.")
    parser.add_argument("run_dir", type=Path, help="Directory containing the experiment CSV files.")
    parser.add_argument("--figure-dir", type=Path, help="Destination for the figures.")
    parser.add_argument("--baseline", help="Scenario name to use in the direct comparison.")
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    default_figures = Path(__file__).resolve().parents[1] / "results" / "figures" / run_dir.name
    try:
        paths = create_figures(run_dir, args.figure_dir or default_figures, baseline_name=args.baseline)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print("Saved " + ", ".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
