from argparse import ArgumentParser
from csv import DictReader
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from matplotlib.figure import Figure

from .metrics import METRIC_NAMES

STRATEGIES = {
    "delta_hedging": ("Delta", "#5D9DC9"),
    "quadratic_hedging": ("Quadratic", "#59A790"),
    "quadratic_hedging_with_limits": ("Quadratic with limits", "#D98183"),
    "static_hedging_with_multiple_options": ("Static", "#E6AD57"),
    "dynamic_hedging_with_transaction_costs": ("Dynamic with costs", "#AC91C5"),
}
INK = "#263444"


@dataclass(frozen=True)
class ScenarioScores:
    expected_jumps: float
    mean_abs_jump: float
    spreads: tuple[float, float]
    tail_probability: float
    n_paths: int
    confidence_level: float
    values: dict[str, dict[str, float]] = field(default_factory=dict)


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
                    n_paths=int(row["n_paths"]),
                    confidence_level=float(row.get("confidence_level", 0.95)),
                )
            scores = scenarios[name].values
            strategy = row["strategy"]
            values = {metric: float(row[metric]) for metric in METRIC_NAMES}
            if strategy in scores or not all(map(isfinite, values.values())):
                raise ValueError(f"Duplicate strategy or nonfinite metrics in scenario {name}.")
            scores[strategy] = values
    if not scenarios:
        raise ValueError("No scenario metrics found.")
    names = next(iter(scenarios.values())).values.keys()
    if len(names) < 2 or not names <= STRATEGIES.keys() or any(scenario.values.keys() != names for scenario in scenarios.values()):
        raise ValueError("Each scenario must include the same two or more known strategies.")
    return scenarios


def _baseline_chart(scenario: ScenarioScores, destination: Path) -> None:
    figure = Figure(figsize=(12, 4.2), layout="constrained")
    axes = figure.subplots(1, len(METRIC_NAMES))
    names = [name for name in STRATEGIES if name in scenario.values]
    labels, colors = zip(*(STRATEGIES[name] for name in names), strict=True)
    titles = ("RMSE ↓", f"ES {100 * scenario.tail_probability:g}% ↓")
    labels_under_titles = ("Deviation from break-even", "Average loss in the worst outcomes")
    for axis, metric, title, caption in zip(axes, METRIC_NAMES, titles, labels_under_titles, strict=True):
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
    jump_label = "expected jump" if scenario.expected_jumps == 1 else "expected jumps"
    axes[0].set_ylabel("Currency units per episode")
    figure.suptitle(
        "Hedging performance in the baseline scenario\n"
        f"{scenario.expected_jumps:g} {jump_label} · {scenario.mean_abs_jump:.2%} mean absolute log jump · "
        f"{futures_spread:g} / {option_spread:g} bps futures / option spreads · {scenario.n_paths:,} paths",
    )
    figure.savefig(destination, dpi=240)


def _read_es_intervals(path: Path) -> dict[tuple[str, str, str], tuple[float, float]]:
    intervals = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in DictReader(file):
            if row["metric"] != "expected_shortfall" or row["inference_eligible"] != "True":
                continue
            scenario, first, second = row["scenario"], row["strategy_a"], row["strategy_b"]
            lower, upper = float(row["lower"]), float(row["upper"])
            if not (isfinite(lower) and isfinite(upper) and lower <= upper):
                raise ValueError(f"Invalid confidence interval in scenario {scenario}.")
            intervals[scenario, first, second] = lower, upper
            intervals[scenario, second, first] = -upper, -lower
    return intervals


def _format_bound(value: float) -> str:
    if 0 < abs(value) < 0.01:
        return f"{value:.2g}"
    return f"{value:,.2f}"


def _scenario_chart(
    scenarios: dict[str, ScenarioScores], intervals: dict[tuple[str, str, str], tuple[float, float]], destination: Path,
) -> None:
    sample = next(iter(scenarios.values()))
    ordered = sorted(scenarios.items(), key=lambda item: (item[1].spreads, item[1].expected_jumps, item[1].mean_abs_jump))
    level = f"{100 * sample.confidence_level:g}%"
    es = f"ES {100 * sample.tail_probability:g}%"
    headings = (
        "F/O spread (bps)", "Expected jumps", "Mean abs. log jump", f"Lowest {es} estimate",
        "Confirmed winner", "Limiting rival", f"{level} CI for ES gap",
    )
    rows = []
    for name, scenario in ordered:
        scores = {strategy: values["expected_shortfall"] for strategy, values in scenario.values.items()}
        best, *rivals = sorted(scores, key=scores.__getitem__)
        comparisons = {rival: intervals.get((name, rival, best)) for rival in rivals}
        unavailable = next((rival for rival, interval in comparisons.items() if interval is None), None)
        if unavailable is not None:
            rival, bounds, winner = unavailable, "Unavailable", False
        else:
            rival = min(rivals, key=lambda other: comparisons[other][0])
            lower, upper = comparisons[rival]
            bounds = f"[{_format_bound(lower)}, {_format_bound(upper)}]"
            winner = lower > 0
        futures, options = scenario.spreads
        rows.append((
            f"{futures:g} / {options:g}", f"{scenario.expected_jumps:g}", f"{scenario.mean_abs_jump:.2%}",
            f"{STRATEGIES[best][0]} ({scores[best]:,.2f})",
            STRATEGIES[best][0] if winner else "Unresolved", STRATEGIES[rival][0], bounds,
        ))

    figure = Figure(figsize=(14, max(4.5, 0.32 * (len(rows) + 1) + 1.65)), facecolor="white")
    axis = figure.add_axes((0.035, 0.115, 0.93, 0.79))
    axis.set_axis_off()
    table = axis.table(cellText=rows, colLabels=headings, cellLoc="center", colLoc="center",
                       colWidths=(0.135, 0.1, 0.115, 0.2, 0.155, 0.155, 0.14), bbox=(0, 0, 1, 1))
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#777777")
        cell.set_linewidth(0.55)
        if row == 0:
            cell.set_facecolor("#F1F1F1")
            cell.get_text().set_fontweight("bold")
        elif column == 4 and rows[row - 1][column] != "Unresolved":
            cell.get_text().set_fontweight("bold")

    figure.text(0.035, 0.967, f"Hedging winners by scenario ({es})", color=INK, fontsize=15, fontweight="bold", va="top")
    figure.text(0.035, 0.935, f"{len(rows)} scenarios. F/O = futures / option spread. Expected jumps are per hedge. ES and ES gaps are in currency units.",
                color=INK, fontsize=9.5, va="top")
    figure.text(0.035, 0.075, "A winner must have lower ES than every rival based on paired confidence intervals within that scenario.",
                color=INK, fontsize=9, va="top")
    figure.text(0.035, 0.048, "The ES gap is rival minus best. The table shows the rival whose interval has the lowest lower bound.",
                color=INK, fontsize=9, va="top")
    figure.savefig(destination, dpi=220)


def create_figures(run_dir: Path, figure_dir: Path, *, baseline_name: str | None = None) -> tuple[Path, Path]:
    scenarios = _read_scores(run_dir / "scenario_metrics.csv")
    intervals = _read_es_intervals(run_dir / "pairwise_comparisons.csv")
    if baseline_name is None:
        baseline_name = "intensity_medium__size_medium__spread_medium"
        if baseline_name not in scenarios:
            baseline_name = next(iter(scenarios))
    if baseline_name not in scenarios:
        raise ValueError(f"Unknown baseline scenario {baseline_name!r}.")

    figure_dir.mkdir(parents=True, exist_ok=True)
    baseline = figure_dir / "baseline_strategy_metrics.png"
    summary = figure_dir / "strategy_summary.png"
    _baseline_chart(scenarios[baseline_name], baseline)
    _scenario_chart(scenarios, intervals, summary)
    return baseline, summary


def main() -> None:
    parser = ArgumentParser(description="Build the baseline chart and ES scenario table from a completed simulation run.")
    default_run = Path(__file__).resolve().parents[1] / "results" / "simulation"
    parser.add_argument("run_dir", nargs="?", type=Path, default=default_run, help="Directory containing the experiment CSV files.")
    parser.add_argument("--figure-dir", type=Path, help="Destination for the figures (default: figures/ inside the run directory).")
    parser.add_argument("--baseline", help="Scenario name to use in the direct comparison.")
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    figure_dir = args.figure_dir or run_dir / "figures"
    try:
        paths = create_figures(run_dir, figure_dir, baseline_name=args.baseline)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    for path in paths:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
