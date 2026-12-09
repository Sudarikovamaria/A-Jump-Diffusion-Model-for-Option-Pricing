import json
from argparse import ArgumentParser
from collections.abc import Iterator
from csv import DictWriter, writer
from dataclasses import asdict, replace
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory

from numpy.random import Generator, SeedSequence, default_rng

from configs.simulation import DEFAULT_CONFIG, SimulationConfig
from hedging.grid_comparison import write_grid_comparisons
from hedging.hedging_episode import run_hedging_episode
from hedging.metrics import compare_strategies, inference_eligible
from hedging.pnl_accounting import PnLResult
from hedging.scenarios import Scenario
from hedging.simulation import simulate_episodes
from hedging.strategies.delta_hedging import DeltaHedging
from hedging.strategies.dynamic_hedging_with_transaction_costs import (
    DynamicHedgingWithTransactionCosts,
)
from hedging.strategies.quadratic_hedging import QuadraticHedging
from hedging.strategies.static_hedging_with_multiple_options import (
    StaticHedgingWithMultipleOptions,
)

STRATEGY_NAMES = (
    "delta_hedging",
    "quadratic_hedging",
    "quadratic_hedging_with_limits",
    "static_hedging_with_multiple_options",
    "dynamic_hedging_with_transaction_costs",
)
METRIC_NAMES = ("rmse", "expected_shortfall")
SCENARIO_COLUMNS = (
    "scenario", "jump_intensity", "expected_jumps", "mean_abs_log_jump", "futures_spread_bps", "option_spread_bps",
    "n_paths", "n_bootstrap", "seed", "tail_probability", "confidence_level",
)


def _paired_results(
    config: SimulationConfig, scenario: Scenario, rng: Generator,
) -> Iterator[tuple[str, dict[str, PnLResult]]]:
    futures, target, hedge_options = config.contracts()
    timestamps = config.timestamps()
    rebalance_times = timestamps[:-1:config.rebalance_every_days]
    parameters = scenario.parameters
    strategies = (
        (DeltaHedging(parameters), rebalance_times),
        (QuadraticHedging(parameters, config.integration_power), rebalance_times),
        (
            DynamicHedgingWithTransactionCosts(
                parameters, config.integration_power, cost_penalty=config.cost_penalty,
                position_limit=config.quadratic_position_limit, trade_limit=config.quadratic_trade_limit,
            ),
            rebalance_times,
        ),
        (StaticHedgingWithMultipleOptions(parameters), timestamps[:1]),
        (
            DynamicHedgingWithTransactionCosts(parameters, config.integration_power, cost_penalty=config.cost_penalty),
            rebalance_times,
        ),
    )
    episodes = simulate_episodes(
        scenario, futures_contract=futures, target_option=target, hedge_options=hedge_options, timestamps=timestamps,
        initial_futures_price=config.initial_futures_price, rate=config.rate, n_paths=config.n_paths, rng=rng,
    )
    for episode in episodes:
        results = {
            name: run_hedging_episode(episode, strategy, rebalance_times=times, initial_cash=config.initial_cash)
            for name, (strategy, times) in zip(STRATEGY_NAMES, strategies, strict=True)
        }
        yield episode.episode_id, results


def _scenario_columns(config: SimulationConfig, scenario: Scenario) -> dict[str, str | int | float]:
    parameters = scenario.parameters
    mean_abs_jump = parameters.up_probability / parameters.eta_up + (1 - parameters.up_probability) / parameters.eta_down
    return {
        "scenario": scenario.name,
        "jump_intensity": parameters.jump_intensity,
        "expected_jumps": parameters.jump_intensity * config.hedge_days / 365,
        "mean_abs_log_jump": mean_abs_jump,
        "futures_spread_bps": scenario.spreads.futures_bps,
        "option_spread_bps": scenario.spreads.options_bps,
        "n_paths": config.n_paths,
        "n_bootstrap": config.n_bootstrap,
        "seed": config.seed,
        "tail_probability": config.tail_probability,
        "confidence_level": config.confidence_level,
    }


def _write_results(
    config: SimulationConfig, scenarios: list[tuple[Scenario, SeedSequence, SeedSequence]], directory: Path,
) -> None:
    with (
        (directory / "scenario_metrics.csv").open("w", newline="", encoding="utf-8") as metrics_file,
        (directory / "pairwise_comparisons.csv").open("w", newline="", encoding="utf-8") as pairs_file,
        (directory / "path_pnl.csv").open("w", newline="", encoding="utf-8") as paths_file,
    ):
        metrics = DictWriter(metrics_file, fieldnames=(*SCENARIO_COLUMNS, "strategy", *METRIC_NAMES))
        pairs = writer(pairs_file)
        paths = writer(paths_file)
        metrics.writeheader()
        pairs.writerow(("scenario", "strategy_a", "strategy_b", "metric", "difference_a_minus_b", "lower", "upper", "inference_eligible"))
        paths.writerow(("scenario", "episode_id", *STRATEGY_NAMES))
        comparisons = []
        for index, (scenario, path_seed, bootstrap_seed) in enumerate(scenarios, start=1):
            print(f"[{index}/{len(scenarios)}] {scenario.name}", flush=True)
            rows = []
            for episode_id, results in _paired_results(config, scenario, default_rng(path_seed)):
                rows.append(results)
                paths.writerow((scenario.name, episode_id, *(results[name].net_pnl for name in STRATEGY_NAMES)))
            comparison = compare_strategies(
                rows, n_bootstrap=config.n_bootstrap, rng=default_rng(bootstrap_seed),
                tail_probability=config.tail_probability, confidence_level=config.confidence_level,
            )
            comparisons.append(comparison)
            conditions = _scenario_columns(config, scenario)
            for name, values in comparison.metrics.items():
                metrics.writerow({**conditions, "strategy": name, **asdict(values)})
            for pair in comparison.pairwise:
                for metric in METRIC_NAMES:
                    interval = getattr(pair, metric)
                    eligible = inference_eligible(config.n_paths, config.n_bootstrap, config.confidence_level, config.tail_probability, metric)
                    pairs.writerow((scenario.name, pair.strategy_a, pair.strategy_b, metric, interval.estimate,
                                    interval.lower if eligible else None, interval.upper if eligible else None, eligible))

    selected = [scenario for scenario, _, _ in scenarios]
    write_grid_comparisons(
        directory, selected, comparisons, METRIC_NAMES, n_paths=config.n_paths, n_bootstrap=config.n_bootstrap,
        confidence_level=config.confidence_level, tail_probability=config.tail_probability,
    )
    root = Path(__file__).resolve().parent
    sources = [Path(__file__), root / "configs" / "simulation.py", *sorted((root / "hedging").rglob("*.py"))]
    manifest = {
        "source_sha256": {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest() for path in sources if path.stat().st_size},
        "grid_intervals": "simultaneous across pairs within each metric",
        "grid_counts": "simultaneous across scenarios and pairs within each metric",
        "factor_intervals": "simultaneous across level contrasts and pairs within each metric",
        "factor_averaging": "equal weight for each combination of the other factors",
        "config": asdict(config), "scenarios": [asdict(scenario) for scenario in selected], "scenario_weights": "equal",
        "python": python_version(), "packages": {name: version(name) for name in ("numpy", "scipy", "matplotlib")},
    }
    (directory / "simulation_config.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")


def run_experiment(config: SimulationConfig, output_dir: Path, *, scenario_name: str | None = None) -> Path:
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Choose a new results directory: {output_dir}")
    grid = config.scenarios()
    market_seed, bootstrap_seed = SeedSequence(config.seed).spawn(2)
    models = dict.fromkeys(scenario.parameters for scenario in grid)
    path_seeds = dict(zip(models, market_seed.spawn(len(models)), strict=True))
    resample_seeds = dict(zip(models, bootstrap_seed.spawn(len(models)), strict=True))
    scenarios = [
        (scenario, path_seeds[scenario.parameters], resample_seeds[scenario.parameters])
        for scenario in grid
        if scenario_name is None or scenario.name == scenario_name
    ]
    if not scenarios:
        raise ValueError(f"No scenarios match {scenario_name!r}.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".simulation-", dir=output_dir.parent) as temp_dir:
        temporary = Path(temp_dir)
        _write_results(config, scenarios, temporary)
        temporary.rename(output_dir)
    return output_dir


def main() -> None:
    parser = ArgumentParser(description="Compare five hedging strategies on common Kou simulation paths.")
    parser.add_argument("--paths", type=int, default=DEFAULT_CONFIG.n_paths, help="Number of paths per scenario.")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_CONFIG.n_bootstrap, help="Paired bootstrap draws per scenario.")
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed, help="Seed for market paths.")
    parser.add_argument("--cost-penalty", type=float, default=DEFAULT_CONFIG.cost_penalty)
    parser.add_argument("--quadratic-position-limit", type=float, default=DEFAULT_CONFIG.quadratic_position_limit)
    parser.add_argument("--quadratic-trade-limit", type=float, default=DEFAULT_CONFIG.quadratic_trade_limit)
    parser.add_argument("--hedge-strike-ratios", nargs="+", type=float, default=DEFAULT_CONFIG.hedge_strike_ratios)
    parser.add_argument("--scenario", help="Run only the scenario with this exact name.")
    parser.add_argument("--output-dir", type=Path, help="New directory for output tables.")
    args = parser.parse_args()
    default_output = Path(__file__).resolve().parent / "results" / "simulation" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    try:
        config = replace(DEFAULT_CONFIG, n_paths=args.paths, n_bootstrap=args.bootstrap, seed=args.seed,
                         quadratic_position_limit=args.quadratic_position_limit, quadratic_trade_limit=args.quadratic_trade_limit,
                         cost_penalty=args.cost_penalty, hedge_strike_ratios=tuple(args.hedge_strike_ratios))
        output = run_experiment(config, args.output_dir or default_output, scenario_name=args.scenario)
    except (ArithmeticError, ValueError, FileExistsError) as error:
        parser.error(str(error))
    print(f"Results saved in {output}")


if __name__ == "__main__":
    main()
