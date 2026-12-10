import json
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory

import pandas as pd

from config import (
    ACF_LAGS, BOOTSTRAP_BLOCK_LENGTHS, BOOTSTRAP_PRIMARY_BLOCK, CONFIDENCE_LEVEL, EVALUATION_PATHS, EVALUATION_RESAMPLES,
    EXPERIMENT_SEED, FIT_GENERATIONS, FIT_PATHS, FIT_POPULATION_PER_PARAMETER, FIT_RECHECK_CANDIDATES, FIT_RECHECK_PATHS,
    FIT_RELATIVE_TOLERANCE, FIT_SCREENING_SUBSTEPS, FIT_SEARCH_RESTARTS, INTERVAL_MINUTES, MARKET_SOURCES, PROCESSED_DIR, RESULTS_DIR, RETURN_QUANTILES, TRAIN_WEIGHT_RESAMPLES,
)
from volatility_clustering.calibration import check_heston_step, fit_model, make_sample, measure_paths, training_scales
from volatility_clustering.diagnostics import fit_intraday_scale


def input_hashes(folder: Path) -> dict[str, str]:
    hashes = {}
    for market in MARKET_SOURCES:
        for suffix in ("5min.csv.gz", "sessions.csv"):
            filename = f"{market}_{suffix}"
            with (folder / filename).open("rb") as source:
                hashes[filename] = file_digest(source, "sha256").hexdigest()
    return hashes


def read_market(folder: Path, source: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily = pd.read_csv(folder / f"{source}_sessions.csv", parse_dates=["session_date"], index_col="session_date")
    intraday = pd.read_csv(folder / f"{source}_5min.csv.gz", parse_dates=["session_date"])
    return daily, intraday


def write_manifest(path: Path, manifest: dict) -> None:
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)


def comparison_settings() -> dict:
    return {
        "acf_lags": list(ACF_LAGS), "return_quantiles": list(RETURN_QUANTILES), "block_lengths": list(BOOTSTRAP_BLOCK_LENGTHS),
        "primary_block": BOOTSTRAP_PRIMARY_BLOCK, "confidence_level": CONFIDENCE_LEVEL, "resamples": EVALUATION_RESAMPLES,
        "paths": EVALUATION_PATHS, "jump_seed": EXPERIMENT_SEED + 300, "diffusion_seed": EXPERIMENT_SEED + 301,
        "bootstrap_seed": EXPERIMENT_SEED + 400,
        "primary_source": "spx500usd", "primary_measure": "RV",
    }


def fit_experiment(daily: pd.DataFrame, intraday: pd.DataFrame, hashes: dict[str, str], workers: int) -> dict:
    train = make_sample(daily.loc[daily["split"].eq("train")], intraday)
    validation = make_sample(daily.loc[daily["split"].eq("validation")], intraday)
    profile = fit_intraday_scale(pd.DataFrame(train.returns)).to_numpy()
    observed = measure_paths(train.returns[None], profile).iloc[0]
    scale_seed = EXPERIMENT_SEED + 10
    scales = training_scales(train, profile, scale_seed)
    seed = EXPERIMENT_SEED + 100
    step_seed = EXPERIMENT_SEED + 200
    processes = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    with processes as pool:
        map_candidates = pool.map if pool else 1
        print(f"Fitting Kou on {train.session_count} complete training sessions.", flush=True)
        kou, _ = fit_model("Kou", train, profile, observed, scales, seed, map_candidates)
        print(f"Kou training loss {kou['training_loss']:.5f}. Both searches converged: {kou['converged']}.", flush=True)
        print("Fitting Heston–Kou on the same training sessions with Kou's fitted jump law.", flush=True)
        heston, screening = fit_model("Heston–Kou", train, profile, observed, scales, seed, map_candidates, common_jumps=kou["parameters"])
        print(f"Heston–Kou training loss {heston['training_loss']:.5f}. Both searches converged: {heston['converged']}.", flush=True)
        checks = [check_heston_step(heston, validation, profile, scales, step_seed, coarse=4)]
        if checks[0]["outside_tolerance"]:
            print("Validation requires eight Heston substeps. Rechecking training candidates before testing.", flush=True)
            heston, _ = fit_model(
                "Heston–Kou", train, profile, observed, scales, seed, map_candidates, common_jumps=kou["parameters"], substeps=8, previous_search=screening,
            )
            checks.append(check_heston_step(heston, validation, profile, scales, step_seed, coarse=8))
    print(f"Validation finished. Heston–Kou uses {heston['substeps']} substeps.", flush=True)
    return {
        "status": "frozen_before_test", "input_sha256": hashes, "python": python_version(),
        "versions": {package: version(package) for package in ("numpy", "pandas", "exchange-calendars", "scipy", "matplotlib")},
        "time_unit_minutes": INTERVAL_MINUTES,
        "samples": {
            name: {
                "start": str(rows.index.min().date()), "end": str(rows.index.max().date()),
                "calendar_sessions": len(rows), "primary_sessions": int(rows["complete_regular_session"].sum()),
            }
            for name in ("train", "validation", "test")
            for rows in [daily.loc[daily["split"].eq(name)]]
        },
        "experiment": "Kou versus Heston–Kou with a common compound-Poisson jump law and shared realized jumps at evaluation",
        "calibration_source": MARKET_SOURCES["spx500usd"],
        "historical_test_sources": dict(MARKET_SOURCES),
        "intraday_profile": profile.tolist(), "train_moments": observed.to_dict(), "train_moment_scales": scales.to_dict(),
        "fit_settings": {
            "workers": workers, "maximum_generations": FIT_GENERATIONS, "population_per_parameter": FIT_POPULATION_PER_PARAMETER,
            "relative_tolerance": FIT_RELATIVE_TOLERANCE, "searches": FIT_SEARCH_RESTARTS, "screening_substeps": FIT_SCREENING_SUBSTEPS,
            "paths": FIT_PATHS, "recheck_paths": FIT_RECHECK_PATHS,
            "recheck_elite_candidates": FIT_RECHECK_CANDIDATES, "weight_bootstrap": {
                "resamples": TRAIN_WEIGHT_RESAMPLES, "block_length": BOOTSTRAP_PRIMARY_BLOCK, "seed": scale_seed,
            },
        },
        "validation": {
            "rule": "Use four substeps if the change at eight is within half the training bootstrap SE plus three Monte Carlo SEs.",
            "checks": checks, "selected_substeps": heston["substeps"], "outside_tolerance": checks[-1]["outside_tolerance"],
        },
        "models": {"Kou": kou, "Heston–Kou": heston}, "comparison": comparison_settings(),
    }


def main() -> None:
    parser = ArgumentParser(description="Compare volatility clustering in Kou and Heston–Kou.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--workers", type=int, default=4)
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--controlled-only", action="store_true", help="Run the shared-jump simulation without market data.")
    phases.add_argument("--fit-only", action="store_true", help="Save the frozen train and validation specification.")
    phases.add_argument("--evaluate-from", type=Path, help="Reuse a frozen specification to reproduce both comparisons.")
    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    if args.controlled_only:
        from volatility_clustering.evaluation import evaluate_controlled

        evaluate_controlled(args.results_dir)
        return
    hashes = input_hashes(args.processed_dir)
    markets = {}
    manifest_path = args.results_dir / "run_manifest.json"
    if args.evaluate_from:
        manifest = json.loads(args.evaluate_from.read_text())
        if manifest["input_sha256"] != hashes or manifest["comparison"] != comparison_settings():
            raise ValueError("The prepared data and comparison settings must match the saved specification.")
    else:
        markets["spx500usd"] = read_market(args.processed_dir, "spx500usd")
        manifest = fit_experiment(*markets["spx500usd"], hashes, args.workers)
        write_manifest(manifest_path, manifest)
    if not args.fit_only:
        from volatility_clustering.evaluation import evaluate_experiment

        markets.update({source: read_market(args.processed_dir, source) for source in MARKET_SOURCES if source not in markets})
        manifest["evaluation"] = evaluate_experiment(markets, manifest, args.results_dir)
        manifest["status"] = "test_evaluated"
        write_manifest(manifest_path, manifest)


if __name__ == "__main__":
    main()
