from dataclasses import replace
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from config import (
    ACF_LAGS, CONTROLLED_CORRELATION, CONTROLLED_DIFFUSION_SEED, CONTROLLED_HALF_LIFE_DAYS, CONTROLLED_JUMP_INTENSITY,
    CONTROLLED_JUMP_RATE, CONTROLLED_JUMP_SEED, CONTROLLED_MEAN_VARIANCE, CONTROLLED_PATHS, CONTROLLED_SESSION_COUNT,
    CONTROLLED_VARIANCE_CV, INTERVAL_MINUTES, MARKET_SOURCES, SESSION_SLOTS,
)
from volatility_clustering.calibration import (
    BPV_ACF_NAMES, MODEL_NAMES, RV_ACF_NAMES, Sample, daily_path_variation, heston_parameters, kou_parameters, make_sample,
    observed_bootstrap, path_acf, project_paths, simulate_diffusion_component, simulate_jump_component, variation_acfs,
)
from volatility_clustering.figures import plot_controlled_acf, plot_controlled_paths, plot_historical_acf, plot_score_summary
from volatility_clustering.models.heston_kou import simulate_heston_kou
from volatility_clustering.models.kou import SimulationGrid, simulate_kou

MEASURES = {"RV": RV_ACF_NAMES, "BPV": BPV_ACF_NAMES}


def _interval(values: np.ndarray, tail: float) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    return tuple(np.quantile(finite, [tail, 1 - tail])) if finite.size else (np.nan, np.nan)


def _controlled_parameters() -> tuple[dict[str, float], dict[str, float]]:
    kou = {
        "log_drift": 0.0, "diffusion_variance": CONTROLLED_MEAN_VARIANCE, "jump_intensity": CONTROLLED_JUMP_INTENSITY,
        "up_probability": 0.5, "up_mean": 1 / CONTROLLED_JUMP_RATE, "down_mean": 1 / CONTROLLED_JUMP_RATE,
    }
    heston = {
        **kou, "log_half_life_days": log(CONTROLLED_HALF_LIFE_DAYS), "variance_cv": CONTROLLED_VARIANCE_CV,
        "correlation": CONTROLLED_CORRELATION,
    }
    return kou, heston


def evaluate_controlled(results_dir: Path) -> dict:
    kou, heston = _controlled_parameters()
    dates = pd.bdate_range("2000-01-03", periods=CONTROLLED_SESSION_COUNT)
    elapsed_days = (dates - dates[0]).days.to_numpy()
    starts = (elapsed_days[:, None] * (1_440 // INTERVAL_MINUTES) + np.arange(SESSION_SLOTS)).ravel()
    grid = SimulationGrid(starts, starts + 1)
    base = kou_parameters(kou)
    nested = replace(heston_parameters(heston), vol_of_variance=0)
    base_path = simulate_kou(grid, base, np.random.default_rng(CONTROLLED_DIFFUSION_SEED))
    nested_path = simulate_heston_kou(grid, nested, np.random.default_rng(CONTROLLED_DIFFUSION_SEED))
    nested_match = np.array_equal(base_path.log_returns, nested_path.log_returns) and np.array_equal(base_path.jump_counts, nested_path.jump_counts)
    if not nested_match:
        raise ValueError("The zero-volatility-of-variance Heston–Kou limit must match Kou.")
    jumps = simulate_jump_component(grid, base, CONTROLLED_PATHS, CONTROLLED_JUMP_SEED)
    example_paths = {}
    rows = []
    for model, candidate in zip(MODEL_NAMES, (kou, heston), strict=True):
        diffusion = simulate_diffusion_component(model, candidate, grid, CONTROLLED_PATHS, CONTROLLED_DIFFUSION_SEED, substeps=4)
        returns = (diffusion + jumps).reshape(CONTROLLED_PATHS, CONTROLLED_SESSION_COUNT, SESSION_SLOTS)
        rv_paths = daily_path_variation(returns)[:, :, 0]
        example_paths[model] = rv_paths[0]
        acfs = path_acf(rv_paths)
        for i, lag in enumerate(ACF_LAGS):
            lo, hi = _interval(acfs[:, i], 0.025)
            rows.append({"model": model, "measure": "RV", "lag": lag, "mean_acf": acfs[:, i].mean(), "path_q025": lo, "path_q975": hi})
    rv = pd.DataFrame(rows)
    jump_second_moment = 2 / CONTROLLED_JUMP_RATE**2
    expected_rv = SESSION_SLOTS * (CONTROLLED_MEAN_VARIANCE + CONTROLLED_JUMP_INTENSITY * jump_second_moment)
    (results_dir / "figures").mkdir(parents=True, exist_ok=True)
    rv.to_csv(results_dir / "controlled_comparison.csv", index=False)
    plot_controlled_paths(example_paths, expected_rv, results_dir / "figures" / "controlled_rv_paths.png")
    plot_controlled_acf(rv, results_dir / "figures" / "controlled_rv_acf.png")
    lag_one = rv.loc[rv["lag"].eq(1)].set_index("model")["mean_acf"].to_dict()
    print(f"Controlled experiment, mean lag-one RV autocorrelation: {lag_one}", flush=True)
    return {
        "paths": CONTROLLED_PATHS, "sessions_per_path": CONTROLLED_SESSION_COUNT, "displayed_path": 0,
        "jump_seed": CONTROLLED_JUMP_SEED, "diffusion_seed": CONTROLLED_DIFFUSION_SEED, "substeps": 4,
        "expected_rv": expected_rv, "shared_realized_jumps": True, "kou_parameters": kou, "heston_parameters": heston,
        "mean_lag_one_rv_acf": lag_one, "zero_vol_of_variance_matches_kou": nested_match,
    }


def _historical_sample(
    sample: Sample, raw_paths: dict[str, np.ndarray], profile: np.ndarray, settings: dict, label: str,
) -> tuple[list[dict], list[dict], dict]:
    market = variation_acfs(daily_path_variation(sample.returns[None])).iloc[0]
    simulated = {model: variation_acfs(daily_path_variation(raw_paths[model])) for model in MODEL_NAMES}
    predicted = {model: values.mean() for model, values in simulated.items()}
    path_indices = np.random.default_rng(settings["bootstrap_seed"] + 1).integers(
        0, settings["paths"], size=(settings["resamples"], settings["paths"]),
    )
    tail = (1 - settings["confidence_level"]) / 2
    predictions = {
        model: pd.DataFrame(values.to_numpy()[path_indices].mean(axis=1), columns=values.columns)
        for model, values in simulated.items()
    }
    if not all(np.isfinite(values.to_numpy()).all() for values in predictions.values()):
        raise ValueError(f"Undefined model autocorrelations on the {label} sample.")
    rows, summary = [], []
    common = {
        "source": label, "market": MARKET_SOURCES[label], "period": f"{sample.dates[0]:%Y-%m-%d} to {sample.dates[-1]:%Y-%m-%d}",
        "sessions": sample.session_count, "returns": int(np.isfinite(sample.returns).sum()),
    }
    estimates = {
        measure: {model: float((predicted[model][list(names)] - market[list(names)]).abs().mean()) for model in MODEL_NAMES}
        for measure, names in MEASURES.items()
    }
    decisions = {}
    for block in settings["block_lengths"]:
        observed_draws = observed_bootstrap(sample, profile, settings["resamples"], settings["bootstrap_seed"], block_length=block)
        for measure, names in MEASURES.items():
            columns = list(names)
            actual = observed_draws[columns].to_numpy()
            errors = {model: np.abs(prediction[columns].to_numpy() - actual).mean(axis=1) for model, prediction in predictions.items()}
            difference = estimates[measure]["Heston–Kou"] - estimates[measure]["Kou"]
            lower, upper = _interval(errors["Heston–Kou"] - errors["Kou"], tail)
            decision = "Heston–Kou" if upper < 0 else "Kou" if lower > 0 else "Inconclusive"
            decisions.setdefault(measure, {})[str(block)] = {
                "lower": lower, "upper": upper, "difference": difference, "decision": decision,
            }
            rows.append({
                **common, "row_type": "paired_mae", "measure": measure, "model": "Heston–Kou", "reference_model": "Kou",
                "block_length": block, "acf_mae": estimates[measure]["Heston–Kou"], "reference_mae": estimates[measure]["Kou"],
                "difference": difference, "ci_lower": lower, "ci_upper": upper, "decision": decision,
            })
            if block != settings["primary_block"]:
                continue
            for model in MODEL_NAMES:
                summary.append({
                    **common, "measure": measure, "model": model, "mae": estimates[measure][model],
                    "mae_difference_vs_kou": difference if model == "Heston–Kou" else np.nan,
                    "ci_lower_vs_kou": lower if model == "Heston–Kou" else np.nan,
                    "ci_upper_vs_kou": upper if model == "Heston–Kou" else np.nan,
                    "decision": decision if model == "Heston–Kou" else "",
                })
            for i, (lag, name) in enumerate(zip(ACF_LAGS, names, strict=True)):
                observed_lower, observed_upper = _interval(actual[:, i], tail)
                rows.append({
                    **common, "row_type": "acf", "measure": measure, "model": "Observed", "lag": lag, "acf": market[name],
                    "block_length": block, "ci_lower": observed_lower, "ci_upper": observed_upper,
                })
                for model in MODEL_NAMES:
                    rows.append({
                        **common, "row_type": "acf", "measure": measure, "model": model, "lag": lag,
                        "acf": predicted[model][name], "block_length": block,
                    })
    details = {"sessions": sample.session_count, "returns": common["returns"], "mae": estimates, "paired_mae_intervals": decisions}
    return rows, summary, details


def _market_paths(sample: Sample, manifest: dict, profile: np.ndarray) -> dict[str, np.ndarray]:
    settings = manifest["comparison"]
    models = manifest["models"]
    base = kou_parameters(models["Kou"]["parameters"])
    extended = kou_parameters(models["Heston–Kou"]["parameters"])
    if extended.jumps != base.jumps or extended.jump_intensity != base.jump_intensity:
        raise ValueError("Both historical models must have the same fitted jump process.")
    jumps = simulate_jump_component(sample.grid, base, settings["paths"], settings["jump_seed"])
    paths = {}
    for model in MODEL_NAMES:
        fit = models[model]
        diffusion = simulate_diffusion_component(
            model, fit["parameters"], sample.grid, settings["paths"], settings["diffusion_seed"], substeps=fit["substeps"],
        )
        paths[model] = project_paths(jumps + diffusion, sample, profile)
    return paths


def evaluate_experiment(markets: dict[str, tuple[pd.DataFrame, pd.DataFrame]], manifest: dict, results_dir: Path) -> dict:
    settings = manifest["comparison"]
    profile = np.asarray(manifest["intraday_profile"])
    comparisons, scores, market_details = [], [], {}
    for source, (daily, intraday) in markets.items():
        sample = make_sample(daily.loc[daily["split"].eq("test")], intraday)
        paths = _market_paths(sample, manifest, profile)
        rows, summary, market_details[source] = _historical_sample(sample, paths, profile, settings, source)
        comparisons.extend(rows)
        scores.extend(summary)
    comparison = pd.DataFrame(comparisons)
    summary = pd.DataFrame(scores)
    primary = settings["primary_source"]
    acfs = comparison.loc[comparison["row_type"].eq("acf")]
    primary_acfs = acfs.loc[acfs["source"].eq(primary)]
    limits = (min(0.0, acfs[["acf", "ci_lower"]].min().min()) - 0.025,
              max(0.0, acfs[["acf", "ci_upper"]].max().max()) + 0.025)
    with TemporaryDirectory(dir=results_dir) as folder:
        temporary = Path(folder)
        controlled = evaluate_controlled(temporary)
        comparison.to_csv(temporary / "model_comparison.csv", index=False)
        summary.to_csv(temporary / "test_score_summary.csv", index=False)
        plot_historical_acf(primary_acfs, "RV", temporary / "figures" / "historical_rv_acf.png", limits)
        plot_historical_acf(primary_acfs, "BPV", temporary / "figures" / "historical_bpv_acf.png", limits)
        plot_historical_acf(acfs.loc[acfs["source"].eq("spx")], "RV", temporary / "figures" / "historical_spx_rv_acf.png", limits)
        plot_score_summary(summary.loc[summary["source"].eq(primary)], settings["primary_block"], temporary / "figures" / "test_score_summary.png")
        (results_dir / "figures").mkdir(exist_ok=True)
        for file in (temporary / "figures").iterdir():
            file.replace(results_dir / "figures" / file.name)
        for name in ("controlled_comparison.csv", "model_comparison.csv", "test_score_summary.csv"):
            (temporary / name).replace(results_dir / name)
    print(summary.to_string(index=False), flush=True)
    return {
        "controlled": controlled, "markets": market_details, "shared_realized_jumps": True,
        "primary_source": primary, "primary_measure": settings["primary_measure"],
        "primary_comparison": market_details[primary]["paired_mae_intervals"][settings["primary_measure"]][str(settings["primary_block"])],
        "intervals": "Market lag pairs are resampled in common calendar blocks. Simulated paths are resampled with the same indices for both models. "
                     "Intervals are pointwise and conditional on fitted parameters. The primary comparison uses RV and the prespecified block length.",
    }
