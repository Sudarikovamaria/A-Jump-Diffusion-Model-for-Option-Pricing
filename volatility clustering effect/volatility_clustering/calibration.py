from dataclasses import dataclass, replace
from math import log, sqrt
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from config import (
    ACF_LAGS, BOOTSTRAP_PRIMARY_BLOCK, FIT_GENERATIONS, FIT_PATHS, FIT_POPULATION_PER_PARAMETER, FIT_RECHECK_CANDIDATES,
    FIT_RECHECK_PATHS, FIT_RELATIVE_TOLERANCE, FIT_SCREENING_SUBSTEPS, FIT_SEARCH_RESTARTS, INTERVAL_MINUTES, RETURN_QUANTILES, SESSION_SLOTS, STEP_CHECK_PATHS,
    TRAIN_WEIGHT_RESAMPLES,
)
from volatility_clustering.diagnostics import (
    _acf_from_moments, _divide, _lag_moments, _session_block_weights, align_session_returns, daily_variation,
)
from volatility_clustering.models.heston_kou import HestonKouParameters, simulate_heston_kou
from volatility_clustering.models.kou import KouJumpParameters, KouParameters, SimulationGrid, simulate_kou

MODEL_NAMES = ("Kou", "Heston–Kou")
RV_ACF_NAMES = tuple(f"rv_acf_{lag}" for lag in ACF_LAGS)
BPV_ACF_NAMES = tuple(f"bpv_acf_{lag}" for lag in ACF_LAGS)
QUANTILE_NAMES = tuple(f"return_q{round(100 * quantile):02d}" for quantile in RETURN_QUANTILES)
SCALE_NAMES = (*QUANTILE_NAMES, "mean_standardized_return", "mean_rv", "mean_bpv", "rv_cv")
MOMENT_NAMES = (*SCALE_NAMES, *RV_ACF_NAMES, *BPV_ACF_NAMES)
COMMON_BOUNDS = (("log_drift", -0.06, 0.06), ("diffusion_variance", 0.20, 3.0))
JUMP_BOUNDS = (
    ("jump_intensity", 0.0005, 0.12), ("up_probability", 0.1, 0.9), ("up_mean", 0.25, 6.0), ("down_mean", 0.25, 6.0),
)
HESTON_BOUNDS = (
    ("log_half_life_days", log(0.1), log(40)), ("variance_cv", 0.02, 2.0), ("correlation", -0.95, 0.95),
)
BOUNDS = {"Kou": COMMON_BOUNDS + JUMP_BOUNDS, "Heston–Kou": COMMON_BOUNDS + HESTON_BOUNDS}
INITIAL = {"Kou": (0.0, 0.9, 0.025, 0.5, 1.4, 1.6), "Heston–Kou": (0.0, 0.9, log(3), 0.5, -0.4)}


@dataclass(frozen=True)
class Sample:
    dates: pd.Index
    returns: np.ndarray
    positions: np.ndarray
    grid: SimulationGrid
    session_count: int


def make_sample(daily: pd.DataFrame, intraday: pd.DataFrame) -> Sample:
    eligible = daily["complete_regular_session"]
    selected = intraday.loc[intraday["session_date"].isin(daily.index[eligible])].sort_values(["session_date", "slot"])
    slots = selected["slot"].to_numpy(dtype=int) - 1
    positions = daily.index.get_indexer(selected["session_date"]) * SESSION_SLOTS + slots
    grid = SimulationGrid.from_interval_ends(selected["interval_end_utc"])
    returns = align_session_returns(selected, daily.index).to_numpy()
    return Sample(daily.index, returns, positions, grid, int(eligible.sum()))


def _mean(values: np.ndarray) -> np.ndarray:
    return _divide(np.nansum(values, axis=-1), np.isfinite(values).sum(axis=-1))


def daily_path_variation(returns: np.ndarray) -> np.ndarray:
    paths, days, slots = returns.shape
    variation = daily_variation(pd.DataFrame(returns.reshape(-1, slots)))
    return variation.to_numpy().reshape(paths, days, 2)


def _scale_moments(returns: np.ndarray, profile: np.ndarray, variation: np.ndarray) -> np.ndarray:
    paths = returns.shape[0]
    quantiles = np.nanquantile(returns.reshape(paths, -1), RETURN_QUANTILES, axis=1).T
    standardized_mean = _mean((returns / profile).reshape(paths, -1))
    mean_rv, mean_bpv = _mean(variation[:, :, 0]), _mean(variation[:, :, 1])
    deviations = variation[:, :, 0] - mean_rv[:, None]
    rv_cv = _divide(np.sqrt(_mean(deviations**2)), mean_rv)
    return np.column_stack((quantiles, standardized_mean, mean_rv, mean_bpv, rv_cv))


def path_acf(daily_values: np.ndarray) -> np.ndarray:
    series = [pd.Series(path) for path in daily_values]
    return np.column_stack([
        _acf_from_moments(np.asarray([_lag_moments(path, lag).sum(axis=0) for path in series])) for lag in ACF_LAGS
    ])


def variation_acfs(variation: np.ndarray) -> pd.DataFrame:
    rv = path_acf(variation[:, :, 0])
    bpv = path_acf(variation[:, :, 1])
    return pd.DataFrame(np.column_stack((rv, bpv)), columns=(*RV_ACF_NAMES, *BPV_ACF_NAMES))


def measure_paths(returns: np.ndarray, profile: np.ndarray) -> pd.DataFrame:
    variation = daily_path_variation(returns)
    scale = pd.DataFrame(_scale_moments(returns, profile, variation), columns=SCALE_NAMES)
    return pd.concat((scale, variation_acfs(variation)), axis=1)


def observed_bootstrap(
    sample: Sample, profile: np.ndarray, resamples: int, seed: int, *, block_length: int = BOOTSTRAP_PRIMARY_BLOCK,
    include_scale: bool = False,
) -> pd.DataFrame:
    count = len(sample.dates)
    weights = _session_block_weights(count, block_length, resamples, seed)
    variation = daily_path_variation(sample.returns[None])[0]
    curves = [
        _acf_from_moments(weights @ _lag_moments(pd.Series(variation[:, column]), lag))
        for column in (0, 1) for lag in ACF_LAGS
    ]
    draws = pd.DataFrame(np.column_stack(curves), columns=(*RV_ACF_NAMES, *BPV_ACF_NAMES))
    if include_scale:
        indices = np.array([np.repeat(np.arange(count), row.astype(int)) for row in weights])
        scale = np.vstack([
            _scale_moments(sample.returns[batch], profile, variation[batch])
            for batch in np.array_split(indices, max(1, (resamples + 23) // 24))
        ])
        draws = pd.concat((pd.DataFrame(scale, columns=SCALE_NAMES), draws), axis=1)
    return draws


def training_scales(sample: Sample, profile: np.ndarray, seed: int) -> pd.Series:
    draws = observed_bootstrap(sample, profile, TRAIN_WEIGHT_RESAMPLES, seed, include_scale=True)
    scales = draws.std(axis=0, ddof=1)
    if not (np.isfinite(scales) & scales.gt(0)).all():
        raise ValueError("Calibration requires a positive bootstrap scale for every training moment.")
    return scales


def kou_parameters(candidate: dict[str, float]) -> KouParameters:
    jumps = KouJumpParameters(candidate["up_probability"], 1 / candidate["up_mean"], 1 / candidate["down_mean"])
    return KouParameters(candidate["log_drift"], candidate["diffusion_variance"], candidate["jump_intensity"], jumps)


def heston_parameters(candidate: dict[str, float]) -> HestonKouParameters:
    kou = kou_parameters(candidate)
    reversion = log(2) * INTERVAL_MINUTES / (1_440 * np.exp(candidate["log_half_life_days"]))
    vol_of_variance = candidate["variance_cv"] * sqrt(2 * reversion * kou.diffusion_variance)
    return HestonKouParameters(kou, reversion, vol_of_variance, candidate["correlation"])


def simulate_jump_component(grid: SimulationGrid, kou: KouParameters, paths: int, seed: int) -> np.ndarray:
    jumps_only = replace(kou, log_drift=0, diffusion_variance=0)
    return simulate_kou(grid, jumps_only, np.random.default_rng(seed), n_paths=paths).log_returns


def simulate_diffusion_component(
    model: str, candidate: dict[str, float], grid: SimulationGrid, paths: int, seed: int, *, substeps: int = 4,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if model == "Kou":
        kou = replace(kou_parameters(candidate), jump_intensity=0)
        return simulate_kou(grid, kou, rng, n_paths=paths).log_returns
    heston = heston_parameters(candidate)
    heston = replace(heston, kou=replace(heston.kou, jump_intensity=0))
    return simulate_heston_kou(grid, heston, rng, n_paths=paths, substeps=substeps).log_returns


def project_paths(paths: np.ndarray, sample: Sample, profile: np.ndarray) -> np.ndarray:
    raw = np.full((len(paths), sample.returns.size), np.nan)
    raw[:, sample.positions] = paths * profile[sample.positions % SESSION_SLOTS]
    return np.where(np.isfinite(sample.returns), raw.reshape(len(paths), *sample.returns.shape), np.nan)


@dataclass(frozen=True)
class SimulatedMomentObjective:
    model: str
    sample: Sample
    profile: np.ndarray
    target: np.ndarray
    weights: np.ndarray
    paths: int
    seed: int
    substeps: int
    fixed_jumps: dict[str, float]
    jump_component: np.ndarray | None

    def candidate(self, vector: np.ndarray) -> dict[str, float]:
        fitted = {name: float(value) for (name, _, _), value in zip(BOUNDS[self.model], vector, strict=True)}
        return {**self.fixed_jumps, **fitted}

    def __call__(self, vector: np.ndarray) -> float:
        candidate = self.candidate(vector)
        jumps = self.jump_component
        if jumps is None:
            jumps = simulate_jump_component(self.sample.grid, kou_parameters(candidate), self.paths, self.seed)
        diffusion = simulate_diffusion_component(
            self.model, candidate, self.sample.grid, self.paths, self.seed + 1, substeps=self.substeps,
        )
        returns = project_paths(diffusion + jumps, self.sample, self.profile)
        variation = daily_path_variation(returns)
        moments = _scale_moments(returns, self.profile, variation)
        if self.model == "Heston–Kou":
            moments = np.column_stack((moments, path_acf(variation[:, :, 0])))
        prediction = moments.mean(axis=0)
        if not np.isfinite(prediction).all():
            return 1e12
        return float(np.sum(self.weights * (prediction - self.target)**2))


def fit_model(
    model: str, sample: Sample, profile: np.ndarray, observed: pd.Series, scales: pd.Series,
    seed: int, workers: Any, *, common_jumps: dict[str, float] | None = None, substeps: int = 4,
    previous_search: tuple | None = None,
) -> tuple[dict[str, Any], tuple]:
    fixed = {} if common_jumps is None else {name: common_jumps[name] for name, _, _ in JUMP_BOUNDS}
    weights = pd.Series(0.0, index=MOMENT_NAMES)
    families = (SCALE_NAMES,) if model == "Kou" else (SCALE_NAMES, RV_ACF_NAMES)
    for family in families:
        names = list(family)
        weights.loc[names] = 1 / (len(families) * len(names) * scales[names]**2)

    used = weights.gt(0)
    target = observed[used].to_numpy()
    objective_weights = weights[used].to_numpy()

    def objective_for(paths: int, simulation_seed: int, steps: int) -> SimulatedMomentObjective:
        jumps = None if common_jumps is None else simulate_jump_component(sample.grid, kou_parameters(common_jumps), paths, simulation_seed)
        return SimulatedMomentObjective(model, sample, profile, target, objective_weights, paths, simulation_seed, steps, fixed, jumps)

    bounds = BOUNDS[model]
    initial = INITIAL[model] if model == "Kou" else (common_jumps["log_drift"], common_jumps["diffusion_variance"], *INITIAL[model][2:])
    screening = objective_for(FIT_PATHS, seed, FIT_SCREENING_SUBSTEPS)
    if previous_search is None:
        previous_search = _screen_candidates(screening, bounds, initial, workers, seed)
    candidate_vectors, search_results = previous_search
    recheck_seed = seed + 10
    recheck = objective_for(FIT_RECHECK_PATHS, recheck_seed, substeps)
    losses = np.asarray(list(map(recheck, candidate_vectors) if workers == 1 else workers(recheck, candidate_vectors)))
    best = int(losses.argmin())
    if not np.isfinite(losses[best]) or losses[best] >= 1e12:
        raise ValueError(f"No supported calibration moments found for {model}.")

    def rechecked_loss(vector: np.ndarray) -> float:
        position = np.flatnonzero(np.all(candidate_vectors == vector, axis=1))[0]
        return float(losses[position])

    searches = [{
        "seed": search_seed, "converged": bool(fit.success), "optimizer_message": str(fit.message),
        "generations": int(fit.nit), "evaluations": int(fit.nfev), "screening_loss": float(fit.fun),
        "loss_by_generation": history, "midpoint_generation": min(int(fit.nit), FIT_GENERATIONS // 2),
        "midpoint_rechecked_loss": rechecked_loss(midpoint), "final_rechecked_loss": rechecked_loss(fit.x),
        "final_population_loss_spread": float(np.std(fit.population_energies)),
        "scipy_stop_threshold": float(FIT_RELATIVE_TOLERANCE * abs(fit.population_energies.mean())),
    } for fit, history, midpoint, search_seed in search_results]
    return {
        "parameters": screening.candidate(candidate_vectors[best]), "fixed_jump_parameters": fixed,
        "bounds": {name: [lower, upper] for name, lower, upper in bounds},
        "training_loss": float(losses[best]), "screening_loss": min(row["screening_loss"] for row in searches),
        "evaluations": sum(row["evaluations"] for row in searches), "rechecked_candidates": len(candidate_vectors),
        "converged": all(row["converged"] for row in searches), "searches": searches, "substeps": substeps,
        "simulation_seed": seed, "recheck_seed": recheck_seed, "weights": weights.to_dict(),
    }, previous_search


def _screen_candidates(objective: SimulatedMomentObjective, bounds, initial, workers: Any, seed: int) -> tuple:
    search_results, candidates = [], [initial]
    for restart in range(FIT_SEARCH_RESTARTS):
        search_seed = seed + 2 + restart
        fit, history, midpoint = _search_candidates(objective, bounds, initial, workers, search_seed, restart + 1)
        elite = fit.population[np.argsort(fit.population_energies)[:FIT_RECHECK_CANDIDATES]]
        candidates.extend((fit.x, midpoint, *elite))
        search_results.append((fit, history, midpoint, search_seed))
    return np.unique(candidates, axis=0), search_results


def _search_candidates(objective: SimulatedMomentObjective, bounds, initial, workers: Any, seed: int, restart: int):
    history, midpoint = [], []

    def track_generation(intermediate_result: Any) -> None:
        history.append(float(intermediate_result.fun))
        if len(history) == FIT_GENERATIONS // 2:
            midpoint.append(intermediate_result.x.copy())
        if len(history) % 10 == 0:
            print(f"{objective.model} search {restart}, generation {len(history)}: loss {history[-1]:.5f}", flush=True)

    fit = differential_evolution(
        objective, [(lower, upper) for _, lower, upper in bounds], x0=initial, maxiter=FIT_GENERATIONS,
        popsize=FIT_POPULATION_PER_PARAMETER, tol=FIT_RELATIVE_TOLERANCE, polish=False, updating="deferred",
        workers=workers, rng=np.random.default_rng(seed), callback=track_generation,
    )
    return fit, history, midpoint[0] if midpoint else fit.x


def check_heston_step(fit: dict, sample: Sample, profile: np.ndarray, scales: pd.Series, seed: int, coarse: int) -> dict:
    candidate = fit["parameters"]
    jumps = simulate_jump_component(sample.grid, kou_parameters(candidate), STEP_CHECK_PATHS, seed)
    summaries = []
    for steps in (coarse, 2 * coarse):
        diffusion = simulate_diffusion_component("Heston–Kou", candidate, sample.grid, STEP_CHECK_PATHS, seed + steps, substeps=steps)
        summaries.append(measure_paths(project_paths(diffusion + jumps, sample, profile), profile))
    coarse_moments, fine_moments = summaries
    change = fine_moments.mean() - coarse_moments.mean()
    simulation_se = np.sqrt((coarse_moments.var(ddof=1) + fine_moments.var(ddof=1)) / STEP_CHECK_PATHS)
    tolerance = 0.5 * scales + 3 * simulation_se
    unresolved = change.abs().gt(tolerance)
    return {
        "coarse": coarse, "fine": 2 * coarse, "paths": STEP_CHECK_PATHS, "jump_seed": seed,
        "diffusion_seeds": [seed + coarse, seed + 2 * coarse], "finer_minus_coarser": change.to_dict(),
        "simulation_se": simulation_se.to_dict(), "tolerance": tolerance.to_dict(),
        "outside_tolerance": unresolved.index[unresolved].tolist(),
    }
