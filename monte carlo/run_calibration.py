"""Synthetic parameter recovery, optimizer comparison and local identifiability."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import differential_evolution, minimize

from experiment_utils import fresh_output, plt, write_csv, write_manifest
from kou_mc import Parameters, reference_call
from surface import BOUNDS, PARAMETER_NAMES, CallSurface, from_unit, parameters, quote_grid, to_unit, vector


class EvaluationBudgetReached(Exception):
    pass


class Objective:
    def __init__(self, surface, observed, budget):
        self.surface, self.observed, self.budget = surface, observed, budget
        self.count, self.best_loss, self.best_x = 0, np.inf, None

    def __call__(self, x):
        if self.count >= self.budget:
            raise EvaluationBudgetReached
        self.count += 1
        loss = float(np.mean((self.surface.prices(from_unit(x)) - self.observed)**2))
        if loss < self.best_loss:
            self.best_loss, self.best_x = loss, np.array(x, copy=True)
        return loss


def fit(surface, observed, method, seed, budget):
    objective = Objective(surface, observed, budget)
    x0 = np.random.default_rng(seed).uniform(0.1, 0.9, 5)
    start = perf_counter()
    try:
        if method == "L-BFGS-B":
            result = minimize(objective, x0, method=method, bounds=[(0, 1)] * 5,
                              options={"maxfun": budget, "maxiter": budget, "ftol": 1e-14, "gtol": 1e-8, "maxls": 40})
        elif method == "Differential Evolution":
            # No implicit L-BFGS-B polishing: compare the two algorithms separately.
            result = differential_evolution(objective, [(0, 1)] * 5, x0=x0,
                                            rng=np.random.default_rng(seed), popsize=8, maxiter=budget,
                                            tol=1e-7, atol=1e-12, polish=False, workers=1)
        else:
            raise ValueError(f"Unknown optimizer: {method}")
        success, message = bool(result.success), str(result.message)
    except EvaluationBudgetReached:
        success, message = False, "Objective evaluation budget reached; best evaluated candidate retained."
    return from_unit(objective.best_x), {
        "optimizer_success": success, "termination": message, "nfev": objective.count,
        "seconds": perf_counter() - start, "start_unit": x0.tolist(),
    }


def sensitivity(surface, theta):
    """Price Jacobian with respect to parameters normalized to search bounds."""
    x = to_unit(theta)
    h = 1e-4
    jacobian = np.column_stack([
        (surface.prices(from_unit(x + np.eye(5)[i] * h))
         - surface.prices(from_unit(x - np.eye(5)[i] * h))) / (2 * h)
        for i in range(5)
    ])
    _, singular, vh = np.linalg.svd(jacobian, full_matrices=True)
    singular = np.pad(singular, (0, 5 - len(singular)))
    rank = int(np.count_nonzero(singular > singular[0] * 1e-8))
    return singular, rank, vh[-1]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--budget", type=int, default=5000, help="Hard cap on pricing objective evaluations per fit.")
    parser.add_argument("--noise-sd", type=float, default=0.02, help="Additive quote noise SD in currency units.")
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results" / "calibration")
    args = parser.parse_args()
    if args.repeats < 1 or args.budget < 40 or not np.isfinite(args.noise_sd) or args.noise_sd <= 0:
        parser.error("Require repeats >= 1, budget >= 40 and finite positive noise SD.")
    fresh_output(parser, args.output_dir)
    truth = vector(Parameters())
    full_k, full_t = quote_grid([80, 90, 100, 110, 120], [0.25, 0.5, 1])
    test_k, test_t = quote_grid([85, 95, 105, 115], [0.125, 0.375, 0.75, 1.5])
    full_surface, test_surface = CallSurface(full_k, full_t), CallSurface(test_k, test_t)
    full_truth, test_truth = full_surface.prices(truth), test_surface.prices(truth)
    # Sparse quotes are a subset of the full surface, sharing the same noise.
    sparse = (full_t == 0.5) & np.isin(full_k, [90, 100, 110])
    rows, quotes, diagnostics, directions = [], [], [], []
    for design, selection in (("full", np.ones(len(full_k), dtype=bool)), ("sparse", sparse)):
        surface = CallSurface(full_k[selection], full_t[selection])
        singular, rank, direction = sensitivity(surface, truth)
        diagnostics.append({
            "design": design, "quotes": int(selection.sum()), "parameters": 5, "local_rank": rank,
            "condition_number": float(singular[0] / singular[-1]) if rank == 5 else "",
            **{f"singular_value_{i+1}": float(value) for i, value in enumerate(singular)},
        })
        # A local sensitivity diagnostic, not a global identification proof.
        for distance in np.linspace(-0.15, 0.15, 61):
            candidate_unit = to_unit(truth) + distance * direction
            if np.all((candidate_unit >= 0) & (candidate_unit <= 1)):
                candidate = from_unit(candidate_unit)
                directions.append({"design": design, "normalized_distance": float(distance),
                                   "train_price_rmse": float(np.sqrt(np.mean((surface.prices(candidate) - full_truth[selection])**2))),
                                   "holdout_price_rmse": float(np.sqrt(np.mean((test_surface.prices(candidate) - test_truth)**2))),
                                   **dict(zip(PARAMETER_NAMES, map(float, candidate)))})
        for noise in (False, True):
            dataset = f"{design}_{'noisy' if noise else 'clean'}"
            for repeat in range(args.repeats):
                noise_seed = args.seed + 1000 + repeat
                perturbation = np.random.default_rng(noise_seed).normal(0, args.noise_sd, len(full_k)) if noise else np.zeros(len(full_k))
                observed = (full_truth + perturbation)[selection]
                # Do not silently clip or repair synthetic observations.
                lower = np.maximum(100 - full_k[selection] * np.exp(-0.05 * full_t[selection]), 0)
                if np.any((observed <= lower) | (observed >= 100)):
                    raise ValueError("Noise violated individual call price bounds; lower --noise-sd.")
                for k, t, clean, quote in zip(full_k[selection], full_t[selection], full_truth[selection], observed):
                    quotes.append({"dataset": dataset, "repeat": repeat, "split": "train", "method": "",
                                   "strike": float(k), "maturity": float(t), "true_price": float(clean),
                                   "observed_price": float(quote), "fitted_price": ""})
                for method in ("L-BFGS-B", "Differential Evolution"):
                    optimizer_seed = args.seed + 2000 + repeat
                    fitted, metadata = fit(surface, observed, method, optimizer_seed, args.budget)
                    fitted_train, fitted_test = surface.prices(fitted), test_surface.prices(fitted)
                    # Check the numerical pricing grid at each retained candidate.
                    refined = CallSurface(full_k[selection], full_t[selection], nodes=512).prices(fitted)
                    refined_test = CallSurface(test_k, test_t, nodes=512).prices(fitted)
                    quad_error = float(max(np.max(abs(refined - fitted_train)), np.max(abs(refined_test - fitted_test))))
                    if quad_error > 1e-6:
                        raise ArithmeticError(f"Quadrature refinement failed: {quad_error}")
                    row = {
                        "dataset": dataset, "repeat": repeat, "method": method,
                        "optimizer_seed": optimizer_seed, "noise_seed": noise_seed,
                        "noise_sd": args.noise_sd if noise else 0, "train_quotes": int(selection.sum()),
                        "observed_train_rmse": float(np.sqrt(np.mean((fitted_train - observed)**2))),
                        "clean_train_rmse": float(np.sqrt(np.mean((fitted_train - full_truth[selection])**2))),
                        "holdout_rmse": float(np.sqrt(np.mean((fitted_test - test_truth)**2))),
                        "normalized_parameter_rmse": float(np.sqrt(np.mean((to_unit(fitted) - to_unit(truth))**2))),
                        "refinement_max_price_difference": quad_error,
                        **{name: float(value) for name, value in zip(PARAMETER_NAMES, fitted)},
                        **{f"relative_error_{name}": float((value - actual) / actual)
                           for name, value, actual in zip(PARAMETER_NAMES, fitted, truth)},
                        **{key: value for key, value in metadata.items() if key != "start_unit"},
                        **{f"start_unit_{name}": value for name, value in zip(PARAMETER_NAMES, metadata["start_unit"])},
                    }
                    rows.append(row)
                    print(f"{dataset:12} repeat={repeat} {method:22} train={row['observed_train_rmse']:.6g} "
                          f"holdout={row['holdout_rmse']:.6g} evals={row['nfev']} success={row['optimizer_success']}", flush=True)
                    # Save progress so long runs remain inspectable.
                    write_csv(args.output_dir / "fits.csv", rows)
                    for k, t, actual, prediction in zip(test_k, test_t, test_truth, fitted_test):
                        quotes.append({"dataset": dataset, "repeat": repeat, "split": "holdout", "method": method,
                                       "strike": float(k), "maturity": float(t), "true_price": float(actual),
                                       "observed_price": "", "fitted_price": float(prediction)})
    summary = []
    for dataset in dict.fromkeys(row["dataset"] for row in rows):
        for method in ("L-BFGS-B", "Differential Evolution"):
            subset = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
            summary.append({
                "dataset": dataset, "method": method, "runs": len(subset),
                "converged_runs": sum(r["optimizer_success"] for r in subset),
                **{f"median_{key}": float(np.median([r[key] for r in subset])) for key in (
                    "observed_train_rmse", "holdout_rmse", "normalized_parameter_rmse", "seconds", "nfev")},
                **{f"range_{name}": float(np.ptp([r[name] for r in subset])) for name in PARAMETER_NAMES},
            })
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(args.output_dir / "quotes.csv", quotes)
    write_csv(args.output_dir / "identifiability.csv", diagnostics)
    write_csv(args.output_dir / "weak_direction.csv", directions)
    # Independent adaptive reference checks on truth across training and holdout.
    adaptive_error = max(abs(reference_call(parameters(truth, Parameters(strike=float(k), maturity=float(t)))) - value)
                         for k, t, value in zip(np.r_[full_k, test_k], np.r_[full_t, test_t], np.r_[full_truth, test_truth]))
    if adaptive_error > 1e-6:
        raise ArithmeticError(f"Adaptive reference mismatch: {adaptive_error}")
    write_manifest(args.output_dir / "run_manifest.json", {
        "experiment": "Synthetic Kou calibration under Q; no market-data validation",
        "truth": dict(zip(PARAMETER_NAMES, map(float, truth))), "spot": 100, "rate": 0.05,
        "bounds": dict(zip(PARAMETER_NAMES, BOUNDS.tolist())), "seed": args.seed,
        "repeats": args.repeats, "objective_evaluation_cap": args.budget, "noise_sd": args.noise_sd,
        "objective": "Unweighted MSE of call prices in currency units, no MC noise",
        "noise": "IID additive Gaussian; shared realization across optimizers and full/sparse subsets; no clipping",
        "holdout": "16 disjoint strike/maturity pairs, clean targets, no selection on holdout",
        "optimizer_comparison": "Single-start L-BFGS-B vs pure DE, equal hard evaluation caps; DE polish=False",
        "repeats_interpretation": "Clean: optimizer initialization only; noisy: initialization and quote noise both change",
        "identifiability": "Jacobian at true parameters in normalized coordinates; rank tolerance smax*1e-8",
        "weak_direction": "Straight line along least-sensitive right singular vector, not a reoptimized profile",
        "adaptive_reference_max_difference": float(adaptive_error),
        "pricing": "256-node fixed quadrature; every fitted training and holdout surface checked against 512 nodes",
    })
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for offset, method in ((-0.18, "L-BFGS-B"), (0.18, "Differential Evolution")):
        subset = [r for r in summary if r["method"] == method]
        for axis, key, label in ((axes[0], "median_holdout_rmse", "Median holdout price RMSE"),
                                 (axes[1], "median_normalized_parameter_rmse", "Median parameter RMSE / bound width")):
            axis.bar(np.arange(len(datasets)) + offset, [max(r[key], 1e-12) for r in subset], width=0.36, label=method)
            axis.set(xticks=range(len(datasets)), xticklabels=datasets, ylabel=label, yscale="log")
            axis.tick_params(axis="x", labelrotation=25)
            axis.legend()
    fig.savefig(args.output_dir / "calibration_comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for design in ("full", "sparse"):
        diagnostic = next(r for r in diagnostics if r["design"] == design)
        axes[0].semilogy(range(1, 6), [max(diagnostic[f"singular_value_{i}"], 1e-12) for i in range(1, 6)], "o-", label=design)
        subset = [r for r in directions if r["design"] == design]
        axes[1].plot([r["normalized_distance"] for r in subset], [r["train_price_rmse"] for r in subset], label=f"{design}: train")
        axes[1].plot([r["normalized_distance"] for r in subset], [r["holdout_price_rmse"] for r in subset], "--", label=f"{design}: holdout")
    axes[0].set(xlabel="Singular value index", ylabel="Price sensitivity (floor 1e-12)", title="Local identifiability at truth")
    axes[1].set(xlabel="Distance along weak direction (normalized)", ylabel="Price RMSE", title="Local weak-direction diagnostic")
    for axis in axes:
        axis.legend()
    fig.savefig(args.output_dir / "identifiability.png", dpi=160)
    plt.close(fig)
    print(f"Saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
