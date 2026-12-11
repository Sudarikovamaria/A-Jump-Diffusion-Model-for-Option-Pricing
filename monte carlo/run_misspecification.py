"""Synthetic Kou truth versus two fair Black–Scholes volatility choices."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.stats import norm

from experiment_utils import fresh_output, plt, write_csv, write_manifest
from kou_mc import Parameters, random_streams, sample_terminal
from surface import CallSurface, bs_call, implied_volatility, quote_grid, vector


def scenarios():
    base = Parameters()
    return {
        "no_jumps": replace(base, intensity=0),
        "paper": base,
        "rare_jumps": replace(base, intensity=0.25),
        "frequent_jumps": replace(base, intensity=2.0),
        "small_jumps": replace(base, eta_up=20, eta_down=10),
        "large_jumps": replace(base, eta_up=5, eta_down=2.5),
        "symmetric_jumps": replace(base, up_probability=0.5, eta_up=7.5, eta_down=7.5),
        "mostly_down": replace(base, up_probability=0.15),
        "mostly_up": replace(base, up_probability=0.8),
    }


def compare(p, strikes, maturities, *, paths, seed):
    surface = CallSurface(strikes, maturities, spot=p.spot, rate=p.rate)
    truth = surface.prices(vector(p))
    # Compound-Poisson log variance uses E[Y^2], not Var(Y).
    variance = p.sigma**2 + 2 * p.intensity * (
        p.up_probability / p.eta_up**2 + (1 - p.up_probability) / p.eta_down**2)
    matched_sigma = np.sqrt(variance)
    streams = random_streams(seed)
    rows = []
    for maturity in np.unique(maturities):
        selection = np.flatnonzero(maturities == maturity)
        atm_price = CallSurface([p.spot], [maturity], spot=p.spot, rate=p.rate).prices(vector(p))[0]
        atm_sigma = implied_volatility(atm_price, p.spot, p.spot, maturity, p.rate)
        totals, squares = np.zeros(len(selection)), np.zeros(len(selection))
        remaining = paths
        while remaining:
            size = min(50_000, remaining)
            terminal = sample_terminal(replace(p, maturity=float(maturity)), size, streams)
            payoff = np.exp(-p.rate * maturity) * np.maximum(terminal[:, None] - strikes[selection], 0)
            totals += payoff.sum(axis=0)
            squares += (payoff**2).sum(axis=0)
            remaining -= size
        means = totals / paths
        se = np.sqrt(np.maximum(squares - totals**2 / paths, 0) / (paths - 1) / paths)
        for j, index in enumerate(selection):
            strike = strikes[index]
            iv = implied_volatility(truth[index], p.spot, strike, maturity, p.rate)
            for method, volatility in (("variance_matched", matched_sigma), ("ATM_fitted", atm_sigma)):
                bs = float(bs_call(p.spot, strike, maturity, p.rate, volatility))
                difference = bs - means[j]
                rows.append({
                    "method": method, "strike": float(strike), "maturity": float(maturity),
                    "kou_price": float(truth[index]), "kou_implied_volatility": iv,
                    "bs_volatility": float(volatility), "bs_price": bs,
                    "bs_minus_kou": float(bs - truth[index]),
                    # Near-zero option prices make raw relative errors misleading.
                    "relative_error_floor_0_1": float((bs - truth[index]) / max(truth[index], 0.1)),
                    "mc_price": float(means[j]), "mc_se": float(se[j]),
                    "bs_minus_mc_ci_lower": float(difference - norm.ppf(0.975) * se[j]),
                    "bs_minus_mc_ci_upper": float(difference + norm.ppf(0.975) * se[j]),
                })
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results" / "misspecification")
    args = parser.parse_args()
    if args.paths < 2:
        parser.error("Use at least two paths.")
    fresh_output(parser, args.output_dir)
    strikes, maturities = quote_grid(np.arange(70, 131, 5), [0.125, 0.25, 0.5, 1, 2])
    rows, summary = [], []
    for index, (name, p) in enumerate(scenarios().items()):
        scenario_rows = compare(p, strikes, maturities, paths=args.paths, seed=args.seed + index)
        rows.extend(dict(scenario=name, **row) for row in scenario_rows)
        for method in ("variance_matched", "ATM_fitted"):
            errors = np.array([r["bs_minus_kou"] for r in scenario_rows if r["method"] == method])
            summary.append({"scenario": name, "method": method, "mae": float(np.mean(abs(errors))),
                            "rmse": float(np.sqrt(np.mean(errors**2))), "max_absolute_error": float(max(abs(errors)))})
        print(f"Completed {name}", flush=True)
    write_csv(args.output_dir / "option_comparison.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    write_manifest(args.output_dir / "run_manifest.json", {
        "experiment": "Synthetic model misspecification, risk-neutral stock calls, no dividends",
        "scenarios": {name: asdict(p) for name, p in scenarios().items()},
        "paths_per_scenario_and_maturity": args.paths, "seed": args.seed,
        "strikes": np.unique(strikes).tolist(), "maturities": np.unique(maturities).tolist(),
        "pricing": "256-node fixed Fourier quadrature; sigma floor 0.06",
        "CI": "pointwise normal, MC uncertainty only; deterministic BS volatility fits",
        "ATM_definition": "K=S0, fitted separately for each maturity using exact synthetic Kou quotes",
        "relative_error_denominator_floor": 0.1,
    })
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for axis, method in zip(axes, ("variance_matched", "ATM_fitted")):
        subset = [r for r in rows if r["scenario"] == "paper" and r["method"] == method]
        values = np.array([r["bs_minus_kou"] for r in subset]).reshape(5, 13)
        limit = max(abs(r["bs_minus_kou"]) for r in rows if r["scenario"] == "paper")
        plot = axis.imshow(values, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.set(xticks=range(0, 13, 2), xticklabels=np.unique(strikes)[::2].astype(int),
                 yticks=range(5), yticklabels=np.unique(maturities), xlabel="Strike", ylabel="Maturity (years)", title=method)
    fig.colorbar(plot, ax=axes, label="BS minus Kou (currency)")
    fig.savefig(args.output_dir / "price_error_heatmaps.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for maturity in np.unique(maturities):
        subset = [r for r in rows if r["scenario"] == "paper" and r["method"] == "ATM_fitted" and r["maturity"] == maturity]
        axes[0].plot([r["strike"] for r in subset], [r["kou_implied_volatility"] for r in subset], label=f"T={maturity:g}")
    axes[0].set(xlabel="Strike", ylabel="Implied volatility", title="Kou smile: paper parameters")
    axes[0].legend()
    labels = list(scenarios())
    for offset, method in ((-0.18, "variance_matched"), (0.18, "ATM_fitted")):
        axes[1].bar(np.arange(len(labels)) + offset, [r["mae"] for r in summary if r["method"] == method], width=0.36, label=method)
    axes[1].set(xticks=range(len(labels)), xticklabels=labels, ylabel="Mean absolute price error", title="All synthetic scenarios")
    axes[1].tick_params(axis="x", labelrotation=65)
    axes[1].legend()
    fig.savefig(args.output_dir / "smiles_and_scenarios.png", dpi=160)
    plt.close(fig)
    print(f"Saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
