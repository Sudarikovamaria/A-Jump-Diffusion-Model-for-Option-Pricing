"""Reproduce Kou (2002), footnote 9, using plain Monte Carlo."""

import csv
import json
import os
import platform
import tempfile
from argparse import ArgumentParser
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

# Keep plotting independent of a GUI and a writable home directory.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "kou-mc-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kou_mc import Parameters, run_mc

PAPER_PRICE = 9.14732


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=int, default=[1_000, 10_000, 100_000, 1_000_000])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=100_000)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results" / "paper_example")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory must be empty; choose a fresh --output-dir to preserve previous runs.")
    parameters = Parameters()
    rows = run_mc(parameters, args.checkpoints, seed=args.seed, batch_size=args.batch_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "convergence.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "source": "https://www.columbia.edu/~sk75/MagSci02.pdf",
        "example": "Kou (2002), footnote 9, journal page 1095",
        "measure": "risk-neutral; stock with no dividends; time in years",
        "parameters": asdict(parameters), "published_call_price": PAPER_PRICE,
        "seed": args.seed, "batch_size": args.batch_size, "checkpoints": args.checkpoints,
        "confidence_level": 0.95, "confidence_intervals": "pointwise asymptotic normal",
        "sampling": "exact terminal law; independent Poisson upward/downward counts and gamma sums",
        "reference_method": "numerical Fourier inversion, independent of MC",
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("numpy", "scipy", "matplotlib")},
    }
    (args.output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    n = [row["paths"] for row in rows]
    estimate = [row["call_price"] for row in rows]
    se = [row["standard_error"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].errorbar(n, estimate, yerr=[row["ci_upper"] - row["call_price"] for row in rows],
                     marker="o", capsize=4, label="MC, pointwise 95% CI")
    axes[0].axhline(PAPER_PRICE, color="black", linestyle="--", label="Kou: 9.14732")
    axes[0].set(xscale="log", xlabel="Number of paths", ylabel="Call price", title="Paper example")
    axes[0].legend()
    axes[1].loglog(n, se, "o-", label="Estimated standard error")
    axes[1].loglog(n, [se[0] * (n[0] / count)**0.5 for count in n], "--", label=r"$N^{-1/2}$ guide")
    axes[1].set(xlabel="Number of paths", ylabel="Standard error", title="Monte Carlo precision")
    axes[1].legend()
    fig.savefig(args.output_dir / "convergence.png", dpi=180)
    plt.close(fig)
    for row in rows:
        print(f"N={row['paths']:>9,}  call={row['call_price']:.6f}  SE={row['standard_error']:.6f}  "
              f"95% CI=[{row['ci_lower']:.6f}, {row['ci_upper']:.6f}]")
    print(f"Fourier reference: {rows[-1]['fourier_reference']:.8f}; paper: {PAPER_PRICE}")
    print(f"Saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
