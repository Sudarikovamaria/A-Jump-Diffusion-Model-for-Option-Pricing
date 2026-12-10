# Volatility clustering in Kou and Heston–Kou

The controlled simulation gives Kou and Heston–Kou the same realized jumps and mean diffusion variance. It tests whether the stochastic variance of Heston adds persistence to daily realized variance.

The historical comparison uses Syncster SPX500USD for training in 2023–2024 and validation in 2025. The primary test uses the 2026 holdout from the same feed. Yahoo Finance SPX in 2026 provides a cross-source check. The primary metric is the mean absolute deviation of the daily realized variance autocorrelation at lags 1, 2, 5, 10 and 20 trading sessions. A paired block bootstrap estimates the confidence interval for the difference between the two errors.

## Run the experiment

From the repository root, enter the experiment directory and install the dependencies. The pinned versions were tested with Python 3.13.

```sh
cd "volatility clustering effect"
python3 -m pip install -r requirements.txt
```

Run the controlled simulation on its own.

```sh
python3 run_experiment.py --controlled-only
```

For the historical comparison, download the source files with the names in the [data instructions](data/README.md), then prepare the data.

```sh
python3 -m volatility_clustering.data --quality-report results/data_quality.csv
```

Replay the historical comparison from the saved `results/run_manifest.json`. The command checks the prepared data against the recorded hashes and regenerates the figures and scores.

```sh
python3 run_experiment.py --evaluate-from results/run_manifest.json
```

To recalibrate from scratch, run the fit and then evaluate the model parameters saved by that fit. Use a separate output directory to keep the archived comparison available.

```sh
refit_dir="$(mktemp -d)"
python3 run_experiment.py --fit-only --workers 6 --results-dir "$refit_dir"
python3 run_experiment.py --evaluate-from "$refit_dir/run_manifest.json" --results-dir "$refit_dir"
```

The fit uses training observations to estimate model parameters and validation observations to select the simulation time step. The evaluation uses the frozen settings to compare both models on the 2026 samples. [Numerical results](results/test_score_summary.csv) · [Comparison figures](results/figures/) · [Data quality](results/data_quality.csv)
