# Volatility clustering in Kou and Heston–Kou

The controlled simulation gives Kou and Heston–Kou the same realized jumps and mean diffusion variance. It tests whether the stochastic variance of Heston adds persistence to daily realized variance.

For the historical comparison, the models use Syncster SPX500USD for training in 2023–2024 and validation in 2025. The primary comparison uses the 2026 holdout from the same feed. Yahoo Finance SPX in 2026 provides a cross-source check. The primary metric is the mean absolute deviation of the daily realized variance autocorrelation at lags 1, 2, 5, 10 and 20 trading sessions.

Install the dependencies and prepare the local data using the [data instructions](data/README.md). Run the controlled experiment, calibration and evaluation with these commands.

```sh
python3 run_experiment.py --controlled-only
python3 run_experiment.py --fit-only --workers 6
python3 run_experiment.py --evaluate-from results/run_manifest.json
```

The controlled run works without market data. Calibration records the parameters, validation results, comparison settings and data hashes. The evaluation command uses the frozen specification and writes the ACF charts and the score table. [Controlled results](results/controlled_comparison.csv) · [Data quality](results/data_quality.csv)
