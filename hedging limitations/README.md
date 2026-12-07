# Hedging Limitations

This part of the project examines how alternative hedges reduce the residual risk of a short European call under the Kou jump-diffusion model.

## Strategies

1. Delta hedging with the underlying instrument.
2. Quadratic hedging with the underlying and additional options.
3. Static hedging with a portfolio of shorter-dated options.
4. Dynamic hedging that accounts for jump risk and transaction costs.

## Experiments

- **Kou simulations.** Run all four strategies on the same simulated paths within each scenario. Vary jump frequency, jump sizes, and bid–ask spreads across scenarios.
- **Historical backtest.** Calculate hedge positions using Kou and evaluate the trades using observed bid–ask quotes. The proposed market is European-style CME options on E-mini S&P 500 futures, with each option matched to its underlying ES contract.

## Evaluation

Compare all six strategy pairs over a common hedging horizon. The primary metric is expected shortfall at the 95% confidence level, measured on losses after trading costs. Report root mean squared hedging error and average transaction costs alongside it.
