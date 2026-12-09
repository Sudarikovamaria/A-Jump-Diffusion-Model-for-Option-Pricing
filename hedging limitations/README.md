# Hedging Limitations

This part of the project examines how alternative hedges reduce the residual risk of a short European call on a futures contract under the Kou jump-diffusion model.

## Strategies

1. **Delta hedging.** Rebalance the futures position using the Kou delta of the target call.
2. **Quadratic hedging.** Choose positions in futures and hedge options to minimize the conditional variance of the hedging error over the next rebalancing interval under Kou.
3. **Quadratic hedging with limits.** Add a penalty for the estimated bid–ask cost of trades to the quadratic objective. The default limits are two contracts in absolute position and one contract per rebalance, applied separately to each hedge instrument.
4. **Static hedging with multiple options.** At inception, form a portfolio of shorter-dated calls across five strikes using the Kou continuation value of the target call. Hold the portfolio to the end of the hedge.
5. **Dynamic hedging with transaction costs.** Use the same cost-penalized quadratic objective as the limited variant, with unrestricted position and trade sizes.

## Simulation experiment

On each path, sell one at-the-money European call on the simulated futures contract. The call expires after 90 calendar days and the hedge runs for 30 calendar days. Five hedge calls on the same futures contract expire on day 30. Their strikes are 90%, 95%, 100%, 105%, and 110% of the initial futures price. Dynamic strategies can rebalance daily. The static strategy trades at inception.

The experiment crosses three jump frequencies, three jump sizes, and three spread levels for 27 scenarios. Jump frequency is measured by the expected number of jumps over the 30-day hedge (0.25, 1, or 3). The mean absolute log jump is approximately 0.52%, 1.05%, or 3.14%. The full bid–ask spreads for futures and options are 0.5/50, 1/100, or 2/200 basis points, respectively.

Each scenario has 1,000 simulated paths with a fixed base seed of 42. The futures prices follow Kou under the risk-neutral measure, and option midprices are calculated with the same model. Each strategy receives the same price and quote history within a scenario. The three spread levels also share futures paths for a given jump frequency and size, so changing the spread leaves the price path fixed.

## Evaluation

Both metrics use terminal net P&L per path in currency units. P&L includes the premium received at the bid, the ask paid to buy back the target call on day 30, hedge trades at bid or ask, futures variation margin, payoff from the expiring hedge options, and interest on cash.

- **RMSE** is the square root of the mean squared net P&L, measured around zero. It captures the magnitude of residual hedging errors and gives large errors more weight.
- **Expected shortfall (ES 5%)** is the average loss in the worst 5% of paths, with loss defined as negative net P&L. At 1,000 paths this uses the 50 worst outcomes. Lower values are preferred for both metrics.

We compare all ten strategy pairs on both metrics. For each of 1,000 bootstrap draws, we resample whole paths with replacement, keeping the five outcomes from each selected path together. We use simultaneous 95% confidence intervals across the ten pairs within each metric and scenario. The grid summary averages the paired differences across equally weighted scenarios.

The [baseline chart](results/simulation/figures/baseline_strategy_metrics.png) shows both metrics in the scenario with medium jump frequency, medium jump size, and medium spreads. The [scenario table](results/simulation/figures/strategy_summary.png) shows the lowest ES estimate for each of the 27 scenarios. A winner is confirmed only when every pairwise interval for the rival's ES minus the candidate's ES lies above zero. Otherwise the scenario is marked `Unresolved`.

## Running the simulation

### Install the dependencies

Open the VS Code terminal at the repository root. Use Python 3.13 to match the saved run. If the terminal is already in `hedging limitations`, skip the first command.

```sh
cd "hedging limitations"
python3 -m pip install -r requirements.txt
```

### Run all 27 scenarios

Run these commands from `hedging limitations`. The experiment uses 1,000 paths per scenario by default. It requires an empty output directory, so `mktemp` gives each run its own location and preserves the saved results. The script prints the location of the CSV tables and run configuration. The figure command saves both PNGs in the run's `figures` folder.

```sh
run_dir="$(mktemp -d)"
python3 run_experiment.py --output-dir "$run_dir"
python3 -m hedging.figures "$run_dir"
```

### Rebuild figures from the saved simulation

To build the figures from the existing CSVs, use the following command. The new PNGs go into a temporary directory, whose path is printed when the command finishes.

```sh
python3 -m hedging.figures results/simulation --figure-dir "$(mktemp -d)"
```

## Interpretation

The simulation shows how the strategies compare when the market follows Kou and the spread and trading rules are controlled. In the saved run, both cost-aware variants have lower grid-average RMSE and ES than the delta and unrestricted quadratic hedges. This pattern gives a concrete question for further research: how much of the benefit carries over to observed markets? The conclusions are conditional on the scenario grid, instruments, and execution assumptions. A final ranking for real markets requires independent historical evidence.
