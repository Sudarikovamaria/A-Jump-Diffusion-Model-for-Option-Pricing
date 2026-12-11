# Synthetic pricing and calibration extensions

These are original numerical experiments based on Kou's model, rather than
experiments reported in Kou (2002). Both use European stock calls under the
risk-neutral measure, S0=100, r=5%, no dividends, with time in years. They require
only the dependencies in `requirements.txt`; no market data are downloaded.

## 1. Model misspecification: Black–Scholes versus Kou

**Question:** after matching variance or fitting an ATM option, how much pricing
error remains when Black–Scholes replaces a Kou market?

`run_misspecification.py` compares nine scenarios: no jumps, the paper's parameters,
rare/frequent jumps, small/large jumps, symmetric jumps, and mostly downward/upward
jumps. The manifest contains the exact parameters; these are illustrative changes
around the paper's example, not fitted market regimes. Each scenario uses 13
strikes from 70 to 130 in steps of five and five maturities: 0.125, 0.25, 0.5, 1, 2.

The two Black–Scholes volatility choices are:

1. **Variance matched.** Match the annual variance of the log return:
   `sigma_BS^2 = sigma_Kou^2 + 2*lambda*(p/eta1^2 + (1-p)/eta2^2)`.
   The compound-Poisson contribution involves E[Y^2], not Var(Y). Both models
   have the same risk-neutral expected stock price. Matching log variance does
   not also match the mean log return or higher moments.
2. **ATM fitted.** For each maturity separately, invert Black–Scholes at the exact
   Kou call price with K=S0=100. Other strikes are not used in that fit. ATM here
   means spot ATM, not forward ATM. This fit uses deterministic Kou prices, so
   it introduces no simulation noise into the BS benchmark.

Kou reference prices use fixed numerical Fourier quadrature. Exact-terminal
Monte Carlo independently estimates all call prices, with common terminal prices
across strikes within a maturity. The saved run uses 200,000 paths per maturity
and scenario. Maturities use successive draws from each scenario's streams, not
joint paths through time. Scenarios have different seeds and are not paired.

`option_comparison.csv` records signed errors `BS - Kou`, implied volatilities,
MC estimates and pointwise 95% intervals for `BS - MC`. The intervals quantify
MC uncertainty only; they are not simultaneous tests over the grid. Relative
errors use `max(Kou price, 0.1)` as denominator, explicitly recorded in the column
name to avoid inflated percentages for almost worthless calls. The primary
summary uses absolute currency errors and equal quote weights, including ATM.

The saved results are:

| Scenario | MAE, variance matched | MAE, ATM fitted |
|---|---:|---:|
| No jumps | < 0.000001 | < 0.000001 |
| Paper parameters | 0.80024 | 0.37863 |
| Frequent jumps | 1.18791 | 0.53739 |
| Large jumps | 3.04647 | 0.78061 |

In this grid, fitting ATM reduces average error, but does not reproduce prices
at all other strikes. In the paper scenario the largest ATM-fitted absolute error
is 0.88036; with large jumps it reaches 1.94474. These are synthetic results under
the stated parameter changes, not a general error bound or market validation.

Run from `monte carlo`:

```sh
python3 run_misspecification.py --output-dir "$(mktemp -d)"
```

Outputs: `option_comparison.csv`, `summary.csv`, `run_manifest.json`,
`price_error_heatmaps.png` and `smiles_and_scenarios.png`.

![Pricing error maps](results/misspecification/price_error_heatmaps.png)

## 2. Calibration and parameter identifiability

**Question:** how accurately can two optimizers recover five Kou parameters from
synthetic option prices, and can accurate price fits conceal inaccurate parameters?

The known parameters are sigma=0.16, lambda=1, p=0.4, eta1=10, eta2=5. Spot and
interest rate are fixed, not estimated. Four datasets separate coverage and noise:

| Dataset | Calibration quotes | Additive price-noise SD |
|---|---|---:|
| full_clean | K=80,90,100,110,120; T=0.25,0.5,1 (15 calls) | 0 |
| full_noisy | Same 15 calls | 0.02 |
| sparse_clean | K=90,100,110; T=0.5 (3 calls) | 0 |
| sparse_noisy | Same 3 calls | 0.02 |

All fits are evaluated on 16 disjoint quote pairs: K=85,95,105,115 and
T=0.125,0.375,0.75,1.5. Holdout targets are clean synthetic prices and are never
used to select a candidate or stopping rule. This checks interpolation and
extrapolation within the same model family, rather than forecasting market data.

Noise is IID Gaussian in currency units, not a bid–ask model. Each repeat shares
the same observations across the two optimizers; sparse observations are a subset
of the same full noisy surface. Quotes are not clipped or repaired. The runner
rejects violations of individual call bounds; it does not enforce convexity across
strikes on the noisy observations.

The objective is unweighted mean squared call-price error. Optimization takes
place in coordinates normalized to these bounds:

| Parameter | Lower | Upper |
|---|---:|---:|
| sigma | 0.06 | 0.40 |
| lambda | 0.05 | 3.00 |
| p | 0.05 | 0.95 |
| eta1 | 3.00 | 30.00 |
| eta2 | 2.00 | 20.00 |

Each dataset has three repeated runs of each algorithm (24 fits). L-BFGS-B uses a
single random start per run and finite-difference gradients. Differential
Evolution uses a population of 40, includes the same starting point, and explicitly
disables local polishing. Each fit has a hard cap of 5,000 objective evaluations,
including gradient-related evaluations. A run reaching the cap keeps its best
evaluated candidate and records `optimizer_success=False`. A successful optimizer
status only means its stopping criterion was met, not that it found a global
minimum or recovered the true parameters.

In clean repeats only the optimizer initialization changes; in noisy repeats both
initialization and quote noise change. Their combined dispersion is not a pure
measure of optimizer variability. Seeds, starts, evaluation counts, stopping
messages and elapsed times are saved. Timings are descriptive for this machine,
not a controlled hardware benchmark. Three repeats and one true parameter vector
are a small experimental baseline, not sufficient for a universal optimizer ranking.

### Saved calibration results

The table gives median **holdout price RMSE** over three runs:

| Dataset | L-BFGS-B | Differential Evolution |
|---|---:|---:|
| full_clean | 0.00000480 | 0.002558 |
| full_noisy | 0.009167 | 0.011744 |
| sparse_clean | 0.121298 | 0.024843 |
| sparse_noisy | 0.134765 | 0.077193 |

L-BFGS-B met its stopping criterion in all 12 fits. All 12 DE runs reached the
evaluation cap, so this is a comparison at a fixed computation budget, not after
both algorithms have converged. The sparse clean L-BFGS-B median training RMSE
is about 3.3e-7 despite a median holdout RMSE of 0.1213. One of those three local
fits stops at a worse training minimum; all individual outcomes remain in the CSV.

Parameter recovery is measured separately: `normalized_parameter_rmse` divides
each parameter error by its search-bound width before taking RMSE. The table also
records each parameter's signed relative error. A small option-price error does
not establish accurate parameter recovery.

### Local identifiability diagnostic

The price Jacobian is computed at the **known true parameters**, with respect to
the five normalized coordinates. Its singular values show sensitivity to parameter
combinations. The full design has local rank five and condition number about 519.
The sparse design has rank three and two zero singular values: the three prices
cannot locally distinguish all five parameter directions to first order.

`weak_direction.csv` moves along the least-sensitive right singular vector and
records both train and holdout errors. It is a straight-line local diagnostic,
not a reoptimized profile likelihood or a confidence region. Full local rank does
not prove global uniqueness, and noisy parameter uncertainty is not quantified by
these singular values alone.

### Numerical checks and execution

Calibration uses deterministic Fourier prices, keeping MC noise out of the
optimization objective. The 256-node Gauss–Legendre integration is checked
against 512 nodes at every retained fit, on both training and holdout quotes.
At the true parameters, all training and holdout quotes are independently checked
against the adaptive integrator used by the original MC experiment. Tests also
cover boundary and randomly drawn parameter vectors. The allowed price difference
is 1e-6; no clipping hides numerical pricing errors.

```sh
python3 run_calibration.py --output-dir "$(mktemp -d)"
python3 -m unittest -v
```

To explore a larger computation budget and more repetitions:

```sh
python3 run_calibration.py --budget 20000 --repeats 10 --output-dir "$(mktemp -d)"
```

Outputs: `fits.csv`, `summary.csv`, `quotes.csv`, `identifiability.csv`,
`weak_direction.csv`, `run_manifest.json`, `calibration_comparison.png` and
`identifiability.png`. In `quotes.csv`, `observed_price` contains calibration
observations and `fitted_price` contains holdout predictions; `true_price` is
always the clean synthetic target.

![Calibration results](results/calibration/calibration_comparison.png)

The original Monte Carlo example and its archived outputs remain available
through [README.md](README.md).
