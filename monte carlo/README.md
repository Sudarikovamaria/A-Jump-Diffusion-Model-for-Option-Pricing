# Monte Carlo verification of Kou's European call example

This experiment reproduces the European stock call price in footnote 9, page 1095,
of S. G. Kou (2002), *A Jump-Diffusion Model for Option Pricing*, Management Science
48(8), 1086–1101. [Author's paper](https://www.columbia.edu/~sk75/MagSci02.pdf#page=10).
The published price is **9.14732**. The paper calculates it analytically; the Monte
Carlo experiment here is an independent numerical verification of that example.

Two additional synthetic experiments are documented in [EXTENSIONS.md](EXTENSIONS.md):
Black–Scholes model misspecification, and Kou calibration with L-BFGS-B versus
Differential Evolution plus identifiability diagnostics.

## Parameters and risk-neutral dynamics

| Parameter | Value | Meaning |
|---|---:|---|
| S0 | 100 | Initial stock price |
| K | 98 | Call strike |
| T | 0.5 | Maturity in years |
| r | 0.05 | Continuously compounded annual interest rate |
| sigma | 0.16 | Annual diffusion volatility |
| lambda | 1 | Expected jumps per year |
| p | 0.4 | Probability of an upward jump |
| eta1 | 10 | Exponential rate of positive log jumps |
| eta2 | 5 | Exponential rate of negative log-jump magnitudes |

These are **risk-neutral** parameters. There are no dividends. This experiment
prices an option on a stock, rather than the futures used in the hedging block.
The rates eta1 and eta2 are not mean jump sizes: the conditional mean log-jump
magnitudes are 1/eta1 and 1/eta2, respectively.

The exact terminal price is

```text
kappa = E[exp(Y) - 1]
      = p * eta1/(eta1 - 1) + (1 - p) * eta2/(eta2 + 1) - 1

S_T = S0 * exp((r - lambda*kappa - sigma^2/2)*T
               + sigma*sqrt(T)*Z + G_up - G_down)

Z      ~ Normal(0, 1)
N_up   ~ Poisson(lambda*T*p)
N_down ~ Poisson(lambda*T*(1-p))
G_up   | N_up   ~ Gamma(shape=N_up, scale=1/eta1)
G_down | N_down ~ Gamma(shape=N_down, scale=1/eta2)
```

The counts are independent by Poisson thinning. Conditional on the counts, the
gamma variables sum the individual exponential jumps; zero counts give zero
jump sums. All driving variables are independent. The compensator makes
E[exp(-r*T)*S_T] = S0. No Euler steps or time grid are needed for a terminal payoff,
so this sampling has no time-discretization bias.

## Estimator and reference

For each path, calculate X = exp(-r*T)*max(S_T-K, 0). The price estimate is the
sample mean of X. The estimated standard error is the sample standard deviation
divided by sqrt(N). The approximate pointwise 95% confidence interval is
mean(X) +/- 1.959964*SE. It is an asymptotic interval, not a simultaneous guarantee
across checkpoints. Estimates use nested samples; successive rows are dependent.

The standard error should scale approximately as N^(-1/2). The realized absolute
error need not decrease at every checkpoint, and a valid 95% interval can miss
the reference. Finite payoff variance is necessary for these intervals; the code
requires eta1 > 2 (stronger than eta1 > 1 required for a finite price).

As an independent reference, `reference_call` numerically inverts the model's
characteristic function using SciPy quadrature. This is **not** an implementation
of Kou's analytical Hh series. It gives **9.14731730**, which rounds to the
published value. The experiment also records the discounted stock mean and its
standard error, the put estimate, and the sample put–call parity residual.
The parity residual equals the discounted stock mean minus S0, up to rounding.

## Run

From the repository root, using Python 3.13:

```sh
cd "monte carlo"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest -v
python3 run_experiment.py --output-dir "$(mktemp -d)"
```

The output directory must be empty to preserve archived runs. The script writes
`convergence.csv`, `convergence.png`, and `run_manifest.json`. The manifest records
parameters, seed, checkpoints, package versions, and the reference method.

To change the sample sizes:

```sh
python3 run_experiment.py --checkpoints 1000 10000 100000 1000000 10000000 --output-dir "$(mktemp -d)"
```

Memory usage is bounded by `--batch-size` (default 100,000), independently of the
total number of paths. Three random streams separate diffusion, jump counts and
jump magnitudes; with the same NumPy version, seed and parameters, resizing
batches or adding checkpoints preserves the underlying sample sequence.

## Saved baseline

The archived run uses seed 42 and one million paths at the final checkpoint.

| Paths | MC call price | Standard error | Approximate 95% CI |
|---:|---:|---:|---:|
| 1,000 | 8.693816 | 0.357922 | [7.992302, 9.395330] |
| 10,000 | 9.126685 | 0.121854 | [8.887855, 9.365514] |
| 100,000 | 9.157212 | 0.038189 | [9.082363, 9.232061] |
| 1,000,000 | 9.136960 | 0.012031 | [9.113379, 9.160541] |

The final interval contains the paper's price. Its half-width is about 0.0236;
this run does not estimate all five decimal places of the published price.

![Monte Carlo convergence](results/paper_example/convergence.png)

The tests check the published price, the zero-jump Black–Scholes limit, the
risk-neutral martingale, simulated log-return moments, sample put–call parity,
one-sided jump laws, and exact sample invariance to batch splitting. Statistical
checks use fixed seeds and six-standard-error tolerances; they do not require
every 95% interval to contain its target.
