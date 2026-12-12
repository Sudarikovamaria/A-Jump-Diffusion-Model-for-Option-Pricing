# A Jump-Diffusion Model for Option Pricing

Experiments based on S. G. Kou (2002), *A Jump-Diffusion Model for Option Pricing*,
Management Science 48(8), 1086–1101.
[Paper](https://www.columbia.edu/~sk75/MagSci02.pdf).


- Replicated the main formulas from the paper and showed that leptokurtic feature and volatility smile hold.
- [Monte Carlo](monte%20carlo/README.md): independent Monte Carlo verification of
  the European stock call example in footnote 9 (published price 9.14732), with
  confidence intervals, convergence plots, and a numerical Fourier reference.
- [Pricing and calibration extensions](monte%20carlo/EXTENSIONS.md): Black–Scholes
  pricing errors under Kou, optimizer comparison, and parameter identifiability.
- [Hedging limitations](hedging%20limitations/README.md): compare five hedging
  strategies under jump risk, spreads, and trading constraints.
- [Volatility clustering](volatility%20clustering%20effect/README.md): compare Kou
  and Heston–Kou in controlled simulations and historical data.
