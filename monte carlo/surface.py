"""Deterministic European call surfaces for the two synthetic experiments."""

from dataclasses import replace

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.special import roots_legendre

from kou_mc import Parameters

PARAMETER_NAMES = ("sigma", "intensity", "up_probability", "eta_up", "eta_down")
BOUNDS = np.array([(0.06, 0.4), (0.05, 3.0), (0.05, 0.95), (3.0, 30.0), (2.0, 20.0)])


def vector(p):
    return np.array([getattr(p, name) for name in PARAMETER_NAMES])


def parameters(theta, base=None):
    return replace(base or Parameters(), **dict(zip(PARAMETER_NAMES, theta, strict=True)))


def to_unit(theta):
    return (np.asarray(theta) - BOUNDS[:, 0]) / np.diff(BOUNDS, axis=1).ravel()


def from_unit(x):
    return BOUNDS[:, 0] + np.asarray(x) * np.diff(BOUNDS, axis=1).ravel()


def bs_call(spot, strikes, maturities, rate, volatility):
    strikes, maturities, volatility = np.broadcast_arrays(strikes, maturities, volatility)
    if np.any(strikes <= 0) or np.any(maturities <= 0) or np.any(volatility <= 0):
        raise ValueError("Positive strikes, maturities and volatility required.")
    scale = volatility * np.sqrt(maturities)
    d1 = (np.log(spot / strikes) + rate * maturities + scale**2 / 2) / scale
    return spot * ndtr(d1) - strikes * np.exp(-rate * maturities) * ndtr(d1 - scale)


def implied_volatility(price, spot, strike, maturity, rate):
    lower = max(spot - strike * np.exp(-rate * maturity), 0)
    if not lower < price < spot:
        raise ValueError("Price must lie strictly inside the call arbitrage bounds.")
    return brentq(lambda vol: float(bs_call(spot, strike, maturity, rate, vol)) - price, 1e-6, 8.0)


class CallSurface:
    """Fixed Gauss–Legendre Fourier grid; smooth objective during calibration.

    The Gaussian tail is cut at exp(-40) using the smallest allowed sigma.
    Check quadrature refinement separately; this tail bound alone does not
    bound finite-node integration error. No clipping hides numerical errors.
    """

    def __init__(self, strikes, maturities, *, spot=100.0, rate=0.05, nodes=256, sigma_floor=0.06):
        self.strikes, self.maturities = np.broadcast_arrays(
            np.asarray(strikes, dtype=float), np.asarray(maturities, dtype=float))
        self.strikes, self.maturities = self.strikes.ravel(), self.maturities.ravel()
        if np.any(self.strikes <= 0) or np.any(self.maturities <= 0) or sigma_floor <= 0:
            raise ValueError("Positive strikes, maturities and sigma floor required.")
        self.spot, self.rate, self.sigma_floor = spot, rate, sigma_floor
        points, weights = roots_legendre(nodes)
        cutoff = np.sqrt(80) / (sigma_floor * np.sqrt(self.maturities[:, None]))
        self.u = (points + 1)[None, :] * cutoff / 2
        self.weights = weights[None, :] * cutoff / 2
        self.kernel = np.exp(-1j * self.u * np.log(self.strikes[:, None] / spot)) / (1j * self.u)
        self.discounted_strikes = self.strikes * np.exp(-rate * self.maturities)

    def prices(self, theta):
        sigma, intensity, probability, up, down = theta
        if sigma < self.sigma_floor or intensity < 0 or not 0 <= probability <= 1 or up <= 1 or down <= 0:
            raise ValueError("Parameters outside the pricing grid's domain.")
        kappa = probability * up / (up - 1) + (1 - probability) * down / (down + 1) - 1
        drift = self.rate - intensity * kappa - sigma**2 / 2
        probabilities = []
        for tilt in (0, 1):
            u = self.u - 1j * tilt
            jump = probability * up / (up - 1j * u) + (1 - probability) * down / (down + 1j * u)
            cf = np.exp(self.maturities[:, None] * (1j * u * drift - sigma**2 * u**2 / 2
                                                    + intensity * (jump - 1) - tilt * self.rate))
            probabilities.append(0.5 + np.sum(self.weights * (self.kernel * cf).real, axis=1) / np.pi)
        return self.spot * probabilities[1] - self.discounted_strikes * probabilities[0]


def quote_grid(strikes, maturities):
    k, t = np.meshgrid(strikes, maturities)
    return k.ravel(), t.ravel()
