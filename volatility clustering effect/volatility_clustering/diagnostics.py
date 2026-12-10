from math import pi
from statistics import NormalDist

import numpy as np
import pandas as pd

from config import SESSION_SLOTS


def align_session_returns(intraday: pd.DataFrame, session_dates: pd.Index) -> pd.DataFrame:
    returns = intraday.pivot(index="session_date", columns="slot", values="log_return")
    slots = pd.Index(range(1, SESSION_SLOTS + 1), name="slot")
    return returns.reindex(index=session_dates, columns=slots)


def fit_intraday_scale(train_returns: pd.DataFrame) -> pd.Series:
    normal_median = NormalDist().inv_cdf(0.75)
    return (train_returns.abs().median(axis=0) / normal_median).rename("intraday_scale")


def daily_variation(returns: pd.DataFrame) -> pd.DataFrame:
    absolute = returns.abs()
    products = absolute * absolute.shift(1, axis=1)
    variation = pd.DataFrame({
        "realized_variance": returns.pow(2).sum(axis=1, min_count=1),
        "bipower_variation": (pi / 2) * products.sum(axis=1, min_count=1),
    })
    return variation.where(returns.notna().all(axis=1), axis=0)


def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0)


def _lag_moments(series: pd.Series, lag: int) -> np.ndarray:
    current, earlier = series.to_numpy(dtype=float), series.shift(lag).to_numpy(dtype=float)
    paired = np.isfinite(current) & np.isfinite(earlier)
    left, right = np.zeros(len(series)), np.zeros(len(series))
    if paired.any():
        left[paired] = current[paired] - current[paired].mean()
        right[paired] = earlier[paired] - earlier[paired].mean()
    return np.column_stack((paired, left, right, left * left, right * right, left * right))


def _acf_from_moments(totals: np.ndarray) -> np.ndarray:
    count, left, right, left_squared, right_squared, product = np.moveaxis(totals, -1, 0)
    left_variance = np.maximum(count * left_squared - left * left, 0)
    right_variance = np.maximum(count * right_squared - right * right, 0)
    correlation = _divide(count * product - left * right, np.sqrt(left_variance * right_variance))
    return np.clip(correlation, -1, 1)


def _session_block_weights(session_count: int, length: int, resamples: int, seed: int) -> np.ndarray:
    if not 1 <= length <= session_count:
        raise ValueError("Block length must be between one and the number of sessions.")
    rng = np.random.default_rng(seed)
    block_count = (session_count + length - 1) // length
    starts = rng.integers(0, session_count, size=(resamples, block_count))
    blocks = (starts[:, :, None] + np.arange(length)) % session_count
    sampled = blocks.reshape(resamples, -1)[:, :session_count]
    return np.array([np.bincount(draw, minlength=session_count) for draw in sampled], dtype=float)
