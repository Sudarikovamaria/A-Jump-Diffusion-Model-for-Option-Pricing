from math import pi
from statistics import NormalDist

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from config import INTERVAL_MINUTES, SESSION_SLOTS


def align_session_returns(intraday: pd.DataFrame, session_dates: pd.Index) -> pd.DataFrame:
    returns = intraday.pivot(index="session_date", columns="slot", values="log_return")
    slots = pd.Index(range(1, SESSION_SLOTS + 1), name="slot")
    return returns.reindex(index=session_dates, columns=slots)


def fit_intraday_scale(train_returns: pd.DataFrame) -> pd.Series:
    normal_median = NormalDist().inv_cdf(0.75)
    return (train_returns.abs().median(axis=0) / normal_median).rename("intraday_scale")


def daily_variation(returns: pd.DataFrame, *, require_complete: bool = True) -> pd.DataFrame:
    absolute = returns.abs()
    products = absolute * absolute.shift(1, axis=1)
    variation = pd.DataFrame({
        "realized_variance": returns.pow(2).sum(axis=1, min_count=1),
        "bipower_variation": (pi / 2) * products.sum(axis=1, min_count=1),
    })
    if require_complete:
        variation = variation.where(returns.notna().all(axis=1), axis=0)
    return variation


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


def session_autocorrelation(series: pd.Series, lags: tuple[int, ...]) -> pd.DataFrame:
    rows = []
    for lag in lags:
        totals = _lag_moments(series, lag).sum(axis=0)
        rows.append({"lag_sessions": lag, "autocorrelation": float(_acf_from_moments(totals)), "pairs": int(totals[0])})
    return pd.DataFrame(rows)


def jump_scores(standardized_returns: pd.DataFrame, window: int) -> pd.DataFrame:
    absolute = standardized_returns.abs().T
    products = absolute * absolute.shift(1)
    variance = (pi / 2) * products.rolling(window - 1).mean().shift(1)
    return (absolute / np.sqrt(variance.where(variance.gt(0)))).T


def calibrate_jump_cutoff(window: int, alpha: float, session_count: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    simulated_returns = pd.DataFrame(rng.standard_normal((session_count, SESSION_SLOTS)))
    maxima = jump_scores(simulated_returns, window).max(axis=1)
    return float(np.quantile(maxima, 1 - alpha, method="higher"))


def detect_jumps(standardized_returns: pd.DataFrame, window: int, cutoff: float) -> pd.DataFrame:
    scores = jump_scores(standardized_returns, window)
    return scores.gt(cutoff).astype("boolean").where(scores.notna())


def _repeat_contributions(flags: np.ndarray, horizon: int) -> np.ndarray:
    periods, remainder = divmod(horizon, INTERVAL_MINUTES)
    if remainder or not 1 <= periods < flags.shape[1]:
        raise ValueError(f"Invalid repeat-jump horizon: {horizon} minutes")
    anchors = flags[:, :-periods]
    windows = sliding_window_view(flags[:, 1:], periods, axis=1)
    eligible = np.isfinite(anchors) & np.isfinite(windows).all(axis=2)
    future_jump = (windows == 1).any(axis=2)
    jump_anchors = eligible & (anchors == 1)
    background_anchors = eligible & (anchors == 0)
    return np.stack((jump_anchors, background_anchors, jump_anchors & future_jump, background_anchors & future_jump), axis=1)


def _repeat_from_counts(totals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    jump_anchors, background_anchors, jump_repeats, background_repeats = np.moveaxis(totals, -2, 0)
    matched = background_anchors > 0
    background_rates = np.divide(
        background_repeats, background_anchors, out=np.zeros_like(background_anchors, dtype=float), where=matched,
    )
    anchor_count = np.where(matched, jump_anchors, 0).sum(axis=-1)
    repeat_count = np.where(matched, jump_repeats, 0).sum(axis=-1)
    weighted_background = (jump_anchors * background_rates).sum(axis=-1)
    return _divide(repeat_count, anchor_count), _divide(weighted_background, anchor_count), anchor_count, repeat_count


def repeat_jump_probabilities(jumps: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    flags = jumps.to_numpy(dtype=float, na_value=np.nan)
    rows = []
    for horizon in horizons:
        totals = _repeat_contributions(flags, horizon).sum(axis=0)
        repeat, background, anchor_count, repeat_count = _repeat_from_counts(totals)
        rows.append({
            "horizon_minutes": horizon,
            "repeat_probability": float(repeat),
            "matched_background_probability": float(background),
            "jump_anchors": int(anchor_count),
            "repeat_count": int(repeat_count),
        })
    return pd.DataFrame(rows)


def _session_block_weights(session_count: int, length: int, resamples: int, seed: int) -> np.ndarray:
    if not 1 <= length <= session_count:
        raise ValueError("Block length must be between one and the number of sessions.")
    rng = np.random.default_rng(seed)
    block_count = (session_count + length - 1) // length
    starts = rng.integers(0, session_count, size=(resamples, block_count))
    blocks = (starts[:, :, None] + np.arange(length)) % session_count
    sampled = blocks.reshape(resamples, -1)[:, :session_count]
    return np.array([np.bincount(draw, minlength=session_count) for draw in sampled], dtype=float)


def block_bootstrap_intervals(
    bipower_variation: pd.Series, jumps: pd.DataFrame, lags: tuple[int, ...], horizons: tuple[int, ...],
    *, block_lengths: tuple[int, ...], resamples: int, confidence_level: float, seed: int,
) -> pd.DataFrame:
    if not bipower_variation.index.equals(jumps.index):
        raise ValueError("Bipower variation and jump flags must share the same session calendar.")
    flags = jumps.to_numpy(dtype=float, na_value=np.nan)
    acf_moments = [_lag_moments(bipower_variation, lag) for lag in lags]
    repeat_counts = [_repeat_contributions(flags, horizon).reshape(len(jumps), -1).astype(float) for horizon in horizons]
    metrics = [("bipower_acf", lag) for lag in lags] + [("repeat_jump_excess", horizon) for horizon in horizons]
    tail = (1 - confidence_level) / (2 * len(metrics))
    rows = []
    for length in block_lengths:
        weights = _session_block_weights(len(jumps), length, resamples, seed + length)
        samples = [_acf_from_moments(weights @ moments) for moments in acf_moments]
        for counts in repeat_counts:
            totals = (weights @ counts).reshape(resamples, 4, -1)
            repeat, background, _, _ = _repeat_from_counts(totals)
            samples.append(repeat - background)
        for (metric, horizon), values in zip(metrics, samples):
            lower, upper = np.quantile(values, [tail, 1 - tail])
            rows.append({
                "metric": metric,
                "horizon": horizon,
                "block_length": length,
                "lower": lower,
                "upper": upper,
                "valid_resamples": int(np.isfinite(values).sum()),
            })
    return pd.DataFrame(rows)


def scale_statistics(
    returns: pd.DataFrame, variation: pd.DataFrame, jumps: pd.DataFrame, quantiles: tuple[float, ...],
) -> dict[str, float | int | pd.Series]:
    tested = int(jumps.notna().to_numpy().sum())
    detected = int(jumps.fillna(False).to_numpy().sum())
    return {
        "return_quantiles": returns.stack().quantile(quantiles),
        "mean_realized_variance": float(variation["realized_variance"].mean()),
        "jump_frequency": detected / tested if tested else np.nan,
        "detected_jumps": detected,
        "tested_intervals": tested,
    }
