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


def session_autocorrelation(series: pd.Series, lags: tuple[int, ...]) -> pd.DataFrame:
    rows = []
    for lag in lags:
        earlier = series.shift(lag)
        paired = series.notna() & earlier.notna()
        left, right = series[paired], earlier[paired]
        correlation = left.corr(right) if left.nunique() > 1 and right.nunique() > 1 else np.nan
        rows.append({"lag_sessions": lag, "autocorrelation": correlation, "pairs": int(paired.sum())})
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


def repeat_jump_probabilities(jumps: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    flags = jumps.to_numpy(dtype=float, na_value=np.nan)
    rows = []
    for horizon in horizons:
        periods, remainder = divmod(horizon, INTERVAL_MINUTES)
        if remainder or not 1 <= periods < flags.shape[1]:
            raise ValueError(f"Invalid repeat-jump horizon: {horizon} minutes")
        anchors = flags[:, :-periods]
        windows = sliding_window_view(flags[:, 1:], periods, axis=1)
        eligible = np.isfinite(anchors) & np.isfinite(windows).all(axis=2)
        future_jump = (windows == 1).any(axis=2)
        jump_anchors = eligible & (anchors == 1)
        background_anchors = eligible & (anchors == 0)
        background_counts = background_anchors.sum(axis=0)
        matched_slots = background_counts > 0
        jump_counts = jump_anchors[:, matched_slots].sum(axis=0)
        anchor_count = int(jump_counts.sum())
        background_rate = (background_anchors & future_jump).sum(axis=0)[matched_slots] / background_counts[matched_slots]
        repeat_count = int((jump_anchors & future_jump)[:, matched_slots].sum())
        rows.append({
            "horizon_minutes": horizon,
            "repeat_probability": repeat_count / anchor_count if anchor_count else np.nan,
            "matched_background_probability": float(jump_counts @ background_rate / anchor_count) if anchor_count else np.nan,
            "jump_anchors": anchor_count,
            "repeat_count": repeat_count,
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
