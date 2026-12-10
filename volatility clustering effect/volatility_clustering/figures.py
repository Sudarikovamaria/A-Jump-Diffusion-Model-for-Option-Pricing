from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import PercentFormatter

from config import (
    ACF_LAGS, BOOTSTRAP_BLOCK_LENGTHS, BOOTSTRAP_CONFIDENCE_LEVEL, BOOTSTRAP_PRIMARY_BLOCK, BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED, FIGURES_DIR, INTERVAL_MINUTES, JUMP_NULL_SEED, JUMP_NULL_SESSIONS, JUMP_SESSION_ALPHA, JUMP_WINDOW,
    PROCESSED_DIR, REPEAT_HORIZONS, RETURN_QUANTILES,
)
from volatility_clustering.diagnostics import (
    align_session_returns, block_bootstrap_intervals, calibrate_jump_cutoff, daily_variation, detect_jumps, fit_intraday_scale,
    repeat_jump_probabilities, scale_statistics, session_autocorrelation,
)

BLUE = "#174f80"
TEAL = "#277c79"
MUTED = "#536675"


def _style_axis(axis: Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#9fadb8")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)


def _draw_intervals(axis: Axes, positions: np.ndarray, intervals: pd.DataFrame, *, scale: float = 1) -> None:
    present = intervals[["lower", "upper"]].notna().all(axis=1).to_numpy()
    positions = positions[present]
    lower = intervals["lower"].to_numpy()[present] * scale
    upper = intervals["upper"].to_numpy()[present] * scale
    axis.vlines(positions, lower, upper, color=BLUE, alpha=0.8, linewidth=1.5)
    axis.scatter(positions, lower, color=BLUE, marker="_", s=55)
    axis.scatter(positions, upper, color=BLUE, marker="_", s=55)


def plot_background_acf(acf: pd.DataFrame, caption: str, interval_caption: str, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.4, 4.7), layout="constrained")
    _style_axis(axis)
    axis.axhline(0, color=MUTED, linewidth=1)
    lags = acf["lag_sessions"].to_numpy()
    _draw_intervals(axis, lags, acf)
    axis.plot(lags, acf["autocorrelation"], color=BLUE, marker="o", linewidth=1.5, zorder=3)
    axis.set_xticks(lags)
    axis.set_xlabel("Lag in NYSE trading sessions")
    axis.set_ylabel("Bipower variation autocorrelation")
    axis.set_title(f"Persistence of background volatility\n{caption}\n{interval_caption}", loc="left")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_repeat_jumps(repeats: pd.DataFrame, caption: str, interval_caption: str, output: Path) -> None:
    figure, (rates, difference) = plt.subplots(
        2, 1, figsize=(7.7, 7.1), sharex=True, height_ratios=(1.1, 1), layout="constrained",
    )
    _style_axis(rates)
    _style_axis(difference)
    positions = np.arange(len(repeats))
    width = 0.32
    rates.bar(positions - width / 2, repeats["repeat_probability"], width, label="After a detected jump", color=BLUE)
    rates.bar(positions + width / 2, repeats["matched_background_probability"], width, label="After no jump, matched by time of day", color=TEAL)
    rates.set_ylabel("Probability of at least one jump")
    rates.yaxis.set_major_formatter(PercentFormatter(1))
    rates.set_title(f"Intraday jump recurrence\n{caption}", loc="left")
    rates.legend(frameon=False, loc="upper left")
    rates.set_ylim(0, rates.get_ylim()[1] * 1.25)
    excess = repeats["repeat_probability"] - repeats["matched_background_probability"]
    difference.axhline(0, color=MUTED, linewidth=1)
    _draw_intervals(difference, positions, repeats, scale=100)
    difference.scatter(positions, 100 * excess, color=BLUE, s=35, zorder=3)
    difference.set_ylabel("Difference in percentage points")
    difference.set_title(f"Excess probability above the matched background\n{interval_caption}", loc="left", fontsize=10)
    labels = [f"{minutes} min\n{count:,} initial jumps" for minutes, count in zip(repeats["horizon_minutes"], repeats["jump_anchors"])]
    difference.set_xticks(positions, labels)
    difference.set_xlabel("Time window after the initial interval")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_close_agreement(daily: pd.DataFrame, caption: str, output: Path) -> None:
    paired = daily.loc[daily["close_comparison_valid"]]
    fred = paired["fred_close_log_return"]
    histdata = paired["histdata_close_log_return"]
    bound = max(float(fred.abs().max()), float(histdata.abs().max())) * 1.05
    figure, axis = plt.subplots(figsize=(6.3, 5.7), layout="constrained")
    _style_axis(axis)
    axis.plot([-bound, bound], [-bound, bound], color=MUTED, linewidth=1, linestyle="--", label="Equal returns")
    axis.scatter(fred, histdata, color=BLUE, alpha=0.52, s=12, edgecolors="none")
    axis.set(xlabel="FRED S&P 500 log return", ylabel="HistData SPX/USD log return", xlim=(-bound, bound), ylim=(-bound, bound), aspect="equal")
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set_title(f"Daily closing return agreement\n{caption} | {len(paired):,} pairs", loc="left")
    axis.legend(frameon=False, loc="upper left")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = ArgumentParser(description="Plot observed volatility clustering on the training sample.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    daily = pd.read_csv(args.processed_dir / "daily_sessions.csv", parse_dates=["session_date"], index_col="session_date")
    intraday = pd.read_csv(args.processed_dir / "histdata_5min.csv.gz", parse_dates=["session_date"])
    train = daily.loc[daily["proposed_split"].eq("train")]
    returns = align_session_returns(intraday, train.index).where(train["primary_sample_candidate"], axis=0)
    profile = fit_intraday_scale(returns)
    standardized = returns.div(profile)
    cutoff = calibrate_jump_cutoff(JUMP_WINDOW, JUMP_SESSION_ALPHA, JUMP_NULL_SESSIONS, JUMP_NULL_SEED)
    jumps = detect_jumps(standardized, JUMP_WINDOW, cutoff)
    variation = daily_variation(returns)
    acf = session_autocorrelation(variation["bipower_variation"], ACF_LAGS)
    repeats = repeat_jump_probabilities(jumps, REPEAT_HORIZONS)
    intervals = block_bootstrap_intervals(
        variation["bipower_variation"], jumps, ACF_LAGS, REPEAT_HORIZONS, block_lengths=BOOTSTRAP_BLOCK_LENGTHS,
        resamples=BOOTSTRAP_RESAMPLES, confidence_level=BOOTSTRAP_CONFIDENCE_LEVEL, seed=BOOTSTRAP_SEED,
    )
    primary = intervals.loc[intervals["block_length"].eq(BOOTSTRAP_PRIMARY_BLOCK)]
    acf_intervals = primary.loc[primary["metric"].eq("bipower_acf"), ["horizon", "lower", "upper"]]
    jump_intervals = primary.loc[primary["metric"].eq("repeat_jump_excess"), ["horizon", "lower", "upper"]]
    acf = acf.merge(acf_intervals.rename(columns={"horizon": "lag_sessions"}), on="lag_sessions", how="left")
    repeats = repeats.merge(jump_intervals.rename(columns={"horizon": "horizon_minutes"}), on="horizon_minutes", how="left")
    statistics = scale_statistics(returns, variation, jumps, RETURN_QUANTILES)
    start, end = train.index.min().year, train.index.max().year
    caption = f"Training sample, {start}–{end}"
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    interval_caption = f"{BOOTSTRAP_CONFIDENCE_LEVEL:.0%} simultaneous intervals, {BOOTSTRAP_PRIMARY_BLOCK}-session blocks"
    plot_background_acf(acf, caption, interval_caption, args.figures_dir / "observed_background_acf.png")
    jump_caption = f"{caption} | Detection starts after {JUMP_WINDOW * INTERVAL_MINUTES} min"
    plot_repeat_jumps(repeats, jump_caption, interval_caption, args.figures_dir / "observed_repeat_jumps.png")
    plot_close_agreement(train, caption, args.figures_dir / "histdata_fred_close_agreement.png")
    print(f"Lee–Mykland-based cutoff: {cutoff:.3f}. Tested intervals: {statistics['tested_intervals']:,}. Detected jumps: {statistics['detected_jumps']:,}.")
    print(f"Detected jump frequency: {statistics['jump_frequency']:.3%}. Mean daily realized variance: {statistics['mean_realized_variance']:.6g}.")
    print(f"Five-minute return quantiles: {statistics['return_quantiles'].to_dict()}")
    print(acf[["lag_sessions", "autocorrelation", "pairs"]].to_string(index=False))
    print(repeats[["horizon_minutes", "repeat_probability", "matched_background_probability", "jump_anchors", "repeat_count"]].to_string(index=False))
    print(f"{BOOTSTRAP_CONFIDENCE_LEVEL:.0%} simultaneous bootstrap intervals across all lags and horizons")
    print(intervals.to_string(index=False, float_format=lambda value: f"{value:+.4f}"))
    positive = intervals.assign(positive=intervals["lower"].gt(0)).groupby(["metric", "horizon"], sort=False)["positive"].all()
    print("Positive across all block lengths")
    print(positive.to_string())


if __name__ == "__main__":
    main()
