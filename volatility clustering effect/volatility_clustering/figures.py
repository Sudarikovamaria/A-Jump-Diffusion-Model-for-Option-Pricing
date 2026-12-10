from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from config import ACF_LAGS, CONTROLLED_PATHS

KOU_COLOR = "#205577"
HESTON_COLOR = "#00766a"
MARKET_COLOR = "#202932"


def _style(axis: Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)


def _save(figure: plt.Figure, output: Path) -> None:
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def plot_controlled_paths(rv: dict[str, np.ndarray], reference: float, output: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(7.8, 5.4), sharex=True, sharey=True, layout="constrained")
    figure.suptitle(f"Daily realized variance with identical jumps\nOne of {CONTROLLED_PATHS} simulated pairs", fontsize=14, fontweight="bold")
    for axis, (model, values), color in zip(axes, rv.items(), (KOU_COLOR, HESTON_COLOR), strict=True):
        _style(axis)
        axis.plot(np.arange(1, len(values) + 1), values / reference, color=color, linewidth=1.1)
        axis.axhline(1, color="#666666", linewidth=1, linestyle="--")
        axis.set_title(model, loc="left")
        axis.set_ylabel("RV / expected RV")
    axes[-1].set_xlabel("Simulated trading session")
    _save(figure, output)


def plot_controlled_acf(table: pd.DataFrame, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 4.7), layout="constrained")
    _style(axis)
    axis.axhline(0, color="#666666", linewidth=1)
    for (model, rows), color in zip(table.groupby("model", sort=False), (KOU_COLOR, HESTON_COLOR), strict=True):
        lags = rows["lag"].to_numpy()
        axis.fill_between(lags, rows["path_q025"], rows["path_q975"], color=color, alpha=0.13)
        axis.plot(lags, rows["mean_acf"], color=color, linewidth=2, marker="o", label=model)
    axis.set_xticks(ACF_LAGS)
    axis.set(xlabel="Lag (trading sessions apart)", ylabel="Autocorrelation of daily realized variance")
    axis.set_title("Volatility persistence in the simulation\nMean across paths with the middle 95% of individual paths shaded", loc="left")
    axis.legend(frameon=False)
    _save(figure, output)


def plot_historical_acf(table: pd.DataFrame, measure: str, output: Path, limits: tuple[float, float]) -> None:
    data = table.loc[table["measure"].eq(measure)]
    observed = data.loc[data["model"].eq("Observed")]
    figure, axis = plt.subplots(figsize=(7.5, 4.7), layout="constrained")
    _style(axis)
    axis.axhline(0, color="#666666", linewidth=1)
    axis.fill_between(observed["lag"], observed["ci_lower"], observed["ci_upper"], color="#9ab0bd", alpha=0.3,
                      label="Market 95% pointwise intervals")
    axis.plot(observed["lag"], observed["acf"], color=MARKET_COLOR, marker="o", linewidth=2, label="Market data")
    for model, color, line in (("Kou", KOU_COLOR, "--"), ("Heston–Kou", HESTON_COLOR, "-.")):
        prediction = data.loc[data["model"].eq(model)]
        axis.plot(prediction["lag"], prediction["acf"], color=color, linestyle=line, marker="s", linewidth=2, label=f"{model} simulation")
    label = "realized variance" if measure == "RV" else "bipower variation"
    axis.set_xticks(ACF_LAGS)
    axis.set(xlabel="Lag (trading sessions apart)", ylabel=f"Autocorrelation of {label}", ylim=limits)
    market, period = data[["market", "period"]].iloc[0]
    axis.set_title(f"Clustering of {label}\n{market}, {period}", loc="left")
    axis.legend(frameon=False, loc="best")
    _save(figure, output)


def plot_score_summary(summary: pd.DataFrame, block_length: int, output: Path) -> None:
    market, period = summary[["market", "period"]].iloc[0]
    rows = []
    for row in summary.itertuples(index=False):
        interval = f"[{100 * row.ci_lower_vs_kou:+.2f}, {100 * row.ci_upper_vs_kou:+.2f}]" if np.isfinite(row.ci_lower_vs_kou) else "—"
        difference = f"{100 * row.mae_difference_vs_kou:+.2f}" if np.isfinite(row.mae_difference_vs_kou) else "—"
        model = "Kou (baseline)" if row.model == "Kou" else row.model
        rows.append([row.measure, model, f"{100 * row.mae:.2f}", difference, interval, row.decision or "—"])
    figure, axis = plt.subplots(figsize=(11.6, 3.45), facecolor="white")
    axis.set_axis_off()
    figure.subplots_adjust(top=0.78, bottom=0.24)
    figure.text(0.125, 0.90, f"{market}, {period}", color="black", fontfamily="DejaVu Serif", fontsize=17, weight="bold")
    table = axis.table(
        cellText=rows, colLabels=["Measure", "Model", "Mean absolute\nACF error", "Change vs Kou", "95% CI for change", "Decision"],
        colWidths=(0.09, 0.17, 0.20, 0.16, 0.19, 0.19), cellLoc="right", bbox=(0, 0.05, 1, 0.92),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, column), cell in table.get_celld().items():
        cell.set_linewidth(0.65)
        cell.set_edgecolor("black")
        cell.set_facecolor("white")
        label = cell.get_text()
        label.set_color("black")
        label.set_fontfamily("DejaVu Serif")
        if row == 0:
            label.set_weight("bold")
        if column in (0, 1, 5) or row == 0:
            label.set_ha("left")
    figure.text(0.125, 0.142, "Error is the mean absolute deviation from the market ACF across five lags.",
                fontsize=10, color="black", fontfamily="DejaVu Serif")
    figure.text(0.125, 0.092, "Change is Heston–Kou error minus Kou error. One autocorrelation point equals 0.01 correlation.",
                fontsize=10, color="black", fontfamily="DejaVu Serif")
    figure.text(0.125, 0.042, f"RV is the primary measure. Paired intervals use {block_length}-session blocks.",
                fontsize=10, color="black", fontfamily="DejaVu Serif")
    _save(figure, output)
