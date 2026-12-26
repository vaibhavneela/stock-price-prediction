"""Charts for the README, the CLI and the web app."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .models import NAIVE

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
DASH = (0, (6, 4))


def _axes(width: float, height: float, title: str, subtitle: str):
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    ax.set_title(f"{title}\n", loc="left", color=INK, fontsize=13, fontweight="bold")
    ax.annotate(subtitle, (0, 1), (0, 7), xycoords="axes fraction", textcoords="offset points",
                color=MUTED, fontsize=9.5)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED)
    ax.set_axisbelow(True)
    return fig, ax


def plot_predictions(predictions: pd.DataFrame, model: str, days: int = 60) -> Figure:
    """Actual vs predicted close for the last `days` of the test set."""
    recent = predictions.tail(days)
    fig, ax = _axes(9, 4.2, "Predicted vs actual next-day close",
                    f"Last {len(recent)} predictions in the test period, by the day each was made")
    ax.plot(recent.index, recent["Actual"], color=BLUE, lw=2, label="Actual")
    ax.plot(recent.index, recent[model], color=ORANGE, lw=2, label=model)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.legend(frameon=False, labelcolor=INK, loc="best")
    return fig


def plot_errors(metrics: pd.DataFrame) -> Figure:
    """Test RMSE of every model, with the naive baseline as a reference line."""
    baseline = metrics.loc[NAIVE, "RMSE"]
    rmse = metrics["RMSE"].drop(NAIVE)[::-1]
    fig, ax = _axes(9, 3.8, "Test error of each model",
                    "RMSE in price units, lower is better. Dashed line: assuming no change")
    ax.barh(rmse.index, rmse, height=0.5, color=BLUE)
    ax.axvline(baseline, color=MUTED, lw=1.5, ls=DASH)
    ax.annotate(f"Naive {baseline:.3f}", (baseline, 1), (0, 4),
                xycoords=("data", "axes fraction"), textcoords="offset points",
                ha="center", color=MUTED, fontsize=9)
    for i, value in enumerate(rmse):
        ax.annotate(f"{value:.3f}", (max(value, baseline), i), (6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9.5)
    ax.set_xlim(0, max(rmse.max(), baseline) * 1.12)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.tick_params(axis="y", labelcolor=INK)
    return fig


def plot_coefficients(coefs: pd.DataFrame, setup: str) -> Figure:
    """Standardised coefficients of the Linear, Ridge and Lasso models, side by side."""
    fig, ax = _axes(9, 1.6 + 0.5 * len(coefs), f"What regularisation does ({setup.lower()} models)",
                    "Standardised coefficients. Bars at zero were shrunk away")
    y = np.arange(len(coefs))[::-1]
    for i, (name, color) in enumerate(zip(coefs.columns, [BLUE, ORANGE, AQUA], strict=True)):
        ax.barh(y + (1 - i) * 0.26, coefs[name], height=0.22, color=color, label=name)
    ax.set_yticks(y, coefs.index)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.legend(frameon=False, labelcolor=INK, loc="best")
    return fig
