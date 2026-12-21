"""Combine the four LLM-effect plots used in manuscript 03.

The figure uses the same 20 paired seeds, RF--EI baseline, percentile-rank
fusion, and time-decayed LLM prior (w0=0.4, tau=8) as the manuscript.

Rows
----
1. Paired first-active-yield differences.
2. Per-seed cumulative AUC values.
3. Mean cumulative AUC with +/-1 SEM.
4. Paired t95 differences.
5. Paired final-best-yield differences.
6. Probability of reaching 95% of the global optimum with Wilson 95% CI.

All legends are collected in the upper-right corner.  Statistics that were
previously printed below the beeswarm panels are placed inside each panel at
the upper right.
"""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib_cache")
)

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "submission" / "fig"

SEEDS = list(range(100, 2001, 100))
MAX_ROUND = 40
THRESHOLD_RATIO = 0.95

BASELINE_ROOT = (
    PROJECT_ROOT
    / "submission"
    / "results"
    / "supporting"
    / "paper_datasets"
    / "rf_ei"
)
PRIOR_ROOT = (
    PROJECT_ROOT
    / "submission"
    / "results"
    / "supporting"
    / "paper_datasets"
    / "rf_llm_decay_rank_w04_tau8"
)

DATASETS = {
    "edbo_aryl": {
        "label": "Buchwald–Hartwig aryl amination",
        "searchspace": PROJECT_ROOT
        / "paper_datasets"
        / "edbo_aryl"
        / "edbo_aryl_searchspace.csv",
    },
    "edbo_direct": {
        "label": "Direct arylation",
        "searchspace": PROJECT_ROOT
        / "paper_datasets"
        / "edbo_direct"
        / "edbo_direct_searchspace.csv",
    },
    "edbo_direct_ext": {
        "label": "Direct arylation extended",
        "searchspace": PROJECT_ROOT
        / "paper_datasets"
        / "edbo_direct_ext"
        / "edbo_direct_ext_searchspace.csv",
    },
}

# One color meaning is used throughout the combined figure.
LLM_COLOR = "#E4572E"
RF_COLOR = "#667085"
TIE_COLOR = "#A6A6A6"
MEAN_COLOR = "#222222"
GRID_COLOR = "#E4E7EC"
POSITIVE_BG = "#FCEFEA"
NEGATIVE_BG = "#F2F4F7"

TITLE_SIZE = 14
LABEL_SIZE = 12
TICK_SIZE = 10.5
ANNOTATION_SIZE = 8.5
LEGEND_SIZE = 10
POINT_SIZE = 32
POINT_ALPHA = 0.74
LINE_WIDTH = 2.4
SEM_ALPHA = 0.20
CI_ALPHA = 0.17
JITTER = 0.22
FONT_SCALE = 1.0


def fs(size: float) -> float:
    """Scale every text element from the original compact-figure sizes."""
    return size * FONT_SCALE


def load_best_so_far(path: Path) -> np.ndarray:
    """Read the saved active-query best-so-far trajectory."""
    if not path.exists():
        raise FileNotFoundError(f"Missing trajectory: {path}")
    # These are locally generated, trusted experiment files.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    trajectory = payload["trajectory"] if isinstance(payload, dict) else payload
    values = np.asarray(
        [float(record["best_so_far"]) for record in trajectory], dtype=float
    )
    if values.size < MAX_ROUND:
        raise ValueError(
            f"Trajectory has {values.size} rounds; expected {MAX_ROUND}: {path}"
        )
    return np.maximum.accumulate(values[:MAX_ROUND])


def read_global_max(path: Path) -> float:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty search space: {path}")
    possible = ["Yield", "yield", "YIELD", "objective"]
    target = next((name for name in possible if name in rows[0]), None)
    if target is None:
        raise KeyError(f"No yield column found in {path}; columns={list(rows[0])}")
    return max(float(row[target]) for row in rows)


def collect_data() -> dict[str, dict[str, np.ndarray | float | str]]:
    results: dict[str, dict[str, np.ndarray | float | str]] = {}
    for dataset, spec in DATASETS.items():
        rf = np.vstack(
            [
                load_best_so_far(BASELINE_ROOT / dataset / f"seed_{seed}.pt")
                for seed in SEEDS
            ]
        )
        llm = np.vstack(
            [
                load_best_so_far(PRIOR_ROOT / dataset / f"seed_{seed}.pt")
                for seed in SEEDS
            ]
        )
        global_max = read_global_max(spec["searchspace"])
        threshold = THRESHOLD_RATIO * global_max
        results[dataset] = {
            "label": spec["label"],
            "rf": rf,
            "llm": llm,
            "rf_auc": np.cumsum(rf, axis=1)
            / np.arange(1, MAX_ROUND + 1)[None, :],
            "llm_auc": np.cumsum(llm, axis=1)
            / np.arange(1, MAX_ROUND + 1)[None, :],
            "first_delta": llm[:, 0] - rf[:, 0],
            "t95_delta": np.asarray(
                [first_hit(row, threshold) for row in rf], dtype=float
            )
            - np.asarray([first_hit(row, threshold) for row in llm], dtype=float),
            "best_delta": llm[:, -1] - rf[:, -1],
            "threshold": threshold,
            "global_max": global_max,
        }
    return results


def first_hit(values: np.ndarray, threshold: float) -> int:
    hits = np.flatnonzero(values >= threshold)
    return int(hits[0] + 1) if hits.size else MAX_ROUND + 1


def wilson_interval(k: int, n: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = k / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = (
        z
        * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
        / denominator
    )
    return max(0.0, center - half), min(1.0, center + half)


def style_axis(ax: plt.Axes, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=fs(TICK_SIZE), length=3)
    if grid:
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.65)
        ax.set_axisbelow(True)


def padded_limits(values: np.ndarray) -> tuple[float, float]:
    mean = float(values.mean())
    sem = float(values.std(ddof=1) / np.sqrt(values.size))
    low = min(float(values.min()), mean - sem, 0.0)
    high = max(float(values.max()), mean + sem, 0.0)
    span = max(high - low, 1.0)
    return low - 0.10 * span, high + 0.10 * span


def draw_difference_panel(
    ax: plt.Axes,
    values: np.ndarray,
    xlabel: str,
    seed_offset: int,
) -> None:
    values = np.asarray(values, dtype=float)
    xmin, xmax = padded_limits(values)
    ax.set_xlim(xmin, xmax)
    ax.axvspan(xmin, 0, color=NEGATIVE_BG, zorder=0)
    ax.axvspan(0, xmax, color=POSITIVE_BG, zorder=0)
    ax.axvline(0, color="#667085", linestyle="--", linewidth=0.9, zorder=1)

    rng = np.random.default_rng(20260914 + seed_offset)
    y = rng.uniform(-JITTER, JITTER, values.size)
    positive = values > 1e-12
    negative = values < -1e-12
    ties = ~(positive | negative)
    for mask, color in (
        (positive, LLM_COLOR),
        (negative, RF_COLOR),
        (ties, TIE_COLOR),
    ):
        ax.scatter(
            values[mask],
            y[mask],
            s=POINT_SIZE,
            color=color,
            alpha=POINT_ALPHA,
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )

    mean = float(values.mean())
    sem = float(values.std(ddof=1) / np.sqrt(values.size))
    ax.errorbar(
        mean,
        0,
        xerr=sem,
        fmt="D",
        markersize=4.8,
        color=MEAN_COLOR,
        ecolor=MEAN_COLOR,
        capsize=3,
        linewidth=1.2,
        markeredgecolor="white",
        markeredgewidth=0.5,
        zorder=5,
    )

    wins, ties_n, losses = int(positive.sum()), int(ties.sum()), int(negative.sum())
    annotation = (
        f"Mean ± SEM: {mean:+.2f} ± {sem:.2f}\n"
        f"LLM / tie / RF–EI: {wins} / {ties_n} / {losses}"
    )
    ax.text(
        0.98,
        0.95,
        annotation,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=fs(ANNOTATION_SIZE),
        color="#344054",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 2.0},
        zorder=6,
    )
    ax.set_ylim(-0.38, 0.38)
    ax.set_yticks([])
    ax.set_xlabel(xlabel, fontsize=fs(LABEL_SIZE))
    style_axis(ax, grid=False)


def draw_auc_seed_panel(ax: plt.Axes, data: dict, seed_offset: int) -> None:
    x = np.arange(1, MAX_ROUND + 1)
    rng = np.random.default_rng(20260920 + seed_offset)
    for key, color, offset in (
        ("llm_auc", LLM_COLOR, -0.14),
        ("rf_auc", RF_COLOR, 0.14),
    ):
        values = np.asarray(data[key])
        for row in values:
            jitter = rng.uniform(-0.025, 0.025, x.size)
            ax.scatter(
                x + offset + jitter,
                row,
                s=8,
                color=color,
                alpha=0.56,
                edgecolors="none",
                zorder=2,
            )
    ax.set_xlim(0.3, MAX_ROUND + 0.7)
    ax.tick_params(labelbottom=False)
    set_auc_ylim(ax, [np.asarray(data["llm_auc"]), np.asarray(data["rf_auc"])])
    style_axis(ax)


def draw_auc_mean_panel(ax: plt.Axes, data: dict) -> None:
    x = np.arange(1, MAX_ROUND + 1)
    bounds: list[np.ndarray] = []
    for key, color in (("llm_auc", LLM_COLOR), ("rf_auc", RF_COLOR)):
        values = np.asarray(data[key])
        mean = values.mean(axis=0)
        sem = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
        low, high = mean - sem, mean + sem
        bounds.extend([low, high])
        ax.fill_between(x, low, high, color=color, alpha=SEM_ALPHA, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=LINE_WIDTH)
    ax.set_xlim(1, MAX_ROUND)
    ax.set_xticks([1, 5, 10, 20, 30, 40])
    ax.set_xlabel("Experimental budget (round)", fontsize=fs(LABEL_SIZE))
    set_auc_ylim(ax, bounds)
    style_axis(ax)


def set_auc_ylim(ax: plt.Axes, arrays: list[np.ndarray]) -> None:
    values = np.concatenate([np.asarray(array).ravel() for array in arrays])
    ymin, ymax = float(np.nanmin(values)), float(np.nanmax(values))
    span = max(ymax - ymin, 1.0)
    ax.set_ylim(max(0.0, ymin - 0.06 * span), ymax + 0.05 * span)


def draw_probability_panel(ax: plt.Axes, data: dict) -> None:
    x = np.arange(1, MAX_ROUND + 1)
    threshold = float(data["threshold"])
    for key, color in (("llm", LLM_COLOR), ("rf", RF_COLOR)):
        matrix = np.asarray(data[key])
        hits = np.sum(matrix >= threshold, axis=0).astype(int)
        probabilities = hits / matrix.shape[0]
        intervals = np.asarray([wilson_interval(int(k), matrix.shape[0]) for k in hits])
        ax.fill_between(
            x,
            intervals[:, 0],
            intervals[:, 1],
            color=color,
            alpha=CI_ALPHA,
            linewidth=0,
        )
        ax.plot(x, probabilities, color=color, linewidth=LINE_WIDTH)
    ax.axhline(0.5, color="#98A2B3", linewidth=0.8, linestyle=(0, (3, 3)))
    ax.set_xlim(1, MAX_ROUND)
    ax.set_ylim(0, 1.03)
    ax.set_xticks([1, 5, 10, 20, 30, 40])
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_xlabel("Optimization round", fontsize=fs(LABEL_SIZE))
    style_axis(ax)


def add_row_letter(fig: plt.Figure, axes: np.ndarray, row: int, letter: str) -> None:
    """Place one panel letter in the upper-left whitespace of a row."""
    y_top = axes[row, 0].get_position().y1
    fig.text(
        0.028,
        y_top + 0.009,
        letter,
        fontsize=fs(14),
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def add_row_legend(
    fig: plt.Figure,
    axes: np.ndarray,
    row: int,
    handles: list[Line2D],
    ncol: int,
) -> None:
    """Place a compact legend in the upper-right whitespace of a row."""
    y_top = axes[row, -1].get_position().y1
    fig.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.985, y_top + 0.005),
        ncol=ncol,
        frameon=False,
        fontsize=fs(LEGEND_SIZE),
        columnspacing=1.2,
        handlelength=1.9,
        handletextpad=0.55,
    )


def make_figure(results: dict[str, dict]) -> plt.Figure:
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": fs(11), "axes.linewidth": 0.9, "svg.fonttype": "none", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(15.2, 11.7))
    grid = fig.add_gridspec(4, 3, left=0.070, right=0.985, bottom=0.075, top=0.885, wspace=0.19, hspace=0.42, height_ratios=[1.0, 1.45, 1.0, 1.0])
    axes = np.asarray([[fig.add_subplot(grid[row, col]) for col in range(3)] for row in range(4)])
    for col, (_, data) in enumerate(results.items()):
        draw_difference_panel(axes[0, col], np.asarray(data["first_delta"]), "First-active-yield improvement (percentage points)", col)
        draw_auc_seed_panel(axes[1, col], data, seed_offset=col)
        draw_auc_mean_panel(axes[1, col], data)
        set_auc_ylim(axes[1, col], [np.asarray(data["llm_auc"]), np.asarray(data["rf_auc"])])
        draw_difference_panel(axes[2, col], np.asarray(data["t95_delta"]), "t95 improvement (rounds earlier)", 20 + col)
        draw_difference_panel(axes[3, col], np.asarray(data["best_delta"]), "Final-best-yield improvement (percentage points)", 40 + col)
    axes[0, 0].set_ylabel("First active", fontsize=fs(LABEL_SIZE))
    axes[1, 0].set_ylabel(r"AUC$_{1:b}$", fontsize=fs(LABEL_SIZE))
    axes[2, 0].set_ylabel("t95", fontsize=fs(LABEL_SIZE))
    axes[3, 0].set_ylabel("Final best", fontsize=fs(LABEL_SIZE))
    method_handles = [Line2D([0], [0], color=LLM_COLOR, lw=LINE_WIDTH, label="RF + time-decayed LLM prior"), Line2D([0], [0], color=RF_COLOR, lw=LINE_WIDTH, label="RF–EI")]
    difference_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=LLM_COLOR, markeredgecolor="white", markersize=7, label="LLM prior better"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=RF_COLOR, markeredgecolor="white", markersize=7, label="RF–EI better"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TIE_COLOR, markeredgecolor="white", markersize=7, label="Tie"),
        Line2D([0], [0], marker="D", color=MEAN_COLOR, linestyle="none", markeredgecolor="white", markersize=6, label="Mean ± 1 SEM"),
    ]
    for col, (_, data) in enumerate(results.items()):
        position = axes[0, col].get_position()
        fig.text((position.x0 + position.x1) / 2, 0.935, str(data["label"]), fontsize=fs(TITLE_SIZE), ha="center", va="center")
    for row, letter in enumerate("abcd"):
        add_row_letter(fig, axes, row, letter)
    for row in (0, 2, 3):
        add_row_legend(fig, axes, row, difference_handles, ncol=4)
    add_row_legend(fig, axes, 1, method_handles, ncol=2)
    return fig


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = collect_data()
    fig = make_figure(results)
    stem = OUTPUT_DIR / "fig_llm_effects_compact"
    fig.savefig(f"{stem}.png", dpi=350, facecolor="white")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {stem}.png")
    print(f"Saved: {stem}.pdf")
    print(f"Saved: {stem}.svg")


if __name__ == "__main__":
    main()



