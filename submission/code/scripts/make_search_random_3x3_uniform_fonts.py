"""Create the nine-panel search-space/RF--EI/random-search figure.

Rows a--c: complete-search-space yield histograms and reference thresholds.
Rows d--f: mean best-so-far trajectories for random search and RF--EI.
Rows g--i: paired per-seed RF--EI improvements (AUC, final best, t95 speed).

The three rows are drawn in one figure so panel letters and typography remain
consistent when the figure is inserted into the manuscript.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SUB = PROJECT_ROOT / "submission"
FIG = SUB / "fig"
SUP = SUB / "results" / "supporting"
BASELINE_ROOT = SUP / "paper_datasets" / "rf_ei"
RANDOM_ROOT = SUP / "paper_datasets" / "random"
SEEDS = list(range(100, 2001, 100))
MAX_ROUND = 40

DATASETS = {
    "edbo_aryl": {
        "label": "Buchwald–Hartwig aryl amination",
        "short": "Buchwald–Hartwig",
        "search": PROJECT_ROOT / "paper_datasets" / "edbo_aryl" / "edbo_aryl_searchspace.csv",
        "train": PROJECT_ROOT / "paper_datasets" / "edbo_aryl" / "edbo_aryl_train.csv",
    },
    "edbo_direct": {
        "label": "Direct arylation",
        "short": "Direct arylation",
        "search": PROJECT_ROOT / "paper_datasets" / "edbo_direct" / "edbo_direct_searchspace.csv",
        "train": PROJECT_ROOT / "paper_datasets" / "edbo_direct" / "edbo_direct_train.csv",
    },
    "edbo_direct_ext": {
        "label": "Direct arylation extended",
        "short": "Direct arylation extended",
        "search": PROJECT_ROOT / "paper_datasets" / "edbo_direct_ext" / "edbo_direct_ext_searchspace.csv",
        "train": PROJECT_ROOT / "paper_datasets" / "edbo_direct_ext" / "edbo_direct_ext_train.csv",
    },
}

LLM = "#D96B3A"
RF = "#2F6DAA"
RANDOM = "#8A8A8A"
INK = "#222222"
GRID = "#D9DDE2"
HIST = "#C9C9C9"
THRESH = "#4D4D4D"
TRAIN = "#2F6DAA"
FONT_SCALE = 1.0


def fs(size: float) -> float:
    """Scale every figure text element from one central setting."""
    return size * FONT_SCALE


def target_column(df: pd.DataFrame) -> str:
    for c in ("Yield", "yield", "YIELD", "objective"):
        if c in df.columns:
            return c
    raise KeyError(f"No yield column in {list(df.columns)}")


def read_yields(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    return pd.to_numeric(df[target_column(df)], errors="coerce").dropna().to_numpy(float)


def load_trajectory(path: Path) -> np.ndarray:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    trajectory = payload["trajectory"]
    values = np.asarray([float(r["best_so_far"]) for r in trajectory], float)
    return np.maximum.accumulate(values[:MAX_ROUND])


def matrices(root: Path, dataset: str) -> np.ndarray:
    return np.vstack([load_trajectory(root / dataset / f"seed_{seed}.pt") for seed in SEEDS])


def first_hit(values: np.ndarray, threshold: float) -> int:
    hit = np.flatnonzero(values >= threshold)
    return int(hit[0] + 1) if hit.size else MAX_ROUND + 1


def ci95(values: np.ndarray) -> np.ndarray:
    return stats.t.ppf(0.975, values.shape[0] - 1) * values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])


def style(ax, grid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=fs(11), length=3)
    if grid:
        ax.grid(axis="y", color=GRID, linewidth=0.75)
        ax.set_axisbelow(True)


def draw_hist(ax, ds, label):
    y = read_yields(DATASETS[ds]["search"])
    train = read_yields(DATASETS[ds]["train"])
    gmax = float(y.max())
    threshold = 0.95 * gmax
    ax.hist(y, bins=40, color=HIST, edgecolor="white", linewidth=0.4)
    ax.axvline(gmax, color="#E76F51", ls="--", lw=1.8, label=f"global max {gmax:.2f}")
    ax.axvline(threshold, color=THRESH, ls=":", lw=1.9, label=f"95% threshold {threshold:.2f}")
    ax.axvline(train.max(), color=TRAIN, ls="-.", lw=1.8, label=f"initial train max {train.max():.2f}")
    n_good = int((y >= threshold).sum())
    ax.set_title(f"{label}\n(≥95%: {n_good}/{len(y)} = {100*n_good/len(y):.2f}%)", fontsize=fs(14), pad=8)
    ax.set_xlabel("Yield (%)", fontsize=fs(13))
    ax.set_ylabel("Count in search space", fontsize=fs(13))
    ax.legend(fontsize=fs(10), loc="upper right", frameon=False)
    style(ax)


def draw_trajectory(ax, ds):
    rf = matrices(BASELINE_ROOT, ds)
    random = matrices(RANDOM_ROOT, ds)
    x = np.arange(1, MAX_ROUND + 1)
    for mat, color, name in ((random, RANDOM, "Random search"), (rf, RF, "RF–EI")):
        mean = mat.mean(axis=0)
        band = ci95(mat)
        ax.plot(x, mean, color=color, lw=2.4, label=name)
        ax.fill_between(x, mean - band, mean + band, color=color, alpha=0.16, lw=0)
    ymax = float(max(rf.max(), random.max()))
    ax.axhline(float(read_yields(DATASETS[ds]["search"]).max()), color=INK, ls="--", lw=0.9, alpha=0.7)
    ax.set_xlim(1, 40)
    ax.set_ylim(0, max(105, ymax * 1.03))
    ax.set_xlabel("Optimization round", fontsize=fs(13))
    ax.set_ylabel("Best yield so far (%)", fontsize=fs(13))
    style(ax)
    if ds == "edbo_aryl":
        ax.legend(fontsize=fs(10), loc="lower right", frameon=False)


def paired_metrics(ds):
    rf = matrices(BASELINE_ROOT, ds)
    random = matrices(RANDOM_ROOT, ds)
    gmax = float(read_yields(DATASETS[ds]["search"]).max())
    threshold = 0.95 * gmax
    rf_auc = rf.mean(axis=1)
    random_auc = random.mean(axis=1)
    rf_best = rf[:, -1]
    random_best = random[:, -1]
    rf_t = np.asarray([first_hit(row, threshold) for row in rf], float)
    random_t = np.asarray([first_hit(row, threshold) for row in random], float)
    return {
        "AUC": rf_auc - random_auc,
        "Final best": rf_best - random_best,
        "95% speed": random_t - rf_t,
    }


def draw_difference(ax, ds):
    diffs = paired_metrics(ds)
    names = list(diffs)
    x = np.arange(3)
    means = np.asarray([diffs[k].mean() for k in names])
    sem = np.asarray([diffs[k].std(ddof=1) / np.sqrt(len(diffs[k])) for k in names])
    colors = [RF, RF, LLM]
    ax.axhline(0, color=INK, lw=0.9)
    ax.errorbar(x, means, yerr=sem, fmt="none", ecolor=INK, elinewidth=1.4, capsize=4, zorder=3)
    ax.scatter(x, means, s=62, color=colors, edgecolor="white", linewidth=0.8, zorder=4)
    ax.set_xticks(x, ["AUC", "Final best", "95% speed"])
    ax.set_xlim(-0.45, 2.45)
    ax.set_xlabel("Metric", fontsize=fs(13))
    ax.set_ylabel("Paired difference\n(positive = better)", fontsize=fs(13))
    style(ax)


def main():
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": fs(11),
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(3, 3, figsize=(16.5, 12.0), constrained_layout=True)
    for col, ds in enumerate(DATASETS):
        draw_hist(axes[0, col], ds, DATASETS[ds]["short"])
        draw_trajectory(axes[1, col], ds)
        draw_difference(axes[2, col], ds)
    for row in range(3):
        for col in range(3):
            axes[row, col].text(-0.15, 1.10, chr(ord("a") + row * 3 + col),
                                transform=axes[row, col].transAxes, fontsize=fs(17),
                                fontweight="bold", va="top", ha="left")
    fig.suptitle("Search-space difficulty and RF–EI improvement over random search",
                 fontsize=fs(17), fontweight="bold", y=1.015)
    FIG.mkdir(parents=True, exist_ok=True)
    stem = FIG / "fig_search_space_rf_random_3x3_uniform_fonts"
    fig.savefig(stem.with_suffix(".png"), dpi=450, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {stem}.png")
    print(f"wrote {stem}.pdf")
    print(f"wrote {stem}.svg")


if __name__ == "__main__":
    main()
