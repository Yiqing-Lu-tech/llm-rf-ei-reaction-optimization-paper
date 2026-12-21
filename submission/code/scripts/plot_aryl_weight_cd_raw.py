#!/usr/bin/env python
"""Plot raw final-best and AUC1:10 values for Buchwald–Hartwig weight sensitivity."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SUB = ROOT / "submission"
CODE = SUB / "code"
sys.path.insert(0, str(CODE))
from src.utils import load_pt  # noqa: E402

DS = "edbo_aryl"
WEIGHTS = np.arange(0.1, 1.0, 0.1)
SEEDS = list(range(100, 2001, 100))
ABL = SUB / "results" / "supporting" / "weight_ablation_rank_ri10"
OUT = SUB / "fig"
RF, LLM, GRID = "#5B6F8A", "#D86A4A", "#E2E6EB"


def trajectory(path: Path):
    return load_pt(path)["trajectory"]


def final_best(path: Path) -> float:
    return float(trajectory(path)[-1]["best_so_far"])


def auc10(path: Path) -> float:
    values = np.asarray([row["best_so_far"] for row in trajectory(path)], dtype=float)
    return float(np.maximum.accumulate(values)[:10].mean())


def main() -> None:
    rows = []
    for weight in WEIGHTS:
        tag = f"w0p{int(round(weight * 10))}"
        for schedule in ("fixed", "exponential_tau8"):
            root = ABL / f"{schedule}_{tag}" / DS
            best_values = np.asarray([final_best(root / f"seed_{seed}.pt") for seed in SEEDS])
            auc_values = np.asarray([auc10(root / f"seed_{seed}.pt") for seed in SEEDS])
            for metric, values in (("final_best", best_values), ("auc1_10", auc_values)):
                rows.append({
                    "dataset": DS,
                    "schedule": schedule,
                    "weight": round(float(weight), 2),
                    "metric": metric,
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)),
                    "sem": float(values.std(ddof=1) / np.sqrt(len(values))),
                    "n": len(values),
                })
    summary = pd.DataFrame(rows)
    summary.to_csv(SUB / "results" / "supporting" / "aryl_weight_raw_best_auc10.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.labelsize": 13, "pdf.fonttype": 42,
                         "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9), sharex=True,
                             constrained_layout=True)
    for ax, metric, ylabel in zip(axes, ("final_best", "auc1_10"),
                                  ("Final best", "AUC$_{1:10}$")):
        for schedule, label, color in (("fixed", "Fixed prior weight", RF),
                                       ("exponential_tau8", "Exponential decay", LLM)):
            part = summary[(summary.metric == metric) & (summary.schedule == schedule)].sort_values("weight")
            x = part.weight.to_numpy()
            y = part["mean"].to_numpy()
            e = part["sem"].to_numpy()
            ax.fill_between(x, y - e, y + e, color=color, alpha=.14, linewidth=0)
            ax.plot(x, y, color=color, lw=2.4, marker="o", ms=5.5, label=label)
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Initial LLM prior weight $w_0$")
        ax.set_xticks(WEIGHTS)
        ax.set_xlim(.05, .95)
    axes[0].legend(frameon=False, loc="best")
    for label, ax in zip(("c", "d"), axes):
        ax.text(-.11, 1.06, label, transform=ax.transAxes,
                fontsize=16, fontweight="bold", va="top")
    fig.suptitle("Buchwald–Hartwig weight sensitivity", fontsize=17, y=1.04)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"fig_aryl_weight_cd_raw.{ext}", dpi=360,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT / "fig_aryl_weight_cd_raw.png")


if __name__ == "__main__":
    main()
