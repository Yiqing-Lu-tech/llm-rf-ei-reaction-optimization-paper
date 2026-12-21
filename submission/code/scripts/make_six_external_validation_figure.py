"""Make the six-task external validation figure used in the manuscript.

Tasks: OER, perovskites, photoswitch, Matbench experimental gap, Matbench MP
gap, and JARVIS 2D gap. The two trajectory CSV files are concatenated and
filtered to the same RF-EI / RF+decayed-LLM comparison.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[3]
SUP = ROOT / "submission" / "results" / "supporting"
FIG = ROOT / "submission" / "fig"

TASKS = ["oer", "perovskites", "photoswitch", "matbench_expt_gap", "matbench_mp_gap", "jarvis_2d_gap"]
LABELS = {
    "oer": "OER\ncatalyst",
    "perovskites": "Perovskites",
    "photoswitch": "Photoswitch",
    "matbench_expt_gap": "Matbench\nExpt Gap",
    "matbench_mp_gap": "Matbench\nMP Gap",
    "jarvis_2d_gap": "JARVIS 2D\nGap",
}
METHODS = [("rf_ei", "RF–EI", "#3B5B7A", "#B9C8D5"), ("rf_llm", "RF + decayed LLM prior", "#D95F43", "#F1B5A6")]


def load_data() -> pd.DataFrame:
    paths = [SUP / "cross_domain" / "cross_domain_trajectories.csv", SUP / "cross_domain_additional" / "cross_domain_trajectories.csv"]
    frames = [pd.read_csv(p) for p in paths if p.exists()]
    if not frames:
        raise FileNotFoundError("No external trajectory CSV files found")
    data = pd.concat(frames, ignore_index=True)
    data = data[data.dataset.isin(TASKS) & data.method.isin([m[0] for m in METHODS])].copy()
    expected = {(task, method): 20 for task in TASKS for method, *_ in METHODS}
    for (task, method), n in expected.items():
        got = data[(data.dataset == task) & (data.method == method)].seed.nunique()
        if got != n:
            raise ValueError(f"{task}/{method}: expected 20 seeds, got {got}")
    return data


def plot_panel(ax, data: pd.DataFrame, column: str, ylabel: str, ylim=(0, 103)) -> None:
    x = np.arange(len(TASKS), dtype=float)
    offsets = {"rf_ei": -0.13, "rf_llm": 0.13}
    rng = np.random.default_rng(20261013)
    for method, label, color, light in METHODS:
        for i, task in enumerate(TASKS):
            vals = data[(data.dataset == task) & (data.method == method) & (data["round"] == (1 if column == "query_percentile" else 10 if column == "auc_percentile_10" else 40))][column.replace("_10", "").replace("_40", "")].to_numpy(float) if column.startswith("query") else data[(data.dataset == task) & (data.method == method) & (data["round"] == (10 if column == "auc_percentile_10" else 40))]["auc_percentile" if column.startswith("auc") else "best_percentile"].to_numpy(float)
            xx = np.full(len(vals), x[i] + offsets[method]) + rng.uniform(-0.055, 0.055, len(vals))
            ax.scatter(xx, vals, s=18, color=light, alpha=.72, edgecolors="white", linewidths=.35, zorder=2)
            mean = float(np.mean(vals)); sem = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
            ax.errorbar(x[i] + offsets[method], mean, yerr=sem, fmt="o", ms=5.7, color=color, mfc=color, mec="white", mew=.6, capsize=3.0, lw=1.1, zorder=4)
    ax.axhline(95, color="#C9CDD4", lw=.8, ls=(0, (2, 2)), zorder=1)
    ax.set_xlim(-.55, len(TASKS) - .45); ax.set_ylim(*ylim); ax.set_xticks(x); ax.set_xticklabels([LABELS[t] for t in TASKS], rotation=18, ha="right", fontsize=8.0)
    ax.set_ylabel(ylabel, fontsize=9); ax.grid(axis="y", color="#E5E7EB", lw=.75); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    data = load_data()
    data.to_csv(FIG / "six_external_validation_trajectories.csv", index=False)
    rows = []
    for task in TASKS:
        for method, *_ in METHODS:
            z = data[(data.dataset == task) & (data.method == method)]
            for metric, round_idx, col in [("first", 1, "query_percentile"), ("auc10", 10, "auc_percentile"), ("auc40", 40, "auc_percentile"), ("final_best", 40, "best_percentile")]:
                v = z[z["round"] == round_idx][col].to_numpy(float)
                rows.append({"dataset": task, "method": method, "metric": metric, "mean": np.mean(v), "sem": np.std(v, ddof=1) / np.sqrt(len(v)), "n": len(v)})
    pd.DataFrame(rows).to_csv(FIG / "six_external_validation_summary.csv", index=False)

    mpl.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.0), constrained_layout=True)
    plot_panel(axes[0, 0], data, "query_percentile", "First-query percentile")
    plot_panel(axes[0, 1], data, "auc_percentile_10", "AUC$_{1:10}$ percentile")
    plot_panel(axes[1, 0], data, "auc_percentile_40", "AUC$_{1:40}$ percentile", ylim=(70, 103))
    plot_panel(axes[1, 1], data, "best_percentile", "Final best percentile", ylim=(70, 103))
    for ax, panel_label in zip(axes.ravel(), "abcd"):
        ax.text(-0.085, 1.025, panel_label, transform=ax.transAxes,
                fontsize=11, fontweight="bold", ha="left", va="bottom")
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=c, markeredgecolor="white", label=lab, markersize=6) for _, lab, c, _ in METHODS]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.985, 1.03), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("External validation: seed-level comparison with and without LLM prior", fontsize=14, y=1.055)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_cross_domain_six_validation.png", dpi=360, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / "fig_cross_domain_six_validation.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(FIG / "fig_cross_domain_six_validation.png")


if __name__ == "__main__":
    main()
