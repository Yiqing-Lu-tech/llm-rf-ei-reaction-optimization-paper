"""Seed-level paired comparison for the six external validation datasets."""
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

TASKS = [
    "oer", "perovskites", "photoswitch",
    "matbench_expt_gap", "matbench_mp_gap", "jarvis_2d_gap",
]
LABELS = {
    "oer": "OER\ncatalyst",
    "perovskites": "Perovskites",
    "photoswitch": "Photoswitch",
    "matbench_expt_gap": "Matbench\nExpt Gap",
    "matbench_mp_gap": "Matbench\nMP Gap",
    "jarvis_2d_gap": "JARVIS 2D\nGap",
}
METHODS = [
    ("rf_ei", "RF–EI", "#5B6F8A", "#B8C5D2"),
    ("rf_llm", "RF + decayed LLM prior", "#D86A4A", "#F1B7A7"),
]
GRID = "#DDE3E9"
FONT_SCALE = 1.0


def fs(size: float) -> float:
    """Scale all figure typography from the original settings."""
    return size * FONT_SCALE


def load_data() -> pd.DataFrame:
    paths = [
        SUP / "cross_domain" / "cross_domain_trajectories.csv",
        SUP / "cross_domain_additional" / "cross_domain_trajectories.csv",
    ]
    data = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    data = data[data.dataset.isin(TASKS)].copy()
    data = data[data.method.isin([method[0] for method in METHODS])].copy()
    for task in TASKS:
        for method, *_ in METHODS:
            subset = data[(data.dataset == task) & (data.method == method)]
            if subset.seed.nunique() != 20:
                raise ValueError(f"{task}/{method}: expected 20 seeds")
            if subset.groupby("seed")["round"].nunique().min() != 40:
                raise ValueError(f"{task}/{method}: expected 40 rounds per seed")
    return data


def metric_values(data: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric == "first":
        out = data[data["round"] == 1].copy()
        out["value"] = out["query_percentile"]
    elif metric == "auc10":
        out = data[data["round"] == 10].copy()
        out["value"] = out["auc_percentile"]
    elif metric == "auc40":
        out = data[data["round"] == 40].copy()
        out["value"] = out["auc_percentile"]
    elif metric == "best":
        out = data[data["round"] == 40].copy()
        out["value"] = out["best_percentile"]
    else:
        raise ValueError(metric)
    return out[["dataset", "method", "seed", "value"]]


def plot_panel(ax, values: pd.DataFrame, title: str, ylabel: str,
               panel_label: str, ylim: tuple[float, float], rng: np.random.Generator) -> list[dict]:
    x = np.arange(len(TASKS), dtype=float)
    offsets = {"rf_ei": -0.14, "rf_llm": 0.14}
    summary = []

    for task_index, task in enumerate(TASKS):
        paired = values[values.dataset == task].pivot(index="seed", columns="method", values="value")
        paired = paired.dropna(subset=["rf_ei", "rf_llm"]).sort_index()
        if len(paired) != 20:
            raise ValueError(f"{task}: paired seed count is {len(paired)}")

        # Light lines connect the same seed under the two methods.
        for _, row in paired.iterrows():
            ax.plot(
                [x[task_index] + offsets["rf_ei"], x[task_index] + offsets["rf_llm"]],
                [row["rf_ei"], row["rf_llm"]],
                color="#9AA2AA", lw=0.65, alpha=0.25, zorder=1,
            )

        for method, label, dark, light in METHODS:
            vals = paired[method].to_numpy(float)
            jitter = rng.uniform(-0.045, 0.045, len(vals))
            xpos = np.full(len(vals), x[task_index] + offsets[method]) + jitter
            ax.scatter(xpos, vals, s=23, facecolors=light, edgecolors="white",
                       linewidths=.45, alpha=.78, zorder=3)
            mean = float(vals.mean())
            sem = float(vals.std(ddof=1) / np.sqrt(len(vals)))
            ax.errorbar(x[task_index] + offsets[method], mean, yerr=sem,
                        fmt="o", ms=6.8, color=dark, mfc=dark, mec="white",
                        mew=.6, capsize=3.0, lw=1.15, zorder=5)
            summary.append({
                "metric": title, "dataset": task, "method": method,
                "n_seeds": len(vals), "mean": mean,
                "sd": float(vals.std(ddof=1)), "sem": sem,
                "paired_delta_mean": float((paired["rf_llm"] - paired["rf_ei"]).mean()),
            })

    ax.axhline(95, color="#AEB7C1", ls=(0, (3, 3)), lw=.8, zorder=0)
    ax.set_title(title, fontsize=fs(11), pad=7)
    ax.text(-0.09, 1.04, panel_label, transform=ax.transAxes,
            fontsize=fs(12), fontweight="bold", va="bottom")
    ax.set_xticks(x, [LABELS[task] for task in TASKS], rotation=20, ha="right", fontsize=fs(8.2))
    ax.set_ylabel(ylabel, fontsize=fs(9.5))
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, lw=.75)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=fs(8.5))
    return summary


def main() -> None:
    data = load_data()
    rng = np.random.default_rng(20261015)
    metrics = [
        ("first", "First-query percentile", "Percentile", (0, 103)),
        ("auc10", "AUC$_{1:10}$ percentile", "Percentile", (0, 103)),
        ("auc40", "AUC$_{1:40}$ percentile", "Percentile", (70, 103)),
        ("best", "Final best percentile", "Percentile", (70, 103)),
    ]

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": fs(9),
        "axes.titlesize": fs(11),
        "axes.labelsize": fs(9.5),
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4), constrained_layout=True)
    summary_rows = []
    for ax, (key, title, ylabel, ylim), label in zip(axes.ravel(), metrics, "abcd"):
        values = metric_values(data, key)
        summary_rows.extend(plot_panel(ax, values, title, ylabel, label, ylim, rng))

    handles = [
        Line2D([0], [0], color="#9AA2AA", lw=1.0, alpha=.7, label="Paired seed"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#B8C5D2",
               markeredgecolor="white", markersize=fs(6), label="RF–EI seed"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#5B6F8A",
               markeredgecolor="white", markersize=fs(6), label="RF–EI mean ± SEM"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#F1B7A7",
               markeredgecolor="white", markersize=fs(6), label="LLM seed"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#D86A4A",
               markeredgecolor="white", markersize=fs(6), label="LLM mean ± SEM"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.025),
               ncol=5, frameon=False, fontsize=fs(8.5), columnspacing=1.2)
    fig.suptitle("External validation: paired seed-level comparison across six datasets",
                 fontsize=fs(14), y=1.065)

    FIG.mkdir(parents=True, exist_ok=True)
    out_png = FIG / "fig_cross_domain_six_seed_paired.png"
    out_pdf = FIG / "fig_cross_domain_six_seed_paired.pdf"
    out_svg = FIG / "fig_cross_domain_six_seed_paired.svg"
    fig.savefig(out_png, dpi=360, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(out_svg, bbox_inches="tight", facecolor="white")
    pd.DataFrame(summary_rows).to_csv(FIG / "six_external_seed_paired_summary.csv", index=False)
    plt.close(fig)
    print(out_png)
    print(out_pdf)
    print(out_svg)


if __name__ == "__main__":
    main()
