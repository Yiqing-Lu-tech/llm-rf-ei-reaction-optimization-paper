from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG = Path(__file__).resolve().parents[2] / 'fig'
NEW_IMAGE = FIG / 'figS_nine_dataset_auc_trajectories.png'
EXTERNAL_TASKS = [
    "oer",
    "perovskites",
    "photoswitch",
    "matbench_expt_gap",
    "matbench_mp_gap",
    "jarvis_2d_gap",
]
MAIN_TASKS = ["edbo_aryl", "edbo_direct", "edbo_direct_ext"]
TASK_LABELS = {
    "edbo_aryl": "Buchwald–Hartwig",
    "edbo_direct": "Direct arylation",
    "edbo_direct_ext": "Direct arylation (extended)",
    "oer": "OER catalyst",
    "perovskites": "Perovskites",
    "photoswitch": "Photoswitch",
    "matbench_expt_gap": "Matbench experimental gap",
    "matbench_mp_gap": "Matbench MP gap",
    "jarvis_2d_gap": "JARVIS 2D gap",
}
ALL_TASKS = MAIN_TASKS + EXTERNAL_TASKS
METHODS = [("rf_ei", "RF–EI", "#3B5B7A", "#B9C8D5"), ("rf_llm", "RF + decayed LLM prior", "#D95F43", "#F1B5A6")]


def make_trajectory_figure(data: pd.DataFrame) -> None:
    raw_path = FIG / "nine_dataset_auc_trajectories.csv"
    data.to_csv(raw_path, index=False)
    checkpoints = []
    for task in ALL_TASKS:
        for method, *_ in METHODS:
            subset = data[(data["dataset"] == task) & (data["method"] == method)]
            for round_idx in [1, 5, 10, 20, 40]:
                vals = subset[subset["round"] == round_idx]["auc_percentile"].to_numpy(float)
                checkpoints.append({"dataset": task, "method": method, "round": round_idx, "mean": float(vals.mean()), "sem": float(vals.std(ddof=1) / np.sqrt(len(vals))), "n": len(vals)})
    pd.DataFrame(checkpoints).to_csv(FIG / "nine_dataset_auc_checkpoints.csv", index=False)

    mpl.rcParams.update({"font.family": "Arial", "font.size": 8.5, "axes.titlesize": 10, "axes.labelsize": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(3, 3, figsize=(15.6, 7.95), sharex=True, sharey=True, constrained_layout=True)
    x = np.arange(1, 41)
    for ax, task in zip(axes.ravel(), ALL_TASKS):
        for method, label, color, light in METHODS:
            subset = data[(data["dataset"] == task) & (data["method"] == method)]
            grouped = subset.groupby("round")["auc_percentile"]
            mean = grouped.mean().reindex(x).to_numpy(float)
            sem = grouped.sem().reindex(x).to_numpy(float)
            ax.plot(x, mean, color=color, lw=1.7, label=label)
            ax.fill_between(x, mean - sem, mean + sem, color=light, alpha=0.35, linewidth=0)
        ax.set_title(TASK_LABELS[task], pad=5)
        ax.set_xlim(1, 40)
        ax.set_ylim(35, 101)
        ax.set_xticks([1, 10, 20, 30, 40])
        ax.grid(axis="y", color="#E5E7EB", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7.5)
    for ax in axes[-1, :]:
        ax.set_xlabel("Active-query round")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative AUC percentile")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.025), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Nine-dataset AUC trajectories under RF–EI and decayed LLM prior", fontsize=14, y=1.075)
    fig.savefig(NEW_IMAGE, dpi=360, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / "figS_nine_dataset_auc_trajectories.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

if __name__ == '__main__':
    make_trajectory_figure(pd.read_csv(FIG / 'nine_dataset_auc_trajectories.csv'))
