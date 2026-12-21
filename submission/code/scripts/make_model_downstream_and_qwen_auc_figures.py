"""Make supplementary model/downstream and Qwen-scale trajectory figures.

All quantities are recomputed from the raw 20-seed Torch trajectories.  Reaction
values are converted to within-dataset objective percentiles using the complete
search space, matching the project's existing AUC convention.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "submission" / "results" / "supporting" / "model_ablation_rank_ri10"
DATA = ROOT / "paper_datasets"
OUT = ROOT / "submission" / "fig"

DATASETS = ["edbo_aryl", "edbo_direct", "edbo_direct_ext"]
DATASET_LABELS = {
    "edbo_aryl": "Buchwald–Hartwig",
    "edbo_direct": "Direct arylation",
    "edbo_direct_ext": "Direct arylation (extended)",
}
DATASET_COLORS = {
    "edbo_aryl": "#E07A5F",
    "edbo_direct": "#2A9D8F",
    "edbo_direct_ext": "#6C5B9B",
}

MODEL_DIRS = {
    "Kimi K2.6": "model-pro-moonshotai-kimi-k2.6__temp0p2__nothink",
    "Intern-S1": "intern-s1",
    "GLM-5.2": "zai-org_GLM-5.2",
    "MiniMax-M2.5": "MiniMaxAI_MiniMax-M2.5",
    "DeepSeek V4 Flash": "model-deepseek-ai-deepseek-v4-flash__temp0p2__nothink",
    "Qwen2.5 32B": "model-qwen-qwen2.5-32b-instruct__temp0p2__nothink__bs8",
}
QWEN_DIRS = {
    "7B": "model-qwen-qwen2.5-7b-instruct__temp0p2__nothink__bs8",
    "14B": "model-qwen-qwen2.5-14b-instruct__temp0p2__nothink__bs8",
    "32B": "model-qwen-qwen2.5-32b-instruct__temp0p2__nothink__bs8",
    "72B": "model-qwen-qwen2.5-72b-instruct__temp0p2__nothink__bs8",
}


def percentile_map(dataset: str) -> tuple[np.ndarray, np.ndarray]:
    path = DATA / dataset / f"{dataset}_searchspace.csv"
    values = pd.read_csv(path)["yield"].to_numpy(float)
    ordered = np.sort(values)
    return values, ordered


def to_percentile(ordered: np.ndarray, value: float) -> float:
    # Same interpolation convention as make_eight_dataset_auc_figure.py:
    # candidate-pool values are the reference scale and unseen values are
    # placed immediately above all pool values <= value.
    pct = 100.0 * np.searchsorted(ordered, float(value), side="right") / max(len(ordered) - 1, 1)
    return float(np.clip(pct, 0.0, 100.0))


def seed_paths(model_dir: Path, dataset: str) -> list[Path]:
    return sorted(
        (model_dir / dataset).glob("seed_*.pt"),
        key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)),
    )


def load_trajectory(model_dir: Path, dataset: str) -> list[dict]:
    _, ordered = percentile_map(dataset)
    rows: list[dict] = []
    paths = seed_paths(model_dir, dataset)
    if len(paths) != 20:
        raise RuntimeError(f"{model_dir.name}/{dataset}: expected 20 seeds, found {len(paths)}")
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        trajectory = payload["trajectory"][:40]
        if len(trajectory) != 40:
            raise RuntimeError(f"{path}: expected 40 rounds, found {len(trajectory)}")
        observed = np.asarray([float(x["observed_yield"]) for x in trajectory], dtype=float)
        best_raw = np.maximum.accumulate(observed)
        best_pct = np.asarray([to_percentile(ordered, x) for x in best_raw], dtype=float)
        query_pct = to_percentile(ordered, observed[0])
        auc = np.cumsum(best_pct) / np.arange(1, len(best_pct) + 1)
        for round_idx in range(40):
            rows.append(
                {
                    "model": payload.get("model", model_dir.name),
                    "dataset": dataset,
                    "seed": int(payload["seed"]),
                    "round": round_idx + 1,
                    "query_percentile": query_pct,
                    "best_percentile": best_pct[round_idx],
                    "auc_percentile": auc[round_idx],
                }
            )
    return rows


def sem(series: pd.Series) -> float:
    return float(series.std(ddof=1) / np.sqrt(series.notna().sum()))


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#D7DEE8", linewidth=0.75, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.5)


def make_model_figure(data: pd.DataFrame) -> None:
    metrics = [
        ("first_query", "First-query percentile", 1),
        ("auc10", r"AUC$_{1:10}$ percentile", 10),
        ("auc40", r"AUC$_{1:40}$ percentile", 40),
        ("final_best", "Final best percentile", 40),
    ]
    summary_rows: list[dict] = []
    for model in MODEL_DIRS:
        for dataset in DATASETS:
            z = data[(data["model_label"] == model) & (data["dataset"] == dataset)]
            by_seed = z.groupby("seed", as_index=False).agg(
                first_query=("query_percentile", "first"),
                auc10=("auc_percentile", lambda x: x.iloc[9]),
                auc40=("auc_percentile", lambda x: x.iloc[39]),
                final_best=("best_percentile", "last"),
            )
            for metric, _, _ in metrics:
                vals = by_seed[metric].to_numpy(float)
                summary_rows.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "metric": metric,
                        "n": len(vals),
                        "mean": float(np.mean(vals)),
                        "sem": float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
                    }
                )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "model_downstream_by_dataset_summary.csv", index=False)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titleweight": "semibold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0), sharey=True, constrained_layout=True)
    x = np.arange(len(MODEL_DIRS), dtype=float)
    for ax, (metric, title, _) in zip(axes.ravel(), metrics):
        for dataset in DATASETS:
            q = summary[(summary["metric"] == metric) & (summary["dataset"] == dataset)]
            q = q.set_index("model").loc[list(MODEL_DIRS)].reset_index()
            y = q["mean"].to_numpy(float)
            e = q["sem"].to_numpy(float)
            color = DATASET_COLORS[dataset]
            ax.plot(x, y, color=color, marker="o", markersize=5.2, linewidth=2.0, label=DATASET_LABELS[dataset])
            ax.fill_between(x, y - e, y + e, color=color, alpha=0.14, linewidth=0)
            ax.errorbar(x, y, yerr=e, color=color, fmt="none", capsize=2.5, linewidth=0.85, alpha=0.9)
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_ylim(0, 103)
        ax.set_xticks(x)
        ax.set_xticklabels(list(MODEL_DIRS), rotation=28, ha="right")
        style_axes(ax)
        ax.set_xlabel("LLM used for prior generation", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Within-dataset percentile", fontsize=9.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Downstream optimization performance across reaction datasets", fontsize=14, y=1.045)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"fig_model_downstream_by_dataset_2x2.{ext}", dpi=420, bbox_inches="tight")
    plt.close(fig)


def make_qwen_figures(data: pd.DataFrame) -> None:
    trajectory_rows: list[dict] = []
    for scale in QWEN_DIRS:
        z = data[data["model_label"] == f"Qwen2.5 {scale}"]
        if z.empty:
            raise RuntimeError(f"No loaded trajectory for Qwen2.5 {scale}")
        for dataset in DATASETS:
            for round_idx in range(1, 41):
                v = z[(z["dataset"] == dataset) & (z["round"] == round_idx)]["auc_percentile"]
                trajectory_rows.append(
                    {
                        "scale": scale,
                        "dataset": dataset,
                        "round": round_idx,
                        "n": int(v.notna().sum()),
                        "mean": float(v.mean()),
                        "sem": sem(v),
                    }
                )
    traj = pd.DataFrame(trajectory_rows)
    traj.to_csv(OUT / "qwen_scale_auc_trajectories_by_dataset.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    for scale in QWEN_DIRS:
        fig, ax = plt.subplots(figsize=(6.6, 4.4), constrained_layout=True)
        for dataset in DATASETS:
            q = traj[(traj["scale"] == scale) & (traj["dataset"] == dataset)].sort_values("round")
            r = q["round"].to_numpy(int)
            y = q["mean"].to_numpy(float)
            e = q["sem"].to_numpy(float)
            color = DATASET_COLORS[dataset]
            ax.plot(r, y, color=color, linewidth=2.2, label=DATASET_LABELS[dataset])
            ax.fill_between(r, y - e, y + e, color=color, alpha=0.15, linewidth=0)
        ax.set_title(f"Qwen2.5 {scale}: cumulative AUC across optimization rounds", fontsize=12, pad=10)
        ax.set_xlabel("Optimization round")
        ax.set_ylabel(r"Cumulative AUC$_{1:t}$ percentile")
        ax.set_xlim(1, 40)
        ax.set_ylim(0, 103)
        ax.set_xticks([1, 5, 10, 20, 30, 40])
        style_axes(ax)
        ax.legend(frameon=False, loc="lower right", fontsize=8.5)
        stem = f"fig_qwen_{scale.lower()}_auc_trajectory_by_dataset"
        for ext in ("png", "pdf", "svg"):
            fig.savefig(OUT / f"{stem}.{ext}", dpi=420, bbox_inches="tight")
        plt.close(fig)

    # Convenient 2×2 overview in addition to the four standalone figures.
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.8), sharex=True, sharey=True, constrained_layout=True)
    for ax, scale in zip(axes.ravel(), QWEN_DIRS):
        for dataset in DATASETS:
            q = traj[(traj["scale"] == scale) & (traj["dataset"] == dataset)].sort_values("round")
            r = q["round"].to_numpy(int); y = q["mean"].to_numpy(float); e = q["sem"].to_numpy(float)
            color = DATASET_COLORS[dataset]
            ax.plot(r, y, color=color, linewidth=1.9, label=DATASET_LABELS[dataset])
            ax.fill_between(r, y - e, y + e, color=color, alpha=0.14, linewidth=0)
        ax.set_title(f"Qwen2.5 {scale}", fontsize=11, pad=7)
        ax.set_ylim(0, 103); ax.set_xlim(1, 40); ax.set_xticks([1, 10, 20, 30, 40]); style_axes(ax)
    for ax in axes[1, :]: ax.set_xlabel("Optimization round")
    for ax in axes[:, 0]: ax.set_ylabel(r"Cumulative AUC$_{1:t}$ percentile")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Qwen2.5 scale comparison: dataset-specific cumulative AUC", fontsize=14, y=1.045)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"fig_qwen_scale_auc_trajectories_2x2.{ext}", dpi=420, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    for label, dirname in MODEL_DIRS.items():
        model_dir = RAW / dirname
        for dataset in DATASETS:
            rows = load_trajectory(model_dir, dataset)
            for row in rows:
                row["model_label"] = label
            all_rows.extend(rows)
    for scale, dirname in QWEN_DIRS.items():
        model_dir = RAW / dirname
        for dataset in DATASETS:
            rows = load_trajectory(model_dir, dataset)
            for row in rows:
                row["model_label"] = f"Qwen2.5 {scale}"
            all_rows.extend(rows)
    data = pd.DataFrame(all_rows)
    data.to_csv(OUT / "model_downstream_and_qwen_raw_metrics.csv", index=False)
    make_model_figure(data)
    make_qwen_figures(data)
    print(f"Wrote figures and tables to {OUT}")
    print(data.groupby(["model_label", "dataset"])["seed"].nunique().unstack().to_string())


if __name__ == "__main__":
    main()
