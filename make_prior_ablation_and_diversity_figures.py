"""Make two supplementary figures from saved, paired offline trajectories.

Figure 1: RF–EI (no prior), fixed LLM prior, and exponentially decayed LLM
prior (matched w0=0.4, tau=8) cumulative best-yield AUC.
Figure 2: cumulative number of unique component levels encountered by RF–EI
and the decayed-prior method. Full condition combinations are not plotted
because candidates are sampled without replacement, so that count is nearly
identical to the round number and is not a useful diversity measure.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent
SUP = ROOT / "submission" / "results" / "supporting"
FIG = ROOT / "submission" / "fig" / "supplement"
OUT = ROOT / "output" / "new_figures"

DATASETS = ["edbo_aryl", "edbo_direct", "edbo_direct_ext"]
LABELS = {
    "edbo_aryl": "Buchwald–Hartwig",
    "edbo_direct": "Direct arylation",
    "edbo_direct_ext": "Direct arylation (extended)",
}
RAW_FILES = {
    "edbo_aryl": ROOT / "paper_datasets" / "_raw" / "aryl_amination.csv",
    "edbo_direct": ROOT / "paper_datasets" / "_raw" / "direct_arylation.csv",
    "edbo_direct_ext": ROOT / "paper_datasets" / "_raw" / "direct_arylation_extended.csv",
}
METHODS = {
    "No prior (RF–EI)": SUP / "paper_datasets" / "rf_ei",
    "Fixed LLM prior (w₀=0.4)": SUP / "weight_ablation_rank_ri10" / "fixed_w0p4",
    "Decayed LLM prior (w₀=0.4, τ=8)": SUP / "weight_ablation_rank_ri10" / "exponential_tau8_w0p4",
}
RF_DECAY = {
    "RF–EI": SUP / "paper_datasets" / "rf_ei",
    "Decayed LLM prior": SUP / "weight_ablation_rank_ri10" / "exponential_tau8_w0p4",
}
COLORS = {
    "No prior (RF–EI)": "#5B6F8A",
    "Fixed LLM prior (w₀=0.4)": "#8B78B5",
    "Decayed LLM prior (w₀=0.4, τ=8)": "#D86A4A",
    "RF–EI": "#5B6F8A",
    "Decayed LLM prior": "#D86A4A",
}
LIGHT = {
    "No prior (RF–EI)": "#B7C3D0",
    "Fixed LLM prior (w₀=0.4)": "#C9B9DC",
    "Decayed LLM prior (w₀=0.4, τ=8)": "#F1AD98",
    "RF–EI": "#B7C3D0",
    "Decayed LLM prior": "#F1AD98",
}


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 13,
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.edgecolor": "#22262E",
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def clean(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E2E6EB", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, stem: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for folder in (FIG, OUT):
        fig.savefig(folder / f"{stem}.png", dpi=360, bbox_inches="tight", facecolor="white")
        fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def seed_number(path: Path) -> int:
    m = re.search(r"seed_(\d+)", path.stem)
    if not m:
        raise ValueError(f"Cannot parse seed from {path}")
    return int(m.group(1))


def load_method_trajectories(base: Path, dataset: str) -> pd.DataFrame:
    folder = base / dataset
    paths = sorted(folder.glob("seed_*.pt"), key=seed_number)
    if len(paths) != 20:
        raise RuntimeError(f"{folder}: expected 20 seeds, found {len(paths)}")
    rows: list[dict] = []
    for path in paths:
        obj = torch.load(path, map_location="cpu", weights_only=False)
        for item in obj["trajectory"]:
            rows.append(
                {
                    "dataset": dataset,
                    "seed": int(obj["seed"]),
                    "round": int(item["step"]),
                    "best_yield": float(item["best_so_far"]),
                    "condition": item.get("condition", {}),
                }
            )
    frame = pd.DataFrame(rows).sort_values(["seed", "round"]).reset_index(drop=True)
    if frame["round"].nunique() != 40:
        raise RuntimeError(f"{folder}: expected 40 rounds")
    frame["auc_1_t"] = frame.groupby("seed")["best_yield"].transform(
        lambda s: s.expanding().mean()
    )
    return frame


def aggregate_curve(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    q = frame.groupby("round")[value].agg(["mean", "std", "count"]).reset_index()
    q["sem"] = q["std"] / np.sqrt(q["count"])
    return q


def plot_auc_ablation() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True, constrained_layout=True)
    rows: list[dict] = []
    for ax, dataset in zip(axes, DATASETS):
        for method, base in METHODS.items():
            df = load_method_trajectories(base, dataset)
            q = aggregate_curve(df, "auc_1_t")
            ax.fill_between(
                q["round"], q["mean"] - q["sem"], q["mean"] + q["sem"],
                color=LIGHT[method], alpha=0.22, linewidth=0,
            )
            ax.plot(q["round"], q["mean"], color=COLORS[method], linewidth=2.35, label=method)
            for _, r in q.iterrows():
                rows.append({"dataset": dataset, "method": method, **r.to_dict()})
        ax.set_title(LABELS[dataset])
        ax.set_xlim(1, 40)
        ax.set_xticks([1, 5, 10, 20, 30, 40])
        ax.set_xlabel("Optimization round")
        clean(ax)
    axes[0].set_ylabel("Cumulative best-yield AUC (1:t)")
    axes[-1].legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle(
        "Ablation of fixed and time-decayed LLM priors",
        fontsize=16,
        y=1.03,
    )
    save(fig, "figS10_prior_mechanism_ablation_auc")
    pd.DataFrame(rows).to_csv(OUT / "figS10_prior_mechanism_ablation_auc.csv", index=False)


def condition_fields(dataset: str, base: Path) -> list[str]:
    sample = load_method_trajectories(base, dataset)
    first = sample.iloc[0]["condition"]
    fields = [k for k in first if "smiles" in k.lower()]
    if not fields:
        raise RuntimeError(f"No component fields found for {dataset}: {first}")
    return fields


def cumulative_component_counts(frame: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    for seed, seed_df in frame.groupby("seed", sort=True):
        seen = {field: set() for field in fields}
        for _, item in seed_df.sort_values("round").iterrows():
            condition = item["condition"]
            for field in fields:
                value = condition.get(field)
                if value is not None:
                    seen[field].add(str(value))
            rows.append(
                {
                    "seed": int(seed),
                    "round": int(item["round"]),
                    "unique_component_levels": sum(len(values) for values in seen.values()),
                }
            )
    return pd.DataFrame(rows)


def plot_exploration_diversity() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True, constrained_layout=True)
    rows: list[dict] = []
    detail_rows: list[dict] = []
    for ax, dataset in zip(axes, DATASETS):
        fields = condition_fields(dataset, RF_DECAY["RF–EI"])
        raw = pd.read_csv(RAW_FILES[dataset])
        total_levels = int(sum(raw[field].nunique(dropna=True) for field in fields))
        field_label = ", ".join(field.replace("_SMILES", "").replace("_", " ") for field in fields)
        for method, base in RF_DECAY.items():
            df = load_method_trajectories(base, dataset)
            counts = cumulative_component_counts(df, fields)
            q = aggregate_curve(counts, "unique_component_levels")
            ax.fill_between(
                q["round"], q["mean"] - q["sem"], q["mean"] + q["sem"],
                color=LIGHT[method], alpha=0.22, linewidth=0,
            )
            ax.plot(q["round"], q["mean"], color=COLORS[method], linewidth=2.35, label=method)
            for _, r in q.iterrows():
                rows.append({"dataset": dataset, "method": method, **r.to_dict()})
            counts["dataset"] = dataset
            counts["method"] = method
            detail_rows.extend(counts.to_dict("records"))
        ax.axhline(total_levels, color="#9AA4AF", linestyle="--", linewidth=0.9)
        ax.text(
            0.02, 0.96, f"Fields: {field_label}\nTotal available levels: {total_levels}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.3, color="#59636F",
        )
        ax.set_title(LABELS[dataset])
        ax.set_xlim(1, 40)
        ax.set_xticks([1, 5, 10, 20, 30, 40])
        ax.set_xlabel("Optimization round")
        clean(ax)
    axes[0].set_ylabel("Cumulative unique component levels")
    axes[-1].legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle(
        "Exploration diversity during active querying",
        fontsize=16,
        y=1.03,
    )
    save(fig, "figS11_exploration_diversity_components")
    pd.DataFrame(rows).to_csv(OUT / "figS11_exploration_diversity_components.csv", index=False)
    pd.DataFrame(detail_rows).to_csv(OUT / "figS11_exploration_diversity_components_by_seed.csv", index=False)


def main() -> None:
    setup_style()
    plot_auc_ablation()
    plot_exploration_diversity()
    print("Generated:")
    print(FIG / "figS10_prior_mechanism_ablation_auc.png")
    print(FIG / "figS11_exploration_diversity_components.png")


if __name__ == "__main__":
    main()
