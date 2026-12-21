"""Build coded figures and tables for the supplementary information.

The script only reads saved offline-replay outputs.  It does not rerun the LLM
or any optimizer.  All panels therefore reproduce the exact saved seeds used
in the manuscript analyses.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[3]
SUB = ROOT / "submission"
SUP = SUB / "results" / "supporting"
FIG = SUB / "fig" / "supplement"
TAB = SUP / "supplement_tables"

RF = "#304A6E"
RF_LIGHT = "#A9B7C9"
GP = "#7B5EA7"
GP_LIGHT = "#C9B9DC"
LLM = "#D4553F"
LLM_LIGHT = "#F1AD98"
FIXED = "#5B6F8A"
DECAY = "#D86A4A"
GRID = "#E2E6EB"
INK = "#22262E"

REACTIONS = ["edbo_aryl", "edbo_direct", "edbo_direct_ext"]
REACTION_LABELS = {
    "edbo_aryl": "Buchwald–Hartwig aryl amination",
    "edbo_direct": "Direct arylation",
    "edbo_direct_ext": "Direct arylation extended",
}
EXTERNAL = ["ocm", "perovskites", "jdft2d", "oer", "photoswitch"]
EXTERNAL_LABELS = {
    "ocm": "OCM catalyst",
    "perovskites": "Perovskite stability",
    "jdft2d": "2D exfoliation",
    "oer": "OER catalyst",
    "photoswitch": "Photoswitch",
}


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 13.5,
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def clean(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, stem: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{stem}.png", dpi=360, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_saved_trajectory(method_dir: str, dataset: str) -> pd.DataFrame:
    base = SUP / "paper_datasets" / method_dir / dataset
    rows: list[dict] = []
    for path in sorted(base.glob("seed_*.pt"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1))):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        seed = int(obj["seed"])
        for item in obj["trajectory"]:
            rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "round": int(item["step"]),
                    "query_yield": float(item["observed_yield"]),
                    "best_yield": float(item["best_so_far"]),
                }
            )
    frame = pd.DataFrame(rows).sort_values(["seed", "round"])
    if frame.empty:
        raise RuntimeError(f"No trajectories in {base}")
    frame["auc_1_t"] = frame.groupby("seed")["best_yield"].transform(
        lambda x: x.expanding().mean()
    )
    return frame


def figure_rf_vs_gp() -> pd.DataFrame:
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9), constrained_layout=True)
    summary: list[dict] = []
    for ax, dataset in zip(axes, REACTIONS):
        methods = [
            ("rf_ei", "RF–EI", RF, RF_LIGHT),
            ("gp_edbo", "GP–EI", GP, GP_LIGHT),
        ]
        for method_dir, label, color, light in methods:
            df = load_saved_trajectory(method_dir, dataset)
            for _, seed_df in df.groupby("seed"):
                ax.plot(
                    seed_df["round"],
                    seed_df["auc_1_t"],
                    color=light,
                    alpha=0.22,
                    linewidth=0.75,
                    zorder=1,
                )
            q = df.groupby("round")["auc_1_t"].agg(["mean", "std", "count"]).reset_index()
            sem = q["std"] / np.sqrt(q["count"])
            ax.fill_between(q["round"], q["mean"] - sem, q["mean"] + sem,
                            color=color, alpha=0.17, linewidth=0, zorder=2)
            ax.plot(q["round"], q["mean"], color=color, linewidth=2.3,
                    label=label, zorder=3)
            for checkpoint in [1, 5, 10, 20, 40]:
                vals = df.loc[df["round"] == checkpoint, "auc_1_t"].to_numpy(float)
                summary.append(
                    {
                        "dataset": dataset,
                        "method": label,
                        "metric": f"AUC_1:{checkpoint}",
                        "n_seeds": len(vals),
                        "mean": vals.mean(),
                        "sd": vals.std(ddof=1),
                        "sem": vals.std(ddof=1) / math.sqrt(len(vals)),
                    }
                )
        ax.set_title(REACTION_LABELS[dataset])
        ax.set_xlim(1, 40)
        ax.set_xticks([1, 5, 10, 20, 30, 40])
        ax.set_xlabel("Optimization round")
        ax.set_ylabel("Cumulative best-yield AUC (1:t)" if dataset == REACTIONS[0] else "")
        clean(ax)
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Per-round comparison of RF–EI and GP–EI", fontsize=16, y=1.03)
    save(fig, "figS_rf_vs_gp_trajectories")
    out = pd.DataFrame(summary)
    TAB.mkdir(parents=True, exist_ok=True)
    out.to_csv(TAB / "tableS_rf_vs_gp_checkpoints.csv", index=False)
    return out


def figure_external_trajectories() -> pd.DataFrame:
    path = SUP / "cross_domain" / "cross_domain_trajectories.csv"
    df = pd.read_csv(path)
    df = df[df["dataset"].isin(EXTERNAL) & df["method"].isin(["rf_ei", "rf_llm"])].copy()
    fig, axes = plt.subplots(2, 3, figsize=(16.2, 8.8), constrained_layout=True)
    axes = axes.ravel()
    summary: list[dict] = []
    for ax, dataset in zip(axes, EXTERNAL):
        for method, label, color, light in [
            ("rf_ei", "RF–EI", RF, RF_LIGHT),
            ("rf_llm", "RF + decayed LLM prior", LLM, LLM_LIGHT),
        ]:
            z = df[(df["dataset"] == dataset) & (df["method"] == method)]
            if z["seed"].nunique() != 20:
                raise RuntimeError(f"{dataset}/{method}: expected 20 seeds")
            for _, seed_df in z.groupby("seed"):
                ax.scatter(seed_df["round"], seed_df["auc_percentile"],
                           s=6.5, color=light, alpha=0.23, linewidths=0, zorder=1)
            q = z.groupby("round")["auc_percentile"].agg(["mean", "std", "count"]).reset_index()
            sem = q["std"] / np.sqrt(q["count"])
            ax.fill_between(q["round"], q["mean"] - sem, q["mean"] + sem,
                            color=color, alpha=0.15, linewidth=0, zorder=2)
            ax.plot(q["round"], q["mean"], color=color, linewidth=2.2,
                    label=label, zorder=3)
            for checkpoint in [1, 5, 10, 20, 40]:
                vals = z.loc[z["round"] == checkpoint, "auc_percentile"].to_numpy(float)
                summary.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "metric": f"AUC_1:{checkpoint}",
                        "n_seeds": len(vals),
                        "mean": vals.mean(),
                        "sd": vals.std(ddof=1),
                        "sem": vals.std(ddof=1) / math.sqrt(len(vals)),
                    }
                )
        ax.set_title(EXTERNAL_LABELS[dataset])
        ax.set_xlim(1, 40)
        ax.set_ylim(20, 101)
        ax.set_xticks([1, 5, 10, 20, 30, 40])
        ax.set_xlabel("Optimization round")
        ax.set_ylabel("AUC$_{1:t}$ percentile")
        clean(ax)
    axes[-1].axis("off")
    handles = [
        Line2D([0], [0], color=RF, lw=2.3, label="RF–EI mean"),
        Line2D([0], [0], color=LLM, lw=2.3, label="RF + decayed LLM mean"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=RF_LIGHT,
               markeredgecolor="none", alpha=0.55, label="Individual seed values"),
    ]
    axes[-1].legend(handles=handles, frameon=False, loc="center", fontsize=12)
    axes[-1].text(0.5, 0.28, "Lines: 20-seed mean\nBands: ±1 SEM\nDots: every seed and round",
                  ha="center", va="center", transform=axes[-1].transAxes, fontsize=11, color="#5D6470")
    fig.suptitle("External validation trajectories across five supplementary datasets",
                 fontsize=16, y=1.02)
    save(fig, "figS_external_seed_trajectories")
    out = pd.DataFrame(summary)
    TAB.mkdir(parents=True, exist_ok=True)
    out.to_csv(TAB / "tableS_external_trajectory_checkpoints.csv", index=False)
    return out


def figure_weight_sweep() -> pd.DataFrame:
    d = pd.read_csv(SUP / "summary_metrics_weight_ablation_rank_ri10.csv")
    base = pd.read_csv(SUP / "summary_metrics_paper_datasets.csv")
    base = base[(base["method"] == "RF+EI (ri10)") & base["dataset"].isin(REACTIONS)]
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 8.3), sharex="col", constrained_layout=True)
    selected_rows: list[dict] = []
    for col, dataset in enumerate(REACTIONS):
        b_auc = float(base[(base["dataset"] == dataset) & (base["metric"] == "auc_best_so_far")]["mean"].iloc[0])
        b_t95 = float(base[(base["dataset"] == dataset) & (base["metric"] == "t95")]["mean"].iloc[0])
        for row, (metric, ylabel) in enumerate(
            [("auc_best_so_far", "ΔAUC$_{1:40}$"), ("t95", "Δt$_{95}$ (rounds earlier)")]
        ):
            ax = axes[row, col]
            for schedule, label, color in [
                ("fixed", "Fixed prior weight", FIXED),
                ("exponential_tau8", "Exponential decay", DECAY),
            ]:
                q = d[(d["dataset"] == dataset) & (d["schedule"] == schedule) & (d["metric"] == metric)].copy()
                q["w0"] = q["config"].str.extract(r"w0=([0-9.]+)", expand=False).astype(float)
                q = q[q["w0"].between(0.1, 0.9)].sort_values("w0")
                q["delta"] = q["mean"] - b_auc if metric == "auc_best_so_far" else b_t95 - q["mean"]
                q["sem"] = q["std"] / np.sqrt(q["n_seeds"].astype(float))
                ax.fill_between(q["w0"], q["delta"] - q["sem"], q["delta"] + q["sem"],
                                color=color, alpha=0.14, linewidth=0)
                ax.plot(q["w0"], q["delta"], color=color, linewidth=2.2,
                        marker="o", markersize=4.5, label=label)
                for _, r in q[q["w0"].isin([0.2, 0.4, 0.8])].iterrows():
                    selected_rows.append(
                        {
                            "dataset": dataset,
                            "schedule": schedule,
                            "w0": r["w0"],
                            "metric": metric,
                            "mean": r["mean"],
                            "sd": r["std"],
                            "delta_vs_rf_ei": r["delta"],
                        }
                    )
            ax.axhline(0, color="#9AA2AD", linestyle="--", linewidth=0.9)
            if row == 0:
                ax.set_title(REACTION_LABELS[dataset])
            ax.set_ylabel(ylabel if col == 0 else "")
            ax.set_xlabel("Initial LLM prior weight $w_0$" if row == 1 else "")
            ax.set_xticks(np.arange(0.1, 1.0, 0.1))
            clean(ax)
    axes[0, 0].legend(frameon=False, loc="best")
    fig.suptitle("Full prior-weight sensitivity: fixed versus time-decayed fusion",
                 fontsize=16, y=1.02)
    save(fig, "figS_weight_sensitivity_full")
    out = pd.DataFrame(selected_rows)
    TAB.mkdir(parents=True, exist_ok=True)
    out.to_csv(TAB / "tableS_weight_selected_settings.csv", index=False)
    return out


def build_dataset_table() -> pd.DataFrame:
    rows = [
        {
            "dataset": "Buchwald–Hartwig aryl amination",
            "domain": "Reaction optimization",
            "n_candidates": 3955,
            "objective": "Maximize isolated/reported yield",
            "direction": "max",
            "raw_variables": "Aryl halide, additive, base, ligand (SMILES)",
            "representation": "Per molecular variable: 7 physicochemical descriptors + 256-bit Morgan fingerprint + missing-reagent flag",
        },
        {
            "dataset": "Direct arylation",
            "domain": "Reaction optimization",
            "n_candidates": 1728,
            "objective": "Maximize yield",
            "direction": "max",
            "raw_variables": "Base, ligand, solvent (SMILES); concentration; temperature",
            "representation": "Molecular descriptors/fingerprints; continuous variables linearly normalized to 0–1",
        },
        {
            "dataset": "Direct arylation extended",
            "domain": "Reaction optimization",
            "n_candidates": 256,
            "objective": "Maximize yield",
            "direction": "max",
            "raw_variables": "Base, ligand, solvent (SMILES); concentration; temperature",
            "representation": "Molecular descriptors/fingerprints; continuous variables linearly normalized to 0–1",
        },
    ]
    rep_text = {
        "ocm": ("Support and catalyst elements; molar loadings; temperature and gas-flow settings",
                "One-hot categorical variables plus standardized numerical process variables"),
        "perovskites": ("Crystal structure and A/B/X-site elemental composition",
                        "Composition statistics from elemental properties plus standardized lattice/structure descriptors"),
        "jdft2d": ("Crystal structure and constituent elements",
                   "Composition statistics from elemental properties plus standardized lattice/structure descriptors"),
        "oer": ("Ni, Fe, Co, Mn, Ce and La catalyst loadings",
                "Six standardized continuous loading variables"),
        "photoswitch": ("Molecular SMILES",
                        "512-bit Morgan fingerprint plus six standardized molecular descriptors"),
    }
    prepared = SUB / "external" / "cross_domain_prepared"
    for key in EXTERNAL:
        meta = json.loads((prepared / f"{key}.json").read_text(encoding="utf-8"))
        raw, rep = rep_text[key]
        rows.append(
            {
                "dataset": EXTERNAL_LABELS[key],
                "domain": meta["domain"],
                "n_candidates": int(meta["n_candidates"]),
                "objective": meta["objective"],
                "direction": meta["direction"],
                "raw_variables": raw,
                "representation": rep,
            }
        )
    out = pd.DataFrame(rows)
    TAB.mkdir(parents=True, exist_ok=True)
    out.to_csv(TAB / "tableS_dataset_representation.csv", index=False, encoding="utf-8-sig")
    return out


def build_configuration_table() -> pd.DataFrame:
    rows = [
        ("Initial observations", "10 randomly sampled candidates; paired across methods"),
        ("Active-query budget", "40 one-at-a-time queries"),
        ("Random seeds", "20 paired seeds: 100, 200, …, 2000"),
        ("RF surrogate", "300 decision trees; tree-wise spread used as empirical uncertainty"),
        ("Acquisition", "Expected improvement with ξ = 0.01"),
        ("LLM configuration", "DeepSeek V4 Flash; temperature 0.2; non-thinking mode; batch size 8"),
        ("Prior generation", "One fixed prior per dataset; target labels and global optimum withheld"),
        ("Rank fusion", "Percentile ranks over the current untested candidate pool"),
        ("Main weight schedule", "w_t = 0.4 exp(−t/8)"),
        ("Primary metrics", "First query; AUC1:5; AUC1:10; AUC1:40; t95; final best"),
        ("External-task scale", "Within-task objective percentile, with direction aligned so higher is better"),
    ]
    out = pd.DataFrame(rows, columns=["item", "setting"])
    TAB.mkdir(parents=True, exist_ok=True)
    out.to_csv(TAB / "tableS_configuration.csv", index=False, encoding="utf-8-sig")
    return out


def main() -> None:
    setup_style()
    build_dataset_table()
    build_configuration_table()
    figure_rf_vs_gp()
    figure_external_trajectories()
    figure_weight_sweep()
    print(f"Wrote supplementary figures to {FIG}")
    print(f"Wrote supplementary tables to {TAB}")


if __name__ == "__main__":
    main()
