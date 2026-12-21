"""Compute paired RF-EI/GP-EI metrics and make a four-panel seed-level figure."""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
SUP = ROOT / "submission" / "results" / "supporting"
FIG = ROOT / "submission" / "fig" / "supplement"
TAB = SUP / "supplement_tables"
DATA = ROOT / "paper_datasets"
DATASETS = ["edbo_aryl", "edbo_direct", "edbo_direct_ext"]
LABELS = {
    "edbo_aryl": "Buchwald–Hartwig",
    "edbo_direct": "Direct arylation",
    "edbo_direct_ext": "Direct arylation\n(extended)",
}
METHODS = {
    "rf_ei": ("RF–EI", SUP / "paper_datasets" / "rf_ei", "#304A6E"),
    "gp_ei": ("GP–EI", SUP / "paper_datasets" / "gp_edbo_rerun_20261015", "#7B5EA7"),
}
SEEDS = list(range(100, 2001, 100))


def pct(ordered: np.ndarray, value: float) -> float:
    return float(np.clip(100.0 * np.searchsorted(ordered, float(value), side="right") / max(len(ordered) - 1, 1), 0.0, 100.0))


def load_method(method: str, dataset: str) -> list[dict]:
    _, root, _ = METHODS[method]
    ordered = np.sort(pd.read_csv(DATA / dataset / f"{dataset}_searchspace.csv")["yield"].to_numpy(float))
    paths = sorted((root / dataset).glob("seed_*.pt"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    if [int(re.search(r"(\d+)", p.stem).group(1)) for p in paths] != SEEDS:
        raise RuntimeError(f"{method}/{dataset}: seed set is not exactly 100..2000 by 100")
    rows = []
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        traj = payload["trajectory"][:40]
        if len(traj) != 40:
            raise RuntimeError(f"{path}: expected 40 rounds, got {len(traj)}")
        observed = np.asarray([float(x["observed_yield"]) for x in traj], dtype=float)
        best_raw = np.maximum.accumulate(observed)
        best = np.asarray([pct(ordered, x) for x in best_raw], dtype=float)
        rows.append({
            "method": method,
            "dataset": dataset,
            "seed": int(payload["seed"]),
            "first_query": pct(ordered, observed[0]),
            "auc10": float(best[:10].mean()),
            "auc40": float(best[:40].mean()),
            "final_best": float(best[39]),
            "best_percentile": best,
        })
    return rows


def main() -> None:
    rows = []
    for method in METHODS:
        for dataset in DATASETS:
            rows.extend(load_method(method, dataset))
    raw = pd.DataFrame(rows)
    metrics = ["first_query", "auc10", "auc40", "final_best"]
    long_rows = []
    for _, row in raw.iterrows():
        for metric in metrics:
            long_rows.append({"method": row.method, "dataset": row.dataset, "seed": row.seed, "metric": metric, "value": row[metric]})
    long = pd.DataFrame(long_rows)
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    long.to_csv(TAB / "tableS_rf_vs_gp_paired_seed_metrics.csv", index=False)
    summary = long.groupby(["dataset", "method", "metric"], as_index=False).agg(
        n=("value", "count"), mean=("value", "mean"), sd=("value", "std")
    )
    summary["sem"] = summary["sd"] / np.sqrt(summary["n"])
    summary.to_csv(TAB / "tableS_rf_vs_gp_paired_seed_summary.csv", index=False)
    diffs = []
    for dataset in DATASETS:
        for metric in metrics:
            z = long[(long.dataset == dataset) & (long.metric == metric)].pivot(index="seed", columns="method", values="value")
            for seed, r in z.iterrows():
                diffs.append({"dataset": dataset, "metric": metric, "seed": int(seed), "gp_minus_rf": float(r["gp_ei"] - r["rf_ei"])})
    diff = pd.DataFrame(diffs)
    diff.to_csv(TAB / "tableS_rf_vs_gp_paired_differences.csv", index=False)

    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0), constrained_layout=True)
    metric_titles = {
        "first_query": "First-query percentile",
        "auc10": r"AUC$_{1:10}$ percentile",
        "auc40": r"AUC$_{1:40}$ percentile",
        "final_best": "Final best percentile",
    }
    x = np.arange(len(DATASETS), dtype=float)
    offsets = {"rf_ei": -0.16, "gp_ei": 0.16}
    rng = np.random.default_rng(20261015)
    for ax, metric in zip(axes.ravel(), metrics):
        for di, dataset in enumerate(DATASETS):
            per_method = {}
            for method in METHODS:
                q = long[(long.dataset == dataset) & (long.method == method) & (long.metric == metric)].sort_values("seed")
                per_method[method] = q
            # Paired lines first, so seed-level pairing remains visible beneath points.
            rf = per_method["rf_ei"].set_index("seed")["value"]
            gp = per_method["gp_ei"].set_index("seed")["value"]
            for seed in SEEDS:
                ax.plot([x[di] + offsets["rf_ei"], x[di] + offsets["gp_ei"]], [rf.loc[seed], gp.loc[seed]], color="#AEB4BF", alpha=0.28, linewidth=0.65, zorder=1)
            for method, (label, _, color) in METHODS.items():
                q = per_method[method]
                jitter = rng.uniform(-0.045, 0.045, len(q))
                xx = x[di] + offsets[method] + jitter
                ax.scatter(xx, q["value"], s=20, color=color, alpha=0.48, edgecolors="white", linewidths=0.35, zorder=2)
                mean = q["value"].mean(); sem = q["value"].std(ddof=1) / np.sqrt(len(q))
                ax.errorbar(x[di] + offsets[method], mean, yerr=sem, fmt="o", color=color, markeredgecolor="white", markeredgewidth=0.7, markersize=6.5, capsize=3, linewidth=1.25, zorder=4)
        ax.set_title(metric_titles[metric], fontsize=11, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[d] for d in DATASETS], fontsize=8.5)
        ax.set_ylim(0 if metric == "first_query" else 70, 103)
        ax.grid(axis="y", color="#E2E6EB", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.set_ylabel("Within-dataset percentile")
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=METHODS[m][2], markeredgecolor="white", markersize=7, label=METHODS[m][0]) for m in METHODS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("Paired seed-level comparison of RF–EI and GP–EI", fontsize=14, y=1.055)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG / f"figS_rf_vs_gp_paired_seed_metrics.{ext}", dpi=420, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", FIG / "figS_rf_vs_gp_paired_seed_metrics.png")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
