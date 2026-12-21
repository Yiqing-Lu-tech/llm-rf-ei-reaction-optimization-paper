#!/usr/bin/env python
"""Summarize model-specific downstream trajectories at early AUC checkpoints."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
SUB = CODE.parent
ROOT = SUB.parent

from src.utils import SEEDS, load_pt  # noqa: E402


DATASETS = ["edbo_aryl", "edbo_direct", "edbo_direct_ext"]
MODELS = [
    ("Qwen2.5-7B", "model-qwen-qwen2.5-7b-instruct__temp0p2__nothink__bs8"),
    ("Qwen2.5-14B", "model-qwen-qwen2.5-14b-instruct__temp0p2__nothink__bs8"),
    ("Qwen2.5-32B", "model-qwen-qwen2.5-32b-instruct__temp0p2__nothink__bs8"),
    ("Qwen2.5-72B", "model-qwen-qwen2.5-72b-instruct__temp0p2__nothink__bs8"),
    ("Qwen3.5-122B-A10B", "model-qwen-qwen3.5-122b-a10b__temp0p2__nothink__bs8"),
]
CHECKPOINTS = [5, 10, 20, 40]


def summary(values: list[float]) -> tuple[float, float, float, float]:
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    half = 2.093024054 * sd / math.sqrt(len(x)) if len(x) > 1 else 0.0
    return mean, sd, mean - half, mean + half


def main() -> None:
    out_root = SUB / "results" / "supporting" / "model_ablation_rank_ri10"
    rows: list[dict[str, object]] = []
    for label, tag in MODELS:
        dataset_rows = []
        for dataset in DATASETS:
            metrics = {"first_query": [], **{f"auc{k}": [] for k in CHECKPOINTS}}
            for seed in SEEDS[:20]:
                path = out_root / tag / dataset / f"seed_{seed}.pt"
                if not path.exists():
                    raise FileNotFoundError(path)
                trajectory = load_pt(path)["trajectory"]
                best = np.maximum.accumulate(
                    np.asarray([r["best_so_far"] for r in trajectory], dtype=float)
                )
                metrics["first_query"].append(float(best[0]))
                for k in CHECKPOINTS:
                    metrics[f"auc{k}"].append(float(best[:k].mean()))
            row: dict[str, object] = {"model": label, "dataset": dataset, "n_seeds": 20}
            for metric, values in metrics.items():
                mean, sd, low, high = summary(values)
                row[f"{metric}_mean"] = mean
                row[f"{metric}_sd"] = sd
                row[f"{metric}_ci95_low"] = low
                row[f"{metric}_ci95_high"] = high
            rows.append(row)
            dataset_rows.append(row)

        overall: dict[str, object] = {"model": label, "dataset": "ALL_EQUAL_DATASET_WEIGHT", "n_seeds": 20}
        for metric in ["first_query", *[f"auc{k}" for k in CHECKPOINTS]]:
            values = [float(row[f"{metric}_mean"]) for row in dataset_rows]
            overall[f"{metric}_mean"] = float(np.mean(values))
            overall[f"{metric}_sd"] = float(np.std(values, ddof=1))
            overall[f"{metric}_ci95_low"] = ""
            overall[f"{metric}_ci95_high"] = ""
        rows.append(overall)

    fields = ["model", "dataset", "n_seeds"]
    for metric in ["first_query", *[f"auc{k}" for k in CHECKPOINTS]]:
        fields += [f"{metric}_mean", f"{metric}_sd", f"{metric}_ci95_low", f"{metric}_ci95_high"]
    out = SUB / "results" / "supporting" / "model_downstream_checkpoints.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")
    for row in rows:
        if row["dataset"] == "ALL_EQUAL_DATASET_WEIGHT":
            print(
                row["model"],
                "first={:.2f} auc5={:.2f} auc10={:.2f} auc20={:.2f} auc40={:.2f}".format(
                    row["first_query_mean"], row["auc5_mean"], row["auc10_mean"],
                    row["auc20_mean"], row["auc40_mean"]
                ),
            )


if __name__ == "__main__":
    main()
