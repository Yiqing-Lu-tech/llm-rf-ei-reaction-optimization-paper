"""Compute per-seed AUC(1:5) and AUC(1:10) for prior replicates."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "supporting" / "model_ablation_rank_ri10"
OUT = ROOT / "results" / "supporting"
DATASETS = ["edbo_aryl", "edbo_direct", "edbo_direct_ext"]
TEMPS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.20, 1.40, 1.60, 1.80, 2.00]
REPS = [1, 2, 3, 4, 5, 6, 7, 8]

def tag(t, rep):
    return f"model-deepseek-ai-deepseek-v4-flash__temp{t:g}".replace(".", "p") + f"__nothink__bs8__rep{rep}"

rows = []
for t in TEMPS:
    for rep in REPS:
        for ds in DATASETS:
            directory = BASE / tag(t, rep) / ds
            for p in sorted(directory.glob("seed_*.pt")):
                obj = torch.load(p, weights_only=False)
                best = np.maximum.accumulate([float(r["best_so_far"]) for r in obj["trajectory"]])
                rows.append({"temperature": t, "replicate": rep, "dataset": ds,
                             "seed": int(obj["seed"]), "auc_1_5": best[:5].mean(),
                             "auc_1_10": best[:10].mean(), "auc_1_40": best.mean()})

detail = pd.DataFrame(rows)
detail.to_csv(OUT / "temperature_replicate_early_auc_detail.csv", index=False, float_format="%.6f")
macro = detail.groupby(["temperature", "replicate"])[["auc_1_5", "auc_1_10", "auc_1_40"]].mean().reset_index()
summary = macro.groupby("temperature").agg({
    "auc_1_5": ["mean", "std"], "auc_1_10": ["mean", "std"], "auc_1_40": ["mean", "std"]
})
summary.columns = ["_".join(x) for x in summary.columns]
summary = summary.reset_index()
summary.to_csv(OUT / "temperature_replicate_early_auc_summary.csv", index=False, float_format="%.6f")
print(f"wrote {len(detail)} seed rows and {len(summary)} temperature summaries")
print(summary.round(2).to_string(index=False))



