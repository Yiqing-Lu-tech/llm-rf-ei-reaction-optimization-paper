#!/usr/bin/env python
"""Run matched random-search baselines on all six paper datasets.

The protocol matches the paper RF/LLM runs: 10 random initial observations,
40 additional queries, and the same 20 paired seeds.  No LLM/API calls are
made.  Results are written under results/supporting/paper_datasets/random.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
SUB = CODE.parent
ROOT = SUB.parent
sys.path.insert(0, str(CODE))

from src.bo_loop import run_single_seed  # noqa: E402
from src.metrics import aggregate_metrics, compute_metrics, global_max_yield  # noqa: E402
from src.utils import SEEDS, load_pt, register_dataset, save_pt  # noqa: E402

DS_SPECS = {
    "edbo_aryl": ["Aryl_halide_SMILES", "Additive_SMILES", "Base_SMILES", "Ligand_SMILES"],
    "edbo_suzuki": ["Electrophile_SMILES", "Nucleophile_SMILES", "Ligand_SMILES",
                    "Base_SMILES", "Solvent_SMILES"],
    "edbo_direct": ["Base_SMILES", "Ligand_SMILES", "Solvent_SMILES",
                    "Concentration", "Temp_C"],
    "edbo_direct_ext": ["Base_SMILES", "Ligand_SMILES", "Solvent_SMILES",
                        "Concentration", "Temp_C"],
}
DATASETS = ["buchwald_sub4", "suzuki", "edbo_aryl", "edbo_suzuki",
            "edbo_direct", "edbo_direct_ext"]


def register_if_needed(name: str) -> None:
    if name in DS_SPECS:
        register_dataset(name, str(ROOT / "paper_datasets" / name),
                         DS_SPECS[name], target_col="yield")


def main() -> None:
    out_root = SUB / "results" / "supporting" / "paper_datasets" / "random"
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = SEEDS[:20]
    rows: list[list[str]] = []
    for ds in DATASETS:
        register_if_needed(ds)
        out_dir = out_root / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        g = global_max_yield(ds)
        per = []
        for seed in seeds:
            path = out_dir / f"seed_{seed}.pt"
            if path.exists():
                traj = load_pt(path)["trajectory"]
            else:
                traj = run_single_seed(ds, seed, n_rounds=40,
                                       strategy="random", random_init=10,
                                       reflection_every=10**9)
                save_pt({"seed": seed, "dataset": ds, "trajectory": traj}, path)
            per.append(compute_metrics(traj, g))
            print(f"{ds} seed={seed} best={traj[-1]['best_so_far']:.2f}", flush=True)
        summ = aggregate_metrics(per)
        for metric in ["initial_round_found_best", "best_found", "t95", "auc_best_so_far"]:
            st = summ[metric]
            rows.append([ds, "Random search (ri10)", metric,
                         f"{st['mean']:.4f}", f"{st['std']:.4f}",
                         f"{st['ci95_low']:.4f}", f"{st['ci95_high']:.4f}", str(len(seeds))])
        print(f"[{ds}] init={summ['initial_round_found_best']['mean']:.2f} "
              f"best={summ['best_found']['mean']:.2f} "
              f"t95={summ['t95']['mean']:.2f} "
              f"auc={summ['auc_best_so_far']['mean']:.2f}", flush=True)

    csv_path = SUB / "results" / "supporting" / "summary_metrics_random_all.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "method", "metric", "mean", "std",
                    "ci95_low", "ci95_high", "n"])
        w.writerows(rows)
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
