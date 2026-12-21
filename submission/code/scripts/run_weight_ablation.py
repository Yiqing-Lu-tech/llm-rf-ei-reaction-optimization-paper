#!/usr/bin/env python
"""Weight/schedule sensitivity for the time-decayed LLM--RF--EI method.

The default run follows the 稿03 protocol: percentile-rank fusion, ten matched
random initial observations, 40 query rounds, and 20 paired seeds.  Results
are kept separate from the earlier five-seed/min-max screening experiment.
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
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
# 稿03正文中的第一组虽以 Buchwald--Hartwig 反应类型呈现，数值来源
# 实际是 EDBO aryl-amination 数据集（first-active gain = 18.15 pp）。
PAPER_DATASETS = ["edbo_aryl", "edbo_direct", "edbo_direct_ext"]
WEIGHTS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def register_if_needed(name: str) -> None:
    if name in DS_SPECS:
        register_dataset(name, str(ROOT / "paper_datasets" / name),
                         DS_SPECS[name], target_col="yield")


def _run_job(job: tuple[str, str, float, int, str]) -> tuple[str, str, float, int, str]:
    """Run one seed in a spawned worker; each job writes a unique file."""
    ds, schedule, weight, seed, out_root_str = job
    register_if_needed(ds)
    out_dir = Path(out_root_str) / f"{schedule}_w{weight:.1f}".replace(".", "p") / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"seed_{seed}.pt"
    if not path.exists():
        kw = dict(strategy="ei", use_llm=True, adaptive_prior=False,
                  llm_prior_weight=weight, random_init=10,
                  fusion_mode="rank",
                  reflection_every=10**9)
        if schedule == "exponential_tau8":
            kw.update(decay_mode="exponential", decay_tau=8.0)
        else:
            kw.update(decay_mode="linear", decay_rounds=10**9)
        traj = run_single_seed(ds, seed, n_rounds=40, **kw)
        save_pt({"seed": seed, "dataset": ds, "trajectory": traj}, path)
    return ds, schedule, weight, seed, str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--datasets", nargs="+", default=PAPER_DATASETS, choices=DATASETS)
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()
    seeds = SEEDS[:args.seeds]
    root = SUB / "results" / "supporting" / "weight_ablation_rank_ri10"
    root.mkdir(parents=True, exist_ok=True)
    rows: list[list[str]] = []

    # w0=0 is exactly RF-EI and is already present in the main baseline.
    configs = [("fixed", w) for w in WEIGHTS] + [("exponential_tau8", w) for w in WEIGHTS]
    jobs = [(ds, schedule, w, seed, str(root))
            for ds in args.datasets for schedule, w in configs for seed in seeds]
    if args.n_jobs <= 1:
        for job in jobs:
            _run_job(job)
            print(f"completed {job[0]} {job[1]} w={job[2]:.1f} seed={job[3]}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            futs = [ex.submit(_run_job, job) for job in jobs]
            for fut in as_completed(futs):
                ds, schedule, w, seed, _ = fut.result()
                print(f"completed {ds} {schedule} w={w:.1f} seed={seed}", flush=True)

    for ds in args.datasets:
        register_if_needed(ds)
        g = global_max_yield(ds)
        for schedule, w in configs:
            tag = f"{schedule}_w{w:.1f}".replace(".", "p")
            out_dir = root / tag / ds
            per = []
            for seed in seeds:
                path = out_dir / f"seed_{seed}.pt"
                traj = load_pt(path)["trajectory"]
                per.append(compute_metrics(traj, g))
            summ = aggregate_metrics(per)
            for metric in ["initial_round_found_best", "best_found", "t95", "auc_best_so_far"]:
                st = summ[metric]
                rows.append([ds, schedule, f"w0={w:.1f}", metric,
                             f"{st['mean']:.4f}", f"{st['std']:.4f}",
                             f"{st['ci95_low']:.4f}", f"{st['ci95_high']:.4f}", str(len(seeds))])
            print(f"[{ds} {schedule} w={w:.1f}] init={summ['initial_round_found_best']['mean']:.2f} "
                  f"best={summ['best_found']['mean']:.2f} t95={summ['t95']['mean']:.2f} "
                  f"auc={summ['auc_best_so_far']['mean']:.2f}", flush=True)

    out_csv = SUB / "results" / "supporting" / "summary_metrics_weight_ablation_rank_ri10.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "schedule", "config", "metric", "mean", "std",
                    "ci95_low", "ci95_high", "n_seeds"])
        w.writerows(rows)
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()


