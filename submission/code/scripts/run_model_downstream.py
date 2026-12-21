#!/usr/bin/env python
"""Run the manuscript downstream protocol with a model-specific prior cache."""
from __future__ import annotations

import argparse
import csv
import re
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

SPECS = {
    "edbo_aryl": ["Aryl_halide_SMILES", "Additive_SMILES", "Base_SMILES", "Ligand_SMILES"],
    "edbo_direct": ["Base_SMILES", "Ligand_SMILES", "Solvent_SMILES", "Concentration", "Temp_C"],
    "edbo_direct_ext": ["Base_SMILES", "Ligand_SMILES", "Solvent_SMILES", "Concentration", "Temp_C"],
}


def register_ds(ds: str) -> None:
    register_dataset(ds, str(ROOT / "paper_datasets" / ds), SPECS[ds], target_col="yield")


def run_job(job: tuple[str, str, int, str]) -> tuple[str, str, int]:
    ds, cache_tag, seed, out_root = job
    register_ds(ds)
    cache = CODE / "logs" / "prior_cache" / f"{ds}__{cache_tag}.json"
    if not cache.exists():
        raise FileNotFoundError(cache)
    out = Path(out_root) / cache_tag / ds / f"seed_{seed}.pt"
    if not out.exists():
        traj = run_single_seed(
            ds, seed, n_rounds=40, strategy="ei", use_llm=True,
            llm_prior_weight=0.4, adaptive_prior=False, random_init=10,
            fusion_mode="rank", prior_cache_tag=cache_tag,
            decay_mode="exponential", decay_tau=8.0,
            reflection_every=10**9,
        )
        save_pt({"seed": seed, "dataset": ds, "model": cache_tag, "trajectory": traj}, out)
    return ds, cache_tag, seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", default="intern-s1")
    ap.add_argument("--datasets", nargs="+", default=list(SPECS), choices=list(SPECS))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()
    seeds = SEEDS[:args.seeds]
    out_root = SUB / "results" / "supporting" / "model_ablation_rank_ri10"
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = [(ds, args.model_tag, seed, str(out_root)) for ds in args.datasets for seed in seeds]
    with ProcessPoolExecutor(max_workers=args.n_jobs) as pool:
        futures = [pool.submit(run_job, job) for job in jobs]
        for done in as_completed(futures):
            ds, tag, seed = done.result()
            print(f"completed {ds} {tag} seed={seed}", flush=True)

    rows = []
    for ds in args.datasets:
        register_ds(ds)
        g = global_max_yield(ds)
        per = []
        for seed in seeds:
            traj = load_pt(out_root / args.model_tag / ds / f"seed_{seed}.pt")["trajectory"]
            per.append(compute_metrics(traj, g))
        summary = aggregate_metrics(per)
        for metric in ["initial_round_found_best", "auc_best_so_far", "t95", "best_found"]:
            st = summary[metric]
            rows.append([ds, args.model_tag, metric, f"{st['mean']:.6f}", f"{st['std']:.6f}",
                         f"{st['ci95_low']:.6f}", f"{st['ci95_high']:.6f}", len(seeds)])
        print(f"[{ds} {args.model_tag}] init={summary['initial_round_found_best']['mean']:.2f} "
              f"auc={summary['auc_best_so_far']['mean']:.2f} t95={summary['t95']['mean']:.2f} "
              f"best={summary['best_found']['mean']:.2f}", flush=True)

    safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "-", args.model_tag).strip("-").lower()
    out_csv = SUB / "results" / "supporting" / f"summary_metrics_model_{safe_tag}_rank_ri10.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "model", "metric", "mean", "std", "ci95_low", "ci95_high", "n_seeds"])
        w.writerows(rows)
    print(f"wrote {out_csv}", flush=True)


if __name__ == "__main__":
    main()
