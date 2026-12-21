#!/usr/bin/env python
"""Run the manuscript RF--EI + time-decayed LLM prior at several temperatures.

Protocol: percentile-rank fusion, w0=0.4, exponential decay tau=8,
10 matched random initial observations, 40 queries and 20 paired seeds.
Temperature-specific value priors must already exist in logs/prior_cache.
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
    "edbo_direct": ["Base_SMILES", "Ligand_SMILES", "Solvent_SMILES", "Concentration", "Temp_C"],
    "edbo_direct_ext": ["Base_SMILES", "Ligand_SMILES", "Solvent_SMILES", "Concentration", "Temp_C"],
}
DATASETS = list(DS_SPECS)


def register_ds(ds: str) -> None:
    register_dataset(ds, str(ROOT / "paper_datasets" / ds), DS_SPECS[ds], target_col="yield")


def temp_tag(value: float) -> str:
    return f"temp{value:g}".replace(".", "p")


def run_job(job: tuple[str, float, int, str]) -> tuple[str, float, int]:
    ds, temp, seed, out_root = job
    register_ds(ds)
    tag = temp_tag(temp)
    cache = CODE / "logs" / "prior_cache" / f"{ds}__{tag}.json"
    if not cache.exists():
        raise FileNotFoundError(f"missing temperature prior cache: {cache}")
    out = Path(out_root) / tag / ds / f"seed_{seed}.pt"
    if not out.exists():
        traj = run_single_seed(
            ds, seed, n_rounds=40, strategy="ei", use_llm=True,
            llm_prior_weight=0.4, adaptive_prior=False,
            random_init=10, fusion_mode="rank",
            prior_cache_tag=tag, decay_mode="exponential", decay_tau=8.0,
            reflection_every=10**9,
        )
        save_pt({"seed": seed, "dataset": ds, "temperature": temp,
                 "prior_cache_tag": tag, "trajectory": traj}, out)
    return ds, temp, seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--temperatures", nargs="+", type=float, default=[0.1, 0.5, 1.0])
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()

    seeds = SEEDS[:args.seeds]
    out_root = SUB / "results" / "supporting" / "temperature_ablation_rank_ri10"
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = [(ds, temp, seed, str(out_root)) for ds in args.datasets
            for temp in args.temperatures for seed in seeds]
    with ProcessPoolExecutor(max_workers=args.n_jobs) as pool:
        futures = [pool.submit(run_job, job) for job in jobs]
        for done in as_completed(futures):
            ds, temp, seed = done.result()
            print(f"completed {ds} T={temp:g} seed={seed}", flush=True)

    rows = []
    for ds in args.datasets:
        register_ds(ds)
        gmax = global_max_yield(ds)
        for temp in args.temperatures:
            tag = temp_tag(temp)
            per_seed = []
            for seed in seeds:
                traj = load_pt(out_root / tag / ds / f"seed_{seed}.pt")["trajectory"]
                per_seed.append(compute_metrics(traj, gmax))
            summary = aggregate_metrics(per_seed)
            for metric in ["initial_round_found_best", "auc_best_so_far", "t95", "best_found"]:
                st = summary[metric]
                rows.append([ds, f"{temp:g}", tag, metric, f"{st['mean']:.6f}",
                             f"{st['std']:.6f}", f"{st['ci95_low']:.6f}",
                             f"{st['ci95_high']:.6f}", len(seeds)])
            print(f"[{ds} T={temp:g}] init={summary['initial_round_found_best']['mean']:.2f} "
                  f"auc={summary['auc_best_so_far']['mean']:.2f} "
                  f"t95={summary['t95']['mean']:.2f} best={summary['best_found']['mean']:.2f}",
                  flush=True)

    out_csv = SUB / "results" / "supporting" / "summary_metrics_temperature_rank_ri10.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dataset", "temperature", "prior_cache_tag", "metric", "mean",
                         "std", "ci95_low", "ci95_high", "n_seeds"])
        writer.writerows(rows)
    print(f"wrote {out_csv}", flush=True)


if __name__ == "__main__":
    main()
