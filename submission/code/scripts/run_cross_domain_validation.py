#!/usr/bin/env python
"""Run paired RF-EI versus time-decayed LLM-prior validation on six domains.

Protocol follows the external-stress-test framing of GOLLuM: each paired run
starts from the same ten observations sampled from the lower half of the task.
All metrics are expressed as full-pool percentiles, so tasks with different
units and maximize/minimize directions are comparable.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from src.acquisition import select_next  # noqa: E402
from src.surrogate import RandomForestSurrogate  # noqa: E402
from cross_domain_common import RESULTS, TASKS, load_task, percentile_of_values  # noqa: E402


SEEDS = [100 * i for i in range(1, 21)]


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:80]


def run_one(task, seed: int, method: str, prior: np.ndarray | None,
            n_rounds: int, random_init: int, w0: float, tau: float) -> list[dict]:
    rng = np.random.default_rng(seed)
    utility = np.asarray(task.utility, dtype=float)
    percentiles = percentile_of_values(utility)
    median = float(np.median(utility))
    low_pool = np.flatnonzero(utility <= median)
    if len(low_pool) < random_init:
        raise ValueError(f"{task.name}: fewer than {random_init} low-performing points")
    initial = rng.choice(low_pool, size=random_init, replace=False)
    observed = list(map(int, initial))
    queried: list[int] = []
    available = np.ones(len(utility), dtype=bool)
    available[initial] = False

    records = []
    for round_idx in range(n_rounds):
        surrogate = RandomForestSurrogate(n_estimators=300, random_state=seed + round_idx)
        surrogate.fit(task.X[observed], utility[observed])
        pool = np.flatnonzero(available)
        weight = 0.0
        pool_prior = None
        if method == "rf_llm":
            if prior is None:
                raise ValueError("rf_llm requested without prior")
            weight = float(w0 * math.exp(-round_idx / tau))
            pool_prior = prior[pool]
        if method == "random":
            # Matched random-search baseline: same initial low-performing pool
            # and seed, then uniform sampling from the remaining candidates.
            idx = int(rng.choice(pool))
        else:
            local = select_next(
                "ei", surrogate, task.X[pool], float(np.max(utility[observed])),
                round_idx, n_rounds, rng, llm_prior_scores=pool_prior,
                llm_prior_weight=weight, fusion_mode="rank",
            )
            idx = int(pool[local])
        queried.append(idx); observed.append(idx); available[idx] = False
        query_pct = float(percentiles[idx])
        best_pct = float(np.max(percentiles[queried]))
        auc_pct = float(np.mean(np.maximum.accumulate(percentiles[queried])))
        records.append({
            "dataset": task.name, "method": method, "seed": seed,
            "round": round_idx + 1, "query_index": idx,
            "query_percentile": query_pct, "best_percentile": best_pct,
            "auc_percentile": auc_pct, "prior_weight": weight,
        })
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--methods", nargs="+", default=["rf_ei", "rf_llm"], choices=["random", "rf_ei", "rf_llm"])
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Flash")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--random-init", type=int, default=10)
    ap.add_argument("--w0", type=float, default=0.4)
    ap.add_argument("--tau", type=float, default=8.0)
    ap.add_argument("--results-dir", default=str(RESULTS), help="directory for trajectories and summaries")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    prior_dir = results_dir / "priors"
    rows = []
    for name in args.datasets:
        task = load_task(name)
        prior = None
        if "rf_llm" in args.methods:
            p = prior_dir / f"{name}__{slug(args.model)}__temp{args.temperature:g}.npy"
            if not p.exists():
                raise FileNotFoundError(f"Missing LLM prior: {p}. Run generate_cross_domain_priors.py first.")
            prior = np.load(p)
        for method in args.methods:
            for seed in SEEDS[:args.seeds]:
                out = results_dir / "trajectories" / name / method / f"seed_{seed}.csv"
                if out.exists():
                    frame = pd.read_csv(out)
                    rows.extend(frame.to_dict("records"))
                    print(f"reused {name}/{method}/seed{seed}", flush=True)
                    continue
                frame = pd.DataFrame(run_one(task, seed, method, prior, args.rounds,
                                             args.random_init, args.w0, args.tau))
                out.parent.mkdir(parents=True, exist_ok=True)
                frame.to_csv(out, index=False)
                rows.extend(frame.to_dict("records"))
                print(f"{name}/{method}/seed{seed}: first={frame.iloc[0].query_percentile:.1f} "
                      f"auc40={frame.iloc[-1].auc_percentile:.1f}", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(results_dir / "cross_domain_trajectories.csv", index=False)
    summary_rows = []
    for (dataset, method), group in raw.groupby(["dataset", "method"], sort=False):
        first = group[group["round"] == 1]["query_percentile"].to_numpy(float)
        final = group.groupby("seed")["auc_percentile"].last().to_numpy(float)
        summary_rows.append({
            "dataset": dataset, "method": method, "n_seeds": len(first),
            "first_query_percentile_mean": first.mean(), "first_query_percentile_sd": first.std(ddof=1),
            "auc40_percentile_mean": final.mean(), "auc40_percentile_sd": final.std(ddof=1),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(results_dir / "cross_domain_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

