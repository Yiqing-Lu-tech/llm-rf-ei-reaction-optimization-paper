"""Fresh paired GP-EI rerun for the three manuscript reaction datasets."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "submission" / "code"
sys.path.insert(0, str(CODE))

from src.bo_loop import run_single_seed
from src.utils import SEEDS, register_dataset, save_pt

DATASETS = {
    "edbo_aryl": ["Aryl_halide_SMILES", "Additive_SMILES", "Base_SMILES", "Ligand_SMILES"],
    "edbo_direct": ["Base_SMILES", "Ligand_SMILES", "Solvent_SMILES", "Concentration", "Temp_C"],
    "edbo_direct_ext": ["Base_SMILES", "Ligand_SMILES", "Solvent_SMILES", "Concentration", "Temp_C"],
}
OUT_ROOT = ROOT / "submission" / "results" / "supporting" / "paper_datasets" / "gp_edbo_rerun_20261015"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--n-rounds", type=int, default=40)
    args = ap.parse_args()
    ds = args.dataset
    register_dataset(ds, str(ROOT / "paper_datasets" / ds), DATASETS[ds], target_col="yield")
    seeds = args.seeds if args.seeds else SEEDS
    out = OUT_ROOT / ds
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for seed in seeds:
        path = out / f"seed_{seed}.pt"
        if path.exists():
            print(f"SKIP existing {path}", flush=True)
            continue
        t_seed = time.time()
        traj = run_single_seed(
            dataset_name=ds,
            seed=seed,
            strategy="ei",
            n_rounds=args.n_rounds,
            use_llm=False,
            reflection_every=10**9,
            surrogate_type="gp",
            stochastic_temp=0.0,
            random_init=10,
        )
        save_pt({"seed": seed, "dataset": ds, "model": "GP-EI rerun 2026-10-15", "trajectory": traj}, path)
        print(f"DONE {ds} seed={seed} best={traj[-1]['best_so_far']:.4f} seconds={time.time()-t_seed:.1f}", flush=True)
    print(f"FINISHED {ds} n={len(seeds)} total_seconds={time.time()-t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
