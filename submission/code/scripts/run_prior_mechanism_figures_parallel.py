from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("RF_N_JOBS", "1")

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from make_prior_mechanism_figures import (  # noqa: E402
    DATASETS,
    SEED_LIST,
    aggregate_alignment,
    load_weight_decay_rows,
    plot_alignment,
    plot_weight_decay,
    replay_rank_alignment,
    OUT_FIG,
    OUT_RESULTS,
)


def worker(job: tuple[str, int]):
    dataset, seed = job
    rows, mismatches = replay_rank_alignment(dataset, seed)
    return dataset, seed, rows, mismatches


def main() -> None:
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    weight_df = load_weight_decay_rows()
    weight_df.to_csv(OUT_RESULTS / "prior_weight_decay_by_round.csv", index=False)
    weight_fig = plot_weight_decay(weight_df)

    jobs = [(dataset, seed) for dataset in DATASETS for seed in SEED_LIST]
    alignment_rows = []
    total_mismatch = 0
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(worker, job) for job in jobs]
        for future in as_completed(futures):
            dataset, seed, rows, mismatches = future.result()
            alignment_rows.extend(rows)
            total_mismatch += mismatches
            print(f"replayed {dataset} seed={seed}: mismatches={mismatches}", flush=True)

    alignment_rows.sort(key=lambda x: (x["dataset"], x["seed"], x["round"]))
    import pandas as pd
    raw_df = pd.DataFrame(alignment_rows)
    raw_df.to_csv(OUT_RESULTS / "llm_rf_rank_alignment_by_seed.csv", index=False)
    summary = aggregate_alignment(alignment_rows)
    summary.to_csv(OUT_RESULTS / "llm_rf_rank_alignment_summary.csv", index=False)
    alignment_fig = plot_alignment(summary)

    print(f"weight figure: {weight_fig}")
    print(f"alignment figure: {alignment_fig}")
    print(f"total replay selection mismatches: {total_mismatch}")
    if total_mismatch:
        raise RuntimeError("Replay did not reproduce all saved selections.")


if __name__ == "__main__":
    main()
