"""Create mechanism figures for prior-weight decay and rank alignment.

The rank-alignment analysis replays the saved w0=0.4, tau=8 RF--EI
trajectories using the same public data, cached LLM priors, RF random seeds,
and random initialization. It does not use unobserved oracle labels to form
either ranking; oracle values are used only to update the observed training
set for the next replay round.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RF_N_JOBS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, sem, spearmanr

CODE = Path(__file__).resolve().parents[1]
SUB = CODE.parent
ROOT = SUB.parent
sys.path.insert(0, str(CODE))

from src.acquisition import expected_improvement  # noqa: E402
from src.bo_loop import (  # noqa: E402
    CACHE_DIR,
    _build_training_pool,
    _prior_scores_for_df,
    _query_oracle,
)
from src.data_loader import load_oracle_data, load_public_data  # noqa: E402
from src.features import NameToSmilesCache, build_feature_matrix  # noqa: E402
from src.surrogate import RandomForestSurrogate  # noqa: E402
from src.utils import SEEDS, load_pt, register_dataset, set_seed  # noqa: E402


DATASETS = ["edbo_aryl", "edbo_direct", "edbo_direct_ext"]
DATASET_LABELS = {
    "edbo_aryl": "Buchwald–Hartwig",
    "edbo_direct": "Direct arylation",
    "edbo_direct_ext": "Direct arylation (extended)",
}
DS_SPECS = {
    "edbo_aryl": ["Aryl_halide_SMILES", "Additive_SMILES", "Base_SMILES", "Ligand_SMILES"],
    "edbo_direct": ["Base_SMILES", "Ligand_SMILES", "Solvent_SMILES", "Concentration", "Temp_C"],
    "edbo_direct_ext": ["Base_SMILES", "Ligand_SMILES", "Solvent_SMILES", "Concentration", "Temp_C"],
}
SEED_LIST = SEEDS[:20]
N_ROUNDS = 40
W0 = 0.4
TAU = 8.0

WEIGHT_ROOT = SUB / "results" / "supporting" / "weight_ablation_rank_ri10"
MAIN_ROOT = SUB / "results" / "supporting" / "paper_datasets" / "rf_llm_decay_rank_w04_tau8"
OUT_FIG = SUB / "fig"
OUT_RESULTS = SUB / "results" / "supporting" / "prior_mechanism"


def register_main_dataset(name: str) -> None:
    register_dataset(
        name,
        str(ROOT / "paper_datasets" / name),
        DS_SPECS[name],
        target_col="yield",
    )


def load_weight_decay_rows() -> pd.DataFrame:
    rows = []
    selected_w0 = [0.1, 0.3, 0.5, 0.7, 0.9]
    for dataset in DATASETS:
        for w0 in selected_w0:
            tag = f"exponential_tau8_w0p{int(round(w0 * 10))}"
            for seed in SEED_LIST:
                path = WEIGHT_ROOT / tag / dataset / f"seed_{seed}.pt"
                obj = load_pt(path)
                traj = obj["trajectory"]
                for record in traj:
                    rows.append(
                        {
                            "dataset": dataset,
                            "dataset_label": DATASET_LABELS[dataset],
                            "w0": w0,
                            "seed": seed,
                            "round": int(record["step"]),
                            "effective_prior_weight": float(record["effective_prior_weight"]),
                        }
                    )
    return pd.DataFrame(rows)


def replay_rank_alignment(dataset: str, seed: int) -> tuple[list[dict], int]:
    """Replay one saved trajectory and compare RF/LLM rankings per round."""
    register_main_dataset(dataset)
    public = load_public_data(dataset)
    oracle = load_oracle_data(dataset)
    saved_path = MAIN_ROOT / dataset / f"seed_{seed}.pt"
    saved_traj = load_pt(saved_path)["trajectory"]

    set_seed(seed)
    rng = np.random.default_rng(seed)
    cache = NameToSmilesCache(CACHE_DIR / f"{dataset}.json")
    prior_path = CACHE_DIR.parent / "prior_cache" / f"{dataset}.json"
    with prior_path.open("r", encoding="utf-8") as fh:
        value_scores = json.load(fh)

    train_df, train_weights = _build_training_pool(public, use_cross_subset=True)
    candidate_pool = public.test_features_df.copy()
    candidate_pool["__query_index__"] = candidate_pool.index

    init_local = rng.choice(len(candidate_pool), size=10, replace=False)
    init_rows = candidate_pool.iloc[init_local]
    init_y = [
        _query_oracle(oracle, public.target_col, int(qi))
        for qi in init_rows["__query_index__"].to_numpy()
    ]
    train_df = init_rows[public.variable_cols].copy()
    train_df[public.target_col] = init_y
    train_df = train_df.reset_index(drop=True)
    train_weights = np.ones(len(train_df), dtype=np.float32)
    candidate_pool = candidate_pool.drop(candidate_pool.index[init_local]).reset_index(drop=True)

    selected_ids = [int(r["query_index"]) for r in saved_traj]
    rows: list[dict] = []
    mismatch_count = 0

    for round_idx in range(N_ROUNDS):
        surrogate = RandomForestSurrogate(random_state=seed)
        X_train = build_feature_matrix(train_df, public.variable_cols, cache)
        y_train = train_df[public.target_col].to_numpy(dtype=np.float32)
        surrogate.fit(X_train, y_train, sample_weight=train_weights)

        X_cand = build_feature_matrix(candidate_pool, public.variable_cols, cache)
        mean, std = surrogate.predict(X_cand)
        incumbent = float(train_df[public.target_col].max())
        rf_score = expected_improvement(mean, std, incumbent)
        llm_score = _prior_scores_for_df(
            candidate_pool, public.variable_cols, value_scores
        ).astype(float)

        n = len(candidate_pool)
        rho = float(spearmanr(rf_score, llm_score).statistic)
        tau = float(kendalltau(rf_score, llm_score).statistic)
        k = min(10, n)
        rf_top = set(np.argpartition(rf_score, -k)[-k:].tolist())
        llm_top = set(np.argpartition(llm_score, -k)[-k:].tolist())
        overlap = 100.0 * len(rf_top & llm_top) / k

        rf_rank = (rankdata(rf_score, method="average") - 1.0) / max(n - 1.0, 1.0)
        llm_rank = (rankdata(llm_score, method="average") - 1.0) / max(n - 1.0, 1.0)
        weight = W0 * np.exp(-round_idx / TAU)
        fused = (1.0 - weight) * rf_rank + weight * llm_rank
        chosen_local = int(np.argmax(fused))
        chosen_query_id = int(candidate_pool.iloc[chosen_local]["__query_index__"])
        expected_query_id = selected_ids[round_idx]
        if chosen_query_id != expected_query_id:
            mismatch_count += 1

        rows.append(
            {
                "dataset": dataset,
                "dataset_label": DATASET_LABELS[dataset],
                "seed": seed,
                "round": round_idx + 1,
                "spearman_rho": rho,
                "kendall_tau": tau,
                "top10_overlap_pct": overlap,
                "effective_prior_weight": weight,
                "replay_query_index": chosen_query_id,
                "saved_query_index": expected_query_id,
            }
        )

        # Update the replay state with the saved query. If a mismatch occurs,
        # follow the saved trajectory so later diagnostics remain auditable.
        chosen_for_update = int(
            candidate_pool.index[candidate_pool["__query_index__"] == expected_query_id][0]
        )
        observed = _query_oracle(oracle, public.target_col, expected_query_id)
        new_row = candidate_pool.iloc[[chosen_for_update]][public.variable_cols].copy()
        new_row[public.target_col] = observed
        train_df = pd.concat([train_df, new_row], ignore_index=True)
        train_weights = np.concatenate([train_weights, [1.0]])
        candidate_pool = candidate_pool.drop(candidate_pool.index[chosen_for_update]).reset_index(drop=True)

    return rows, mismatch_count


def aggregate_alignment(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    records = []
    for (dataset, label, rnd), g in df.groupby(["dataset", "dataset_label", "round"], sort=True):
        for metric in ["spearman_rho", "kendall_tau", "top10_overlap_pct"]:
            vals = g[metric].to_numpy(dtype=float)
            records.append(
                {
                    "dataset": dataset,
                    "dataset_label": label,
                    "round": rnd,
                    "metric": metric,
                    "mean": float(np.mean(vals)),
                    "sem": float(sem(vals)) if len(vals) > 1 else 0.0,
                    "n_seeds": len(vals),
                }
            )
    return pd.DataFrame(records)


def plot_weight_decay(df: pd.DataFrame) -> Path:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 12, "axes.labelsize": 11})
    colors = ["#E07A5F", "#5B8E9D", "#8A6BBE", "#C58C5A", "#4E9A78"]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        sub = df[df["dataset"] == dataset]
        for color, w0 in zip(colors, [0.1, 0.3, 0.5, 0.7, 0.9]):
            g = sub[sub["w0"] == w0].groupby("round")["effective_prior_weight"]
            mean = g.mean()
            err = g.agg(lambda x: sem(x) if len(x) > 1 else 0.0)
            rounds = mean.index.to_numpy()
            ax.plot(rounds, mean.to_numpy(), color=color, lw=2.0, label=fr"$w_0={w0:.1f}$")
            ax.fill_between(rounds, mean.to_numpy() - err.to_numpy(), mean.to_numpy() + err.to_numpy(), color=color, alpha=0.10, lw=0)
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_xlabel("Optimization round")
        ax.set_xlim(1, 40)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color="#DDE3EA", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Effective prior weight $w_t$")
    axes[-1].legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle("Time-decayed LLM prior weight across optimization rounds", y=1.02, fontsize=15)
    fig.tight_layout()
    out = OUT_FIG / "fig_prior_weight_decay_across_rounds"
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    return out.with_suffix(".png")


def plot_alignment(df: pd.DataFrame) -> Path:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 12, "axes.labelsize": 11})
    metrics = [
        ("spearman_rho", "Spearman $\\rho$", (-1.0, 1.0), "#E07A5F"),
        ("kendall_tau", "Kendall $\\tau$", (-1.0, 1.0), "#5B8E9D"),
        ("top10_overlap_pct", "Top-10 overlap (%)", (0.0, 100.0), "#8A6BBE"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(13.6, 9.4), sharex=True)
    for i, (metric, ylabel, ylim, color) in enumerate(metrics):
        for j, dataset in enumerate(DATASETS):
            ax = axes[i, j]
            sub = df[(df["dataset"] == dataset) & (df["metric"] == metric)]
            x = sub["round"].to_numpy()
            y = sub["mean"].to_numpy()
            e = sub["sem"].to_numpy()
            ax.plot(x, y, color=color, lw=2.2)
            ax.fill_between(x, y - e, y + e, color=color, alpha=0.18, lw=0)
            ax.set_ylim(*ylim)
            ax.grid(axis="y", color="#DDE3EA", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(DATASET_LABELS[dataset])
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 2:
                ax.set_xlabel("Optimization round")
            ax.set_xlim(1, 40)
    fig.suptitle("Agreement between RF–EI and LLM candidate rankings", y=0.995, fontsize=15)
    fig.text(0.5, 0.955, "Mean ± SEM across 20 seeds; rankings are computed over the remaining candidate pool at each round", ha="center", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_FIG / "fig_llm_rf_rank_alignment_across_rounds"
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    return out.with_suffix(".png")


def main() -> None:
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    weight_df = load_weight_decay_rows()
    weight_df.to_csv(OUT_RESULTS / "prior_weight_decay_by_round.csv", index=False)
    weight_fig = plot_weight_decay(weight_df)

    alignment_rows = []
    mismatches = {}
    for dataset in DATASETS:
        for seed in SEED_LIST:
            rows, mismatch_count = replay_rank_alignment(dataset, seed)
            alignment_rows.extend(rows)
            mismatches[(dataset, seed)] = mismatch_count
            print(f"replayed {dataset} seed={seed}: mismatches={mismatch_count}", flush=True)
    raw_df = pd.DataFrame(alignment_rows)
    raw_df.to_csv(OUT_RESULTS / "llm_rf_rank_alignment_by_seed.csv", index=False)
    summary = aggregate_alignment(alignment_rows)
    summary.to_csv(OUT_RESULTS / "llm_rf_rank_alignment_summary.csv", index=False)
    alignment_fig = plot_alignment(summary)

    total_mismatch = sum(mismatches.values())
    print(f"weight figure: {weight_fig}")
    print(f"alignment figure: {alignment_fig}")
    print(f"total replay selection mismatches: {total_mismatch}")
    if total_mismatch:
        raise RuntimeError("Replay did not reproduce all saved selections; inspect the raw CSV before using the figure.")


if __name__ == "__main__":
    main()
