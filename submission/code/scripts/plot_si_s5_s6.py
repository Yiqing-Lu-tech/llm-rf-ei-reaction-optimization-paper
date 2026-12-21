from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import sem

SUB = Path(__file__).resolve().parents[2]
OUT_FIG = SUB / 'fig'
OUT_RESULTS = SUB / 'results/supporting/prior_mechanism'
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

N_ROUNDS = 40
W0 = 0.4
TAU = 8.0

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

if __name__ == '__main__':
    plot_weight_decay(pd.read_csv(OUT_RESULTS / 'prior_weight_decay_by_round.csv'))
    plot_alignment(pd.read_csv(OUT_RESULTS / 'llm_rf_rank_alignment_summary.csv'))
