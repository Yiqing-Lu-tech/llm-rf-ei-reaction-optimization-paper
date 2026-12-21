"""Draw the six-panel model/weight/temperature figure with uniform typography.

Panels a, b, e and f previously came from large standalone raster figures and
therefore looked smaller than panels c and d after composition.  This script
draws all six panels natively on one Matplotlib canvas so every panel uses the
same title, axis, tick and legend sizes.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from plot_model_comparisons import (
    DATASET_COLORS,
    DATASET_ORDER,
    MODEL_ORDER,
    _dataset_label,
    load_rho,
    load_seed_first_query,
)


ROOT = Path(__file__).resolve().parents[2]
SUP = ROOT / "results" / "supporting"
OUT = ROOT.parent / "fig"
OUT.mkdir(parents=True, exist_ok=True)
LEGACY_OUT = ROOT / "fig"
LEGACY_OUT.mkdir(parents=True, exist_ok=True)

CORAL = "#D96C55"
BLUE = "#5B6F8A"
GRID = "#D9DEE5"
TEMP_COLORS = {
    "edbo_aryl": "#E88A76",
    "edbo_direct": "#2A9D8F",
    "edbo_direct_ext": "#6A4C93",
}
TEMP_LABELS = {
    "edbo_aryl": "Buchwald-Hartwig",
    "edbo_direct": "Direct arylation",
    "edbo_direct_ext": "Extended direct arylation",
}
TEMP_DATASETS = list(TEMP_COLORS)
FONT_SCALE = 1.0


def fs(size: float) -> float:
    """Scale all typography from the original figure settings."""
    return size * FONT_SCALE


def style_axis(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=fs(11))


def panel_a(ax):
    df = load_rho()
    labels, means, spreads = [], [], []
    for model in MODEL_ORDER:
        sub = df[df.plot_model.eq(model)]
        if sub.empty:
            continue
        vals = sub.groupby("plot_dataset", as_index=False).rho_value.mean().rho_value
        labels.append(model)
        means.append(float(vals.mean()))
        spreads.append(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=spreads, capsize=4, width=0.68,
           color="#E88A76", alpha=0.82, edgecolor="#C96555", linewidth=0.75,
           error_kw={"elinewidth": 1.25, "capthick": 1.25, "ecolor": "#93483D"})
    ax.axhline(0, color="#777777", lw=0.8, ls="--")
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.set_ylabel("Mean Spearman ρ")
    ax.set_title("Prior–objective agreement across reaction datasets")
    ax.text(0.99, 0.98, "bar: mean across datasets\nerror bar: dataset SD",
            transform=ax.transAxes, ha="right", va="top", fontsize=fs(10.5),
            color="#555555")
    style_axis(ax)


def panel_b(ax):
    df = load_seed_first_query()
    q = df[df.model_raw.str.contains("model-qwen-qwen2.5-", case=False, na=False)].copy()
    names = [("7b", 3), ("14b", 4), ("32b", 5), ("72b", 6)]
    for dataset in DATASET_ORDER:
        xs, mus, sds = [], [], []
        for key, xpos in names:
            sub = q[(q.model_raw.str.lower().str.contains(key, na=False)) &
                    (q.dataset.map(_dataset_label) == dataset)]
            if sub.empty:
                continue
            xs.append(xpos)
            mus.append(sub.first_value.mean())
            sds.append(sub.first_value.std(ddof=1))
        xs, mus, sds = map(np.asarray, (xs, mus, sds))
        color = DATASET_COLORS[dataset]
        ax.plot(xs, mus, color=color, lw=2.4, marker="o", ms=6,
                label=dataset, zorder=3)
        ax.fill_between(xs, mus - sds, mus + sds, color=color,
                        alpha=0.12, linewidth=0)
    ax.set_xticks([3, 4, 5, 6])
    ax.set_xlabel(r"log$_2$(model size in B; rounded scale bins)")
    ax.set_ylabel("Mean first-query observed yield")
    ax.set_title("Qwen2.5: first-query yield across model scales")
    ax.legend(frameon=False, loc="upper left", title="Dataset", fontsize=fs(10),
              title_fontsize=fs(11))
    ax.text(0.99, 0.02, "shaded bands: ±1 SD across seeds",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=fs(10.5),
            color="#666666")
    style_axis(ax)


def panel_weight(ax, metric, ylabel):
    df = pd.read_csv(SUP / "direct_weight_best_auc10.csv")
    df = df[df.metric.eq(metric)]
    for schedule, label, color in [
        ("fixed", "Fixed prior weight", BLUE),
        ("exponential_tau8", "Exponential decay", CORAL),
    ]:
        sub = df[df.schedule.eq(schedule)].sort_values("weight")
        x = sub.weight.to_numpy(float)
        y = sub["mean"].to_numpy(float)
        sem = sub["sem"].to_numpy(float)
        ax.plot(x, y, color=color, lw=2.5, marker="o", ms=6, label=label, zorder=3)
        ax.fill_between(x, y - sem, y + sem, color=color, alpha=0.14, linewidth=0)
    ax.axhline(0, color="#8FA0B2", lw=0.9, ls="--")
    ax.set_xticks(np.arange(0.1, 1.0, 0.1))
    ax.set_xlabel(r"Initial LLM prior weight $w_0$")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, loc="lower left", fontsize=fs(10.5))
    style_axis(ax)


def panel_temperature(ax, detail, value_col, ylabel, rng, show_legend=False):
    detail = detail[detail.dataset.isin(TEMP_DATASETS)].copy()
    detail["temperature"] = detail.temperature.astype(float)
    macro = detail.groupby(["temperature", "replicate", "dataset"], as_index=False)[value_col].mean()
    curve = macro.groupby("temperature", as_index=False)[value_col].mean().sort_values("temperature")
    temps = curve.temperature.to_numpy()
    means = curve[value_col].to_numpy()
    xfine = np.linspace(temps.min(), temps.max(), 900)
    yfine = PchipInterpolator(temps, means)(xfine)
    for dataset in TEMP_DATASETS:
        sub = detail[detail.dataset.eq(dataset)]
        jitter = rng.uniform(-0.006, 0.006, len(sub))
        ax.scatter(sub.temperature.to_numpy() + jitter, sub[value_col].to_numpy(),
                   s=15, alpha=0.28, color=TEMP_COLORS[dataset], edgecolors="none", zorder=1)
    ax.plot(xfine, yfine, color=CORAL, lw=3.0, zorder=4)
    ax.scatter(temps, means, s=42, color=CORAL, edgecolors="white", linewidths=0.8, zorder=5)
    ax.axvline(1.0, color="#555555", ls=(0, (3, 3)), lw=1.0, zorder=2)
    ax.set_xlabel("Sampling temperature")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0.0, 2.05)
    ticks = [0.05, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{x:.2f}" for x in ticks], rotation=45, ha="right")
    style_axis(ax)
    if show_legend:
        handles = [Line2D([0], [0], color=CORAL, lw=3, label="Smoothed macro mean")]
        handles += [Line2D([0], [0], marker="o", linestyle="none", markersize=5,
                          markerfacecolor=TEMP_COLORS[d], markeredgecolor="none",
                          alpha=0.75, label=TEMP_LABELS[d]) for d in TEMP_DATASETS]
        ax.legend(handles=handles, frameon=False, fontsize=fs(9.5), loc="lower center")


def main():
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": fs(11),
        "axes.titlesize": fs(14),
        "axes.labelsize": fs(13),
        "xtick.labelsize": fs(11),
        "ytick.labelsize": fs(11),
        "legend.fontsize": fs(10.5),
    })
    fig, axes = plt.subplots(3, 2, figsize=(16.0, 15.0))
    panel_a(axes[0, 0])
    panel_b(axes[0, 1])
    panel_weight(axes[1, 0], "final_best", "Final-best improvement vs RF–EI")
    panel_weight(axes[1, 1], "auc1_10", r"ΔAUC$_{1:10}$ vs RF–EI")
    auc = pd.read_csv(SUP / "temperature_replicate_early_auc_detail.csv")
    best = pd.read_csv(SUP / "temperature_replicate_first10_best_detail.csv")
    rng = np.random.default_rng(20260930)
    panel_temperature(axes[2, 0], auc, "auc_1_10", "AUC (rounds 1–10)", rng)
    panel_temperature(axes[2, 1], best, "best_within_10", "Best yield within first 10 rounds", rng, True)
    for label, ax in zip("abcdef", axes.flat):
        ax.text(-0.14, 1.10, label, transform=ax.transAxes, fontsize=fs(16),
                fontweight="bold", va="top", ha="left")
    fig.text(0.5, 0.018,
             "Dots: per-seed values; orange line: equal-weight mean across three datasets; dashed line: T=1.0",
             ha="center", fontsize=fs(10.5), color="#666666")
    fig.subplots_adjust(left=0.08, right=0.985, top=0.975, bottom=0.07,
                        hspace=0.42, wspace=0.25)
    png = OUT / "fig_model_weight_temperature_six_panel.png"
    pdf = OUT / "fig_model_weight_temperature_six_panel.pdf"
    svg = OUT / "fig_model_weight_temperature_six_panel.svg"
    fig.savefig(png, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    for target in (LEGACY_OUT / png.name, LEGACY_OUT / pdf.name, LEGACY_OUT / svg.name):
        target.write_bytes((OUT / target.name).read_bytes())
    plt.close(fig)
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    print(f"wrote {svg}")


if __name__ == "__main__":
    main()


