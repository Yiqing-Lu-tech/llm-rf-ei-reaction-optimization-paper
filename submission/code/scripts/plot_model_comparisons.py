"""Publication plots for model fit and scale comparisons.

The script intentionally reads the project CSV files rather than embedding
numbers in the figure code.  It supports the two result layouts currently
used in this project (prior-rho tables and downstream checkpoint tables).

Outputs (PNG/PDF) are written to ``fig/model_comparison``.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

_HERE = Path.cwd()
_PROJECT = Path(__file__).resolve().parents[3]
ROOT = _PROJECT
SUP = ROOT / "submission" / "results" / "supporting"
OUT = ROOT / "fig" / "model_comparison"
OUT.mkdir(parents=True, exist_ok=True)

# Palette used throughout the manuscript.
COLORS = {
    "DeepSeek V4 Flash": "#E88A76",
    "Qwen 32B": "#55A99A",
    "Intern-S1": "#6A4C93",
    "Kimi K2.6": "#F4A261",
    "GLM-5.2": "#457B9D",
    "MiniMax-M2.5": "#264653",
    "DeepSeek": "#E88A76",
    "Qwen": "#2A9D8F",
}
MODEL_ORDER = ["Kimi K2.6", "Intern-S1", "GLM-5.2", "MiniMax-M2.5", "DeepSeek V4 Flash", "Qwen 32B"]
# Consistent, distinct colors for the three reaction datasets.
DATASET_COLORS = {
    "Buchwald–Hartwig": "#E88A76",
    "Direct arylation": "#2A9D8F",
    "Direct arylation (extended)": "#6A4C93",
}
DATASET_ORDER = ["Buchwald–Hartwig", "Direct arylation", "Direct arylation (extended)"]


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def _read_csv(name: str) -> pd.DataFrame:
    p = SUP / name
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def _find(df: pd.DataFrame, *need: str) -> str | None:
    for c in df.columns:
        n = _norm(c)
        if all(x in n for x in need):
            return c
    return None


def _model_label(value: str) -> str:
    s = str(value)
    l = s.lower()
    if "kimi" in l:
        return "Kimi K2.6"
    if "intern" in l or "书生" in s:
        return "Intern-S1"
    if "glm" in l:
        return "GLM-5.2"
    if "minimax" in l:
        return "MiniMax-M2.5"
    if "qwen" in l and ("32b" in l or "qwen2.5-32" in l):
        return "Qwen 32B"
    if "deepseek" in l and ("v4-flash" in l or "deepseek-flash" in l):
        return "DeepSeek V4 Flash"
    return s


def _dataset_label(value: str) -> str:
    s = str(value).lower()
    if "aryl" in s and "ext" not in s:
        return "Buchwald–Hartwig"
    if "direct_ext" in s or "extended" in s:
        return "Direct arylation (extended)"
    if "direct" in s:
        return "Direct arylation"
    return str(value)


def load_rho() -> pd.DataFrame:
    """Load rho rows and retain the requested model panel.

    The current rho table may have one row per prior replicate or one row per
    model/dataset/temperature.  We retain every available row so the plot
    faithfully shows the observed point cloud; the mean is calculated within
    model after pooling datasets equally.
    """
    df = _read_csv("model_temperature_prior_rho.csv")
    if df.empty:
        raise FileNotFoundError(SUP / "model_temperature_prior_rho.csv")
    mc = _find(df, "model")
    dc = _find(df, "dataset")
    rc = _find(df, "rho")
    if not (mc and dc and rc):
        raise ValueError(f"rho table lacks model/dataset/rho columns: {list(df.columns)}")
    out = df.copy()
    out["plot_model"] = out[mc].map(_model_label)
    out["plot_dataset"] = out[dc].map(_dataset_label)
    out["rho_value"] = pd.to_numeric(out[rc], errors="coerce")
    # Use the default screening temperature where it is available.  If a
    # model has no temperature field, keep all rows.
    tc = _find(df, "temperature")
    if tc:
        t = pd.to_numeric(df[tc], errors="coerce")
        keep = (t - 0.2).abs() < 1e-8
        if keep.any():
            out = out.loc[keep].copy()
    out = out[out.plot_model.isin(MODEL_ORDER) & out.rho_value.notna()].copy()
    # Complete the requested six-model panel with the earlier A3 rho tables.
    # These tables share the same three A3 tasks (buchwald_sub4, suzuki,
    # edbo_aryl); the current temperature table supplies Kimi and Qwen-32B.
    out = out[out.plot_model.isin(["Kimi K2.6", "Qwen 32B"])].copy()
    a3 = _read_csv("a3_multimodel_rho.csv")
    if not a3.empty:
        a3 = a3[a3["dataset"].isin(["buchwald_sub4", "suzuki", "edbo_aryl"])].copy()
        for col, label in [("DeepSeek-v4-flash", "DeepSeek V4 Flash"),
                           ("Qwen2.5-72B-Instruct", "Qwen 32B"),
                           ("GLM-5.2", "GLM-5.2"),
                           ("MiniMax-M2.5", "MiniMax-M2.5")]:
            if col in a3.columns:
                z = pd.DataFrame({"plot_model": label,
                                  "plot_dataset": a3["dataset"].map(_dataset_label),
                                  "rho_value": pd.to_numeric(a3[col], errors="coerce")})
                # Keep the named Qwen-32B source from the current table and
                # use the A3 table only for the other model families.
                if label != "Qwen 32B":
                    out = pd.concat([out, z], ignore_index=True)
    si = _read_csv("a3_rho_intern-s1.csv")
    if not si.empty and "rho_intern-s1" in si.columns:
        out = pd.concat([out, pd.DataFrame({"plot_model": "Intern-S1",
                                            "plot_dataset": si["dataset"].map(_dataset_label),
                                            "rho_value": pd.to_numeric(si["rho_intern-s1"], errors="coerce")})], ignore_index=True)
    out = out.groupby(["plot_model", "plot_dataset"], as_index=False).rho_value.mean()
    if out.empty:
        raise ValueError("No requested models found in rho table. Run the model screen first.")
    return out


def plot_rho(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    labels, means, spreads = [], [], []
    for m in MODEL_ORDER:
        sub = df[df.plot_model == m]
        if sub.empty:
            continue
        dmean = sub.groupby("plot_dataset", as_index=False).rho_value.mean().rho_value
        labels.append(m); means.append(float(dmean.mean())); spreads.append(float(dmean.std(ddof=1)) if len(dmean) > 1 else 0.0)
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=spreads, capsize=4, width=.68, color=COLORS["DeepSeek"], alpha=.82,
           edgecolor="#C96555", linewidth=.75, error_kw={"elinewidth": 1.25, "capthick": 1.25, "ecolor": "#93483D"})
    ax.axhline(0, color="#777777", lw=.8, ls="--")
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.set_ylabel("Mean Spearman ρ")
    ax.set_title("Prior–objective agreement across reaction datasets", pad=10)
    ax.grid(axis="y", color="#D9DEE5", lw=.8, alpha=.8); ax.set_axisbelow(True)
    ax.text(.99, .98, "bar: mean across datasets\\nerror bar: dataset SD", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color="#555555")
    fig.tight_layout(); fig.savefig(OUT / "fig_model_rho_comparison.png", dpi=320, bbox_inches="tight"); fig.savefig(OUT / "fig_model_rho_comparison.pdf", bbox_inches="tight"); plt.close(fig)


def load_first_query() -> pd.DataFrame:
    """Load first-query values from downstream tables.

    We prefer a dedicated first-query column.  Otherwise the first checkpoint
    (round 1) is used.  The routine is deliberately schema-tolerant so it can
    consume both the old and new exports in this repository.
    """
    candidates = ["model_downstream_checkpoints.csv", "model_prior_replicate_summary.csv", "summary_metrics_paper_datasets.csv", "summary_metrics_temperature_rank_ri10.csv"]
    df = next((x for x in (_read_csv(n) for n in candidates) if not x.empty), pd.DataFrame())
    if df.empty:
        raise FileNotFoundError("No downstream summary CSV found")
    mc = _find(df, "model")
    if not mc:
        raise ValueError(f"downstream table lacks model column: {list(df.columns)}")
    # dataset column is optional in a fully aggregated table.
    dc = _find(df, "dataset")
    out = df.copy()
    out["plot_model_raw"] = out[mc].astype(str)
    out["plot_model"] = out["plot_model_raw"].map(_model_label)
    if dc:
        out["plot_dataset"] = out[dc].map(_dataset_label)
    else:
        out["plot_dataset"] = "macro mean"
    # Identify a first-query or first-active-yield column.
    value = None
    for c in df.columns:
        n = _norm(c)
        if ("first" in n and ("yield" in n or "active" in n or "query" in n)) or n in {"yfirst", "firstactive"}:
            value = c; break
    if value is None:
        # Model-screening summary format: paired first-query improvement.
        for c in df.columns:
            n = _norm(c)
            if "mean" in n and "delta" in n and ("across" in n or "prior" in n):
                value = c; break
    if value is None:
        # checkpoint format: select round 1 and use the best-so-far/yield col.
        rc = _find(df, "round") or _find(df, "iteration")
        if rc:
            out = out[pd.to_numeric(out[rc], errors="coerce") == 1].copy()
        for c in df.columns:
            n = _norm(c)
            if any(k in n for k in ("bestyield", "best", "yield")) and "auc" not in n:
                value = c; break
    if value is None:
        raise ValueError(f"Cannot identify first-query value in: {list(df.columns)}")
    out["first_value"] = pd.to_numeric(out[value], errors="coerce")
    out = out[out.first_value.notna()]
    return out


def _scale_from_name(raw: str) -> float | None:
    s = str(raw).lower().replace("a", "")
    # Qwen2.5 labels: 7B/14B/32B/72B; Qwen3.5-122B-A10B uses total 122B.
    m = re.search(r"(?:-|/)(\d+(?:\.\d+)?)b", s)
    return float(m.group(1)) if m else None


def plot_scale(df: pd.DataFrame, family: str, title: str, outfile: str) -> None:
    if family == "Qwen":
        mask = df.plot_model_raw.str.contains("qwen2\.5", case=False, regex=True) & df.plot_model_raw.str.contains(r"(?:7|14|32|72|122)b", case=False, regex=True)
    else:
        mask = df.plot_model_raw.str.contains("deepseek", case=False) & df.plot_model_raw.str.contains(r"(?:v4|v3\.2|v3\.1)", case=False, regex=True)
    sub = df.loc[mask].copy()
    sub = sub[~sub.plot_dataset.astype(str).str.contains("ALL_EQUAL|macro", case=False, regex=True, na=False)].copy()
    sub["scale_b"] = sub.plot_model_raw.map(_scale_from_name)
    sub = sub[sub.scale_b.notna()]
    if sub.empty:
        raise ValueError(f"No {family} scale rows found in downstream CSV")
    # Equal-weight datasets and seeds before plotting each size.
    group_cols = ["scale_b", "plot_dataset"]
    if "seed" in sub.columns:
        group_cols.append("seed")
    agg = sub.groupby(group_cols, as_index=False).first_value.mean()
    summary = agg.groupby("scale_b", as_index=False).first_value.agg(["mean", "std", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    rng = np.random.default_rng(29 if family == "Qwen" else 31)
    for _, r in agg.iterrows():
        x = r.scale_b + rng.uniform(-0.035 * max(summary.scale_b), 0.035 * max(summary.scale_b))
        ax.scatter(x, r.first_value, s=27, alpha=0.45, color=COLORS[family], edgecolors="white", linewidths=.35)
    ax.plot(summary.scale_b, summary["mean"], color=COLORS[family], lw=2.2, marker="o", ms=6, zorder=3)
    ax.fill_between(summary.scale_b, summary["mean"] - summary["std"].fillna(0), summary["mean"] + summary["std"].fillna(0), color=COLORS[family], alpha=.15, linewidth=0)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Model size (B parameters; total parameters where reported; log scale)")
    ax.set_ylabel("First-query objective / percentile")
    ax.set_title(title, pad=10)
    ax.grid(axis="y", color="#D9DEE5", lw=.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / (outfile + ".png"), dpi=320, bbox_inches="tight")
    fig.savefig(OUT / (outfile + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def load_deepseek_first_query() -> pd.DataFrame:
    rows = []
    for p in sorted(SUP.glob("summary_metrics_model_*.csv")):
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        if not {"model", "dataset", "metric", "mean"}.issubset(d.columns):
            continue
        d = d[d["model"].astype(str).str.contains("deepseek", case=False, na=False)].copy()
        d = d[d["metric"].astype(str).str.contains("initial_round_found_best|first", case=False, regex=True, na=False)]
        if d.empty:
            continue
        d["plot_model_raw"] = d["model"].astype(str)
        d["first_value"] = pd.to_numeric(d["mean"], errors="coerce")
        d["plot_dataset"] = d["dataset"].map(_dataset_label)
        rows.append(d[["plot_model_raw", "first_value", "plot_dataset"]])
    if not rows:
        return pd.DataFrame(columns=["plot_model_raw", "first_value", "plot_dataset"])
    out = pd.concat(rows, ignore_index=True)
    # Collapse duplicate temperature/replicate exports by model and dataset.
    return out.groupby(["plot_model_raw", "plot_dataset"], as_index=False).first_value.mean()


def plot_deepseek_series(df: pd.DataFrame) -> None:
    if df.empty:
        print("No DeepSeek first-query summary files found; skipped DeepSeek plot")
        return
    order = [
        ("deepseek-v3.2", "DeepSeek V3.2"),
        ("deepseek-v4-flash", "DeepSeek V4 Flash"),
        ("deepseek-flash", "DeepSeek V4.1 Flash"),
        ("deepseek-v4-pro", "DeepSeek V4 Pro"),
    ]
    labels, vals = [], []
    for key, label in order:
        if key == "deepseek-flash":
            sub = df[df.plot_model_raw.str.lower().str.contains("deepseek-flash__temp0p2__nothink__ensemble5", na=False)]
        else:
            sub = df[df.plot_model_raw.str.lower().str.contains(key, na=False)]
            sub = sub[sub.plot_model_raw.str.lower().str.contains("__temp0p2__nothink", na=False)]
            sub = sub[~sub.plot_model_raw.str.lower().str.contains("bs8|ensemble", regex=True, na=False)]
        if sub.empty:
            continue
        labels.append(label)
        vals.append(sub.groupby("plot_dataset").first_value.mean().mean())
    if not vals:
        print("No recognized DeepSeek series labels found; skipped DeepSeek plot")
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    x = np.arange(len(vals))
    for i, label in enumerate(labels):
        raw = df[df.plot_model_raw.str.lower().str.contains(label.lower().replace(" ", "-"), na=False)]
        if raw.empty:
            # Match by the canonical order key instead.
            key = order[i][0]
            raw = df[df.plot_model_raw.str.lower().str.contains(key, na=False)]
        ax.scatter(np.full(len(raw), i) + np.random.default_rng(41+i).uniform(-.14,.14,len(raw)), raw.first_value, s=42, alpha=.58, color=COLORS["DeepSeek"], edgecolors="white", linewidths=.35)
    ax.plot(x, vals, color=COLORS["DeepSeek"], marker="o", lw=2.2, ms=6)
    ax.set_xticks(x, labels, rotation=16, ha="right")
    ax.set_ylabel("First-query objective / percentile")
    ax.set_xlabel("DeepSeek model series (ordered by released family; size not reported consistently)")
    ax.set_title("DeepSeek family: first-query performance across available models", pad=10)
    ax.grid(axis="y", color="#D9DEE5", lw=.8); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "fig_deepseek_scale_first_query.png", dpi=320, bbox_inches="tight")
    fig.savefig(OUT / "fig_deepseek_scale_first_query.pdf", bbox_inches="tight")
    plt.close(fig)

def load_seed_first_query() -> pd.DataFrame:
    import torch
    rows = []
    base = SUP / "model_ablation_rank_ri10"
    for p in base.glob("*/*/seed_*.pt"):
        try:
            z = torch.load(p, map_location="cpu", weights_only=False)
            tr = z.get("trajectory", [])
            if not tr:
                continue
            first = tr[0]
            rows.append({"model_raw": str(z.get("model", p.parent.parent.name)),
                         "dataset": str(z.get("dataset", p.parent.name)),
                         "seed": int(z.get("seed", p.stem.split("_")[-1])),
                         "first_value": float(first.get("observed_yield"))})
        except Exception:
            continue
    return pd.DataFrame(rows)


def plot_qwen_seed_scale(df: pd.DataFrame) -> None:
    q = df[df.model_raw.str.contains("model-qwen-qwen2.5-", case=False, na=False)].copy()
    names = [("7b", "Qwen 7B", 3), ("14b", "Qwen 14B", 4), ("32b", "Qwen 32B", 5), ("72b", "Qwen 72B", 6)]
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    for dataset in DATASET_ORDER:
        xs, mus, sds = [], [], []
        for key, label, xpos in names:
            sub = q[(q.model_raw.str.lower().str.contains(key, na=False)) &
                    (q.dataset.map(_dataset_label) == dataset)]
            if sub.empty:
                continue
            xs.append(xpos)
            mus.append(sub.first_value.mean())
            sds.append(sub.first_value.std(ddof=1))
        if not xs:
            continue
        xs, mus, sds = np.asarray(xs), np.asarray(mus), np.asarray(sds)
        color = DATASET_COLORS[dataset]
        ax.plot(xs, mus, color=color, lw=2.4, marker="o", ms=6,
                label=dataset, zorder=3)
        ax.fill_between(xs, mus - sds, mus + sds, color=color,
                        alpha=.12, linewidth=0)
    ax.set_xticks([3, 4, 5, 6], ["3", "4", "5", "6"])
    ax.set_xlabel(r"log$_2$(model size in B; rounded scale bins)")
    ax.set_ylabel("Mean first-query observed yield")
    ax.set_title("Qwen2.5: first-query yield across model scales", pad=10)
    ax.grid(axis="y", color="#D9DEE5", lw=.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="best", title="Dataset")
    ax.text(.99, .02, "shaded bands: ±1 SD across seeds",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.5, color="#666666")
    fig.tight_layout()
    fig.savefig(OUT / "fig_qwen_scale_first_query.png", dpi=320, bbox_inches="tight")
    fig.savefig(OUT / "fig_qwen_scale_first_query.pdf", bbox_inches="tight")
    plt.close(fig)

def plot_deepseek_seed_series(df: pd.DataFrame) -> None:
    d = df[df.model_raw.str.contains("deepseek", case=False, na=False)].copy()
    order = [("v4-flash__temp0p2__nothink", "V4 Flash (284B)", 284),
             ("deepseek-flash__temp0p2__nothink__ensemble5", "V4.1 Flash (552B)", 552),
             ("v3.2__temp0p2__nothink", "V3.2 (671B)", 671),
             ("v4-pro__temp0p2__nothink", "V4 Pro (1.6T)", 1600)]
    rows = []
    for key, label, size in order:
        sub = d[d.model_raw.str.lower().str.contains(key, na=False)]
        if key != "deepseek-flash__temp0p2__nothink__ensemble5":
            sub = sub[~sub.model_raw.str.lower().str.contains(
                "bs8|ensemble", regex=True, na=False)]
        if not sub.empty:
            rows.append((label, size, sub))
    rows.sort(key=lambda z: z[1])
    if not rows:
        return
    x = np.log2([r[1] for r in rows])
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    for dataset in DATASET_ORDER:
        mus, sds = [], []
        for _, _, sub in rows:
            dsub = sub[sub.dataset.map(_dataset_label) == dataset]
            mus.append(dsub.first_value.mean() if not dsub.empty else np.nan)
            sds.append(dsub.first_value.std(ddof=1) if len(dsub) > 1 else 0.0)
        mus, sds = np.asarray(mus), np.asarray(sds)
        valid = np.isfinite(mus)
        if not valid.any():
            continue
        color = DATASET_COLORS[dataset]
        ax.plot(x[valid], mus[valid], color=color, lw=2.4, marker="o",
                ms=6, label=dataset, zorder=3)
        ax.fill_between(x[valid], mus[valid] - sds[valid],
                        mus[valid] + sds[valid], color=color,
                        alpha=.12, linewidth=0)
    ax.set_xticks(x, [r[0] for r in rows], rotation=14, ha="right")
    ax.set_xlabel(r"log$_2$(total/backbone parameters; B)")
    ax.set_ylabel("Mean first-query observed yield")
    ax.set_title("DeepSeek: first-query yield across model scales", pad=10)
    ax.grid(axis="y", color="#D9DEE5", lw=.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="best", title="Dataset")
    ax.text(.99, .02, "shaded bands: ±1 SD across seeds",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.5, color="#666666")
    fig.tight_layout()
    fig.savefig(OUT / "fig_deepseek_scale_first_query.png", dpi=320, bbox_inches="tight")
    fig.savefig(OUT / "fig_deepseek_scale_first_query.pdf", bbox_inches="tight")
    plt.close(fig)

def plot_temperature_first_query() -> None:
    p = SUP / "summary_metrics_temperature_rank_ri10.csv"
    if not p.exists():
        print("Temperature downstream summary not found")
        return
    d = pd.read_csv(p)
    d = d[d.metric.astype(str).eq("initial_round_found_best")].copy()
    if d.empty: return
    g = d.groupby("temperature")
    x = np.array(sorted(g.groups), dtype=float)
    mu = np.array([g.get_group(t)["mean"].mean() for t in x])
    # Pool between-dataset and within-seed variation for the shaded band.
    sd = np.array([np.sqrt(np.mean(g.get_group(t)["std"].to_numpy()**2 + (g.get_group(t)["mean"].to_numpy()-g.get_group(t)["mean"].mean())**2)) for t in x])
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    if len(x) >= 3:
        try:
            from scipy.interpolate import PchipInterpolator
            xd = np.linspace(x.min(), x.max(), 300)
            mfun = PchipInterpolator(x, mu); lfun = PchipInterpolator(x, mu-sd); ufun = PchipInterpolator(x, mu+sd)
            ys, lo, hi = mfun(xd), lfun(xd), ufun(xd)
        except Exception:
            xd = np.linspace(x.min(), x.max(), 300); ys=np.interp(xd,x,mu); lo=np.interp(xd,x,mu-sd); hi=np.interp(xd,x,mu+sd)
    else:
        xd=x; ys=mu; lo=mu-sd; hi=mu+sd
    ax.plot(xd, ys, color=COLORS["DeepSeek"], lw=2.5, label="mean first-query yield")
    ax.set_xlabel("Temperature")
    ax.set_ylabel("Mean first-query observed yield")
    ax.set_title("Temperature sensitivity of first-query yield", pad=10)
    ax.set_xticks(x, [f"{t:g}" for t in x])
    ax.grid(axis="y", color="#D9DEE5", lw=.8); ax.set_axisbelow(True); ax.legend(frameon=False, loc="best")
    ax.text(.99,.03,f"n={len(x)} tested temperatures",transform=ax.transAxes,ha="right",va="bottom",fontsize=9,color="#666666")
    fig.tight_layout(); fig.savefig(OUT / "fig_temperature_first_query_curve.png",dpi=320,bbox_inches="tight"); fig.savefig(OUT / "fig_temperature_first_query_curve_noshade.pdf",bbox_inches="tight"); plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    rho = load_rho(); plot_rho(rho)
    seed = load_seed_first_query()
    plot_qwen_seed_scale(seed)
    plot_deepseek_seed_series(seed)
    plot_temperature_first_query()
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()









