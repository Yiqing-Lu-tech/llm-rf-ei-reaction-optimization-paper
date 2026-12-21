"""Create the six manuscript overview figures (Fig. 2--Fig. 6).

All panels are generated from the saved CSV/PT results.  The script uses one
visual language throughout: purple/indigo for structure and domain context,
coral for the LLM-prior method, slate for RF--EI, and green/blue accents for
the external validation domains.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib_cache"))

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, RegularPolygon
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, t

ROOT = Path(__file__).resolve().parents[3]
SUB = ROOT / "submission"
CODE = SUB / "code"
SUP = SUB / "results" / "supporting"
FIG = SUB / "fig"
sys.path.insert(0, str(CODE / "scripts"))
from cross_domain_common import load_task  # noqa: E402

# Reference-like palette: deep purple/orange, with muted backgrounds.
INK = "#24223A"
PURPLE = "#5B2A86"
PURPLE_DARK = "#3C1F5A"
PURPLE_LIGHT = "#E8DDF2"
CORAL = "#E76F51"
ORANGE = "#F28E2B"
ORANGE_LIGHT = "#FBE5DE"
SLATE = "#667085"
SLATE_LIGHT = "#E9EDF3"
GREEN = "#4FAF7B"
GREEN_LIGHT = "#DCEFE3"
BLUE = "#4C78A8"
BLUE_LIGHT = "#DDE8F4"
GOLD = "#D9A441"
GRID = "#E6E4EA"
PALE = "#FAF9FC"

DOMAIN_COLORS = {
    "Reaction": PURPLE,
    "Catalysis": GREEN,
    "Materials": ORANGE,
    "Molecular design": CORAL,
    "Semiconductor": BLUE,
}

NINE = [
    "edbo_aryl", "edbo_direct", "edbo_direct_ext", "oer", "perovskites",
    "photoswitch", "matbench_expt_gap", "matbench_mp_gap", "jarvis_2d_gap",
]
LABEL = {
    "edbo_aryl": "Buchwald–Hartwig",
    "edbo_direct": "Direct arylation",
    "edbo_direct_ext": "Direct arylation ext.",
    "oer": "OER catalyst",
    "perovskites": "Perovskites",
    "photoswitch": "Photoswitch",
    "matbench_expt_gap": "Matbench expt gap",
    "matbench_mp_gap": "Matbench MP gap",
    "jarvis_2d_gap": "JARVIS 2D gap",
}
DOMAIN = {
    "edbo_aryl": "Reaction", "edbo_direct": "Reaction", "edbo_direct_ext": "Reaction",
    "oer": "Catalysis", "perovskites": "Materials", "photoswitch": "Molecular design",
    "matbench_expt_gap": "Semiconductor", "matbench_mp_gap": "Semiconductor", "jarvis_2d_gap": "Semiconductor",
}


def style() -> None:
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 9.5, "axes.titlesize": 11,
        "axes.labelsize": 9.5, "axes.edgecolor": INK, "axes.linewidth": .8,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def clean(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.5, length=3)


def letter(ax: plt.Axes, s: str) -> None:
    ax.text(-0.08, 1.04, s, transform=ax.transAxes, fontsize=14,
            fontweight="bold", va="top", color=INK)


def save(fig: plt.Figure, stem: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{stem}.png", dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pct(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, float)
    return 100.0 * (rankdata(values, method="average") - 1) / max(len(values) - 1, 1)


def reaction_objective(name: str) -> np.ndarray:
    p = ROOT / "paper_datasets" / name / f"{name}_test.csv"
    return pd.read_csv(p)["yield"].to_numpy(float)


def external_objective(name: str) -> np.ndarray:
    task = load_task(name)
    return np.asarray(task.utility, float)


def add_tile(ax, x, color, title, names, glyph):
    tile = FancyBboxPatch((x, .17), .185, .68, boxstyle="round,pad=.012,rounding_size=.025",
                          facecolor="white", edgecolor=color, lw=1.2)
    ax.add_patch(tile)
    ax.add_patch(Circle((x+.03, .69), .022, facecolor=color, edgecolor="none"))
    ax.text(x+.03, .69, glyph, ha="center", va="center", fontsize=9, color="white", fontweight="bold")
    ax.text(x+.062, .71, title, fontsize=8.4, fontweight="bold", va="center", color=INK)
    ax.text(x+.03, .54, names, fontsize=7.0, va="top", linespacing=1.45, color="#58566B")


def fig2() -> None:
    """Domain portfolio, representation matrix and normalized objective ridges."""
    fig = plt.figure(figsize=(16.2, 5.0), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.4, 1.25], wspace=.25)
    # A: information tiles.
    ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); letter(ax, "a")
    ax.set_title("Domain portfolio", loc="left", pad=4, fontweight="bold")
    tiles = [
        (PURPLE, "Reaction optimization", "Buchwald–Hartwig\nDirect arylation\nDirect arylation ext.", "R"),
        (GREEN, "Catalysis", "OER catalyst", "C"),
        (ORANGE, "Materials", "Perovskites", "M"),
        (CORAL, "Molecular design", "Photoswitch", "D"),
        (BLUE, "Semiconductor", "Matbench expt gap\nMatbench MP gap\nJARVIS 2D gap", "S"),
    ]
    for i, (c, t0, n, g) in enumerate(tiles): add_tile(ax, .015 + i*.195, c, t0, n, g)
    ax.text(.02, .05, "Nine benchmark tasks; names are abbreviated in later panels.", fontsize=7.6, color="#777486")

    # B: matrix.
    ax = fig.add_subplot(gs[0, 1]); letter(ax, "b")
    ax.set_title("Variable type and representation", loc="left", pad=4, fontweight="bold")
    rows = [LABEL[x] for x in NINE]
    cols = ["Molecular\ncomponents", "Continuous\nparameters", "Composition /\nelements", "Categorical\nscientific vars.", "Objective"]
    mat = np.array([
        [1,0,0,1,1], [1,1,0,1,1], [1,1,0,1,1], [0,1,0,1,1], [0,0,1,1,1],
        [1,0,0,0,1], [0,0,1,1,1], [0,0,1,1,1], [0,0,1,1,1],
    ])
    cmap = LinearSegmentedColormap.from_list("presence", ["#F5F3F8", PURPLE_LIGHT, PURPLE])
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=7.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=7.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, "●" if mat[i,j] else "–", ha="center", va="center", fontsize=10,
                    color=PURPLE_DARK if mat[i,j] else "#A4A0B1")
    ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True); ax.set_yticks(np.arange(-.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", bottom=False, left=False)
    ax.text(0, -1.55, "Encoding", fontsize=8, fontweight="bold", color=INK)
    ax.text(.0, -1.10, "molecular → descriptors + fingerprint", fontsize=7.2, color="#5D5A6D")
    ax.text(2.1, -1.10, "continuous → normalized value", fontsize=7.2, color="#5D5A6D")
    ax.text(3.55, -1.10, "composition → element descriptors", fontsize=7.2, color="#5D5A6D")
    ax.set_ylim(8.7, -0.5)

    # C: ridgelines.
    ax = fig.add_subplot(gs[0, 2]); letter(ax, "c")
    ax.set_title("Objective distribution overview", loc="left", pad=4, fontweight="bold")
    x = np.linspace(0, 100, 201)
    for i, name in enumerate(NINE):
        vals = pct(reaction_objective(name) if name.startswith("edbo_") else external_objective(name))
        h, _ = np.histogram(vals, bins=np.linspace(0,100,61), density=True)
        h = np.convolve(h, np.ones(5)/5, mode="same")
        h = h / max(h.max(), 1e-9) * .62
        centers = np.linspace(.83, 99.17, len(h))
        base = len(NINE)-1-i
        color = DOMAIN_COLORS[DOMAIN[name]]
        ax.fill_between(centers, base, base+h, color=color, alpha=.22, lw=0)
        ax.plot(centers, base+h, color=color, lw=1.2)
        ax.text(-2.5, base+.12, LABEL[name], ha="right", va="center", fontsize=7.0)
        ax.text(101.5, base+.11, f"n={len(vals):,}", ha="left", va="center", fontsize=7.0, color="#777486")
        ax.axhline(base, color="#ECEAF0", lw=.6)
    ax.set_xlim(-42, 115); ax.set_ylim(-.15, 8.8); ax.set_yticks([]); ax.set_xlabel("Normalized objective percentile (0–100)")
    clean(ax, "x")
    ax.text(.98, .04, "higher = better", transform=ax.transAxes, ha="right", fontsize=7.5, color="#777486")
    save(fig, "fig2_domain_representation_objective")


def fig3() -> None:
    """Model screen, temperature screen and RF-versus-GP backbone selection."""
    fig = plt.figure(figsize=(16.2, 4.7), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 1.0], wspace=.3)
    # A model heatmap using the comparable five-prior first-query screen.
    ax = fig.add_subplot(gs[0,0]); letter(ax, "a"); ax.set_title("LLM screening", loc="left", pad=4, fontweight="bold")
    model_order = ["deepseek", "qwen", "kimi", "deepseek_v32"]
    model_names = {"deepseek":"DeepSeek V4-Flash", "qwen":"Qwen 3.6-27B", "kimi":"Kimi K2.6", "deepseek_v32":"DeepSeek V3.2"}
    d = pd.read_csv(SUP / "model_prior_replicate_summary.csv")
    d = d[(d.level=="dataset") & d.model_key.isin(model_order) & d.dataset.isin(["edbo_aryl","edbo_direct","edbo_direct_ext"])]
    mm = d.pivot(index="model_key", columns="dataset", values="mean_delta_across_5_priors").reindex(model_order)
    vals = mm[["edbo_aryl","edbo_direct","edbo_direct_ext"]].to_numpy(float)
    lim = max(abs(np.nanmin(vals)), abs(np.nanmax(vals)))
    im = ax.imshow(vals, cmap=LinearSegmentedColormap.from_list("div", [BLUE, "#F8F7F4", CORAL]), norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels(["Buchwald–\nHartwig", "Direct\narylation", "Direct aryl.\next."])
    ax.set_yticks(range(4)); ax.set_yticklabels([model_names[x] for x in model_order])
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i,j]:+.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(vals[i,j])>.55*lim else INK)
    ax.set_xlabel("Development reaction task"); ax.set_ylabel("Model")
    cbar = fig.colorbar(im, ax=ax, fraction=.045, pad=.03); cbar.set_label("First-query gain (pp)", fontsize=8); cbar.ax.tick_params(labelsize=7)

    # B temperature line.
    ax = fig.add_subplot(gs[0,1]); letter(ax, "b"); ax.set_title("Temperature screening", loc="left", pad=4, fontweight="bold")
    temp = pd.read_csv(SUP / "summary_metrics_temperature_rank_ri10.csv")
    temp = temp[(temp.metric=="auc_best_so_far") & temp.dataset.isin(["edbo_aryl","edbo_direct","edbo_direct_ext"])][["dataset","temperature","mean"]]
    main = pd.read_csv(SUP / "summary_metrics_decay_rank_w04_tau8.csv")
    main = main[(main.metric=="auc_best_so_far") & main.dataset.isin(["edbo_aryl","edbo_direct","edbo_direct_ext"])][["dataset","mean"]].assign(temperature=.2)
    temp = pd.concat([temp, main], ignore_index=True)
    base = pd.read_csv(SUP / "summary_metrics_paper_datasets.csv")
    base = base[(base.method=="RF+EI (ri10)") & (base.metric=="auc_best_so_far")][["dataset","mean"]].rename(columns={"mean":"rf"})
    temp = temp.merge(base, on="dataset"); temp["delta"] = temp["mean"]-temp["rf"]
    cols = {"edbo_aryl":CORAL,"edbo_direct":PURPLE,"edbo_direct_ext":GREEN}; labs={"edbo_aryl":"Buchwald–Hartwig","edbo_direct":"Direct arylation","edbo_direct_ext":"Extended"}
    for name,g in temp.groupby("dataset"):
        g=g.sort_values("temperature"); ax.plot(g.temperature,g.delta,"o-",lw=1.8,ms=4.5,color=cols[name],label=labs[name])
    av=temp.groupby("temperature",as_index=False).delta.mean(); ax.plot(av.temperature,av.delta,"D--",lw=1.8,ms=4,color=INK,label="Equal-task mean")
    ax.axhline(0,color=SLATE,lw=.8,ls="--"); ax.axvline(.2,color=PURPLE_LIGHT,lw=5,alpha=.8,zorder=0)
    ax.set_xticks([.1,.2,.5,1.0]); ax.set_xlabel("Temperature"); ax.set_ylabel("ΔAUC (40 rounds) vs RF–EI")
    ax.legend(frameon=False, fontsize=7.4, loc="lower left"); clean(ax)

    # C RF versus GP, using the two tasks with a matching GP benchmark.
    ax = fig.add_subplot(gs[0,2]); letter(ax, "c"); ax.set_title("Data-driven backbone", loc="left", pad=4, fontweight="bold")
    gp = pd.read_csv(SUP / "summary_metrics_gp.csv"); gp=gp[(gp.method=="gp_ei") & (gp.metric=="auc_best_so_far")]
    rf = pd.read_csv(SUP / "summary_metrics_paper_baselines.csv"); rf=rf[(rf.method=="RF+EI (ri10)") & (rf.metric=="auc_best_so_far")]
    names=["Buchwald–Hartwig","Suzuki"]
    for i,(ds,lab) in enumerate(zip(["buchwald_sub4","suzuki"],names)):
        rv=float(rf[rf.dataset==ds]["mean"].iloc[0]); gv=float(gp[gp.dataset==ds]["mean"].iloc[0]);
        ax.plot([gv,rv],[i,i],color="#B6B1C1",lw=2.2,zorder=1)
        ax.scatter(gv,i,s=48,color=BLUE,edgecolor="white",lw=.7,zorder=2); ax.scatter(rv,i,s=48,color=CORAL,edgecolor="white",lw=.7,zorder=2)
        ax.text(gv,i+.18,f"{gv:.1f}",ha="center",fontsize=7); ax.text(rv,i-.23,f"{rv:.1f}",ha="center",fontsize=7)
    ax.set_yticks(range(2)); ax.set_yticklabels(names); ax.set_xlabel("40-round AUC percentile")
    ax.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=CORAL,label="RF–EI",markersize=6),Line2D([0],[0],marker="o",color="none",markerfacecolor=BLUE,label="GP–EI",markersize=6)],frameon=False,fontsize=8,loc="lower right")
    ax.text(.02,-.19,"RF–EI retained as the data-driven backbone",transform=ax.transAxes,fontsize=8,color="#777486")
    clean(ax,"x")
    save(fig, "fig3_model_temperature_backbone")


def load_reaction_traj(dataset: str, method: str) -> pd.DataFrame:
    method_dir = "rf_ei" if method=="rf_ei" else "rf_llm_decay_rank_w04_tau8"
    base = SUP / "paper_datasets" / method_dir / dataset
    target = reaction_objective(dataset)
    pcts = pct(target)
    rows=[]
    for f in sorted(base.glob("seed_*.pt")):
        x=torch.load(f,map_location="cpu",weights_only=False); seed=int(x["seed"])
        tr=sorted(x["trajectory"],key=lambda z:int(z["step"]))
        best=[]; query=[]
        for z in tr[:40]:
            q=float(z["observed_yield"]); idx=int(z["query_index"]); qv=float(pcts[idx])
            query.append(qv); best.append(float(pcts[idx]) if not best else max(best[-1],qv))
        for r,(q,b) in enumerate(zip(query,best),1): rows.append({"dataset":dataset,"method":method,"seed":seed,"round":r,"query_percentile":q,"best_percentile":b,"auc_percentile":float(np.mean(best[:r]))})
    return pd.DataFrame(rows)


def all_traj() -> pd.DataFrame:
    selected=NINE
    ext=[]
    for p in [SUP/"cross_domain"/"cross_domain_trajectories.csv", SUP/"cross_domain_additional"/"cross_domain_trajectories.csv"]:
        if p.exists(): ext.append(pd.read_csv(p))
    ext=pd.concat(ext,ignore_index=True) if ext else pd.DataFrame()
    ext=ext[ext.dataset.isin(selected)]
    rx=pd.concat([load_reaction_traj(x,m) for x in ["edbo_aryl","edbo_direct","edbo_direct_ext"] for m in ["rf_ei","rf_llm"]],ignore_index=True)
    return pd.concat([ext,rx],ignore_index=True)


def paired_summary(tr: pd.DataFrame) -> pd.DataFrame:
    out=[]
    for ds in NINE:
        e=tr[(tr.dataset==ds)&(tr.method=="rf_ei")].sort_values(["seed","round"])
        l=tr[(tr.dataset==ds)&(tr.method=="rf_llm")].sort_values(["seed","round"])
        a=e.merge(l,on=["seed","round"],suffixes=("_ei","_llm"))
        for metric,col,round0 in [("first","query_percentile",1),("auc5","auc_percentile",5),("auc10","auc_percentile",10)]:
            z=a[a["round"]==round0][f"{col}_llm"].to_numpy()-a[a["round"]==round0][f"{col}_ei"].to_numpy(); out.append({"dataset":ds,"metric":metric,"mean":float(np.mean(z)),"sd":float(np.std(z,ddof=1))})
        def t95(x):
            h=x.loc[x.best_percentile>=95,"round"]; return int(h.iloc[0]) if len(h) else 41
        ae=a.groupby("seed").apply(lambda x: t95(x[["round","best_percentile_ei"]].rename(columns={"best_percentile_ei":"best_percentile"})),include_groups=False)
        al=a.groupby("seed").apply(lambda x: t95(x[["round","best_percentile_llm"]].rename(columns={"best_percentile_llm":"best_percentile"})),include_groups=False)
        z=ae.to_numpy()-al.to_numpy(); out.append({"dataset":ds,"metric":"t95","mean":float(np.mean(z)),"sd":float(np.std(z,ddof=1))})
        z=a[a["round"]==40].best_percentile_llm.to_numpy()-a[a["round"]==40].best_percentile_ei.to_numpy(); out.append({"dataset":ds,"metric":"best","mean":float(np.mean(z)),"sd":float(np.std(z,ddof=1))})
    return pd.DataFrame(out)


def fig4_and_5() -> None:
    tr=all_traj(); sm=paired_summary(tr)
    # Fig 4: heatmap + distributions.
    fig=plt.figure(figsize=(16.2,5.8),constrained_layout=True); gs=fig.add_gridspec(1,2,width_ratios=[1.65,1],wspace=.28)
    ax=fig.add_subplot(gs[0,0]); letter(ax,"a"); ax.set_title("Early-search gain across domains",loc="left",pad=4,fontweight="bold")
    mat=sm[sm.metric.isin(["first","auc5","auc10"])].pivot(index="dataset",columns="metric",values="mean").reindex(NINE)[["first","auc5","auc10"]]
    vals=mat.to_numpy(float); lim=max(abs(np.nanmin(vals)),abs(np.nanmax(vals)),1)
    im=ax.imshow(vals,cmap=LinearSegmentedColormap.from_list("gain",[BLUE,"#F7F3ED",CORAL]),norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels(["First active\nquery","ΔAUC 1:5","ΔAUC 1:10"])
    ax.set_yticks(range(9)); ax.set_yticklabels([LABEL[x] for x in NINE])
    for i,ds in enumerate(NINE):
        for j,m in enumerate(["first","auc5","auc10"]):
            v=mat.loc[ds,m]; ax.text(j,i,f"{v:+.1f}",ha="center",va="center",fontsize=8,color="white" if abs(v)>.55*lim else INK)
        if i in [2,3,4,5]: ax.axhline(i+.5,color="white",lw=2)
    ax.set_xlabel("RF+LLM minus RF–EI (percentile points)"); cbar=fig.colorbar(im,ax=ax,fraction=.035,pad=.02); cbar.set_label("Positive = LLM gain",fontsize=8)
    # B: three compact distributions over nine task-level means.
    right=gs[0,1].subgridspec(3,1,hspace=.55)
    for k,m in enumerate(["first","auc5","auc10"]):
        a=fig.add_subplot(right[k,0]); letter(a, "b" if k==0 else "")
        vals=sm[sm.metric==m].set_index("dataset").reindex(NINE)["mean"].to_numpy(float)
        y=np.arange(9); colors=[DOMAIN_COLORS[DOMAIN[x]] for x in NINE]
        a.axvline(0,color=SLATE,lw=.8,ls="--"); a.hlines(y,0,vals,color="#D3CFDA",lw=1)
        a.scatter(vals,y,c=colors,s=26,zorder=3,edgecolor="white",lw=.4)
        a.set_yticks([]); a.set_xlabel({"first":"ΔFirst active query","auc5":"ΔAUC 1:5","auc10":"ΔAUC 1:10"}[m],fontsize=8)
        a.set_xlim(min(-5,np.nanmin(vals)-2),max(5,np.nanmax(vals)+2)); clean(a,"x")
    save(fig,"fig4_early_gain_matrix")

    # Fig 5: trajectories, t95 and final best.
    fig=plt.figure(figsize=(16.2,6.5),constrained_layout=True); gs=fig.add_gridspec(2,2,height_ratios=[1.45,1],width_ratios=[1.55,1],wspace=.28,hspace=.5)
    ax=fig.add_subplot(gs[0,:]); letter(ax,"a"); ax.set_title("Early-search advantage accumulates before RF–EI takes over",loc="left",pad=4,fontweight="bold")
    diffs=[]
    for ds in NINE:
        e=tr[(tr.dataset==ds)&(tr.method=="rf_ei")]; l=tr[(tr.dataset==ds)&(tr.method=="rf_llm")]
        z=e.merge(l,on=["seed","round"],suffixes=("_ei","_llm")); z["delta"]=z.auc_percentile_llm-z.auc_percentile_ei; z["dataset"]=ds; diffs.append(z[["dataset","seed","round","delta"]])
        ax.plot(z.groupby("round").delta.mean(),color=DOMAIN_COLORS[DOMAIN[ds]],alpha=.20,lw=.8)
    dif=pd.concat(diffs,ignore_index=True)
    for dom,g in dif.assign(domain=dif.dataset.map(DOMAIN)).groupby("domain"):
        q=g.groupby("round").delta.agg(["mean","std","count"]).reset_index(); se=q["std"].fillna(0)/np.sqrt(q["count"])
        ax.plot(q["round"],q["mean"],lw=2.7,color=DOMAIN_COLORS[dom],label=dom)
        ax.fill_between(q["round"],q["mean"]-se,q["mean"]+se,color=DOMAIN_COLORS[dom],alpha=.12,lw=0)
    ax.axhline(0,color=SLATE,lw=.8,ls="--"); ax.set_xlabel("Iteration"); ax.set_ylabel("ΔAUC 1:t (percentile points)"); ax.legend(frameon=False,ncol=5,fontsize=8,loc="upper left"); clean(ax)
    for idx,m in enumerate(["t95","best"]):
        ax=fig.add_subplot(gs[1,idx]); letter(ax,"b" if idx==0 else "c");
        s=sm[sm.metric==m].set_index("dataset").reindex(NINE); y=np.arange(9); vals=s["mean"].to_numpy(float); sd=s["sd"].to_numpy(float)
        colors=[DOMAIN_COLORS[DOMAIN[x]] for x in NINE]; ax.axvline(0,color=SLATE,lw=.8,ls="--")
        ax.errorbar(vals,y,xerr=1.96*sd/np.sqrt(20),fmt="none",ecolor="#AAA5B5",elinewidth=1,capsize=2,zorder=1)
        ax.scatter(vals,y,c=colors,s=28,edgecolor="white",lw=.5,zorder=2)
        ax.set_yticks(y); ax.set_yticklabels([LABEL[x] for x in NINE],fontsize=7.3); ax.invert_yaxis();
        ax.set_xlabel("Δt95 (rounds earlier)" if m=="t95" else "Δfinal best (percentile points)"); clean(ax,"x")
    save(fig,"fig5_auc_t95_best_summary")


def read_weight_summary() -> pd.DataFrame:
    d=pd.read_csv(SUP/"summary_metrics_weight_ablation_rank_ri10.csv")
    d["strategy"]=d.schedule.str.replace("exponential_tau8","decay",regex=False).str.replace("fixed","fixed",regex=False)+" "+d.config.str.replace("w0=","w=",regex=False)
    return d


def fig6() -> None:
    """Weight schedule schematic, strategy heatmaps and representative trajectory."""
    d=read_weight_summary(); tasks=["edbo_aryl","edbo_direct","edbo_direct_ext"]; tasklab=["Buchwald–Hartwig","Direct arylation","Extended"]
    base=pd.read_csv(SUP/"summary_metrics_paper_datasets.csv"); base=base[(base.method=="RF+EI (ri10)") & base.dataset.isin(tasks)]
    b_auc=base[base.metric=="auc_best_so_far"].set_index("dataset")["mean"]; b_t=base[base.metric=="t95"].set_index("dataset")["mean"]
    d["delta_auc"]=d.apply(lambda r: float(r["mean"])-float(b_auc[r["dataset"]]) if r.metric=="auc_best_so_far" else np.nan,axis=1)
    d["delta_t95"]=d.apply(lambda r: float(b_t[r["dataset"]])-float(r["mean"]) if r.metric=="t95" else np.nan,axis=1)
    # A schematic plus two heatmaps and one trajectory.
    fig=plt.figure(figsize=(16.2,6.2),constrained_layout=True); gs=fig.add_gridspec(2,3,width_ratios=[.95,1.05,1.35],height_ratios=[.65,1.35],wspace=.35,hspace=.55)
    ax=fig.add_subplot(gs[0,0]); letter(ax,"a"); ax.set_title("Weight schedules",loc="left",pad=4,fontweight="bold")
    r=np.arange(1,41); ax.plot(r,np.full(40,.2),color=BLUE,lw=1.8,label="fixed low")
    ax.plot(r,np.full(40,.8),color=CORAL,lw=1.8,label="fixed high")
    ax.plot(r,.4*np.exp(-(r-1)/8),color=PURPLE,lw=2.4,label="exponential decay")
    ax.set_xlabel("Iteration"); ax.set_ylabel("LLM weight"); ax.set_ylim(0,.95); ax.legend(frameon=False,fontsize=7.3,loc="center right"); clean(ax)
    # B heatmap 1: AUC40 gain.
    for col,metric,title,lab in [(1,"delta_auc","AUC performance","ΔAUC 40"),(2,"delta_t95","Convergence speed","Δt95 earlier")]:
        ax=fig.add_subplot(gs[0,col]); letter(ax,"b" if col==1 else "c"); ax.set_title(title,loc="left",pad=4,fontweight="bold")
        order=["fixed w=0.2","fixed w=0.4","fixed w=0.6","fixed w=0.8","decay w=0.2","decay w=0.4","decay w=0.6","decay w=0.8"]
        mm=d[d.metric==("auc_best_so_far" if metric=="delta_auc" else "t95")].pivot(index="strategy",columns="dataset",values=metric).reindex(order)[tasks]
        vals=mm.to_numpy(float); lim=max(abs(np.nanmin(vals)),abs(np.nanmax(vals)),.1); im=ax.imshow(vals,cmap=LinearSegmentedColormap.from_list("heat",[BLUE,"#F7F3ED",CORAL]),norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),aspect="auto")
        ax.set_xticks(range(3)); ax.set_xticklabels(tasklab,fontsize=7); ax.set_yticks(range(8)); ax.set_yticklabels(order,fontsize=7)
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]): ax.text(j,i,f"{vals[i,j]:+.1f}",ha="center",va="center",fontsize=7,color="white" if abs(vals[i,j])>.55*lim else INK)
        ax.set_xlabel(lab,fontsize=8); cbar=fig.colorbar(im,ax=ax,fraction=.04,pad=.03); cbar.ax.tick_params(labelsize=6)
    # D representative trajectory spans bottom right.
    ax=fig.add_subplot(gs[1,1:]); letter(ax,"d"); ax.set_title("Representative trajectory: direct arylation",loc="left",pad=4,fontweight="bold")
    task="edbo_direct"; raw=reaction_objective(task); pcts=pct(raw)
    configs=[("RF–EI",SUP/"paper_datasets"/"rf_ei"/task,SLATE),("fixed high",SUP/"weight_ablation_rank_ri10"/"fixed_w0p8"/task,CORAL),("decay",SUP/"weight_ablation_rank_ri10"/"exponential_tau8_w0p4"/task,PURPLE)]
    for lab,folder,c in configs:
        arr=[]
        for f in sorted(folder.glob("seed_*.pt")):
            x=torch.load(f,map_location="cpu",weights_only=False); best=[]
            for z in sorted(x["trajectory"],key=lambda q:int(q["step"]))[:40]: best.append(float(pcts[int(z["query_index"])] if not best else max(best[-1],float(pcts[int(z["query_index"])]))))
            arr.append(best)
        if not arr: continue
        aa=np.asarray(arr,float); m=aa.mean(0); se=aa.std(0,ddof=1)/np.sqrt(len(aa)); xx=np.arange(1,len(m)+1)
        ax.plot(xx,m,color=c,lw=2.2,label=lab); ax.fill_between(xx,m-se,m+se,color=c,alpha=.13,lw=0)
    ax.axhline(95,color=GOLD,lw=1,ls="--"); ax.set_xlabel("Iteration"); ax.set_ylabel("Best-so-far percentile"); ax.legend(frameon=False,fontsize=8,loc="lower right"); clean(ax)
    save(fig,"fig6_weight_schedule_ablation")


def main() -> None:
    style(); fig2(); fig3(); fig4_and_5(); fig6()
    print("Wrote Fig.2--Fig.6 to", FIG)


if __name__ == "__main__": main()




