"""Revised compact manuscript layouts for Fig.2, Fig.4, Fig.5 and Fig.6.

The layouts are deliberately information-dense and landscape-oriented.  They
reuse the saved paired trajectories and weight-ablation summaries; no image is
edited by hand.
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
from matplotlib.patches import FancyBboxPatch, Circle, RegularPolygon
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SUB = ROOT / "submission"
SUP = SUB / "results" / "supporting"
FIG = SUB / "fig"
sys.path.insert(0, str(SUB / "code" / "scripts"))
from make_six_manuscript_figures import (  # noqa: E402
    all_traj, external_objective, reaction_objective, pct, NINE, LABEL, DOMAIN,
)

INK = "#24223A"
PURPLE = "#542788"
PURPLE_LIGHT = "#E8DDF2"
CORAL = "#E76F51"
ORANGE = "#F28E2B"
SLATE = "#667085"
BLUE = "#4C78A8"
GREEN = "#4FAF7B"
GOLD = "#D9A441"
GRID = "#E8E6ED"
PALE = "#FBFAFD"
GROUPS = {
    "Chemical systems": ["edbo_aryl", "edbo_direct", "edbo_direct_ext", "oer"],
    "Molecular / functional materials": ["perovskites", "photoswitch"],
    "Electronic materials / semiconductors": ["matbench_expt_gap", "matbench_mp_gap", "jarvis_2d_gap"],
}
GROUP_COLORS = {"Chemical systems": PURPLE, "Molecular / functional materials": CORAL, "Electronic materials / semiconductors": BLUE}


def style() -> None:
    mpl.rcParams.update({"font.family": "Arial", "font.size": 9.2,
                         "axes.titlesize": 11, "axes.labelsize": 9.2,
                         "axes.edgecolor": INK, "axes.linewidth": .8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})


def clean(ax, grid="y"):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=.7); ax.set_axisbelow(True)
    ax.tick_params(labelsize=11.0, length=3)
    ax.xaxis.label.set_size(12.8); ax.yaxis.label.set_size(12.8); ax.title.set_size(14.0)


def letter(ax, value):
    if value:
        ax.text(-0.06, 1.04, value, transform=ax.transAxes, fontsize=14,
                fontweight="bold", color=INK, va="top")


def save(fig, stem):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{stem}.png", dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def objective_values(name):
    return pct(reaction_objective(name) if name.startswith("edbo_") else external_objective(name))


def add_group_module(ax, x, color, title, names, symbol):
    box = FancyBboxPatch((x, .20), .30, .64, boxstyle="round,pad=.014,rounding_size=.025",
                         facecolor="white", edgecolor=color, lw=1.25)
    ax.add_patch(box)
    ax.add_patch(Circle((x+.045, .72), .028, facecolor=color, edgecolor="none"))
    ax.text(x+.045, .72, symbol, ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    ax.text(x+.085, .73, title, fontsize=12.0, fontweight="bold", va="center", color=INK)
    ax.text(x+.035, .57, names, fontsize=11.5, color="#5D5A6D", va="top", linespacing=1.5)
    ax.text(x+.035, .225, f"{len(names.splitlines())} datasets", fontsize=10.0, color="#777486", va="center")


def fig2() -> None:
    """Compact landscape information figure: families, variables, and distributions."""
    fig=plt.figure(figsize=(18.4,7.8), constrained_layout=True)
    gs=fig.add_gridspec(2,6,height_ratios=[1.12,.88],hspace=.14,wspace=.07)
    # a: give the family cards half of the first row so their text remains inside the frame.
    ax=fig.add_subplot(gs[0,:3]); ax.axis("off"); letter(ax,"a")
    ax.set_title("Three benchmark families",loc="left",pad=3,fontweight="bold")
    add_group_module(ax,.02,PURPLE,"Chemical systems","Buchwald–Hartwig\nDirect arylation\nDirect arylation ext.\nOER catalyst","C")
    add_group_module(ax,.35,CORAL,"Molecular / functional","Perovskites\nPhotoswitch","M")
    add_group_module(ax,.68,BLUE,"Electronic materials","Matbench expt gap\nMatbench MP gap\nJARVIS 2D gap","E")
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    ax.text(.02,.055,"Reaction, functional-material and semiconductor benchmarks",fontsize=8.0,color="#777486")
    # b: matrix plus a readable legend, without a large empty right margin.
    ax=fig.add_subplot(gs[0,3:]); letter(ax,"b")
    ax.set_title("Dataset composition and variable structure",loc="left",pad=3,fontweight="bold")
    rows=[LABEL[x] for x in NINE]
    cols=["Molecular\ncomponents","Continuous\nparameters","Compositional /\nelemental","Categorical\nscientific","Objective"]
    mat=np.array([[1,0,0,1,1],[1,1,0,1,1],[1,1,0,1,1],[0,1,0,1,1],
                  [0,0,1,1,1],[1,0,0,0,1],[0,0,1,1,1],[0,0,1,1,1],[0,0,1,1,1]])
    cmap=LinearSegmentedColormap.from_list("present",["#F4F1F8",PURPLE_LIGHT,PURPLE])
    ax.imshow(mat,cmap=cmap,vmin=0,vmax=1,aspect="auto",extent=(-.5,4.5,8.5,-.5))
    ax.set_xticks(range(5)); ax.set_xticklabels(cols,fontsize=10.5)
    ax.set_yticks(range(9)); ax.set_yticklabels(rows,fontsize=10.0)
    for i in range(9):
        for j in range(5):
            ax.text(j,i,"●" if mat[i,j] else "–",ha="center",va="center",fontsize=10,
                    color=PURPLE if mat[i,j] else "#AAA6B5")
    ax.set_xticks(np.arange(-.5,5,1),minor=True); ax.set_yticks(np.arange(-.5,9,1),minor=True)
    ax.grid(which="minor",color="white",lw=1.1); ax.tick_params(which="minor",bottom=False,left=False)
    ax.set_xlim(-.5,8.65); ax.set_ylim(8.55,-.55)
    x0=4.78
    ax.text(x0,.05,"Encoding",fontsize=12.0,fontweight="bold",va="top")
    legend=[("molecular","descriptors + fingerprints"),("continuous","normalized values"),
            ("composition","elemental descriptors"),("categorical","corresponding encoding")]
    for k,(a,b) in enumerate(legend):
        y=1.20+k*1.48
        ax.add_patch(Circle((x0+.12,y),.075,color=[CORAL,GREEN,BLUE,PURPLE][k],alpha=.88))
        ax.text(x0+.29,y,f"{a} → {b}",fontsize=11.5,va="center",color="#5D5A6D")
    # c-e: adjacent ridgeline-like histogram strips, matching the compact reference style.
    for idx,(gname,tasks) in enumerate(GROUPS.items()):
        ax=fig.add_subplot(gs[1,2*idx:2*idx+2]); letter(ax,chr(ord("c")+idx))
        ax.set_title(gname,loc="left",pad=2,fontweight="bold")
        for r,ds in enumerate(tasks):
            vals=objective_values(ds)
            h,_=np.histogram(vals,bins=np.linspace(0,100,61),density=True)
            h=np.convolve(h,np.ones(5)/5,mode="same")
            h=h/max(h.max(),1e-9)*.52
            centers=np.linspace(.83,99.17,len(h)); base=len(tasks)-1-r; color=GROUP_COLORS[gname]
            ax.fill_between(centers,base,base+h,color=color,alpha=.22,lw=0)
            ax.plot(centers,base+h,color=color,lw=1.15)
            ax.axhline(base,color="#EEEAF2",lw=.6)
        ax.axvline(95,color=SLATE,lw=1.0,ls="--",alpha=.9,zorder=3)
        ax.set_xlim(0,100); ax.set_ylim(-.12,len(tasks)-.02); ax.set_yticks([len(tasks)-1-r+.13 for r in range(len(tasks))])
        ax.set_yticklabels([LABEL[x] for x in tasks],fontsize=7.8)
        ax.set_xlabel("Normalized objective percentile",fontsize=8.4)
        clean(ax,"x")
    save(fig,"fig2_revised_families_variables_distributions")


def paired_table(tr):
    out=[]
    for ds in NINE:
        e=tr[(tr.dataset==ds)&(tr.method=="rf_ei")]
        l=tr[(tr.dataset==ds)&(tr.method=="rf_llm")]
        z=e.merge(l,on=["seed","round"],suffixes=("_ei","_llm"))
        row={"dataset":ds}
        for key, col, rnd in [("first","query_percentile",1),("auc5","auc_percentile",5),("auc10","auc_percentile",10)]:
            row[key]=z.loc[z["round"]==rnd,f"{col}_llm"].to_numpy()-z.loc[z["round"]==rnd,f"{col}_ei"].to_numpy()
        def t95(frame, col):
            out=[]
            for _, q in frame.groupby("seed"):
                h=q.loc[q[col]>=95,"round"]; out.append(int(h.iloc[0]) if len(h) else 41)
            return np.asarray(out,float)
        row["t95"]=t95(z,"best_percentile_ei")-t95(z,"best_percentile_llm")
        row["best"]=z.loc[z["round"]==40,"best_percentile_llm"].to_numpy()-z.loc[z["round"]==40,"best_percentile_ei"].to_numpy()
        out.append(row)
    return out


def fig4() -> None:
    """Early-gain map followed by mixed RF–EI/LLM per-seed point clouds."""
    tr=all_traj(); rows=paired_table(tr)
    fig=plt.figure(figsize=(19.0,12.0),constrained_layout=True)
    gs=fig.add_gridspec(4,1,height_ratios=[.72,1.0,1.0,1.0],hspace=.17)
    ax=fig.add_subplot(gs[0,0]); letter(ax,"a")
    ax.set_title("Early-gain summary across the nine tasks",loc="left",pad=3,fontweight="bold")
    metrics=["first","auc5","auc10"]; mlab=["First active query","ΔAUC 1:5","ΔAUC 1:10"]
    vals=np.array([[np.mean(next(r[m] for r in rows if r["dataset"]==ds)) for ds in NINE] for m in metrics])
    lim=max(abs(vals.min()),abs(vals.max()),1)
    ax.imshow(vals,cmap=LinearSegmentedColormap.from_list("gain",[BLUE,"#F7F3ED",CORAL]),
              norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect="auto")
    ax.set_xticks(range(9)); ax.set_xticklabels([LABEL[x] for x in NINE],rotation=24,ha="right",fontsize=8.3)
    ax.set_yticks(range(3)); ax.set_yticklabels(mlab,fontsize=8.5); ax.set_xlabel("Dataset (grouped by benchmark family)",fontsize=8.5)
    for i in range(3):
        for j in range(9):
            v=vals[i,j]; ax.text(j,i,f"{v:+.1f}",ha="center",va="center",fontsize=8.3,color="white" if abs(v)>.55*lim else INK)
    for x in [3.5,5.5]: ax.axvline(x,color="white",lw=2.2)
    for center,title,color in [(1.5,"Chemical systems",PURPLE),(4.5,"Molecular / functional",CORAL),(7.5,"Electronic / semiconductors",BLUE)]:
        ax.text(center,-1.02,title,ha="center",va="bottom",fontsize=8.6,fontweight="bold",color=color,transform=ax.transData)
    ax.set_ylim(2.55,-.55)
    cbar=fig.colorbar(ax.images[0],ax=ax,fraction=.016,pad=.008); cbar.set_label("RF+LLM − RF–EI (percentile points)",fontsize=8); cbar.ax.tick_params(labelsize=7)
    # Keep the two methods at the same dataset center; horizontal jitter separates ties and makes the clouds full.
    xpos=np.arange(9)*1.35
    for r,(metric,title) in enumerate([("first","First active query percentile"),("auc5","AUC 1:5 percentile"),("auc10","AUC 1:10 percentile")],start=1):
        ax=fig.add_subplot(gs[r,0]); letter(ax,chr(ord("b")+r-1)); ax.set_title(title,loc="left",pad=3,fontweight="bold")
        for j,ds in enumerate(NINE):
            e=tr[(tr.dataset==ds)&(tr.method=="rf_ei")]; l=tr[(tr.dataset==ds)&(tr.method=="rf_llm")]
            if metric=="first": ev=e[e["round"]==1].query_percentile.to_numpy(); lv=l[l["round"]==1].query_percentile.to_numpy()
            elif metric=="auc5": ev=e[e["round"]==5].auc_percentile.to_numpy(); lv=l[l["round"]==5].auc_percentile.to_numpy()
            else: ev=e[e["round"]==10].auc_percentile.to_numpy(); lv=l[l["round"]==10].auc_percentile.to_numpy()
            rng=np.random.default_rng(8000+j+r)
            je=rng.normal(0,.19,len(ev)); jl=rng.normal(0,.19,len(lv))
            ax.scatter(np.full(len(ev),xpos[j])+je,ev,s=15,color=SLATE,alpha=.64,linewidths=0,zorder=2)
            ax.scatter(np.full(len(lv),xpos[j])+jl,lv,s=15,color=CORAL,alpha=.64,linewidths=0,zorder=2)
            ax.errorbar(xpos[j],np.mean(ev),yerr=np.std(ev,ddof=1)/np.sqrt(len(ev)),fmt="o",ms=5.0,color=SLATE,ecolor=INK,capsize=2,lw=.9,zorder=4)
            ax.errorbar(xpos[j],np.mean(lv),yerr=np.std(lv,ddof=1)/np.sqrt(len(lv)),fmt="o",ms=5.0,color=CORAL,ecolor=INK,capsize=2,lw=.9,zorder=4)
        ax.set_xlim(xpos[0]-0.65,xpos[-1]+0.65); ax.set_ylim(0,101); ax.set_xticks(xpos); ax.set_xticklabels([LABEL[x] for x in NINE],rotation=24,ha="right",fontsize=7.8); ax.set_ylabel("Percentile",fontsize=8.5)
        for x in [xpos[3]+.675,xpos[5]+.675]: ax.axvline(x,color="#D5D0DB",lw=1)
        clean(ax)
        if r==1:
            ax.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=CORAL,label="RF + time-decayed LLM",markersize=6),Line2D([0],[0],marker="o",color="none",markerfacecolor=SLATE,label="RF–EI",markersize=6)],frameon=False,ncol=2,fontsize=8,loc="upper left")
    save(fig,"fig4_revised_early_gain_per_seed")


def group_traj(tr, tasks, method):
    z=tr[tr.dataset.isin(tasks)&tr.method.eq(method)]
    q=z.groupby("round")["auc_percentile"].agg(["mean","std","count"]).reset_index(); q["sem"]=q["std"].fillna(0)/np.sqrt(q["count"].clip(lower=1)); return q


def endpoint_values(tr, tasks, metric):
    out=[]
    for ds in tasks:
        e=tr[(tr.dataset==ds)&(tr.method=="rf_ei")]; l=tr[(tr.dataset==ds)&(tr.method=="rf_llm")]; z=e.merge(l,on=["seed","round"],suffixes=("_ei","_llm"))
        if metric=="best": vals=z[z["round"]==40].best_percentile_llm.to_numpy()-z[z["round"]==40].best_percentile_ei.to_numpy()
        else:
            a=[]; b=[]
            for _,q in z.groupby("seed"):
                h=q.loc[q.best_percentile_ei>=95,"round"]; a.append(int(h.iloc[0]) if len(h) else 41)
                h=q.loc[q.best_percentile_llm>=95,"round"]; b.append(int(h.iloc[0]) if len(h) else 41)
            vals=np.asarray(a)-np.asarray(b)
        out.append((ds,vals))
    return out


def fig5() -> None:
    """Three domain columns with reference-style seed clouds and SEM ribbons."""
    tr=all_traj(); domains=list(GROUPS.items())
    fig=plt.figure(figsize=(18.2,11.7),constrained_layout=True)
    gs=fig.add_gridspec(3,3,height_ratios=[.90,1.10,1.95],wspace=.12,hspace=.22)
    # Reference-style per-seed clouds: same coral/slate palette and dense points.
    for col,(gname,tasks) in enumerate(domains):
        ax=fig.add_subplot(gs[0,col]); letter(ax,"a" if col==0 else "")
        ax.set_title(gname,loc="left",pad=3,fontweight="bold")
        for method,c in [("rf_ei",SLATE),("rf_llm",CORAL)]:
            z=tr[tr.dataset.isin(tasks)&tr.method.eq(method)]
            rng=np.random.default_rng(200+col)
            for rr,g in z.groupby("round"):
                xx=np.full(len(g),rr)+(0.035 if method=="rf_llm" else -.035)+rng.normal(0,.030,len(g))
                ax.scatter(xx,g.auc_percentile,s=7.0,color=c,alpha=.38,linewidths=0)
        ax.set_xlim(1,40); ax.set_ylim(0,101); ax.set_ylabel("Per-seed AUC 1:t" if col==0 else "")
        clean(ax)
        if col==0:
            ax.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=CORAL,label="RF + time-decayed LLM",markersize=5),Line2D([0],[0],marker="o",color="none",markerfacecolor=SLATE,label="RF–EI",markersize=5)],frameon=False,fontsize=7.5,loc="lower right")
    # Mean curves and SEM regions, matching the supplied reference panel c.
    for col,(gname,tasks) in enumerate(domains):
        ax=fig.add_subplot(gs[1,col]); letter(ax,"b" if col==0 else "")
        for method,c,label0 in [("rf_llm",CORAL,"RF + time-decayed LLM prior"),("rf_ei",SLATE,"RF–EI")]:
            q=group_traj(tr,tasks,method); m=q["mean"].to_numpy(float); se=q["sem"].to_numpy(float); x=q["round"].to_numpy(float)
            ax.fill_between(x,m-se,m+se,color=c,alpha=.18,lw=0,zorder=1)
            ax.plot(x,m,color=c,lw=2.2,label=label0,zorder=2)
        ax.set_xlim(1,40); ax.set_ylim(0,101); ax.set_xlabel("Experimental budget (round)"); ax.set_ylabel("Mean AUC 1:t" if col==0 else "")
        clean(ax)
        if col==0:
            handles=[Line2D([0],[0],color=CORAL,lw=2.2,label="RF + time-decayed LLM prior"),Line2D([0],[0],color=SLATE,lw=2.2,label="RF–EI"),Line2D([0],[0],marker="o",color="none",markerfacecolor="#B8B5BF",label="Tie",markersize=5),Line2D([0],[0],marker="D",color=INK,label="Mean ± 1 SEM",markersize=4)]
            ax.legend(handles=handles,frameon=False,fontsize=7.0,loc="lower right",ncol=2)
    # Endpoint block: compact paired differences for t95 and final best.
    for col,(gname,tasks) in enumerate(domains):
        sub=gs[2,col].subgridspec(2,1,hspace=.20)
        for rr,(metric,title) in enumerate([("t95","Δt95 (rounds earlier)"),("best","Δfinal best")]):
            ax=fig.add_subplot(sub[rr,0]); letter(ax,chr(ord("c")+rr) if col==0 else "")
            vals=endpoint_values(tr,tasks,metric); yy=np.arange(len(vals))
            for i,(ds,v) in enumerate(vals):
                color=GROUP_COLORS[gname]; ax.axhline(i,color="#F0EEF3",lw=.6,zorder=0)
                ax.scatter(v,i+np.random.default_rng(i+col*11).normal(0,.035,len(v)),s=14,color=color,alpha=.72,linewidths=0)
                ax.errorbar(np.mean(v),i,xerr=np.std(v,ddof=1)/np.sqrt(len(v)),fmt="o",color=INK,ecolor=INK,ms=3.5,capsize=2,lw=.8,zorder=3)
            ax.axvline(0,color=SLATE,lw=.8,ls="--"); ax.set_yticks(yy); ax.set_yticklabels([LABEL[x] for x,_ in vals],fontsize=8.4); ax.invert_yaxis(); ax.set_xlabel(title,fontsize=8); clean(ax,"x")
    save(fig,"fig5_revised_domain_trajectories_endpoints")


def fig6() -> None:
    """Smooth weight-response curves for fixed and exponentially decayed priors."""
    d=pd.read_csv(SUP/"summary_metrics_weight_ablation_rank_ri10.csv")
    tasks=[("edbo_aryl","Buchwald–Hartwig"),("edbo_direct","Direct arylation")]
    base=pd.read_csv(SUP/"summary_metrics_paper_datasets.csv")
    base=base[(base.method=="RF+EI (ri10)") & base.dataset.isin([x[0] for x in tasks])]
    fig,axes=plt.subplots(2,2,figsize=(12.6,7.5),sharex="col",constrained_layout=True)
    weights=[.1,.2,.3,.4,.5,.6,.7,.8,.9]
    for col,(ds,title) in enumerate(tasks):
        b_auc=float(base[(base.dataset==ds)&(base.metric=="auc_best_so_far")]["mean"].iloc[0])
        b_t=float(base[(base.dataset==ds)&(base.metric=="t95")]["mean"].iloc[0])
        for row,(metric,ylab) in enumerate([("auc_best_so_far","ΔAUC 40"),("t95","Δt95 (rounds earlier)")]):
            ax=axes[row,col]; letter(ax,chr(ord("a")+row*2+col)); ax.set_title(title,loc="left",pad=3,fontweight="bold") if row==0 else None
            for schedule,color,label0 in [("fixed",SLATE,"fixed"),("exponential_tau8",CORAL,"exponential decay")]:
                q=d[(d.dataset==ds)&(d.schedule==schedule)&(d.metric==metric)].copy()
                q["w"]=q.config.str.extract(r"w0=([0-9.]+)",expand=False).astype(float); q=q.sort_values("w")
                q=q[q.w.isin(weights)]
                if len(q)==0: continue
                q["delta"]=q["mean"]-b_auc if metric=="auc_best_so_far" else b_t-q["mean"]
                q["sem"]=q["std"]/np.sqrt(q["n_seeds"].astype(float)) if "n_seeds" in q else q["std"]/np.sqrt(20)
                xx=np.linspace(float(q.w.min()),float(q.w.max()),200); yy=np.interp(xx,q.w.to_numpy(),q.delta.to_numpy())
                ax.plot(xx,yy,color=color,lw=2.2,label=label0,zorder=2)
                ax.fill_between(q.w,q.delta-q["sem"],q.delta+q["sem"],color=color,alpha=.16,lw=0,zorder=1)
                ax.scatter(q.w,q.delta,s=28,color=color,edgecolor="white",linewidth=.5,zorder=3)
            ax.axhline(0,color="#A9A5B1",lw=.8,ls="--"); ax.set_ylabel(ylab if col==0 else ""); ax.set_xticks(weights); ax.set_xlabel("Initial LLM weight $w_0$" if row==1 else ""); clean(ax)
            if row==0 and col==0: ax.legend(frameon=False,fontsize=8,loc="best")
    fig.suptitle("Weight sensitivity: fixed versus time-decayed prior",fontsize=13.5,fontweight="bold",y=1.02)
    save(fig,"fig6_revised_weight_sensitivity")


def main():
    style(); fig2(); fig4(); fig5(); fig6(); print("Wrote revised Fig.2, Fig.4, Fig.5 and Fig.6")


if __name__ == "__main__": main()



















