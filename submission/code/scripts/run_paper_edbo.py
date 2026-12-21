#!/usr/bin/env python
"""在接入的 EDBO 外部数据集上跑对照（论文扩展评测，任务②③）。

注册 EDBO 数据集（aryl_amination 全 Buchwald / EDBO suzuki，条件为 SMILES），
按指定方法跑 20 种子（EDBO 原生 random_init=10 协议），保存轨迹 + 汇总指标。

用法（RF 方法用 base 环境；GP 方法用 mars_env）：
    python scripts/run_paper_edbo.py --dataset edbo_aryl --config rf_llm --seeds 20
    <mars_env> scripts/run_paper_edbo.py --dataset edbo_suzuki --config gp_edbo --seeds 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
SUB = CODE.parent
ROOT = SUB.parent
sys.path.insert(0, str(CODE))

from src.utils import register_dataset, SEEDS, save_pt  # noqa: E402
from src.bo_loop import run_single_seed  # noqa: E402
from src.metrics import aggregate_metrics, compute_metrics, global_max_yield  # noqa: E402

DS_SPECS = {
    "edbo_aryl": ["Aryl_halide_SMILES", "Additive_SMILES", "Base_SMILES", "Ligand_SMILES"],
    "edbo_suzuki": ["Electrophile_SMILES", "Nucleophile_SMILES", "Ligand_SMILES",
                    "Base_SMILES", "Solvent_SMILES"],
    "edbo_direct": ["Base_SMILES", "Ligand_SMILES", "Solvent_SMILES",
                    "Concentration", "Temp_C"],  # 含连续变量（浓度/温度），走数值分支
    "edbo_direct_ext": ["Base_SMILES", "Ligand_SMILES", "Solvent_SMILES",
                        "Concentration", "Temp_C"],
}
# 方法配置：random_init=10（EDBO 原生协议）统一
CONFIGS = {
    "gp_edbo": dict(surrogate_type="gp", strategy="ei", random_init=10),
    "rf_ei":   dict(surrogate_type="rf", strategy="ei", random_init=10),
    "rf_llm":  dict(surrogate_type="rf", strategy="ei", random_init=10, use_llm=True),
    "rf_llm_decay_rank_w04_tau8": dict(
        surrogate_type="rf", strategy="ei", random_init=10, use_llm=True,
        llm_prior_weight=0.4, adaptive_prior=False, fusion_mode="rank",
        decay_mode="exponential", decay_tau=8.0,
    ),
    # A1 负对照：真实先验分被逐种子随机置换（同分布、无真实信号）
    "rf_llm_shuffle": dict(surrogate_type="rf", strategy="ei", random_init=10,
                           use_llm=True, shuffle_prior=True),
    # A2：把 LLM 先验叠到 GP 代理上（GP+LLM），与 gp_edbo(=GP+EI) 配对比较，
    # 证明先验贡献与"代理模型 RF vs GP"正交。需在 mars_env（有 botorch）中运行。
    "gp_llm": dict(surrogate_type="gp", strategy="ei", random_init=10, use_llm=True),
}
LABELS = {"gp_edbo": "EDBO_style_GP-BO", "rf_ei": "RF+EI (ri10)",
          "rf_llm": "RF+LLM_adaptive (ri10)", "rf_llm_shuffle": "RF+LLM_shuffled (ri10)",
          "rf_llm_decay_rank_w04_tau8": "RF+EI+decayed LLM prior (ri10)",
          "gp_llm": "GP+LLM_adaptive (ri10)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DS_SPECS))
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()

    name = args.dataset
    register_dataset(name, str(ROOT / "paper_datasets" / name),
                     DS_SPECS[name], target_col="yield")
    seeds = SEEDS[:args.seeds]
    if args.config == "rf_llm_decay_rank_w04_tau8":
        cache = CODE / "logs" / "prior_cache" / f"{name}.json"
        if not cache.is_file():
            ap.error(f"Archived LLM prior is required: {cache}")
    out_dir = SUB / "results" / "supporting" / "paper_datasets" / args.config / name
    out_dir.mkdir(parents=True, exist_ok=True)
    kw = CONFIGS[args.config]
    g = global_max_yield(name)

    per = []
    for s in seeds:
        f = out_dir / f"seed_{s}.pt"
        if f.exists():
            from src.utils import load_pt
            traj = load_pt(f)["trajectory"]
        else:
            traj = run_single_seed(name, s, n_rounds=40, reflection_every=10 ** 9, **kw)
            save_pt({"seed": s, "dataset": name, "trajectory": traj}, f)
        per.append(compute_metrics(traj, g))
        print(f"  {name}/{args.config} seed {s}: best={traj[-1]['best_so_far']:.2f}", flush=True)

    summ = aggregate_metrics(per)
    import csv
    csv_path = SUB / "results" / "supporting" / "summary_metrics_paper_datasets.csv"
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if write_header:
            w.writerow(["dataset", "method", "metric", "mean", "std", "ci95_low", "ci95_high", "n"])
        for mk, st in summ.items():
            w.writerow([name, LABELS[args.config], mk, f"{st['mean']:.4f}", f"{st['std']:.4f}",
                        f"{st['ci95_low']:.4f}", f"{st['ci95_high']:.4f}", len(seeds)])
    print(f"[{name}/{args.config}] best={summ['best_found']['mean']:.2f} "
          f"init={summ['initial_round_found_best']['mean']:.2f} "
          f"auc={summ['auc_best_so_far']['mean']:.2f}", flush=True)


if __name__ == "__main__":
    main()
