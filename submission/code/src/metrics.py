"""核心优化指标计算。对应策略文档第 5.1 节 / 赛题说明第 84-94 行。

红线提醒：本模块是全代码库里唯一允许读取 `*_searchspace.csv`（全局最优值）
的地方。searchspace 对参赛者是"上帝视角"，只能用于事后自评，绝不能传入
bo_loop.py 的决策路径。
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .data_loader import load_oracle_data
from .utils import DATASET_PATHS


def global_max_yield(dataset_name: str) -> float:
    oracle = load_oracle_data(dataset_name)
    target_col = DATASET_PATHS[dataset_name]["target_col"]
    return float(oracle.searchspace_df[target_col].max())


def compute_metrics(trajectory: list[dict], global_max: float,
                     threshold_ratio: float = 0.95) -> dict:
    """trajectory: run_single_seed() 的返回值，长度 = n_rounds。

    best-so-far 语义（重要）：轨迹里每步的 `best_so_far` 只统计算法**主动查询**过
    的点的最高产率，不包含初始训练集标签。理由：赛题四个核心指标（尤其
    initial_round_found_best "反映初始设计/热启动/先验知识利用质量"）用于队伍间
    区分，若把所有队伍都相同的训练集最大值算进去则永远无法区分；且提交的 .pt
    轨迹本身只含 40 个查询点。bo_loop.py 中 EI 采集函数用的 incumbent（含训练集）
    与此是两个不同概念，切勿混淆。"""
    n_rounds = len(trajectory)
    best_so_far = np.array([r["best_so_far"] for r in trajectory], dtype=np.float64)
    # 保险起见做一次单调性修正（理论上 bo_loop.py 已保证单调不减）
    best_so_far = np.maximum.accumulate(best_so_far)

    initial_round_found_best = float(best_so_far[0])
    best_found = float(best_so_far[-1])

    threshold = threshold_ratio * global_max
    reached = np.where(best_so_far >= threshold)[0]
    t95 = int(reached[0] + 1) if len(reached) > 0 else n_rounds + 1  # 未达标记为 > n_rounds

    # AUC：best-so-far 曲线的平均值（等价于按轮数归一化的面积），
    # 同时体现早期发现能力（曲线越早爬升，平均值越高）和后期稳定性。
    auc_best_so_far = float(best_so_far.mean())

    return {
        "initial_round_found_best": initial_round_found_best,
        "best_found": best_found,
        "t95": t95,
        "auc_best_so_far": auc_best_so_far,
    }


def aggregate_metrics(per_seed_metrics: list[dict], confidence: float = 0.95) -> dict:
    """对 20 个种子的指标做均值/标准差/置信区间聚合。

    n=20 时用 t 分布（而非正态近似）计算置信区间更严谨，
    需要在 results_and_analysis 里写明用的是哪种（见备赛策略第 5.1 节）。
    """
    keys = per_seed_metrics[0].keys()
    n = len(per_seed_metrics)
    summary = {}
    for k in keys:
        values = np.array([m[k] for m in per_seed_metrics], dtype=np.float64)
        mean = values.mean()
        std = values.std(ddof=1) if n > 1 else 0.0
        if n > 1:
            se = std / np.sqrt(n)
            t_crit = stats.t.ppf((1 + confidence) / 2, df=n - 1)
            ci_half = t_crit * se
        else:
            ci_half = 0.0
        summary[k] = {
            "mean": float(mean),
            "std": float(std),
            "ci95_low": float(mean - ci_half),
            "ci95_high": float(mean + ci_half),
        }
    return summary
