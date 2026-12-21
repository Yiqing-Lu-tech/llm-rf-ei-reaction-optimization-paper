"""数据加载。

防泄漏红线：本模块把"参赛者可见数据"（train / test_features / options）和
"oracle 数据"（test.csv 的 Yield 列、searchspace.csv）在返回结构上物理分开。
决策相关代码（features.py / surrogate.py / acquisition.py / llm_agent.py /
bo_loop.py 里的选点逻辑）只允许接触 `PublicData`；`OracleData` 只能在
bo_loop.py 的 query() 函数与 scripts/metrics.py 里出现。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .utils import DATASET_PATHS


@dataclass
class PublicData:
    """参赛者侧可用数据。"""

    dataset_name: str
    train_df: pd.DataFrame          # 含 Yield，初始先验数据
    test_features_df: pd.DataFrame  # 不含 Yield，公开候选池，index 即 query_index
    options: dict                   # 离散变量候选项配置
    variable_cols: list[str]
    target_col: str


@dataclass
class OracleData:
    """仅供本地离线评测使用，绝不能进入决策代码路径。"""

    test_df: pd.DataFrame          # 含 Yield，query() 用它做真值反馈
    searchspace_df: pd.DataFrame   # 含 Yield，metrics.py 用它算全局最优/95% 阈值


def _dataset_dir(name: str) -> Path:
    if name not in DATASET_PATHS:
        raise ValueError(f"未知数据集: {name}，可选 {list(DATASET_PATHS)}")
    return DATASET_PATHS[name]["dir"]


def load_public_data(dataset_name: str) -> PublicData:
    cfg = DATASET_PATHS[dataset_name]
    d = cfg["dir"]

    train_df = pd.read_csv(d / cfg["train"])
    test_features_df = pd.read_csv(d / cfg["test_features"])
    with open(d / cfg["options"], "r", encoding="utf-8") as f:
        options = json.load(f)

    # Buchwald_sub4 的 train.csv 合并了 5 个子集共 35 条，本产物训练要按需筛选，
    # 但跨子集数据保留在 train_df 里供第 3.4 节的迁移学习模块使用，不在此处丢弃。
    return PublicData(
        dataset_name=dataset_name,
        train_df=train_df,
        test_features_df=test_features_df,
        options=options,
        variable_cols=cfg["variable_cols"],
        target_col=cfg["target_col"],
    )


def load_oracle_data(dataset_name: str) -> OracleData:
    """仅供 bo_loop.query() 和 scripts/metrics.py 调用。"""
    cfg = DATASET_PATHS[dataset_name]
    d = cfg["dir"]
    test_df = pd.read_csv(d / cfg["test"])
    searchspace_df = pd.read_csv(d / cfg["searchspace"])
    return OracleData(test_df=test_df, searchspace_df=searchspace_df)


def own_product_train_mask(public: PublicData) -> pd.Series:
    """Buchwald_sub4 专用：标出 train_df 里属于本产物的行（其余是可迁移的跨子集数据）。

    通过 test_features_df 中固定的 Product 值反推本产物名称，避免硬编码字符串。
    """
    if "Product" not in public.train_df.columns:
        # Suzuki 只有单一产物，不需要这个区分
        return pd.Series(True, index=public.train_df.index)
    own_product = public.test_features_df["Product"].iloc[0]
    return public.train_df["Product"] == own_product
