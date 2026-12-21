"""通用工具：路径解析、随机种子控制、.pt 文件读写。"""
from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np
import torch

# submission/code/src/utils.py -> parents[3] 是比赛数据集根目录
# （.../submission/code/src/utils.py 的 parents: [src, code, submission, root]）
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_PATHS = {
    "buchwald_sub4": {
        "dir": PROJECT_ROOT / "Buchwald_sub4",
        "train": "buchwald_sub4_train.csv",
        "test_features": "buchwald_sub4_test_features.csv",
        "test": "buchwald_sub4_test.csv",  # oracle，仅供 query()/本地指标计算使用
        "searchspace": "buchwald_sub4_searchspace.csv",  # oracle，仅供 metrics.py 使用
        "options": "options.json",
        "target_col": "Yield",
        "variable_cols": ["Reactant2", "Ligand", "Additive", "Base"],
    },
    "suzuki": {
        "dir": PROJECT_ROOT / "Suzuki",
        "train": "suzuki_train.csv",
        "test_features": "suzuki_test_features.csv",
        "test": "suzuki_test.csv",
        "searchspace": "suzuki_searchspace.csv",
        "options": "options.json",
        "target_col": "Yield",
        "variable_cols": ["Electrophile", "Nucleophile", "Ligand", "Base", "Solvent"],
    },
}

def register_dataset(name: str, directory, variable_cols: list[str],
                      target_col: str = "Yield", prefix: str | None = None,
                      options: str = "options.json") -> dict:
    """程序化注册一个新数据集（论文扩展评测用），使其可被 load_public_data 等直接调用。

    约定 5 文件命名：<prefix>_{train,test_features,test,searchspace}.csv + options.json，
    与内置 Buchwald/Suzuki 完全一致。配合 scripts/prepare_dataset.py 可把任意
    "完整搜索空间 CSV" 一键转成本 schema 并注册，从而接入 EDBO/Summit/Olympus 等外部基准。
    """
    prefix = prefix or name
    DATASET_PATHS[name] = {
        "dir": Path(directory),
        "train": f"{prefix}_train.csv",
        "test_features": f"{prefix}_test_features.csv",
        "test": f"{prefix}_test.csv",
        "searchspace": f"{prefix}_searchspace.csv",
        "options": options,
        "target_col": target_col,
        "variable_cols": list(variable_cols),
    }
    return DATASET_PATHS[name]


SEEDS = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000,
         1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000]

N_ROUNDS = 40
BUDGET_PER_ROUND = 1


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def save_pt(obj, path: Path) -> None:
    """torch.save 的包装：先写入内存 buffer 再落盘。

    本赛题数据集路径含中文目录名（"2026-物质科学赛道初评对外数据集"）。
    实测发现旧版 PyTorch（1.13, Windows）在处理带非 ASCII 字符的绝对路径时，
    其内部 PyTorchFileWriter 会做一次编码转换（疑似 UTF-8 字节被当作系统
    ANSI 代码页解读），导致路径乱码、报 "Parent directory ... does not exist"。
    绕过方式：torch.save 只写入内存 buffer（不接触文件系统路径），
    落盘环节改用 Python 内置的 Path.write_bytes()（原生支持 Unicode 路径）。
    新版 PyTorch（environment.yml 锁定的 2.2.2）本身应已修复此问题，
    但这个包装是无害的，保留可避免团队成员本机装到旧版 torch 时踩同一个坑。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    path.write_bytes(buffer.getvalue())


def load_pt(path: Path):
    data = path.read_bytes()
    return torch.load(io.BytesIO(data), weights_only=False)
