"""特征工程层：IUPAC 名 -> SMILES -> RDKit 描述符 + Morgan 指纹。

对应策略文档第 3.3 节。核心动机：训练集样本极少（7~35 条），大多数类别取值
（尤其 Additive 22 种 / Suzuki 各变量）在本产物训练集里从未出现过，纯 one-hot
无法外推，必须用分子结构相似性做泛化。

依赖：rdkit、py2opsin（后者需要本机 Java 运行时）。
    conda install -c conda-forge rdkit
    pip install py2opsin
两个依赖都是可选导入：环境未装时，本模块仍可被导入（不会在 import 阶段报错），
但调用 featurize_value 会抛出清晰的 RuntimeError，方便区分"没装依赖"和"解析失败"。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    # 用非弃用的 MorganGenerator（新版 rdkit 会对 AllChem.GetMorganFingerprintAsBitVect
    # 每次调用打印弃用警告，跑 20 种子时会刷屏）。两个环境的 rdkit 均支持该 API。
    from rdkit.Chem import rdFingerprintGenerator
    _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
    _HAS_RDKIT = True
except ImportError:
    _HAS_RDKIT = False

try:
    from py2opsin import py2opsin
    _HAS_OPSIN = True
except ImportError:
    _HAS_OPSIN = False

# 一个候选值的描述符维度：7 个物化描述符 + 1 个"是否为 Nothing/空值"哨兵位
N_PHYSCHEM_DESC = 7
FP_N_BITS = 256
VECTOR_DIM = N_PHYSCHEM_DESC + FP_N_BITS + 1  # +1 是 Nothing 哨兵位


def physchem_column_indices(n_vars: int) -> list[int]:
    """返回"仅物化描述符 + Nothing 哨兵"的列下标（丢弃 256 位 Morgan 指纹）。

    用途：高斯过程（GPSurrogate）用单尺度 Matérn 核时，256×n_vars 的稀疏指纹位
    标准化后会主导欧氏距离、淹没 7 个有化学意义的物化描述符，导致 GP 明显劣化
    （实测 Buchwald：全特征 GP best=75.7 vs 物化-only GP best=85.9）。故 GP 路径
    只取低维物化描述符。随机森林不受此影响，仍用全特征（指纹对 RF 有增益）。"""
    idx: list[int] = []
    for j in range(n_vars):
        base = j * VECTOR_DIM
        idx += list(range(base, base + N_PHYSCHEM_DESC))  # 7 个物化描述符
        idx.append(base + VECTOR_DIM - 1)                  # Nothing 哨兵位
    return idx


def fingerprint_column_indices(n_vars: int) -> list[int]:
    """返回所有变量的 Morgan 指纹位列下标（每变量 256 位，不含描述符与哨兵）。

    用途：复合核 GP（CompositeGPSurrogate）对指纹位施加 Tanimoto 核。Tanimoto
    核要求**原始二进制值**（0/1），不能标准化——这与描述符走 Matérn 核前需标准化
    正好相反，故需分区取列。"""
    idx: list[int] = []
    for j in range(n_vars):
        base = j * VECTOR_DIM
        idx += list(range(base + N_PHYSCHEM_DESC, base + N_PHYSCHEM_DESC + FP_N_BITS))
    return idx


def is_smiles_like(s: str) -> bool:
    """粗粒度预筛：明显含空格的字符串不可能是 SMILES，直接排除。

    真正的判别不靠正则（IUPAC 立体描述符如 "lambda5"、"kappa2" 含字母紧跟
    数字，容易被"字母+数字"这类启发式正则误判为 SMILES 的环闭合标记，
    见 name_to_smiles 里 "N-[dimethylamino-...-lambda5-...]" 曾经的误判 bug）。
    真正的分流逻辑是"先跑 OPSIN，失败了再校验原串本身是否是合法 SMILES"，
    这个函数只做一次性排除空格串这种不可能是 SMILES 的情况，避免浪费一次
    无意义的 RDKit 校验调用。
    """
    if s.strip().lower() == "nothing":
        return False
    return " " not in s


class NameToSmilesCache:
    """本地缓存，避免每个种子重复调用 OPSIN/LLM。"""

    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        if cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as f:
                self._cache: dict[str, str | None] = json.load(f)
        else:
            self._cache = {}
        self._dirty = False  # 仅当有新增解析时才需要写盘

    def get(self, name: str) -> str | None:
        return self._cache.get(name)

    def set(self, name: str, smiles: str | None) -> None:
        self._cache[name] = smiles
        self._dirty = True

    def save(self) -> None:
        """原子写：先写临时文件再 os.replace。

        关键：**缓存未变更（_dirty=False）时直接返回、不写盘**。这消除了并行跑
        20 种子时的写竞争——特征缓存一旦预热完成，后续所有运行都不会 set()，
        自然不写文件。首次预热建议先单进程跑一遍任一种子把缓存填满，再并行。

        Windows 特有：多进程若仍偶发同时 os.replace 同一目标，会报 WinError 5
        （目标被占用，Linux 无此问题）。此处对该异常做容忍——因为并发写入的内容
        完全相同，某个进程写成功即可，失败的进程忽略即可，不影响正确性。"""
        if not self._dirty:
            return
        import os
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._cache, f, ensure_ascii=False, indent=2)
        try:
            os.replace(tmp_path, self.cache_path)
        except PermissionError:
            # 另一进程正持有目标文件；内容一致，放弃本次替换即可
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        self._dirty = False


def name_to_smiles(name: str, cache: NameToSmilesCache, llm_fallback=None) -> str | None:
    """把一个候选取值（IUPAC 名或已是 SMILES 或 "Nothing"）解析为规范 SMILES。

    llm_fallback: 可选的 callable(name) -> str|None，OPSIN 解析失败时兜底调用
    大模型翻译，翻译结果必须再经 RDKit 校验合法性才能采信（见下方）。
    """
    if name.strip().lower() == "nothing":
        return None  # 用专门的哨兵位表示，不进入分子解析

    cached = cache.get(name)
    if cached is not None or name in cache._cache:
        return cached

    smiles: str | None = None

    # 优先跑 OPSIN——它是 IUPAC 语法的确定性解析器，对真正的 SMILES 字符串
    # 会直接解析失败（不是合法 IUPAC 语法），所以"先 OPSIN 后回退"比
    # "先用正则猜是不是 SMILES"更稳健，不会被 lambda5/kappa2 这类立体
    # 描述符里的"字母+数字"误伤。
    if _HAS_OPSIN:
        try:
            result = py2opsin(name)
            smiles = result if result else None
        except Exception:
            smiles = None

    if smiles is None and is_smiles_like(name) and _HAS_RDKIT and _validate_smiles(name):
        smiles = name  # OPSIN 解析不出来，但原串本身已经是合法 SMILES

    if smiles is None and llm_fallback is not None:
        candidate = llm_fallback(name)
        if candidate and _validate_smiles(candidate):
            smiles = candidate

    if smiles is not None and not _validate_smiles(smiles):
        smiles = None  # 解析出的东西 RDKit 都读不了，宁可置空也不能喂脏数据

    cache.set(name, smiles)
    return smiles


def _validate_smiles(smiles: str) -> bool:
    if not _HAS_RDKIT:
        raise RuntimeError("需要安装 rdkit：conda install -c conda-forge rdkit")
    return Chem.MolFromSmiles(smiles) is not None


def compute_descriptors(smiles: str | None) -> np.ndarray:
    """返回定长向量：[7 个物化描述符, 256 位 Morgan 指纹, 1 位 Nothing 哨兵]。

    smiles=None（对应 "Nothing" 或解析失败）时返回全零描述符 + 哨兵位=1，
    让代理模型能显式区分"未加入该试剂"和"结构未知"，而不是都归零混为一谈。
    """
    if not _HAS_RDKIT:
        raise RuntimeError("需要安装 rdkit：conda install -c conda-forge rdkit")

    if smiles is None:
        vec = np.zeros(VECTOR_DIM, dtype=np.float32)
        vec[-1] = 1.0
        return vec

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        vec = np.zeros(VECTOR_DIM, dtype=np.float32)
        vec[-1] = 1.0
        return vec

    physchem = np.array([
        Descriptors.MolWt(mol),
        Descriptors.TPSA(mol),
        Descriptors.MolLogP(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol),
        rdMolDescriptors.CalcNumRings(mol),
    ], dtype=np.float32)

    fp = _MORGAN_GEN.GetFingerprint(mol)
    fp_arr = np.array(fp, dtype=np.float32)

    return np.concatenate([physchem, fp_arr, np.zeros(1, dtype=np.float32)])


def featurize_value(name: str, cache: NameToSmilesCache, llm_fallback=None) -> np.ndarray:
    smiles = name_to_smiles(name, cache, llm_fallback=llm_fallback)
    return compute_descriptors(smiles)


def _is_numeric_column(values) -> bool:
    """列是否为纯数值（如浓度/温度等连续反应参数）。全部可转 float 即视为数值列。"""
    try:
        for v in values:
            float(v)
        return True
    except (ValueError, TypeError):
        return False


def _numeric_vector(value) -> np.ndarray:
    """数值型反应变量（浓度/温度等）的特征向量：把标量放进第 0 个描述符槽，其余置零。

    这样：①保持与化学列相同的定长 VECTOR_DIM 分块布局（无需改采集/模型层）；
    ②该槽落在 physchem_column_indices 内，RF（全特征）与 GP（描述符-only）都能用到；
    ③RF 尺度不敏感、GP 拟合时会标准化，故直接存原始值即可。"""
    vec = np.zeros(VECTOR_DIM, dtype=np.float32)
    vec[0] = float(value)
    return vec


def build_feature_matrix(
    df,
    variable_cols: list[str],
    cache: NameToSmilesCache,
    llm_fallback=None,
) -> np.ndarray:
    """把 DataFrame 里每一行的多个变量值拼接为一个定长特征向量。

    列顺序固定，跨 train/test_features 调用时特征维度和含义保持一致。
    数值列（浓度/温度等连续参数）走 _numeric_vector 分支，化学列走 SMILES→描述符分支。
    """
    n_rows = len(df)
    n_vars = len(variable_cols)
    out = np.zeros((n_rows, n_vars * VECTOR_DIM), dtype=np.float32)

    # 按列缓存，同一取值在同一批数据里只解析一次
    for j, col in enumerate(variable_cols):
        unique_vals = df[col].unique()
        if _is_numeric_column(unique_vals):
            val_to_vec = {v: _numeric_vector(v) for v in unique_vals}
        else:
            val_to_vec = {
                v: featurize_value(str(v), cache, llm_fallback=llm_fallback)
                for v in unique_vals
            }
        col_matrix = np.stack([val_to_vec[v] for v in df[col]])
        out[:, j * VECTOR_DIM:(j + 1) * VECTOR_DIM] = col_matrix

    return out


def feature_names(variable_cols: list[str]) -> list[str]:
    """配套的特征名列表，写入 feature_names.json 供团队其他成员对照维度含义。"""
    physchem_names = ["MolWt", "TPSA", "LogP", "NumHDonors", "NumHAcceptors",
                       "NumRotatableBonds", "NumRings"]
    names = []
    for col in variable_cols:
        for p in physchem_names:
            names.append(f"{col}__{p}")
        for b in range(FP_N_BITS):
            names.append(f"{col}__MorganBit{b}")
        names.append(f"{col}__IsNothing")
    return names
