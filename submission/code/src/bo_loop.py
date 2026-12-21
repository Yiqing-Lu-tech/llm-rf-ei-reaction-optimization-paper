"""决策编排层（ask-tell 循环）。对应策略文档第 3.7 节。

三条工程红线（务必保持）：
1. Yield 只在 `_query_oracle()` 内部被读取，其余函数只操作 PublicData。
2. 每轮都 retrain 代理模型（数据量小，成本可忽略）。
3. 每个种子必须有独立的 np.random.Generator，不共享全局随机状态。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .acquisition import select_next
from .data_loader import OracleData, PublicData, load_oracle_data, load_public_data, own_product_train_mask
from .features import NameToSmilesCache, build_feature_matrix
from .llm_agent import LLMClient, PriorAgent, RationaleAgent, ReflectionAgent, prior_quality_factor
from .surrogate import RandomForestSurrogate
from .utils import N_ROUNDS, set_seed

CACHE_DIR = Path(__file__).resolve().parents[1] / "logs" / "feature_cache"


def _query_oracle(oracle: OracleData, target_col: str, query_index: int) -> float:
    """唯一允许读取 Yield 的地方。query_index 对应 test_features/test.csv 的行号。"""
    return float(oracle.test_df.loc[query_index, target_col])


def default_interaction_pairs(dataset_name: str) -> list[tuple[str, str]]:
    """交互感知先验的默认关键变量对（机理上耦合最强的对）。"""
    if dataset_name == "buchwald_sub4":
        return [("Ligand", "Base")]
    if dataset_name == "suzuki":
        return [("Electrophile", "Nucleophile"), ("Ligand", "Base")]
    return []


def _pair_prior_scores_for_df(df: pd.DataFrame, pair_scores: dict) -> np.ndarray:
    """把变量对协同分向量化映射到 df 每行，返回各行的交互先验分（各对均值）。"""
    from .llm_agent import PriorAgent
    sep = PriorAgent.PAIR_SEP
    out = np.full(len(df), 5.0, dtype=np.float64)
    per_pair = np.zeros((len(pair_scores), len(df)), dtype=np.float64)
    for i, (pair_key, mapping) in enumerate(pair_scores.items()):
        a, b = pair_key.split(sep)
        keys = df[a].astype(str) + sep + df[b].astype(str)
        per_pair[i] = keys.map(lambda k: mapping.get(k, 5.0)).to_numpy(dtype=np.float64)
    if len(pair_scores) > 0:
        out = per_pair.mean(axis=0)
    return out


def _prior_scores_for_df(df: pd.DataFrame, variable_cols: list[str],
                          value_scores: dict) -> np.ndarray:
    """把 value_scores（{变量:{取值:分}}）向量化映射到 df 每一行，返回各行先验分
    （组分打分的均值）。缺失取值记为中性 5.0。用于候选池与训练集两处。"""
    comp_sum = np.zeros(len(df), dtype=np.float64)
    for col in variable_cols:
        mapping = value_scores.get(col, {})
        comp_sum += df[col].map(lambda v: mapping.get(str(v), 5.0)).to_numpy(dtype=np.float64)
    return comp_sum / len(variable_cols)


def _variable_prior_scores_for_df(df: pd.DataFrame, variable_cols: list[str],
                                  value_scores: dict | None) -> np.ndarray:
    """Return one normalized LLM-prior column per reaction variable."""
    out = np.full((len(df), len(variable_cols)), 0.5, dtype=np.float64)
    if value_scores is None:
        return out
    for j, col in enumerate(variable_cols):
        mapping = value_scores.get(col, {})
        out[:, j] = df[col].map(
            lambda v: mapping.get(str(v), 5.0)
        ).to_numpy(dtype=np.float64) / 10.0
    return out


def _cross_validated_variable_prior_quality(
    X: np.ndarray,
    y: np.ndarray,
    prior_components: np.ndarray,
    *,
    random_state: int,
    sample_weight: np.ndarray | None = None,
    n_splits: int = 3,
    n_repeats: int = 3,
    n_estimators: int = 60,
    n_bootstrap: int = 400,
    lcb_quantile: float = 0.10,
    gain_reference: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate variable-wise incremental value with paired out-of-fold MAE.

    Baseline and augmented RFs share folds and random states. A one-sided
    bootstrap lower bound of relative MAE reduction is mapped to [0, 1].
    Only labels already present in ``y`` enter this calculation.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import RepeatedKFold

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float64)
    prior_components = np.asarray(prior_components, dtype=np.float32)
    n, n_vars = prior_components.shape
    qualities = np.zeros(n_vars, dtype=np.float64)
    gain_lcbs = np.zeros(n_vars, dtype=np.float64)
    if n < max(9, n_splits * 2) or np.ptp(y) < 1e-10:
        return qualities, gain_lcbs

    splitter = RepeatedKFold(
        n_splits=min(n_splits, n),
        n_repeats=max(1, n_repeats),
        random_state=random_state,
    )
    splits = list(splitter.split(X))
    base_losses: list[np.ndarray] = []
    variable_losses: list[list[np.ndarray]] = [[] for _ in range(n_vars)]

    for fold_idx, (train_idx, valid_idx) in enumerate(splits):
        model_seed = int(random_state + 1009 * fold_idx)
        fit_weight = None if sample_weight is None else np.asarray(sample_weight)[train_idx]
        base = RandomForestRegressor(
            n_estimators=n_estimators, random_state=model_seed,
            n_jobs=1, min_samples_leaf=1,
        )
        base.fit(X[train_idx], y[train_idx], sample_weight=fit_weight)
        base_losses.append(np.abs(y[valid_idx] - base.predict(X[valid_idx])))

        for j in range(n_vars):
            pj = prior_components[:, j:j + 1]
            if np.ptp(pj) < 1e-10:
                variable_losses[j].append(base_losses[-1].copy())
                continue
            Xj = np.column_stack([X, pj])
            aug = RandomForestRegressor(
                n_estimators=n_estimators, random_state=model_seed,
                n_jobs=1, min_samples_leaf=1,
            )
            aug.fit(Xj[train_idx], y[train_idx], sample_weight=fit_weight)
            variable_losses[j].append(
                np.abs(y[valid_idx] - aug.predict(Xj[valid_idx]))
            )

    base_loss = np.concatenate(base_losses)
    base_scale = float(np.mean(base_loss)) + 1e-12
    rng = np.random.default_rng(random_state ^ 0x45D9F3B)
    for j in range(n_vars):
        aug_loss = np.concatenate(variable_losses[j])
        paired_relative_gain = (base_loss - aug_loss) / base_scale
        if np.ptp(prior_components[:, j]) < 1e-10:
            lcb = 0.0
        elif n_bootstrap > 0:
            draw = rng.integers(
                0, len(paired_relative_gain),
                size=(n_bootstrap, len(paired_relative_gain)),
            )
            boot_means = paired_relative_gain[draw].mean(axis=1)
            lcb = float(np.quantile(boot_means, lcb_quantile))
        else:
            lcb = float(np.mean(paired_relative_gain))
        gain_lcbs[j] = lcb
        qualities[j] = float(np.clip(lcb / max(gain_reference, 1e-12), 0.0, 1.0))
    return qualities, gain_lcbs


def _weighted_pairwise_concordance(pred: np.ndarray, y: np.ndarray,
                                   min_yield_gap: float = 5.0) -> float:
    """High-yield-focused pairwise ranking concordance in [0, 1]."""
    pred = np.asarray(pred, dtype=float); y = np.asarray(y, dtype=float)
    if len(y) < 4 or np.ptp(y) < 1e-10:
        return 0.5
    ii, kk = np.triu_indices(len(y), k=1)
    dy = y[ii] - y[kk]
    keep = np.abs(dy) >= min_yield_gap
    if not np.any(keep):
        return 0.5
    dy = dy[keep]; dp = pred[ii[keep]] - pred[kk[keep]]
    top_cut = float(np.quantile(y, 0.80))
    weights = np.where(np.maximum(y[ii[keep]], y[kk[keep]]) >= top_cut, 2.0, 1.0)
    agree = np.where(dy * dp > 0, 1.0, np.where(np.abs(dp) < 1e-12, 0.5, 0.0))
    return float(np.sum(weights * agree) / np.sum(weights))


def _cross_validated_variable_rank_quality(
    X: np.ndarray, y: np.ndarray, prior_components: np.ndarray, *,
    random_state: int, sample_weight: np.ndarray | None = None,
    n_splits: int = 3, n_repeats: int = 3, n_estimators: int = 60,
    n_bootstrap: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate variable quality from high-yield ranking plus MAE gains."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import RepeatedKFold
    X = np.asarray(X, dtype=np.float32); y = np.asarray(y, dtype=float)
    prior_components = np.asarray(prior_components, dtype=np.float32)
    n, n_vars = prior_components.shape
    quality = np.zeros(n_vars, dtype=float); prob_pos = np.zeros(n_vars, dtype=float)
    if n < max(9, n_splits * 2) or np.ptp(y) < 1e-10:
        return quality, prob_pos
    splits = list(RepeatedKFold(
        n_splits=min(n_splits, n), n_repeats=max(1, n_repeats),
        random_state=random_state,
    ).split(X))
    base_preds, aug_preds = [], [[] for _ in range(n_vars)]
    for fold_idx, (tr, va) in enumerate(splits):
        seed = int(random_state + 1009 * fold_idx)
        fw = None if sample_weight is None else np.asarray(sample_weight)[tr]
        base = RandomForestRegressor(n_estimators=n_estimators, random_state=seed,
                                     n_jobs=1, min_samples_leaf=1)
        base.fit(X[tr], y[tr], sample_weight=fw); base_preds.append(base.predict(X[va]))
        for j in range(n_vars):
            if np.ptp(prior_components[:, j]) < 1e-10:
                aug_preds[j].append(base_preds[-1].copy()); continue
            Xj = np.column_stack([X, prior_components[:, j]])
            aug = RandomForestRegressor(n_estimators=n_estimators, random_state=seed,
                                        n_jobs=1, min_samples_leaf=1)
            aug.fit(Xj[tr], y[tr], sample_weight=fw)
            aug_preds[j].append(aug.predict(Xj[va]))
    yr = np.concatenate([y[va] for _, va in splits]); br = np.concatenate(base_preds)
    base_mae = float(np.mean(np.abs(yr - br))) + 1e-12
    rng = np.random.default_rng(random_state ^ 0x19A3D5E7)
    for j in range(n_vars):
        if np.ptp(prior_components[:, j]) < 1e-10: continue
        ar = np.concatenate(aug_preds[j]); nr = len(yr)
        gains = np.empty(max(1, n_bootstrap), dtype=float)
        for b in range(len(gains)):
            idx = rng.integers(0, nr, size=nr); yb, bb, ab = yr[idx], br[idx], ar[idx]
            rank_gain = (_weighted_pairwise_concordance(ab, yb)
                         - _weighted_pairwise_concordance(bb, yb))
            mae_gain = (np.mean(np.abs(yb - bb)) - np.mean(np.abs(yb - ab))) / base_mae
            gains[b] = 0.7 * rank_gain + 0.3 * mae_gain
        p = float(np.mean(gains > 0.0)); prob_pos[j] = p
        quality[j] = float(np.clip(max(0.0, 2.0 * p - 1.0) * n / (n + 10.0), 0.0, 1.0))
    return quality, prob_pos


def _prior_components_for_df(df: pd.DataFrame, variable_cols: list[str],
                             value_scores: dict | None,
                             pair_scores: dict | None) -> np.ndarray:
    """Return one normalized (0--1) feature per main/pair prior component.

    The first column is the mean single-variable score.  Additional columns are
    the individual interaction-pair scores.  Keeping the components separate is
    what allows the online calibration layer to learn that, for example, a
    ligand--base interaction is useful while the marginal ligand score is not.
    """
    if value_scores:
        main = _prior_scores_for_df(df, variable_cols, value_scores)
    else:
        main = np.full(len(df), 5.0, dtype=np.float64)
    cols = [main]
    if pair_scores:
        sep = PriorAgent.PAIR_SEP
        for pair_key, mapping in pair_scores.items():
            a, b = pair_key.split(sep)
            keys = df[a].astype(str) + sep + df[b].astype(str)
            cols.append(keys.map(lambda k: mapping.get(k, 5.0)).to_numpy(dtype=np.float64))
    return np.column_stack(cols) / 10.0


def _fit_online_prior_model(train_df: pd.DataFrame, variable_cols: list[str],
                            target_col: str, value_scores: dict | None,
                            pair_scores: dict | None, alpha: float = 8.0) -> np.ndarray | None:
    """Fit a small ridge calibration using only currently observed labels.

    Yields are scaled by the known percent-yield range (0--100).  The ridge is
    centred on a conservative prior model (intercept 0.5, main effect 0.7 and
    small interaction effects), so the first few observations cannot produce an
    unstable reversal of the chemical prior.  No search-space/test labels enter
    this fit.
    """
    if value_scores is None or len(train_df) < 4:
        return None
    z = _prior_components_for_df(train_df, variable_cols, value_scores, pair_scores)
    y = np.clip(train_df[target_col].to_numpy(dtype=float) / 100.0, 0.0, 1.0)
    X = np.column_stack([np.ones(len(z)), z])
    ncoef = X.shape[1]
    theta0 = np.zeros(ncoef, dtype=float)
    theta0[0] = 0.5
    theta0[1] = 0.7
    if ncoef > 2:
        theta0[2:] = 0.15 / (ncoef - 2)
    # Do not penalize the intercept; shrink all prior-component coefficients.
    penalty = np.diag(np.r_[0.0, np.full(ncoef - 1, float(alpha))])
    lhs = X.T @ X + penalty + 1e-8 * np.eye(ncoef)
    rhs = X.T @ y + penalty @ theta0
    try:
        return np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        return None


def _online_prior_scores(df: pd.DataFrame, variable_cols: list[str],
                         value_scores: dict | None, pair_scores: dict | None,
                         theta: np.ndarray | None) -> np.ndarray:
    """Map calibrated prior components to a candidate score in [0, 1]."""
    z = _prior_components_for_df(df, variable_cols, value_scores, pair_scores)
    if theta is None or len(z) + 1 != len(theta):
        raw = z[:, 0]
    else:
        raw = np.column_stack([np.ones(len(z)), z]) @ theta
    # A rank-preserving min-max scale makes the prior compatible with EI's
    # normalized score in acquisition.select_next.
    lo, hi = float(np.min(raw)), float(np.max(raw))
    if hi - lo < 1e-12:
        return np.zeros(len(raw), dtype=np.float64)
    return (raw - lo) / (hi - lo)


def _cross_validated_prior_quality(train_df: pd.DataFrame, variable_cols: list[str],
                                   target_col: str, value_scores: dict | None,
                                   pair_scores: dict | None, alpha: float = 8.0,
                                   shrink_k: float = 10.0) -> float:
    """Estimate prior reliability with leave-one-out predictions.

    In-sample correlations can be spuriously high when only a handful of
    selected points are available.  Leave-one-out ridge predictions test whether
    the prior transfers to an observation not used to fit its correction.  The
    result is shrunk toward zero for small n and clipped to [0, 1].
    """
    from scipy.stats import spearmanr
    n = len(train_df)
    if value_scores is None or n < 8:
        return 0.25 if n < 8 else 0.0
    z = _prior_components_for_df(train_df, variable_cols, value_scores, pair_scores)
    y = np.clip(train_df[target_col].to_numpy(dtype=float) / 100.0, 0.0, 1.0)
    preds = np.full(n, np.nan, dtype=float)
    for i in range(n):
        keep = np.ones(n, dtype=bool); keep[i] = False
        sub = train_df.iloc[np.flatnonzero(keep)]
        theta = _fit_online_prior_model(sub, variable_cols, target_col,
                                        value_scores, pair_scores, alpha=alpha)
        if theta is not None:
            xi = np.r_[1.0, z[i]]
            preds[i] = float(xi @ theta)
    good = np.isfinite(preds)
    if good.sum() < 6 or np.ptp(preds[good]) < 1e-10 or np.ptp(y[good]) < 1e-10:
        return 0.0
    rho = float(spearmanr(preds[good], y[good]).statistic)
    if not np.isfinite(rho):
        return 0.0
    return float(np.clip(max(0.0, rho) * good.sum() / (good.sum() + shrink_k), 0.0, 1.0))


def _build_training_pool(public: PublicData,
                          use_cross_subset: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    """返回 (训练集 DataFrame, 样本权重)。

    Buchwald_sub4：本产物 7 条权重 1.0，其余 4 子集共 28 条权重 0.3
    （对应策略文档第 3.4 节"轻量替代方案"——跨子集数据以降权方式参与训练，
    而不是当作本产物的等价标签）。Suzuki 没有跨子集数据，权重全 1.0。

    use_cross_subset=False（消融用）：丢弃跨子集的 28 条，只保留本产物 7 条，
    用于量化"跨子集迁移"这一层的贡献。
    """
    mask = own_product_train_mask(public)
    if not use_cross_subset:
        df = public.train_df[mask.to_numpy()].copy().reset_index(drop=True)
        return df, np.ones(len(df), dtype=np.float32)
    weights = np.where(mask.to_numpy(), 1.0, 0.3).astype(np.float32)
    return public.train_df.copy(), weights


def run_single_seed(
    dataset_name: str,
    seed: int,
    strategy: str = "ei",
    n_rounds: int = N_ROUNDS,
    use_llm: bool = False,
    llm_prior_weight: float = 1.0,
    adaptive_prior: bool = True,
    reflection_every: int = 10,
    rationale_every: int = 0,
    surrogate_type: str = "rf",
    stochastic_temp: float = 0.0,
    fusion_mode: str = "weighted",
    interaction_prior: bool = False,
    use_cross_subset: bool = True,
    random_init: int = 0,
    shuffle_prior: bool = False,
    prior_cache_tag: str = "",
    shrink_k: float = 10.0,
    decay_rounds: float = 8.0,
    decay_mode: str = "linear",
    decay_tau: float = 15.0,
    min_prior_weight: float = 0.0,
    online_prior_correction: bool = False,
    correction_alpha: float = 8.0,
    reliability_aware: bool = False,
    prior_weight_cap: float = 1.0,
    uncertainty_gate: bool = False,
    cv_variable_quality: bool = False,
    cv_start_round: int = 5,
    cv_update_every: int = 3,
    cv_repeats: int = 3,
    cv_trees: int = 60,
    cv_bootstrap: int = 400,
    cv_lcb_quantile: float = 0.10,
    cv_gain_reference: float = 0.10,
    cv_ema_beta: float = 0.8,
    cv_quality_metric: str = "mae",
) -> list[dict]:
    """strategy 支持 'ei'/'ucb'/'thompson'/'random'。'random' = 纯随机搜索（不训练
    代理模型、每轮随机选一个未查询候选），作为消融的下界参照。
    use_cross_subset：Buchwald 是否使用跨子集 28 条迁移数据（消融该层贡献用）。
    random_init>0：EDBO 风格随机初始化（论文已发表基线协议）——每种子随机抽 N 个初始
    实验点替代给定训练集，使 GP+EI 成为满足独立重复口径的 EDBO 基线。"""
    """rationale_every：每隔多少轮生成一次推荐理由（0 表示不生成）。
    每轮都生成会带来 40×20×2=1600 次额外 API 调用，全量跑时建议设为 0 或较大值，
    只在需要给报告/答辩取样解释时开启（如设为 10）。

    adaptive_prior：先验权重自适应。开启后，先验融合权重 = llm_prior_weight ×
    轮次衰减 × 先验质量因子，其中质量因子由"本产物已观测标签"上的 Spearman 秩相关
    在线估计（见 llm_agent.prior_quality_factor）。这让弱先验数据集（Suzuki ρ≈0.20）
    自动获得比强先验数据集（Buchwald）更小的权重，且全程不使用 test 标签。
    默认 llm_prior_weight=1.0，即**融合权重直接等于在线估计的先验质量**（a-priori
    原则选择，非按 oracle 表现调节的任意 cap）：Buchwald round0≈0.38、Suzuki≈0.22。

    surrogate_type：'rf' = RandomForest（baseline，纯 CPU）；'gp' = BoTorch
    SingleTaskGP（P3 进阶，可跑 GPU，需在装了 botorch 的环境如 mars_env 中运行）。"""
    set_seed(seed)
    rng = np.random.default_rng(seed)

    public = load_public_data(dataset_name)
    oracle = load_oracle_data(dataset_name)  # 只在本函数作用域内出现，query 之外不传递出去

    cache = NameToSmilesCache(CACHE_DIR / f"{dataset_name}.json")

    llm_client = LLMClient() if use_llm else LLMClient(base_url="", model="")
    llm_client.enabled = llm_client.enabled and use_llm
    prior_agent = PriorAgent(llm_client)
    rationale_agent = RationaleAgent(llm_client)
    reflection_agent = ReflectionAgent(llm_client)

    train_df, train_weights = _build_training_pool(public, use_cross_subset=use_cross_subset)
    candidate_pool = public.test_features_df.copy()
    candidate_pool["__query_index__"] = candidate_pool.index

    # EDBO 风格随机初始化（论文的"已发表基线"协议，Shields Nature 2021）：
    # 不用赛题给定的固定训练集，而是每个种子从候选池随机抽 random_init 个点作为
    # 初始"已做实验"（其真值经 _query_oracle 观测，等价于先跑了 N 个实验），
    # 并从候选池移除。这样 GP+EI 在不同种子下初始集不同 → 20 次真正独立运行（std≠0），
    # 符合 EDBO/Summit 的原生评测协议。不泄漏：只观测被抽中点的真值。
    if random_init > 0:
        init_local = rng.choice(len(candidate_pool), size=random_init, replace=False)
        init_rows = candidate_pool.iloc[init_local]
        ys = [_query_oracle(oracle, public.target_col, int(qi))
              for qi in init_rows["__query_index__"].to_numpy()]
        train_df = init_rows[public.variable_cols].copy()
        train_df[public.target_col] = ys
        train_df = train_df.reset_index(drop=True)
        train_weights = np.ones(len(train_df), dtype=np.float32)
        candidate_pool = candidate_pool.drop(
            candidate_pool.index[init_local]).reset_index(drop=True)

    # LLM 化学先验：整个优化过程只算一次（基于分子结构，不随轮次变化），
    # 20 个种子共用同一份缓存的先验分数。value_scores 形如 {变量: {取值: 分数}}。
    value_scores = None
    pair_scores = None
    if use_llm:
        # prior_cache_tag：选择用哪个模型蒸馏的先验缓存（A3 多 LLM 下游验证）。
        # 空=默认 DeepSeek（{ds}.json）；非空={ds}__{tag}.json（如 zai-org_GLM-5.2）。
        _prior_name = dataset_name if not prior_cache_tag else f"{dataset_name}__{prior_cache_tag}"
        value_scores = prior_agent.score_option_values(
            dataset_name, public.options, public.variable_cols,
            cache_path=CACHE_DIR.parent / "prior_cache" / f"{_prior_name}.json",
        )
        if value_scores is not None and interaction_prior:
            # 交互感知先验：变量对协同分（配体×碱、亲电×亲核），缓存共用。
            pair_scores = prior_agent.score_pair_values(
                dataset_name, public.options, default_interaction_pairs(dataset_name),
                cache_path=CACHE_DIR.parent / "prior_cache" / f"{dataset_name}_pairs.json",
            )

    # 打乱先验负对照（论文 A1）：在每个变量内部**随机置换取值→分数的对应关系**，
    # 保持该变量分数的多重集合（同样的分布/幅度/"偏置强度"）不变，只摧毁"化学取值↔分数"
    # 的真实对应。这样得到一个与真实先验统计特性相同、但不含任何真实机理信号的"伪先验"。
    # 预期：在线质量因子（Spearman 秩相关）检测到伪先验与已观测产率不相关 → 自动降权到≈0，
    # 强先验数据集（edbo_aryl）上真实先验的冷启动增益随之消失。用独立于主 rng 的随机流，
    # 逐种子生成不同置换（20 种子等于对多个随机置换求平均，排除"某次幸运置换"的偶然性）。
    if use_llm and shuffle_prior and value_scores is not None:
        shuf_rng = np.random.default_rng(seed ^ 0x5DEECE66D)

        def _permute(mapping: dict) -> dict:
            keys = list(mapping.keys())
            vals = shuf_rng.permutation(np.asarray(list(mapping.values()), dtype=float))
            return dict(zip(keys, vals.tolist()))

        value_scores = {col: _permute(m) for col, m in value_scores.items()}
        if pair_scores:
            pair_scores = {pk: _permute(m) for pk, m in pair_scores.items()}

    def _blended_prior(df: pd.DataFrame) -> np.ndarray:
        """统一的候选先验定义：单变量先验，可选叠加交互先验（各半）。
        候选池与自适应权重的训练历史都走这一函数，保证两处先验定义一致。"""
        p = _prior_scores_for_df(df, public.variable_cols, value_scores)
        if pair_scores:
            p = 0.5 * p + 0.5 * _pair_prior_scores_for_df(df, pair_scores)
        return p

    if value_scores is not None:
        # 先验分与随机种子无关、也不随轮次变化，故对整个候选池一次性向量化计算并存为
        # 一列（随候选池收缩自动对齐）。避免每轮用 iloc 逐行取值——Suzuki 5731 候选 ×
        # 40 轮的嵌套 .iloc 会产生 22 万次调用、极慢。
        candidate_pool["__prior__"] = _blended_prior(candidate_pool)
        if cv_variable_quality:
            candidate_components = _variable_prior_scores_for_df(
                candidate_pool, public.variable_cols, value_scores
            )
            for j in range(len(public.variable_cols)):
                candidate_pool[f"__prior_var_{j}__"] = candidate_components[:, j]

    # 先验权重自适应所需：跟踪训练集里"本产物"标签点的先验分与产率。
    # 初始训练集中，Buchwald 只有本产物 7 条算数（跨子集 28 条结构-产率关系不同、
    # 会把相关性带偏，见校准记录）；Suzuki 全部 29 条都是本产物。之后每轮查询到的
    # 点都是本产物，逐步并入，使质量因子随观测增多而更准。
    own_prior_hist: list[float] = []
    own_yield_hist: list[float] = []
    if value_scores is not None and adaptive_prior:
        # With random_init the training frame has been replaced by observed
        # random points, so every row is a legal calibration observation.  In
        # the standard warm-start protocol retain the Buchwald own-product mask.
        if random_init > 0:
            own_mask = np.ones(len(train_df), dtype=bool)
        else:
            own_mask = own_product_train_mask(public).to_numpy()
        init_prior = _blended_prior(train_df)
        for pv, yv, keep in zip(init_prior, train_df[public.target_col].to_numpy(float), own_mask):
            if keep:
                own_prior_hist.append(float(pv))
                own_yield_hist.append(float(yv))

    trajectory: list[dict] = []
    n_vars = len(public.variable_cols)
    if surrogate_type == "gp":
        from .surrogate import GPSurrogate
        from .features import physchem_column_indices
        surrogate = GPSurrogate(random_state=seed)
        # GP 只用低维物化描述符（丢弃 256 位指纹，见 physchem_column_indices 说明）
        feat_cols = physchem_column_indices(n_vars)
    elif surrogate_type == "gp_composite":
        from .surrogate import CompositeGPSurrogate
        from .features import physchem_column_indices, fingerprint_column_indices
        # 复合核 GP 用全特征：描述符走 Matérn、指纹走 Tanimoto，故传入两组列下标
        # （下标是相对“完整特征向量”的，feat_cols=None 表示不预先切列）。
        surrogate = CompositeGPSurrogate(
            random_state=seed,
            desc_idx=physchem_column_indices(n_vars),
            fp_idx=fingerprint_column_indices(n_vars),
        )
        feat_cols = None
    else:
        surrogate = RandomForestSurrogate(random_state=seed)
        feat_cols = None  # RF 用全特征

    # 两个"best"是不同概念，务必解耦（详见下方注释）：
    #   incumbent    —— EI 采集函数的当前最优基准，包含初始训练集，模型确实"知道"
    #                    这些点，用它算 improvement 才正确。
    #   best_queried —— 轨迹/评测指标的 best-so-far，只统计算法主动查询过的点，
    #                    不含初始训练集。赛题四个核心指标（尤其 initial_round_found_best
    #                    "反映热启动/先验知识利用质量"）若把所有队伍都相同的训练集
    #                    最大值算进去，就永远无法区分队伍，与其定义目的矛盾；且 .pt
    #                    轨迹本身只保存 40 个查询点。故指标一律以 best_queried 为准。
    best_queried = float("-inf")

    cv_quality_state: np.ndarray | None = None
    cv_gain_lcb_state = np.zeros(len(public.variable_cols), dtype=np.float64)
    cv_variable_weights = np.full(
        len(public.variable_cols), 1.0 / len(public.variable_cols), dtype=np.float64
    )
    cv_global_quality = 1.0
    cv_positive_probability = np.zeros(len(public.variable_cols), dtype=np.float64)

    for round_idx in range(n_rounds):
        if strategy == "random":
            # 随机搜索下界：不训练代理模型，直接从未查询候选中等概率抽一个
            local_idx = int(rng.integers(len(candidate_pool)))
            predicted_yield = float("nan")
        else:
            X_train = build_feature_matrix(train_df, public.variable_cols, cache)
            y_train = train_df[public.target_col].to_numpy(dtype=np.float32)
            if feat_cols is not None:
                X_train = X_train[:, feat_cols]
            surrogate.fit(X_train, y_train, sample_weight=train_weights)

            X_cand = build_feature_matrix(candidate_pool, public.variable_cols, cache)
            if feat_cols is not None:
                X_cand = X_cand[:, feat_cols]

            incumbent = float(train_df[public.target_col].max())

            # 把先验分映射到当前候选池的每一行；权重随轮次衰减——冷启动阶段
            # 无数据、先验最重要（主打 initial_round_found_best），有观测后代理模型
            # 逐渐接管，先验退居次席。
            llm_prior_scores = None
            effective_prior_weight = 0.0
            if value_scores is not None:
                if cv_variable_quality:
                    quality_start_round = 0 if cv_quality_metric == "rank" else cv_start_round
                    if round_idx >= quality_start_round and (
                        cv_quality_state is None
                        or (round_idx - quality_start_round) % max(1, cv_update_every) == 0
                    ):
                        train_components = _variable_prior_scores_for_df(
                            train_df, public.variable_cols, value_scores
                        )
                        if cv_quality_metric == "rank":
                            raw_quality, cv_positive_probability = \
                                _cross_validated_variable_rank_quality(
                                    X_train, y_train, train_components,
                                    random_state=seed + 10000 + round_idx,
                                    sample_weight=train_weights, n_splits=3,
                                    n_repeats=cv_repeats, n_estimators=cv_trees,
                                    n_bootstrap=cv_bootstrap,
                                )
                            cv_gain_lcb_state = cv_positive_probability.copy()
                        else:
                            raw_quality, cv_gain_lcb_state = \
                                _cross_validated_variable_prior_quality(
                                    X_train, y_train, train_components,
                                    random_state=seed + 10000 + round_idx,
                                    sample_weight=train_weights, n_splits=3,
                                    n_repeats=cv_repeats, n_estimators=cv_trees,
                                    n_bootstrap=cv_bootstrap,
                                    lcb_quantile=cv_lcb_quantile,
                                    gain_reference=cv_gain_reference,
                                )
                        if cv_quality_state is None:
                            cv_quality_state = raw_quality
                        else:
                            beta = float(np.clip(cv_ema_beta, 0.0, 1.0))
                            cv_quality_state = beta * cv_quality_state + (1.0 - beta) * raw_quality

                    if cv_quality_metric == "rank":
                        active_quality = (
                            cv_quality_state.copy() if cv_quality_state is not None
                            else np.zeros(len(public.variable_cols), dtype=np.float64)
                        )
                        cv_global_quality = (
                            float(np.max(active_quality)) if active_quality.sum() > 1e-12 else 0.0
                        )
                    elif round_idx < cv_start_round:
                        active_quality = np.ones(len(public.variable_cols), dtype=np.float64)
                        cv_global_quality = 1.0
                    else:
                        active_quality = (
                            cv_quality_state.copy() if cv_quality_state is not None
                            else np.zeros(len(public.variable_cols), dtype=np.float64)
                        )
                        total_quality = float(active_quality.sum())
                        cv_global_quality = (
                            float(np.dot(active_quality, active_quality) / total_quality)
                            if total_quality > 1e-12 else 0.0
                        )
                    if active_quality.sum() > 1e-12:
                        cv_variable_weights = active_quality / active_quality.sum()
                    else:
                        cv_variable_weights = np.zeros(len(public.variable_cols), dtype=np.float64)
                    cand_components = candidate_pool[
                        [f"__prior_var_{j}__" for j in range(len(public.variable_cols))]
                    ].to_numpy(dtype=np.float64)
                    llm_prior_scores = (cand_components @ cv_variable_weights).astype(np.float32)
                elif online_prior_correction:
                    theta = _fit_online_prior_model(
                        train_df, public.variable_cols, public.target_col,
                        value_scores, pair_scores, alpha=correction_alpha,
                    )
                    llm_prior_scores = _online_prior_scores(
                        candidate_pool, public.variable_cols, value_scores,
                        pair_scores, theta,
                    ).astype(np.float32)
                else:
                    llm_prior_scores = candidate_pool["__prior__"].to_numpy(dtype=np.float32)
                if decay_mode == "exponential":
                    decay = math.exp(-round_idx / float(decay_tau))
                else:
                    decay = max(0.0, 1.0 - round_idx / float(decay_rounds))
                if cv_variable_quality:
                    quality = cv_global_quality
                elif reliability_aware:
                    # Out-of-sample quality is recomputed from currently
                    # observed labels only.  This is slower than the original
                    # in-sample Spearman gate but protects the first few rounds
                    # from overconfident, dataset-mismatched priors.
                    quality = _cross_validated_prior_quality(
                        train_df, public.variable_cols, public.target_col,
                        value_scores, pair_scores, alpha=correction_alpha,
                        shrink_k=shrink_k,
                    ) if adaptive_prior else 1.0
                else:
                    quality = prior_quality_factor(own_prior_hist, own_yield_hist, shrink_k=shrink_k) \
                        if adaptive_prior else 1.0
                uncertainty_factor = 1.0
                if uncertainty_gate:
                    _, cand_std = surrogate.predict(X_cand)
                    # A high mean RF uncertainty means the data-driven model
                    # has less evidence, so retain more room for the prior.
                    u = float(np.mean(cand_std) / (np.max(cand_std) + 1e-9))
                    uncertainty_factor = 0.5 + 0.5 * float(np.clip(u, 0.0, 1.0))
                effective_prior_weight = min(
                    float(prior_weight_cap),
                    llm_prior_weight * decay * quality * uncertainty_factor,
                ) + min_prior_weight

            local_idx = select_next(
                strategy=strategy,
                surrogate=surrogate,
                X_candidates=X_cand,
                best_so_far=incumbent,
                round_idx=round_idx,
                n_rounds=n_rounds,
                rng=rng,
                llm_prior_scores=llm_prior_scores,
                llm_prior_weight=effective_prior_weight,
                stochastic_temp=stochastic_temp,
                fusion_mode=fusion_mode,
            )
            pred_mean, _ = surrogate.predict(X_cand[local_idx:local_idx + 1])
            predicted_yield = float(pred_mean[0])

        query_index = int(candidate_pool.iloc[local_idx]["__query_index__"])
        condition = {col: candidate_pool.iloc[local_idx][col] for col in public.variable_cols}

        observed_yield = _query_oracle(oracle, public.target_col, query_index)
        best_queried = max(best_queried, observed_yield)

        # 查询到的点都是本产物，并入自适应先验的观测历史（下一轮质量因子更准）
        if value_scores is not None and adaptive_prior:
            own_prior_hist.append(float(candidate_pool.iloc[local_idx]["__prior__"]))
            own_yield_hist.append(float(observed_yield))

        rationale = None
        if use_llm and rationale_every > 0 and (round_idx + 1) % rationale_every == 0:
            # 特征重要性仅 RF 提供；GP 无此属性时传空列表，解释智能体退化为
            # 仅基于候选条件本身生成理由。
            fi = getattr(getattr(surrogate, "model", None), "feature_importances_", None)
            top_features_idx = list(np.argsort(fi)[::-1][:5]) if fi is not None else []
            rationale = rationale_agent.explain(
                dataset_name, condition, [str(i) for i in top_features_idx]
            )

        record = {
            "step": round_idx + 1,
            "query_index": query_index,
            "condition": condition,
            "observed_yield": observed_yield,
            "predicted_yield": predicted_yield,
            "best_so_far": best_queried,
            "rationale": rationale,
            "effective_prior_weight": float(effective_prior_weight),
            "cv_global_quality": float(cv_global_quality) if cv_variable_quality else None,
            "cv_variable_quality": (
                {col: float(q) for col, q in zip(
                    public.variable_cols,
                    cv_quality_state if cv_quality_state is not None
                    else np.ones(len(public.variable_cols), dtype=float),
                )} if cv_variable_quality else None
            ),
            "cv_variable_weight": (
                {col: float(w) for col, w in zip(public.variable_cols, cv_variable_weights)}
                if cv_variable_quality else None
            ),
            "cv_gain_lcb": (
                {col: float(g) for col, g in zip(public.variable_cols, cv_gain_lcb_state)}
                if cv_variable_quality else None
            ),
            "cv_positive_probability": (
                {col: float(g) for col, g in zip(public.variable_cols, cv_positive_probability)}
                if cv_variable_quality and cv_quality_metric == "rank" else None
            ),
        }
        trajectory.append(record)

        # 把本轮观测并入训练集，供下一轮 retrain
        new_row = candidate_pool.iloc[[local_idx]][public.variable_cols].copy()
        new_row[public.target_col] = observed_yield
        train_df = pd.concat([train_df, new_row], ignore_index=True)
        train_weights = np.concatenate([train_weights, [1.0]])

        candidate_pool = candidate_pool.drop(candidate_pool.index[local_idx]).reset_index(drop=True)

        if use_llm and (round_idx + 1) % reflection_every == 0:
            reflection_agent.reflect(dataset_name, trajectory[-reflection_every:])

    cache.save()
    return trajectory
