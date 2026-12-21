"""采集函数层。对应策略文档第 3.5 节。

三种可选策略：
- expected_improvement: EI，主策略，利用/探索平衡好、计算便宜。
- upper_confidence_bound: UCB，beta 可做时间衰减，用于前期加探索奖励。
- thompson_sampling_select: 配合 RandomForestSurrogate 的逐树采样，
  不需要 EI 的解析形式，探索性更强，适合 baseline 默认策略。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def expected_improvement(mean: np.ndarray, std: np.ndarray, best_so_far: float,
                          xi: float = 0.01) -> np.ndarray:
    std = np.maximum(std, 1e-9)
    improvement = mean - best_so_far - xi
    z = improvement / std
    ei = improvement * norm.cdf(z) + std * norm.pdf(z)
    ei[std < 1e-8] = 0.0
    return ei


def upper_confidence_bound(mean: np.ndarray, std: np.ndarray, beta: float) -> np.ndarray:
    return mean + beta * std


def beta_schedule(round_idx: int, n_rounds: int, beta_start: float = 3.0,
                   beta_end: float = 0.5) -> float:
    """前期探索、后期利用的线性衰减调度，用于 3.5 节的"早期探索奖励"。"""
    progress = min(round_idx / max(n_rounds - 1, 1), 1.0)
    return beta_start + (beta_end - beta_start) * progress


def thompson_sampling_select(surrogate, X_candidates: np.ndarray,
                              rng: np.random.Generator) -> int:
    """返回 argmax 的候选下标（相对于传入的 X_candidates，非全局 index）。"""
    sample = surrogate.sample_posterior(X_candidates, rng)
    return int(np.argmax(sample))


def stochastic_argmax(scores: np.ndarray, rng: np.random.Generator,
                       temperature: float, top_k: int = 5) -> int:
    """在 top-k 候选上按 Boltzmann（softmax）分布采样，而非硬 argmax。

    用于"真随机高效 GP"：GP-EI 是确定性的（训练集固定 + EI 无随机），20 种子
    轨迹完全相同（std=0），不满足赛题"20 次独立运行"口径。用带温度的随机采集
    注入恰到好处的随机性——温度→0 退化为 argmax（保样本效率），温度适中则在
    最优的几个候选间随机（产生种子多样性）。按 top-k 内分数的标准差归一化温度，
    使同一温度在不同数据集/量纲下语义一致。"""
    if temperature <= 0:
        return int(np.argmax(scores))
    k = min(top_k, len(scores))
    top_idx = np.argpartition(scores, -k)[-k:]
    s = scores[top_idx].astype(np.float64)
    scale = s.std()
    if scale < 1e-12:
        return int(top_idx[rng.integers(k)])  # top-k 齐平，等概率随机打破
    logits = (s - s.max()) / (scale * temperature)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return int(top_idx[rng.choice(k, p=p)])


def select_next(
    strategy: str,
    surrogate,
    X_candidates: np.ndarray,
    best_so_far: float,
    round_idx: int,
    n_rounds: int,
    rng: np.random.Generator,
    llm_prior_scores: np.ndarray | None = None,
    llm_prior_weight: float = 0.0,
    stochastic_temp: float = 0.0,
    fusion_mode: str = "weighted",
    arbitration_top_k: int = 15,
) -> int:
    """统一入口，返回相对候选数组的下标。

    llm_prior_scores：第 3.6 节先验智能体的打分（与候选数组等长），
    通过加权融合方式叠加到数值化的采集函数分数上，而非直接替代决策——
    这是"LLM 增强、BO 决策"设计原则的具体落地。

    stochastic_temp>0：对最终分数走 Boltzmann 随机采集（见 stochastic_argmax），
    使确定性代理（GP）也能产生 20 条真正独立的轨迹。thompson 策略本身已随机，
    不叠加此项。

    fusion_mode：先验与 BO 的融合方式。
      "weighted"     —— min-max 归一化分数加权求和（默认）。
      "rank"         —— 把 EI 和先验分别变成百分位秩后加权（稿03）。
      "arbitration"  —— 多智能体仲裁：取 BO top-k 与 LLM 先验 top-k 的交集，
                        交集非空则在共识候选里选（体现"两个智能体都认可"），
                        空集则回退到 weighted 融合。更贴近"协同决策"叙事，
                        且决策依据可解释（可报告本轮是否达成共识）。
    """
    if strategy == "thompson":
        idx = thompson_sampling_select(surrogate, X_candidates, rng)
        scores = None
    elif strategy == "ei":
        mean, std = surrogate.predict(X_candidates)
        scores = expected_improvement(mean, std, best_so_far)
        idx = int(np.argmax(scores))
    elif strategy == "ucb":
        mean, std = surrogate.predict(X_candidates)
        beta = beta_schedule(round_idx, n_rounds)
        scores = upper_confidence_bound(mean, std, beta)
        idx = int(np.argmax(scores))
    else:
        raise ValueError(f"未知采集策略: {strategy}")

    use_prior = (llm_prior_scores is not None and llm_prior_weight > 0
                 and scores is not None)

    if use_prior and fusion_mode == "arbitration":
        idx, scores = _arbitrate(scores, llm_prior_scores, llm_prior_weight,
                                  arbitration_top_k)
    elif use_prior and fusion_mode == "rank":
        from scipy.stats import rankdata
        n = len(scores)
        if n <= 1:
            norm_scores = np.zeros_like(scores, dtype=np.float64)
            norm_prior = np.zeros_like(llm_prior_scores, dtype=np.float64)
        else:
            norm_scores = (rankdata(scores, method="average") - 1.0) / (n - 1.0)
            norm_prior = (rankdata(llm_prior_scores, method="average") - 1.0) / (n - 1.0)
        scores = (1 - llm_prior_weight) * norm_scores + llm_prior_weight * norm_prior
        idx = int(np.argmax(scores))
    elif use_prior:
        norm_scores = _minmax_norm(scores)
        norm_prior = _minmax_norm(llm_prior_scores)
        scores = (1 - llm_prior_weight) * norm_scores + llm_prior_weight * norm_prior
        idx = int(np.argmax(scores))

    if stochastic_temp > 0 and scores is not None:
        idx = stochastic_argmax(scores, rng, stochastic_temp)

    return idx


def _arbitrate(scores: np.ndarray, prior_scores: np.ndarray,
               prior_weight: float, top_k: int) -> tuple[int, np.ndarray]:
    """多智能体仲裁：BO top-k ∩ 先验 top-k。

    返回 (选中下标, 用于后续可选随机采集的分数向量)。共识非空时，把分数向量
    置为"仅在共识集合上有效的加权融合分"（集合外置 -inf），这样即便叠加随机采集
    也只在共识候选间抖动；共识为空时退回全局加权融合分。"""
    n = len(scores)
    k = min(top_k, n)
    bo_top = set(np.argpartition(scores, -k)[-k:].tolist())
    prior_top = set(np.argpartition(prior_scores, -k)[-k:].tolist())
    consensus = bo_top & prior_top

    norm_scores = _minmax_norm(scores)
    norm_prior = _minmax_norm(prior_scores)
    fused = (1 - prior_weight) * norm_scores + prior_weight * norm_prior

    if consensus:
        masked = np.full(n, -np.inf, dtype=np.float64)
        cons_idx = np.fromiter(consensus, dtype=int)
        masked[cons_idx] = fused[cons_idx]
        return int(np.argmax(masked)), masked
    return int(np.argmax(fused)), fused


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)
