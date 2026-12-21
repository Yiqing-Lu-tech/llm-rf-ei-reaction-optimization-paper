"""LLM / 多智能体增强层。对应策略文档第 3.6 节。

设计原则：可插拔、默认关闭。没有 API Key 时，PriorAgent/RationaleAgent 的
调用会直接返回 None / 空字符串，bo_loop.py 据此自动退化为纯 BO 流程，
保证核心决策循环不依赖 API 可用性（壁仞 API 7.17 才开放，比开发启动晚一周，
见备赛策略文档第 3.6 节 / 第 8 章风险表）。

防泄漏红线：本模块任何 prompt 构造函数都不允许接收 Yield/产率数值作为输入，
只能传入候选的化学结构信息（变量名 + IUPAC 名/官能团描述）和反应机理背景。
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .utils import PROJECT_ROOT

LOG_DIR = Path(__file__).resolve().parents[1] / "logs" / "llm_calls"


class LLMClient:
    """OpenAI 兼容协议的轻量封装。默认适配 DeepSeek-V4（思考模式），
    也兼容壁仞提供的 stepfun3.5 / minimax2.x 等 OpenAI-compatible 端点。

    环境变量（按优先级回退）：
        DEEPSEEK_API_KEY 或 LLM_API_KEY   API Key
        LLM_BASE_URL                       endpoint，默认 https://api.deepseek.com
        LLM_MODEL                          模型名，默认 deepseek-v4-flash

    思考模式（对应 deepseek 说明文档）：deepseek-v4-flash 默认支持思考模式，
    通过 extra_body 传入 {"thinking": {"type": "enabled"}, "reasoning_effort": ...}
    开启。思考模式产出的 reasoning_content（模型的推理链）会一并落盘到审计日志，
    直接作为决赛评分「AI Scientist 参与过程与闭环设计」的可追踪证据。
    """

    DEFAULT_BASE_URL = "https://api.deepseek.com"

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        thinking: bool = True,
        reasoning_effort: str = "high",
        thinking_budget: int | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        temperature: float = 0.2,
    ):
        # timeout/max_retries：约束单次调用，避免个别思考型模型（minimax）无限挂起。
        # 默认 None=用 SDK 默认（deepseek 稳定，无需设）。
        self.timeout = timeout
        self.max_retries = max_retries
        # max_tokens：部分思考型模型（如 minimax-2.7）会把大量 token 用于内部推理，
        # 不给足预算会在产出最终 JSON 前被截断（finish_reason=length）。默认 None=不传
        # （用服务端默认，deepseek-v4-flash 正常）；对话型稳健模型无需设置。
        self.max_tokens = max_tokens
        self.temperature = float(temperature)
        self.api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("LLM_API_KEY")
        # base_url 传入空字符串时视为「显式禁用」（bo_loop 在 use_llm=False 时会这么传）
        if base_url == "":
            self.base_url = None
        else:
            self.base_url = base_url or os.environ.get("LLM_BASE_URL") or self.DEFAULT_BASE_URL
        self.model = model or os.environ.get("LLM_MODEL", "deepseek-v4-flash")
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        self.thinking_budget = (
            max(128, int(thinking_budget)) if thinking_budget is not None else None
        )
        self.enabled = bool(self.api_key and self.base_url)
        if self.enabled:
            from openai import OpenAI  # 延迟导入，未装依赖时不影响其余模块
            ckw = {}
            if self.timeout is not None:
                ckw["timeout"] = self.timeout
            if self.max_retries is not None:
                ckw["max_retries"] = self.max_retries
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, **ckw)
        else:
            self._client = None

    def _extra_body(self) -> dict:
        # SiliconFlow models (notably Qwen/GLM) may think by default.  Omitting
        # the flag is therefore not equivalent to a controlled non-thinking
        # condition; send the platform's documented boolean explicitly.
        if self.base_url and "siliconflow" in self.base_url.lower():
            body: dict[str, object] = {"enable_thinking": bool(self.thinking)}
            if self.thinking and self.thinking_budget is not None:
                body["thinking_budget"] = self.thinking_budget
            elif self.thinking and (
                "deepseek" in self.model.lower() or "glm-5.2" in self.model.lower()
            ):
                body["reasoning_effort"] = self.reasoning_effort
            return body
        if not self.thinking:
            # DeepSeek V4/V4.1 enables thinking by default. Explicitly disable
            # it so non-thinking runs return JSON in ``content``.
            if self.base_url and "deepseek.com" in self.base_url.lower():
                return {"thinking": {"type": "disabled"}}
            return {}
        return {"thinking": {"type": "enabled"}, "reasoning_effort": self.reasoning_effort}

    def chat(self, system_prompt: str, user_prompt: str, tag: str,
             *, json_response: bool = False) -> str | None:
        if not self.enabled:
            return None
        kwargs = dict(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            extra_body=self._extra_body(),
        )
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if json_response and self.base_url and (
            "siliconflow" in self.base_url.lower()
            or "deepseek.com" in self.base_url.lower()
        ):
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        content = msg.content
        reasoning = getattr(msg, "reasoning_content", None)
        _log_call(
            tag, system_prompt, user_prompt, content, reasoning=reasoning,
            model=self.model, base_url=self.base_url,
            temperature=self.temperature, thinking=self.thinking,
            reasoning_effort=self.reasoning_effort,
            thinking_budget=self.thinking_budget,
        )
        return content


def _log_call(tag: str, system_prompt: str, user_prompt: str, response: str,
              reasoning: str | None = None, *, model: str | None = None,
              base_url: str | None = None, temperature: float | None = None,
              thinking: bool | None = None,
              reasoning_effort: str | None = None,
              thinking_budget: int | None = None) -> None:
    """所有 LLM 调用落盘，作为第 7 章防泄漏审计 + 决赛问辩闭环设计的证据链。

    思考模式下额外记录 reasoning_content（模型推理链），用于展示 AI Scientist
    的决策过程。注意：reasoning 仅用于审计与展示，不参与任何数值决策。
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tag": tag,
        "model": model,
        "base_url": base_url,
        "temperature": temperature,
        "thinking": thinking,
        "reasoning_effort": reasoning_effort,
        "thinking_budget": thinking_budget,
        "system": system_prompt,
        "user": user_prompt,
        "reasoning": reasoning,
        "response": response,
    }
    log_file = LOG_DIR / f"{tag}.jsonl"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _log_prior_error(*, dataset_name: str, variable: str, attempt: int,
                     max_attempts: int, error: str, client: "LLMClient") -> None:
    """Persist provider/parse failures without recording credentials."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_name,
        "variable": variable,
        "attempt": int(attempt),
        "max_attempts": int(max_attempts),
        "model": client.model,
        "base_url": client.base_url,
        "temperature": client.temperature,
        "thinking": client.thinking,
        "reasoning_effort": client.reasoning_effort,
        "thinking_budget": client.thinking_budget,
        "error": error,
    }
    with open(LOG_DIR / "prior_errors.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _valid_score_list(scores: list[float] | None, expected_len: int) -> bool:
    if scores is None or len(scores) != expected_len:
        return False
    try:
        return all(math.isfinite(float(x)) and 0.0 <= float(x) <= 10.0
                   for x in scores)
    except (TypeError, ValueError):
        return False


def _valid_score_mapping(mapping: object, values: list[object]) -> bool:
    if not isinstance(mapping, dict):
        return False
    expected = {str(v) for v in values}
    if set(mapping) != expected:
        return False
    return _valid_score_list(list(mapping.values()), len(values))


PRIOR_SYSTEM_PROMPT = """你是一名精通钯催化偶联反应（Buchwald-Hartwig C-N 偶联、
Suzuki-Miyaura C-C 偶联）机理的合成化学专家。你会看到某一个反应变量
（如配体 Ligand、碱 Base、添加剂 Additive、溶剂 Solvent、亲电试剂 Electrophile、
亲核试剂 Nucleophile）的一组候选取值（IUPAC 名称）。请仅依据反应机理知识，
对该变量的每个取值单独打一个 0-10 的分数，表示它在该类偶联反应中促成高产率的
相对潜力（10=机理上最有利，0=最不利）。评判依据示例：
- 配体：富电子、大位阻的膦配体（如三叔丁基膦、Buchwald 型联芳基膦）通常有利于
  氧化加成和还原消除，评分偏高；给电子弱、小位阻的配体偏低。
- 碱：强度适中、溶解性好的碱有利于转金属化/去质子化；"Nothing"（不加碱）通常偏低。
- 添加剂：能抑制催化剂失活、稳定活性物种的偏高。
- 亲核/亲电试剂：反应活性高的卤代物/硼试剂形式偏高（如碘代>溴代>氯代的氧化加成活性）。
严格要求：只做同一变量内部取值之间的相对排序性质打分，不要预测任何具体产率数值。
你没有、也不会被提供任何实验产率数据，判断完全基于化学机理知识。"""


PAIR_PRIOR_SYSTEM_PROMPT = """你是一名精通钯催化偶联反应机理的合成化学专家。你会看到
一个反应变量对（如配体×碱、亲电试剂×亲核试剂）的一组组合。请对每个组合的**协同
效应**打 0-10 分——关注两个组分搭配是否在机理上相互匹配、协同促成高产率，而不是
各自单独的优劣。例如：大位阻富电子膦配体与强度合适的碱协同利于氧化加成-还原消除的
整体循环；高活性卤代物（碘/溴）与易转金属化的硼试剂形式搭配更顺畅。
严格要求：只做相对排序性质的定性协同打分，不预测任何具体产率数值，判断完全基于机理。"""


class PriorAgent:
    """第 3.6 节角色 1：化学知识先验智能体。用于 initial_round_found_best。

    设计要点（相比每候选打分的改进）：按 options.json 里"每个变量的每个取值"
    分别打分（Buchwald 约 32 个取值、Suzuki 约 35 个），而不是对成千上万个
    完整候选组合打分。这样：
      1. token 量与调用可靠性可控（每个变量一次调用，全数据集一次性完成）；
      2. 契合化学家"分别评估各配体/碱/添加剂效应"的思维方式；
      3. 一个完整候选的先验分 = 其各组分取值打分的均值，可组合到任意候选上。
    结果全程缓存，20 个种子共用一份先验，不重复调用 API。
    """

    def __init__(self, client: LLMClient):
        self.client = client

    def score_option_values(
        self, dataset_name: str, options: dict, variable_cols: list[str],
        cache_path: "Path | None" = None,
        *, strict: bool = False, max_attempts: int = 1,
        retry_delay: float = 2.0, batch_size: int | None = None,
    ) -> dict[str, dict[str, float]] | None:
        """对每个优化变量的每个候选取值打分。

        返回 {变量名: {取值: 分数}}；LLM 不可用时返回 None，
        调用方据此跳过先验融合，纯 BO 继续运行。

        cache_path：先验分数落盘路径。先验只依赖分子结构、与随机种子无关，
        20 个种子应复用同一份先验，避免 20× 的重复 API 调用。命中缓存时
        直接读取，不再请求 LLM。
        """
        # 正式缓存只包含完整、通过校验的结果。生成中断时，已成功的变量写入
        # ``*.partial``，下次只补齐失败变量，不重复支付成功调用的费用。
        if cache_path is not None and cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        if not self.client.enabled:
            return None
        partial_path = (cache_path.with_suffix(cache_path.suffix + ".partial")
                        if cache_path is not None else None)
        result: dict[str, dict[str, float]] = {}
        if partial_path is not None and partial_path.exists():
            try:
                with open(partial_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    result = loaded
            except (OSError, json.JSONDecodeError):
                result = {}
        partial_result = dict(result)
        failures: list[str] = []
        max_attempts = max(1, int(max_attempts))
        requested_batch_size = max(0, int(batch_size or 0))
        for col in variable_cols:
            values = list(options.get(col, []))
            if not values:
                continue
            cached_mapping = partial_result.get(col)
            if _valid_score_mapping(cached_mapping, values):
                continue
            # Partial mappings may contain successful batches from an earlier
            # interrupted run.  Keep only finite 0-10 scores for current values.
            collected: dict[str, float] = {}
            if isinstance(cached_mapping, dict):
                for value in values:
                    key = str(value)
                    score = cached_mapping.get(key)
                    if _valid_score_list([score], 1):
                        collected[key] = float(score)
            if _valid_score_mapping(collected, values):
                result[col] = {str(v): collected[str(v)] for v in values}
                partial_result[col] = result[col]
                continue
            pending = [value for value in values if str(value) not in collected]
            current_batch_size = requested_batch_size or max(1, len(pending))
            batches = [pending[i:i + current_batch_size]
                       for i in range(0, len(pending), current_batch_size)]
            column_failed = False
            for batch_index, batch_values in enumerate(batches, start=1):
                batch_label = (f"{col}[batch {batch_index}/{len(batches)}]"
                               if len(batches) > 1 else col)
                user_prompt = (
                    f"数据集：{dataset_name}\n变量名：{col}\n"
                    f"候选取值列表（第 {batch_index}/{len(batches)} 批，JSON 数组）：\n"
                    + json.dumps(batch_values, ensure_ascii=False)
                    + f"\n本批共有 {len(batch_values)} 个候选。请返回一个 JSON 对象，"
                    + f"唯一字段为 scores；scores 必须恰好包含 {len(batch_values)} 个数值，"
                    + "与输入顺序严格一致。每个数值必须满足 0 <= score <= 10，"
                    + "不得使用负数或大于 10 的数值。"
                    + "严格使用格式 {\"scores\":[8.0, 6.5]}，不要返回解释或其他字段。"
                )
                scores = None
                last_error = "unknown error"
                for attempt in range(1, max_attempts + 1):
                    try:
                        response = self.client.chat(
                            PRIOR_SYSTEM_PROMPT, user_prompt,
                            tag=f"prior_{dataset_name}_{col}_batch{batch_index}",
                            json_response=True,
                        )
                        scores = _parse_score_array(
                            response, expected_len=len(batch_values)
                        )
                        if not _valid_score_list(scores, len(batch_values)):
                            scores = None
                            last_error = "response was not a valid 0-10 JSON score array"
                        else:
                            break
                    except Exception as e:  # noqa: BLE001 provider/network error
                        last_error = f"{type(e).__name__}: {e}"
                    _log_prior_error(
                        dataset_name=dataset_name, variable=batch_label,
                        attempt=attempt, max_attempts=max_attempts,
                        error=last_error, client=self.client,
                    )
                    print(f"    [warn] {dataset_name}/{batch_label} attempt "
                          f"{attempt}/{max_attempts} failed: {last_error}", flush=True)
                    if attempt < max_attempts and retry_delay > 0:
                        time.sleep(float(retry_delay) * attempt)
                if scores is None:
                    failures.append(f"{batch_label}: {last_error}")
                    column_failed = True
                    if not strict:
                        scores = [5.0] * len(batch_values)
                    else:
                        continue
                collected.update({str(v): float(s)
                                  for v, s in zip(batch_values, scores)})
                partial_result[col] = collected
                if partial_path is not None:
                    partial_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(partial_path, "w", encoding="utf-8") as f:
                        json.dump(partial_result, f, ensure_ascii=False, indent=2)
            if column_failed and strict:
                result.pop(col, None)
                continue
            result[col] = {str(v): collected[str(v)] for v in values}
            partial_result[col] = result[col]
        if failures and strict:
            joined = "; ".join(failures)
            raise RuntimeError(
                f"Incomplete LLM prior for {dataset_name}; formal cache was not written. "
                f"Failed variables: {joined}"
            )
        if cache_path is not None and not failures:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            if partial_path is not None:
                partial_path.unlink(missing_ok=True)
        return result

    @staticmethod
    def candidate_prior(condition: dict, value_scores: dict[str, dict[str, float]]) -> float:
        """由各组分取值打分求一个完整候选的先验分（均值），缺失取值记为中性 5.0。"""
        comp = [value_scores.get(col, {}).get(str(val), 5.0) for col, val in condition.items()]
        return float(sum(comp) / len(comp)) if comp else 5.0

    PAIR_SEP = "||"

    def score_pair_values(
        self, dataset_name: str, options: dict, pairs: list[tuple[str, str]],
        cache_path: "Path | None" = None,
    ) -> dict[str, dict[str, float]] | None:
        """交互感知先验：对关键变量对（如配体×碱、亲电×亲核）的组合打协同分。

        单变量独立打分再取均值，会丢失"某配体只与某碱协同"这类交互信息。这里让
        LLM 对指定变量对的**笛卡尔组合**打 0-10 协同分，补上交互项。

        返回 {"colA||colB": {"valA||valB": score}}；用 "||" 拼接以便 JSON 缓存
        （JSON 键不能是元组）。LLM 不可用返回 None。
        """
        # 缓存先于 enabled 检查（同 score_option_values），支持离线复现。
        if cache_path is not None and cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        if not self.client.enabled:
            return None
        result: dict[str, dict[str, float]] = {}
        for a, b in pairs:
            va, vb = list(options.get(a, [])), list(options.get(b, []))
            if not va or not vb:
                continue
            combos = [(x, y) for x in va for y in vb]
            combo_labels = [f"{x} + {y}" for x, y in combos]
            user_prompt = (
                f"数据集：{dataset_name}\n变量对：{a} 与 {b}\n"
                f"以下是二者的组合列表（JSON 数组，格式 'A取值 + B取值'）：\n"
                + json.dumps(combo_labels, ensure_ascii=False)
                + f"\n请评估每个组合的**协同效应**——不是各自单独的好坏，而是这个 {a}"
                + f" 与这个 {b} 搭配是否协同促成高产率（考虑机理上的匹配，如配体位阻/"
                + "电子性质与碱强度/溶解性的配合，亲电试剂活性与亲核试剂转金属化能力的匹配）。"
                + "返回一个 JSON 对象，唯一字段为 scores。scores 必须是与输入等长、"
                + "顺序一致的数组，每个元素为 0-10 打分。"
                + "严格使用格式 {\"scores\":[8.0, 6.5]}，不要返回解释或其他字段。"
            )
            response = self.client.chat(
                PAIR_PRIOR_SYSTEM_PROMPT, user_prompt,
                tag=f"pairprior_{dataset_name}_{a}_{b}", json_response=True,
            )
            scores = _parse_score_array(response, expected_len=len(combos))
            if scores is None:
                scores = [5.0] * len(combos)
            key = f"{a}{self.PAIR_SEP}{b}"
            result[key] = {
                f"{x}{self.PAIR_SEP}{y}": s for (x, y), s in zip(combos, scores)
            }
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        return result

    @classmethod
    def candidate_pair_prior(cls, condition: dict,
                              pair_scores: dict[str, dict[str, float]]) -> float | None:
        """由变量对协同分求一个候选的交互先验分（各对的均值）。无可用对时返回 None。"""
        comps = []
        for pair_key, mapping in pair_scores.items():
            a, b = pair_key.split(cls.PAIR_SEP)
            if a in condition and b in condition:
                vk = f"{condition[a]}{cls.PAIR_SEP}{condition[b]}"
                comps.append(mapping.get(vk, 5.0))
        if not comps:
            return None
        return float(sum(comps) / len(comps))


def prior_quality_factor(prior_scores, yields, shrink_k: float = 10.0) -> float:
    """先验权重自适应的核心：用**已合法观测到的标签**估计先验有多可信，
    返回 [0,1] 的质量因子，供 bo_loop 按数据集/轮次动态缩放先验权重。

    ★防泄漏说明★：这里只用初始训练集 + 算法已查询过的点（都是可合法使用的
    标签），**绝不使用 test/searchspace 的真值**。这与"用离线 searchspace ρ 直接
    设超参"有本质区别——后者会把测试标签引入超参调节，属于数据泄漏。

    做法：Spearman 秩相关（先验分 vs 真实产率），clip 到 [0,1]（负相关→0，
    直接关掉先验），再乘以样本量收缩因子 n/(n+k)——小样本的高相关多半是过拟合
    （如 Buchwald 本产物仅 7 点时 ρ=0.93），收缩后回到与离线真值一致的量级
    （0.93·7/17≈0.38，接近离线 ρ=0.49；Suzuki 0.295·29/39≈0.22，接近 0.20）。

    离线校准见 scripts/validate_prior.py 的对照。样本过少或先验分全同时返回
    中性 0.5，避免早期噪声主导。
    """
    import numpy as np
    from scipy.stats import spearmanr

    prior_scores = np.asarray(prior_scores, dtype=float)
    yields = np.asarray(yields, dtype=float)
    n = len(yields)
    if n < 4 or np.ptp(prior_scores) < 1e-9 or np.ptp(yields) < 1e-9:
        return 0.5
    rho, _ = spearmanr(prior_scores, yields)
    if not np.isfinite(rho):
        return 0.5
    rho = float(np.clip(rho, 0.0, 1.0))
    return rho * n / (n + shrink_k)


RATIONALE_SYSTEM_PROMPT = """你是一名合成化学专家，需要为一次反应条件推荐写一句
简短的化学语言解释（不超过 80 字），说明为什么这个条件组合有较高产率潜力。
你会看到被选中的候选条件，以及代理模型认为最重要的几个特征。请结合反应机理
给出解释，不要编造没有依据的具体产率数值。"""


class RationaleAgent:
    """第 3.6 节角色 2：候选推荐解释智能体。对应"科学合理性与可解释性"评分点。"""

    def __init__(self, client: LLMClient):
        self.client = client

    def explain(self, dataset_name: str, condition: dict, top_features: list[str]) -> str | None:
        if not self.client.enabled:
            return None
        user_prompt = (
            f"数据集：{dataset_name}\n被选中的候选条件：{json.dumps(condition, ensure_ascii=False)}\n"
            f"代理模型最重要的特征：{top_features}\n请给出推荐理由。"
        )
        return self.client.chat(RATIONALE_SYSTEM_PROMPT, user_prompt, tag=f"rationale_{dataset_name}")


REFLECTION_SYSTEM_PROMPT = """你是化学反应条件优化项目的分析助手。你会看到最近若干轮
的实验条件与观测产率，请总结目前呈现出的规律（例如哪类配体/添加剂/碱的组合
系统性偏高或偏低），用于后续轮次的策略调整参考。请保持简洁、可核查，
不要过度泛化只出现过一两次的偶然现象。"""


class ReflectionAgent:
    """第 3.6 节角色 3：反思智能体。每 5~10 轮调用一次，写入闭环审计日志。"""

    def __init__(self, client: LLMClient):
        self.client = client

    def reflect(self, dataset_name: str, recent_trajectory: list[dict]) -> str | None:
        if not self.client.enabled:
            return None
        user_prompt = (
            f"数据集：{dataset_name}\n最近若干轮记录：\n"
            + json.dumps(recent_trajectory, ensure_ascii=False)
        )
        return self.client.chat(REFLECTION_SYSTEM_PROMPT, user_prompt, tag=f"reflection_{dataset_name}")


def _parse_score_array(response: str | None, expected_len: int) -> list[float] | None:
    if response is None:
        return None
    # Accept the requested {"scores": [...]}, a bare array, Markdown JSON
    # fences, or JSON embedded in a short explanatory sentence. Length and
    # range validation remain strict in the caller.
    def _coerce(obj: object) -> list[float] | None:
        if isinstance(obj, dict):
            obj = obj.get("scores")
        if not isinstance(obj, list) or len(obj) != expected_len:
            return None
        out: list[float] = []
        try:
            for item in obj:
                if isinstance(item, bool):
                    return None
                if isinstance(item, dict):
                    if "score" in item:
                        item = item["score"]
                    else:
                        item = next(
                            (v for v in item.values()
                             if isinstance(v, (int, float)) and not isinstance(v, bool)),
                            None,
                        )
                if item is None:
                    return None
                out.append(float(item))
        except (TypeError, ValueError):
            return None
        return out

    cleaned = response.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    decoder = json.JSONDecoder()
    candidates = [cleaned]
    candidates.extend(cleaned[m.start():] for m in re.finditer(r"[\[{]", cleaned))
    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            obj, _ = decoder.raw_decode(candidate)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        parsed = _coerce(obj)
        if parsed is not None:
            return parsed
    # 兜底：宽松地用正则抽取所有浮点数（应对 minimax 等模型在数组里混入
    # 幻觉文本，如 "[7. Cummings, 2.5, 9.5]"）。仅当抽到的数字个数恰好等于
    # 期望长度时才采纳，避免误取到无关数字；否则返回 None（上层记为中性 5.0）。
    # 该兜底不影响 deepseek 的干净输出（已在上一步命中），只让跨模型比较更公平。
    nums = re.findall(r"-?\d+(?:\.\d+)?", response)
    if len(nums) == expected_len:
        try:
            return [float(x) for x in nums]
        except ValueError:
            return None
    return None

