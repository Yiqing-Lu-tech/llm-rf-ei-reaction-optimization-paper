#!/usr/bin/env python
"""Generate one cached, label-free LLM prior for each external task.

The selected paper configuration is reused without external-task tuning:
DeepSeek-V4-Flash, temperature 0.2, non-thinking.  Only task descriptions and
candidate levels are sent to the model.  Objective values are never included.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from src.llm_agent import LLMClient  # noqa: E402
from cross_domain_common import PREPARED, RESULTS, TASKS, load_task, scores_to_prior  # noqa: E402


SYSTEM = """You are a careful scientific prior elicitation assistant.
Score each supplied candidate level from 0 to 10 for its relative potential to
achieve the stated optimization objective.  Use general scientific knowledge
only.  You are not given and must not infer any labels from the benchmark.
Return exactly one JSON object of the form {\"scores\": [s1, s2, ...]} in the
same order as the levels.  Do not add prose.  Scores must be finite numbers in
[0, 10].  When evidence is weak, use moderate scores rather than invented
precision.  Treat explicit missing/none levels as neutral (5)."""


def parse_scores(text: str | None, n: int) -> list[float]:
    if not text:
        raise ValueError("empty response")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    obj = json.loads(cleaned)
    values = obj.get("scores") if isinstance(obj, dict) else None
    if not isinstance(values, list) or len(values) != n:
        raise ValueError(f"expected {n} scores")
    out = [float(x) for x in values]
    if not all(0.0 <= x <= 10.0 for x in out):
        raise ValueError("scores outside [0, 10]")
    return out


def safe_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:80]


def score_axis(client: LLMClient, dataset: str, axis: dict, *, max_attempts: int = 3) -> dict[str, float]:
    levels = [str(x) for x in axis["levels"]]
    batch_size = int(axis.get("batch_size", 40))
    mapping: dict[str, float] = {}
    for start in range(0, len(levels), batch_size):
        batch = levels[start:start + batch_size]
        numbered = "\n".join(f"{i + 1}. {value}" for i, value in enumerate(batch))
        prompt = (
            f"Domain: {TASKS[dataset]['domain']}\n"
            f"Task: {TASKS[dataset]['objective']}.\n"
            f"Variable/representation: {axis['description']}.\n"
            f"Score the following {len(batch)} levels in exactly this order:\n{numbered}"
        )
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                reply = client.chat(
                    SYSTEM,
                    prompt,
                    tag=f"cross_domain_{dataset}_{safe_slug(axis['name'])}_{start:04d}",
                    json_response=True,
                )
                scores = parse_scores(reply, len(batch))
                mapping.update(dict(zip(batch, scores)))
                break
            except Exception as exc:  # provider and parse failures are retried
                last_error = exc
                print(f"[warn] {dataset}/{axis['name']} batch {start} attempt {attempt}: {exc}", flush=True)
                time.sleep(min(2 * attempt, 6))
        else:
            raise RuntimeError(f"failed {dataset}/{axis['name']} batch {start}: {last_error}")
    return mapping


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "deepseek-ai/DeepSeek-V4-Flash"))
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--results-dir", default=str(RESULTS), help="directory for prior caches")
    args = ap.parse_args()

    client = LLMClient(model=args.model, temperature=args.temperature, thinking=False,
                       timeout=args.timeout, max_retries=1, max_tokens=4096)
    if not client.enabled:
        raise SystemExit("LLM client not enabled; set LLM_API_KEY and LLM_BASE_URL")

    out_dir = Path(args.results_dir) / "priors"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        task = load_task(name)
        cache = out_dir / f"{name}__{safe_slug(args.model)}__temp{args.temperature:g}.json"
        if cache.exists():
            payload = json.loads(cache.read_text(encoding="utf-8"))
            print(f"{name}: reused {cache}", flush=True)
        else:
            payload = {}
            partial = cache.with_suffix(".partial.json")
            if partial.exists():
                payload = json.loads(partial.read_text(encoding="utf-8"))
            for axis in task.metadata["axes"]:
                if axis["name"] not in payload:
                    payload[axis["name"]] = score_axis(client, name, axis)
                    partial.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            cache.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            if partial.exists():
                partial.unlink()
        prior = scores_to_prior(task, payload)
        npy = out_dir / f"{name}__{safe_slug(args.model)}__temp{args.temperature:g}.npy"
        import numpy as np
        np.save(npy, prior.astype(np.float32))
        print(f"{name}: prior range={prior.min():.3f}..{prior.max():.3f} -> {npy}", flush=True)


if __name__ == "__main__":
    main()

