#!/usr/bin/env python
"""A2 —— 竞赛两数据集（buchwald_sub4 / suzuki）的 GP+LLM vs GP+EI 配对对照。

为保证"唯一差异是先验"，这里对竞赛数据集**用同一 GP 配置新跑两条线**（不复用来源不明的
edbo_style），逐种子配对（同 seed = 同 10 点初始）：
  gp_ei_a2  : GP + EI + random_init=10（无先验）
  gp_llm_a2 : 同上 + use_llm=True（自适应 LLM 先验）
输出到 paper_baselines/{gp_ei_a2,gp_llm_a2}/{ds}/seed_{s}.pt。

必须在 mars_env（含 botorch）中运行：
  <mars_env python> scripts/run_a2_gp_competition.py
"""
from __future__ import annotations

import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
SUB = CODE.parent
sys.path.insert(0, str(CODE))

from src.utils import SEEDS, save_pt  # noqa: E402
from src.bo_loop import run_single_seed  # noqa: E402

CONFIGS = {
    "gp_ei_a2":  dict(surrogate_type="gp", strategy="ei", random_init=10),
    "gp_llm_a2": dict(surrogate_type="gp", strategy="ei", random_init=10, use_llm=True),
}


def main():
    for cfg_name, kw in CONFIGS.items():
        for ds in ["buchwald_sub4", "suzuki"]:
            out_dir = SUB / "results" / "supporting" / "paper_baselines" / cfg_name / ds
            out_dir.mkdir(parents=True, exist_ok=True)
            for s in SEEDS[:20]:
                f = out_dir / f"seed_{s}.pt"
                if f.exists():
                    continue
                traj = run_single_seed(ds, s, n_rounds=40, reflection_every=10 ** 9, **kw)
                save_pt({"seed": s, "dataset": ds, "trajectory": traj}, f)
                print(f"  {ds}/{cfg_name} seed {s}: best={traj[-1]['best_so_far']:.2f}", flush=True)
    print("A2_GP_COMPETITION_DONE", flush=True)


if __name__ == "__main__":
    main()
