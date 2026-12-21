#!/usr/bin/env python
"""Prepare six external finite-pool optimization tasks.

Raw files are intentionally kept separate from prepared feature matrices.  The
prepared files contain model features, an offline oracle utility, and a label-
free mapping from candidates to LLM-scored variable levels.
"""
from __future__ import annotations

import argparse

from cross_domain_common import PREPARERS, TASKS, save_task


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(PREPARERS), choices=list(PREPARERS))
    args = ap.parse_args()
    for name in args.datasets:
        task = PREPARERS[name]()
        path = save_task(task)
        print(
            f"{name}: n={len(task.utility)} features={task.X.shape[1]} "
            f"target=[{task.raw_target.min():.4g}, {task.raw_target.max():.4g}] "
            f"direction={TASKS[name]['direction']} -> {path}",
            flush=True,
        )


if __name__ == "__main__":
    main()

