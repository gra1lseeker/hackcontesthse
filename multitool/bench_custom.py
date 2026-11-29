"""Замер на custom-dataset: сколько клеток ловит офлайн-планировщик."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from agent import models, planner


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", default="custom_dataset/custom-dataset")
    parser.add_argument("--tasks", default="")
    parser.add_argument("--budget", type=int, default=150)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="bench_custom.jsonl")
    args = parser.parse_args()

    root = Path(args.problems)
    out = Path(args.out)
    ids = ([int(x) for x in args.tasks.split(",")] if args.tasks
           else sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()))
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                done.add(json.loads(line)["tid"])
            except Exception:
                pass
    started = time.monotonic()
    with out.open("a", encoding="utf-8") as handle:
        for index, tid in enumerate(ids):
            if tid in done:
                continue
            task = models.load(root / str(tid))
            t0 = time.monotonic()
            try:
                result = planner.search(task, budget=args.budget, seconds=args.seconds, seed=args.seed)
                row = {
                    "tid": tid,
                    "cells": len(task.candidates),
                    "hits": sorted(h.cell for h in result.hits),
                    "verdicts": {h.cell: h.verdict for h in result.hits},
                    "inputs": result.inputs,
                    "valid": result.valid,
                    "seconds": round(time.monotonic() - t0, 1),
                    "stats": {k: dict(v) for k, v in result.stats.items()},
                }
            except Exception as exc:  # noqa: BLE001
                row = {"tid": tid, "error": f"{type(exc).__name__}: {exc}"[:400]}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            elapsed = time.monotonic() - started
            left = len(ids) - index - 1
            eta = elapsed / max(1, index + 1) * left
            print(f"{tid}: hits={len(row.get('hits', []))}/{row.get('cells', 5)} "
                  f"valid={row.get('valid')} t={row.get('seconds')}s "
                  f"done={index + 1}/{len(ids)} eta={eta / 60:.1f}m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
