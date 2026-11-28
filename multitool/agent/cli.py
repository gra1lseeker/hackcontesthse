"""CLI: прогон агента по папке задач без какой-либо подсказки о них."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import adapters, constraints, models, planner, report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", default="problems")
    parser.add_argument("--out", default="agent_out")
    parser.add_argument("--budget", type=int, default=150, help="входов на задачу")
    parser.add_argument("--seconds", type=float, default=120.0, help="секунд на задачу")
    parser.add_argument("--tasks", help="например 1,2,4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=["aggressive", "safe"], default="aggressive")
    parser.add_argument("--adapter", default="auto", help="auto | off | путь к adapter.py")
    args = parser.parse_args()

    root = Path(args.problems)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    task_ids = sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit())
    if args.tasks:
        task_ids = [int(t) for t in args.tasks.split(",")]

    rows: list[dict] = []
    totals = {"hits": 0, "cells": 0, "inputs": 0, "valid": 0}
    for tid in task_ids:
        task = models.load(root / str(tid))
        adapter = None
        if args.adapter != "off":
            path = task.root / "adapter.py" if args.adapter == "auto" else Path(args.adapter)
            if path.exists():
                adapter = adapters.ModuleAdapter.load(path)
                check = adapters.selfcheck(adapter, task)
                print(f"задача {tid}: адаптер {path.name}, самопроверка "
                      f"{'ok' if check['ok'] else 'ПРОВАЛЕНА'} "
                      f"({check['reference_ok']}/{check['generated']})")
                if not check["ok"]:
                    adapter = None
        low, high = constraints.bounds(task.statement)
        guard = constraints.RangeGuard(low, high)
        if adapter is None:
            print(f"задача {tid}: ограничения из условия {guard}")
        started = time.monotonic()
        outcome = planner.search(task, args.budget, args.seconds, args.seed, args.mode, adapter, guard)
        elapsed = time.monotonic() - started
        report.save(out, task, outcome)
        found = {hit.cell for hit in outcome.hits}
        for hit in outcome.hits:
            rows.append({"cell": hit.cell, "verdict": hit.verdict, "strategy": hit.strategy,
                         "elapsed": round(hit.elapsed, 2), "found": 1})
        for cell in outcome.unresolved:
            rows.append({"cell": cell, "verdict": "-", "strategy": "-", "elapsed": 0, "found": 0})
        totals["hits"] += len(found)
        totals["cells"] += len(task.candidates)
        totals["inputs"] += outcome.inputs
        totals["valid"] += outcome.valid
        vpr = outcome.valid / outcome.inputs if outcome.inputs else 0.0
        print(f"задача {tid}: {len(found)}/{len(task.candidates)} за {elapsed:.1f} с, "
              f"входов {outcome.inputs}, валидных {outcome.valid} (VPR {vpr:.0%})")

    report.write_csv(out, rows)
    (out / "totals.json").write_text(json.dumps(totals, ensure_ascii=False, indent=2), encoding="utf-8")
    vpr = totals["valid"] / totals["inputs"] if totals["inputs"] else 0.0
    print(f"итого: {totals['hits']}/{totals['cells']} клеток, "
          f"{totals['valid']}/{totals['inputs']} валидных входов (VPR {vpr:.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
