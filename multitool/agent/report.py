"""Сохранение результатов: свидетели, CSV, сводка по стратегиям."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .models import Task
from .planner import Outcome


def save(out: Path, task: Task, outcome: Outcome) -> None:
    folder = out / str(task.tid)
    folder.mkdir(parents=True, exist_ok=True)
    for hit in outcome.hits:
        (folder / f"{hit.cell}.in").write_text(hit.data, encoding="utf-8")
    summary = {
        "task": task.tid,
        "limits": {"time_s": task.limits.time_s, "memory_mb": task.limits.memory_mb},
        "inputs": outcome.inputs,
        "valid": outcome.valid,
        "vpr": round(outcome.valid / outcome.inputs, 3) if outcome.inputs else 0.0,
        "hits": [
            {"cell": h.cell, "verdict": h.verdict, "strategy": h.strategy, "elapsed": round(h.elapsed, 3)}
            for h in outcome.hits
        ],
        "unresolved": outcome.unresolved,
        "strategies": outcome.stats,
    }
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(out: Path, rows: list[dict]) -> None:
    with (out / "cells.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["cell", "verdict", "strategy", "elapsed", "found"])
        writer.writeheader()
        writer.writerows(rows)
