"""Замер на custom-dataset с бюджетом 30 минут и лимитом 6 минут на задачу."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from agent import inputcheck, models, planner


def load_manifest(root: Path) -> dict[int, dict]:
    path = root / "manifest.json"
    if not path.is_file():
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {int(p["id"]): p for p in manifest.get("problems", [])}


def markdown(rows: list[dict], meta: dict[int, dict], cells: int, elapsed: float) -> str:
    hits = sum(len(row.get("hits", [])) for row in rows)
    lines = [
        "# Custom-dataset: прогон с лимитом 6 минут на задачу",
        "",
        f"- задач: {len(rows)}",
        f"- клеток: {cells}",
        f"- найдено: {hits} ({hits / cells:.1%})" if cells else "- найдено: 0",
        f"- время: {elapsed / 60:.1f} мин",
        "",
        "| категория | найдено | клеток | доля |",
        "|---|---|---|---|",
    ]
    by_category: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        category = str(meta.get(row["tid"], {}).get("category", "—"))
        by_category[category][0] += len(row.get("hits", []))
        by_category[category][1] += int(row.get("cells", 5))
    for category, (found, total) in sorted(by_category.items(), key=lambda kv: kv[1][0] / max(1, kv[1][1])):
        lines.append(f"| {category} | {found} | {total} | {found / total:.0%} |")
    lines += ["", "| задача | найдено | валидных | время |", "|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['tid']} | {len(row.get('hits', []))}/{row.get('cells', 5)} | "
                     f"{row.get('valid', 0)} | {row.get('seconds', 0)} с |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", default="custom_dataset/custom-dataset")
    parser.add_argument("--tasks", default="", help="список id через запятую; пусто — все")
    parser.add_argument("--limit", type=int, default=0, help="взять первые N задач")
    parser.add_argument("--budget", type=int, default=600, help="входов на задачу")
    parser.add_argument("--seconds", type=float, default=360.0, help="секунд на задачу")
    parser.add_argument("--total-minutes", type=float, default=30.0, help="общий лимит прогона")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-validate", action="store_true", help="не проверять входы (старая метрика)")
    parser.add_argument("--out", default="bench_custom.jsonl")
    parser.add_argument("--report", default="", help="путь к markdown-отчёту")
    args = parser.parse_args()

    root = Path(args.problems)
    out = Path(args.out)
    ids = ([int(x) for x in args.tasks.split(",") if x.strip()] if args.tasks
           else sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()))
    if args.limit:
        ids = ids[:args.limit]
    done: set[int] = set()
    rows: list[dict] = []
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append(row)
            done.add(int(row["tid"]))

    meta = load_manifest(root)
    started = time.monotonic()
    deadline = started + args.total_minutes * 60
    cells = 0
    with out.open("a", encoding="utf-8") as handle:
        for index, tid in enumerate(ids):
            if tid in done:
                cells += int(next((r for r in rows if int(r["tid"]) == tid), {}).get("cells", 5))
                continue
            left_total = deadline - time.monotonic()
            if left_total <= 5:
                print("общий лимит исчерпан", flush=True)
                break
            task = models.load(root / str(tid))
            validator = None if args.no_validate else (
                lambda text, task=task: inputcheck.check(text, task) is True)
            cells += len(task.candidates)
            per_task = min(args.seconds, left_total)
            t0 = time.monotonic()
            try:
                result = planner.search(task, budget=args.budget, seconds=per_task, seed=args.seed,
                                        validator=validator)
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
                row = {"tid": tid, "cells": len(task.candidates), "error": f"{type(exc).__name__}: {exc}"[:400],
                       "seconds": round(time.monotonic() - t0, 1)}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            rows.append(row)
            elapsed = time.monotonic() - started
            left = len(ids) - index - 1
            eta = elapsed / max(1, index + 1) * left
            print(f"{tid}: hits={len(row.get('hits', []))}/{row.get('cells', 5)} "
                  f"valid={row.get('valid')} t={row.get('seconds')}s done={index + 1}/{len(ids)} "
                  f"eta={eta / 60:.1f}m total_left={(deadline - time.monotonic()) / 60:.1f}m", flush=True)

    elapsed = time.monotonic() - started
    text = markdown(rows, meta, cells, elapsed)
    report = Path(args.report) if args.report else out.with_suffix(".md")
    report.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
