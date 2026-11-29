"""Аудит валидности входов: проверяем границы и формат из условия."""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from agent import models, planner, structgen

RANGE = re.compile(r"(\d[\d\s]*)\s*\\(?:le|leq)\s*([a-zA-Z_]+)\s*\\(?:le|leq)\s*([^$\\\n]+)")


def tex_num(raw: str) -> int | None:
    expr = raw.replace("\\cdot", "*").replace("$", "").replace(" ", "").replace(",", ".")
    expr = re.sub(r"\\[a-z]+", "", expr)
    if not expr or not re.fullmatch(r"[\d*^().]+", expr):
        return None
    try:
        return int(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:  # noqa: BLE001
        return None


def bounds(statement: str) -> dict[str, tuple[int, int]]:
    start = statement.find("## Формат ввода")
    end = statement.find("## Формат вывода")
    section = statement[start:end if end > start else len(statement)]
    result: dict[str, tuple[int, int]] = {}
    for low, name, high in RANGE.findall(section):
        value = tex_num(high)
        try:
            low_value = int(low.replace(" ", ""))
        except ValueError:
            continue
        if value is not None and value >= low_value:
            result.setdefault(name, (low_value, value))
    return result


def sum_bound(statement: str) -> int | None:
    match = re.search(r"sum of [a-z_]+[^.]*?\\(?:le|leq)\s*([^$\\\n.]+)", statement)
    return tex_num(match.group(1)) if match else None


def parse_with(name: str, lines: list[str], index: int):
    for parser in structgen.PARSERS:
        if parser.__name__.lstrip("_") == name:
            try:
                return parser(lines, index)
            except IndexError:
                return None
    return None


def validate(text: str, sample: str, rules: dict[str, tuple[int, int]], limit_sum: int | None) -> str:
    found = structgen.shape(structgen._lines(sample))
    if found is None:
        return "unknown"
    mode, name, _ = found
    lines = structgen._lines(text)
    cases, index = [], 0 if mode == "single" else 1
    if mode == "multi":
        try:
            total = int(lines[0])
        except (ValueError, IndexError):
            return "invalid"
        if "t" in rules and not rules["t"][0] <= total <= rules["t"][1]:
            return "invalid"
        if total > 100000:
            return "invalid"
    else:
        total = 1
    for _ in range(total):
        got = parse_with(name, lines, index)
        if got is None:
            return "invalid"
        case, index = got
        cases.append(case)
    if index != len(lines):
        return "invalid"
    sizes = 0
    for case in cases:
        kind = case["kind"]
        n = int(case.get("n") or 0)
        sizes += n
        if "n" in rules and not rules["n"][0] <= n <= rules["n"][1]:
            return "invalid"
        if kind == "array":
            values = case["arr"]
        elif kind == "k_array":
            values = case["arr"]
        elif kind == "m_values":
            values = case["arr"]
        else:
            values = []
        if values:
            low, high = rules.get("a_i") or rules.get("a") or (-10**18, 10**18)
            if not low <= min(values) and max(values) <= high:
                return "invalid"
            if any(v < low or v > high for v in values):
                return "invalid"
    if limit_sum is not None and sizes > limit_sum:
        return "invalid"
    return "valid"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", default="custom_dataset/custom-dataset")
    parser.add_argument("--tasks", default="")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--budget", type=int, default=120)
    parser.add_argument("--seconds", type=float, default=25.0)
    parser.add_argument("--out", default="audit.jsonl")
    args = parser.parse_args()
    root = Path(args.problems)
    ids = ([int(x) for x in args.tasks.split(",")] if args.tasks
           else sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()))
    rows = []
    with Path(args.out).open("w", encoding="utf-8") as handle:
        for tid in ids[:args.limit]:
            task = models.load(root / str(tid))
            rules = bounds(task.statement)
            limit_sum = sum_bound(task.statement)
            result = planner.search(task, budget=args.budget, seconds=args.seconds, seed=1)
            stats = {"valid": 0, "invalid": 0, "unknown": 0}
            for hit in result.hits:
                verdict = validate(hit.data, task.samples[0], rules, limit_sum)
                stats[verdict] += 1
            row = {"tid": tid, "hits": len(result.hits), **stats,
                   "hit_list": [{"cell": h.cell, "strategy": h.strategy, "check": validate(
                       h.data, task.samples[0], rules, limit_sum)} for h in result.hits]}
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{tid}: hits={row['hits']} valid={row['valid']} invalid={row['invalid']} unknown={row['unknown']}", flush=True)
    total = sum(r["hits"] for r in rows)
    invalid = sum(r["invalid"] for r in rows)
    print(f"ИТОГО hit={total} invalid={invalid} ({invalid/max(1,total):.0%}) valid={sum(r['valid'] for r in rows)} unknown={sum(r['unknown'] for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
