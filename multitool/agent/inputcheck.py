"""Встроенная проверка входа: границы из условия и частые структурные гарантии.

Возвращает True (валиден), False (нарушает условие) или None (проверить нечем).
Нужна как обязательный фильтр: без неё любой вход считается «взломом», и метрика
завышается в разы.
"""
from __future__ import annotations

import re

from . import structgen
from .models import Task

RANGE = re.compile(r"(\d[\d\s]*)\s*\\(?:le|leq)\s*([a-zA-Z_]+)\s*\\(?:le|leq)\s*([^$\\\n]+)")


def _tex_num(raw: str) -> int | None:
    expr = raw.replace("\\cdot", "*").replace("$", "").replace(" ", "").replace(",", ".")
    expr = re.sub(r"\\[a-z]+", "", expr)
    if not expr or not re.fullmatch(r"[\d*^().]+", expr):
        return None
    try:
        return int(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:  # noqa: BLE001
        return None


def rules(statement: str) -> dict[str, tuple[int, int]]:
    start = statement.find("## Формат ввода")
    end = statement.find("## Формат вывода")
    section = statement[start:end if end > start else len(statement)]
    result: dict[str, tuple[int, int]] = {}
    for low, name, high in RANGE.findall(section):
        value = _tex_num(high)
        try:
            low_value = int(low.replace(" ", ""))
        except ValueError:
            continue
        if value is not None and value >= low_value:
            result.setdefault(name, (low_value, value))
    return result


def sum_bound(statement: str) -> int | None:
    match = re.search(r"sum of [a-z_]+[^.]*?\\(?:le|leq)\s*([^$\\\n.]+)", statement)
    return _tex_num(match.group(1)) if match else None


def _parse(name: str, lines: list[str], index: int):
    for parser in structgen.PARSERS:
        if parser.__name__.lstrip("_") == name:
            try:
                return parser(lines, index)
            except IndexError:
                return None
    return None


def _connected(edges: list[tuple[int, int]], n: int) -> bool:
    if n <= 0:
        return False
    graph: list[list[int]] = [[] for _ in range(n + 1)]
    for left, right in edges:
        if not (1 <= left <= n and 1 <= right <= n):
            return False
        graph[left].append(right)
        graph[right].append(left)
    seen = {1}
    stack = [1]
    while stack:
        node = stack.pop()
        for nxt in graph[node]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return len(seen) == n


def check(text: str, task: Task) -> bool | None:
    found = structgen.shape(structgen._lines(task.samples[0]))
    if found is None:
        return None
    mode, name, _ = found
    lines = structgen._lines(text)
    cases = []
    index = 0 if mode == "single" else 1
    if mode == "multi":
        try:
            total = int(lines[0])
        except (ValueError, IndexError):
            return False
        if total < 1 or total > 100_000:
            return False
    else:
        total = 1
    for _ in range(total):
        got = _parse(name, lines, index)
        if got is None:
            return False
        case, index = got
        cases.append(case)
    if index != len(lines):
        return False

    bounds = rules(task.statement)
    limit_sum = sum_bound(task.statement)
    statement = task.statement.lower()
    total_n = 0
    for case in cases:
        n = int(case.get("n") or 0)
        total_n += n
        if "n" in bounds and not bounds["n"][0] <= n <= bounds["n"][1]:
            return False
        if "t" in bounds and mode == "multi" and not bounds["t"][0] <= total <= bounds["t"][1]:
            return False
        values = case.get("arr") or []
        if values:
            low, high = bounds.get("a_i") or bounds.get("a") or (-10**18, 10**18)
            if any(v < low or v > high for v in values):
                return False
        if any("permutation" in statement for _ in (0,)):
            if sorted(values) != list(range(1, n + 1)):
                return False
        if "distinct" in statement or "unique" in statement:
            if len(set(values)) != len(values):
                return False
        if "sorted" in statement and values != sorted(values):
            return False
        if case["kind"] in {"pairs", "triples", "n_q", "grid"}:
            edges = []
            if case["kind"] == "pairs":
                for row in case["rows"]:
                    try:
                        edges.append((int(row[0]), int(row[1])))
                    except (TypeError, ValueError):
                        return False
            if edges and ("tree" in statement or "connected" in statement):
                if len(edges) != n - 1 or not _connected(edges, n):
                    return False
    if limit_sum is not None and total_n > limit_sum:
        return False
    return True
