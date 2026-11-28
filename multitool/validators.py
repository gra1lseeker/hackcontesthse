#!/usr/bin/env python3
"""Валидаторы ограничений по условиям 10 задач. Проверяют только вход."""
from __future__ import annotations

import sys
from pathlib import Path

MAX = 10**6


class Invalid(Exception):
    pass


def ints(data: str) -> list[int]:
    tokens = data.split()
    try:
        return [int(t) for t in tokens]
    except ValueError as exc:
        raise Invalid(f"не число: {exc}") from exc


def one_line(values: list[int], count: int) -> None:
    if len(values) != count:
        raise Invalid(f"ожидалось {count} чисел, получено {len(values)}")


def v1(data: str) -> None:
    values = ints(data)
    one_line(values, 5)
    if any(not 1 <= v <= MAX for v in values):
        raise Invalid("значение вне 1..1e6")


def v2(data: str) -> None:
    values = ints(data)
    one_line(values, 2)
    if any(not 1 <= v <= 10**9 for v in values):
        raise Invalid("A или B вне 1..1e9")


def v3(data: str) -> None:
    lines = data.splitlines()
    n = int(lines[0])
    if not 1 <= n <= 1000:
        raise Invalid("N вне 1..1000")
    names = lines[1:1 + n]
    if len(names) != n:
        raise Invalid("меньше имён, чем N")
    if len(set(names)) != n:
        raise Invalid("имена повторяются")
    for name in names:
        if not name or len(name) > 2000 or not name.isalpha() or not name.islower():
            raise Invalid(f"плохое имя {name!r}")
    k = int(lines[1 + n])
    if not 1 <= k <= 10:
        raise Invalid("k вне 1..10")
    targets = list(map(int, lines[2 + n].split()))
    if len(targets) != k or any(not 1 <= t <= n for t in targets):
        raise Invalid("неверная последовательность a_i")


def v4(data: str) -> None:
    values = ints(data)
    n, cap = values[0], values[1]
    if not (1 <= n <= 100 and 1 <= cap <= 10000):
        raise Invalid("N или M вне ограничений")
    if len(values) != 2 + 2 * n:
        raise Invalid("неверное число чисел")
    weights = values[2:2 + n]
    costs = values[2 + n:]
    if any(not 1 <= w <= 100 for w in weights) or any(not 1 <= c <= 100 for c in costs):
        raise Invalid("m_i или c_i вне 1..100")


def v5(data: str) -> None:
    lines = data.splitlines()
    n = int(lines[0])
    if not 1 <= n <= 1000:
        raise Invalid("N вне 1..1000")
    if len(lines) != 1 + n:
        raise Invalid("неверное число строк")
    for line in lines[1:]:
        parts = list(map(int, line.split()))
        if len(parts) != 4:
            raise Invalid("нужно 4 числа")
        h1, m1, h2, m2 = parts
        if not (0 <= h1 <= 23 and 0 <= h2 <= 23 and 0 <= m1 <= 59 and 0 <= m2 <= 59):
            raise Invalid("время вне диапазона")


def v6(data: str) -> None:
    values = ints(data)
    one_line(values, 32)
    m, a = values[0], values[1:]
    if not 1 <= m <= 10**9:
        raise Invalid("M вне 1..1e9")
    if any(not 1 <= x <= 10**9 for x in a):
        raise Invalid("a_i вне 1..1e9")


def v7(data: str) -> None:
    values = ints(data)
    k = values[0]
    if not 1 <= k <= 100:
        raise Invalid("K вне 1..100")
    points = values[1:]
    if len(points) != k:
        raise Invalid("неверное число очков")
    if any(not 0 <= p <= 2 * (k - 1) for p in points):
        raise Invalid("очки вне 0..2(K-1)")
    if any(points[i] < points[i + 1] for i in range(k - 1)):
        raise Invalid("очки не по убыванию")
    if sum(points) != k * (k - 1):
        raise Invalid("сумма очков не равна K(K-1)")


def v8(data: str) -> None:
    values = ints(data)
    n, m = values[0], values[1]
    if not (2 <= n <= 10**5 and 1 <= m <= 10**5):
        raise Invalid("N или M вне ограничений")
    if len(values) != 2 + 2 * m + 2:
        raise Invalid("неверное число чисел")
    edges = [(values[2 + 2 * i], values[3 + 2 * i]) for i in range(m)]
    for a, b in edges:
        if not (1 <= a <= n and 1 <= b <= n) or a == b:
            raise Invalid("плохое ребро")
    s, t = values[-2], values[-1]
    if not (1 <= s <= n and 1 <= t <= n) or s == t:
        raise Invalid("плохие S и T")
    parent = list(range(n + 1))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = {find(v) for v in range(1, n + 1)}
    if len(roots) != 1:
        raise Invalid("граф несвязен")


def v9(data: str) -> None:
    if len(data.encode()) > 1024 * 1024:
        raise Invalid("вход больше 1 Мб")
    lines = data.splitlines()
    n = int(lines[0])
    if not 1 <= n <= 10**6:
        raise Invalid("N вне 1..1e6")
    if len(lines) != 1 + n:
        raise Invalid("неверное число строк")
    for line in lines[1:]:
        if not line.isdigit() or len(line) > 5000:
            raise Invalid("не десятичное число до 5000 цифр")


def v10(data: str) -> None:
    values = ints(data)
    n = values[0]
    if not 1 <= n <= 90000:
        raise Invalid("N вне 1..90000")
    if len(values) != 3 + 2 * n:
        raise Invalid("неверное число чисел")
    if any(abs(x) > 10**4 for x in values[1:]):
        raise Invalid("координата вне |1e4|")


VALIDATORS = {i: globals()[f"v{i}"] for i in range(1, 11)}


def validate(task: int, data: str) -> tuple[bool, str]:
    try:
        VALIDATORS[task](data)
        return True, ""
    except Invalid as exc:
        return False, str(exc)
    except (ValueError, IndexError) as exc:
        return False, f"разбор: {exc}"


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "submit"
    bad = 0
    for path in sorted(root.glob("*.in")):
        task = int(path.stem.split("-")[0])
        ok, reason = validate(task, path.read_text(encoding="utf-8"))
        if not ok:
            bad += 1
            print(f"{path.name}: НЕВАЛИДЕН — {reason}")
    total = len(list(root.glob("*.in")))
    print(f"проверено {total}, невалидных {bad}")
