"""Генераторы по форме входа: массивы, строки, пары, сетки, запросы, ходы.

Форма берётся из первого сэмпла: угадываем разметку кейсов (t + повторяющиеся
блоки), затем пересобираем вход с согласованными счётчиками. Это чинит главную
проблему шаблонного мутатора: он меняет n, не меняя число элементов.
"""
from __future__ import annotations

import random
import re
import string
from typing import Callable, Iterator

from .models import Task

NUMBER = re.compile(r"-?\d+")
DIRS = "UDLR"
BIG = 200_000


def _ints(line: str) -> list[int]:
    return [int(m.group()) for m in NUMBER.finditer(line)]


def _lines(sample: str) -> list[str]:
    return sample.strip("\n").split("\n")


def _one(line: str) -> int | None:
    parts = line.split()
    return int(parts[0]) if len(parts) == 1 and parts[0].lstrip("-").isdigit() else None


def _array(lines: list[str], i: int):
    n = _one(lines[i])
    arr = _ints(lines[i + 1]) if i + 1 < len(lines) else []
    if n is None or n < 0 or len(arr) != n:
        return None
    return {"kind": "array", "n": n, "arr": arr}, i + 2


def _k_array(lines: list[str], i: int):
    head = _ints(lines[i])
    if len(head) != 2:
        return None
    n, k = head
    arr = _ints(lines[i + 1]) if i + 1 < len(lines) else []
    if len(arr) != n or not 0 <= k <= 20:
        return None
    return {"kind": "k_array", "n": n, "k": k, "arr": arr}, i + 2


def _m_values(lines: list[str], i: int):
    head = _ints(lines[i])
    if len(head) != 2:
        return None
    n, m = head
    arr = _ints(lines[i + 1]) if i + 1 < len(lines) else []
    if len(arr) != m or m > n:
        return None
    return {"kind": "m_values", "n": n, "m": m, "arr": arr}, i + 2


def _pairs(lines: list[str], i: int):
    n = _one(lines[i])
    if n is None:
        return None
    rows = [lines[i + 1 + j].split() for j in range(n)] if i + n < len(lines) + 1 else []
    if len(rows) != n or any(len(r) != 2 for r in rows):
        return None
    return {"kind": "pairs", "n": n, "rows": rows}, i + n + 1


def _triples(lines: list[str], i: int):
    n = _one(lines[i])
    if n is None:
        return None
    rows = [_ints(lines[i + 1 + j]) for j in range(n)] if i + n < len(lines) + 1 else []
    if len(rows) != n or any(len(r) != 3 for r in rows):
        return None
    return {"kind": "triples", "n": n, "rows": rows}, i + n + 1


def _grid(lines: list[str], i: int):
    head = _ints(lines[i])
    if len(head) != 3:
        return None
    n, m, k = head
    if not (1 <= n <= 60 and 1 <= m <= 60) or not 0 <= k < n * m:
        return None
    rows = [lines[i + 1 + j] for j in range(n)] if i + n < len(lines) + 1 else []
    if len(rows) != n or any(len(r) != m for r in rows):
        return None
    extra = [_ints(lines[i + 1 + n + j]) for j in range(k)] if i + n + k < len(lines) + 1 else []
    if any(len(r) != 3 for r in extra):
        return None
    return {"kind": "grid", "n": n, "m": m, "k": k, "rows": rows, "extra": extra}, i + n + k + 1


def _n_q(lines: list[str], i: int):
    head = _ints(lines[i])
    if len(head) != 2:
        return None
    n, q = head
    row = lines[i + 1].split() if i + 1 < len(lines) else []
    queries = [_ints(lines[i + 2 + j]) for j in range(q)] if i + 1 + q < len(lines) + 1 else []
    if len(row) != n or len(queries) != q or any(len(r) != 2 for r in queries):
        return None
    return {"kind": "n_q", "n": n, "q": q, "row": row, "queries": queries}, i + q + 2


def _string_case(lines: list[str], i: int):
    head = _ints(lines[i])
    if not head:
        return None
    n = head[0]
    text = lines[i + 1] if i + 1 < len(lines) else ""
    if len(text) != n or " " in text:
        return None
    return {"kind": "string", "n": n, "extra": head[1:], "text": text}, i + 2


def _perm_string(lines: list[str], i: int):
    head = _ints(lines[i])
    if len(head) != 2:
        return None
    n, k = head
    perm = _ints(lines[i + 1]) if i + 1 < len(lines) else []
    text = lines[i + 2] if i + 2 < len(lines) else ""
    if len(perm) != n or len(text) != n or sorted(perm) != list(range(1, n + 1)):
        return None
    return {"kind": "perm_string", "n": n, "k": k, "perm": perm, "text": text}, i + 3


def _nm_lines(lines: list[str], i: int):
    head = _ints(lines[i])
    if len(head) != 2:
        return None
    n, m = head
    rows = []
    for j in range(m):
        row = _ints(lines[i + 1 + j]) if i + 1 + j < len(lines) else []
        if not row or row[0] != len(row) - 1:
            return None
        rows.append(row)
    return {"kind": "nm_lines", "n": n, "m": m, "rows": rows}, i + m + 1


PARSERS: list[Callable[[list[str], int], tuple[dict, int] | None]] = [
    _array, _k_array, _m_values, _pairs, _triples, _grid, _n_q, _string_case,
    _perm_string, _nm_lines,
]


def shape(lines: list[str]) -> tuple[str, str, list[dict]] | None:
    if not lines:
        return None
    first = _ints(lines[0])
    if len(first) == 1 and first[0] >= 1:
        t = first[0]
        for parse in PARSERS:
            cases, index = [], 1
            ok = True
            for _ in range(t):
                got = parse(lines, index)
                if got is None:
                    ok = False
                    break
                case, index = got
                cases.append(case)
            if ok and index == len(lines):
                return ("multi", parse.__name__.lstrip("_"), cases)
    for parse in PARSERS:
        got = parse(lines, 0)
        if got is not None and got[1] == len(lines):
            return ("single", parse.__name__.lstrip("_"), [got[0]])
    return None


def _sizes(sample_n: int, rng: random.Random, big: bool) -> list[int]:
    small = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 50, 64, 100, 128, 256, 512, 1024]
    if big:
        small += [4096, 16384, 65536, BIG]
    cap = max(sample_n, 2)
    values = [n for n in small if n <= max(cap * 4, 64)]
    if sample_n >= 1:
        values += [sample_n, sample_n + 1]
    return sorted({max(1, v) for v in values})


def _pool(values: list[int], n: int, rng: random.Random) -> list[int]:
    if values and max(values) <= n:
        return sorted({0, 1, 2, 3, n // 2, n - 1, n} & set(range(0, n + 1)))
    base = sorted({0, 1, 2, 3, -1, 10, 1000, 10**6, 10**9})
    if values:
        base += [min(values), max(values), max(values) + 1]
        if min(values) < 0:
            base += [min(values) - 1]
    return sorted(set(base))


def _seq(n: int, values: list[int], rng: random.Random) -> list[int]:
    mode = rng.choice(["random", "same", "sorted", "reverse", "two", "edge", "perm"])
    if mode == "same":
        v = rng.choice(values)
        return [v] * n
    if mode == "sorted":
        return sorted(rng.choice(values) for _ in range(n))
    if mode == "reverse":
        return sorted((rng.choice(values) for _ in range(n)), reverse=True)
    if mode == "two":
        a, b = rng.choice(values), rng.choice(values)
        return [a if i % 2 == 0 else b for i in range(n)]
    if mode == "edge":
        return [values[0] if i == 0 else values[-1] for i in range(n)]
    return [rng.choice(values) for _ in range(n)]


def _case_text(case: dict, rng: random.Random, big: bool) -> str | None:
    kind = case["kind"]
    if kind == "array":
        n = rng.choice(_sizes(case["n"], rng, big))
        arr = _seq(n, _pool(case["arr"], n, rng), rng)
        return f"{n}\n{' '.join(map(str, arr))}"
    if kind == "k_array":
        n = rng.choice(_sizes(case["n"], rng, big))
        k = rng.choice([0, 1, min(2, n), min(5, n), min(10, n)])
        return f"{n} {k}\n{' '.join(map(str, _seq(n, _pool(case['arr'], n, rng), rng)))}"
    if kind == "m_values":
        n = rng.choice(_sizes(case["n"], rng, big))
        m = rng.randint(1, n)
        values = sorted(rng.sample(range(1, n + 1), m))
        return f"{n} {m}\n{' '.join(map(str, values))}"
    if kind == "pairs":
        n = rng.choice(_sizes(case["n"], rng, False))
        vocab = sorted({tok for row in case["rows"] for tok in row})
        rows = " ".join(f"{rng.choice(vocab)} {rng.choice(vocab)}" for _ in range(n))
        return f"{n}\n{rows}"
    if kind == "triples":
        n = rng.choice(_sizes(case["n"], rng, False))
        rows = "\n".join(f"{rng.randint(0, 5)} {rng.randint(0, 5)} {rng.randint(0, 5)}" for _ in range(n))
        return f"{n}\n{rows}"
    if kind == "grid":
        n = rng.randint(2, 8)
        m = rng.randint(2, 8)
        k = rng.randint(0, min(3, n * m - 1))
        chars = sorted({ch for row in case["rows"] for ch in row} or {"#", "."})
        grid = "\n".join("".join(rng.choice(chars) for _ in range(m)) for _ in range(n))
        extra = "\n".join(f"{rng.randint(0, n)} {rng.randint(0, m)} {rng.randint(1, 3)}" for _ in range(k))
        return f"{n} {m} {k}\n{grid}" + (f"\n{extra}" if k else "")
    if kind == "n_q":
        n = rng.choice(_sizes(case["n"], rng, False))
        q = rng.choice([1, 2, min(5, n), n])
        vocab = sorted({tok for tok in case["row"]})
        row = " ".join(rng.choice(vocab) for _ in range(n))
        lines = []
        for _ in range(q):
            left = rng.randint(1, n)
            lines.append(f"{left} {rng.randint(left, n)}")
        return f"{n} {q}\n{row}\n" + "\n".join(lines)
    if kind == "string":
        n = rng.choice(_sizes(case["n"], rng, big))
        alphabet = sorted(set(case["text"])) or ["a"]
        mode = rng.choice(["same", "random", "ab", "period", "palindrome"])
        if mode == "same":
            text = alphabet[0] * n
        elif mode == "ab":
            text = "".join(alphabet[i % len(alphabet)] for i in range(n))
        elif mode == "period":
            period = "".join(rng.choice(alphabet) for _ in range(max(1, n // 2)))
            text = (period * (n // len(period) + 1))[:n]
        elif mode == "palindrome":
            half = "".join(rng.choice(alphabet) for _ in range(n // 2))
            text = half + (alphabet[0] if n % 2 else "") + half[::-1]
        else:
            text = "".join(rng.choice(alphabet) for _ in range(n))
        extra = " ".join(map(str, case["extra"]))
        return f"{n} {extra}".strip() + f"\n{text}"
    if kind == "perm_string":
        n = rng.choice(_sizes(case["n"], rng, False))
        perm = list(range(1, n + 1))
        rng.shuffle(perm)
        alphabet = sorted(set(case["text"])) or ["a", "b"]
        text = "".join(rng.choice(alphabet) for _ in range(n))
        return f"{n} {rng.choice([0, 1, min(2, n), n])}\n{' '.join(map(str, perm))}\n{text}"
    if kind == "nm_lines":
        n = rng.choice(_sizes(case["n"], rng, False))
        m = rng.randint(1, n)
        lines = []
        for _ in range(m):
            k = rng.randint(1, max(1, n // m + 1))
            lines.append(" ".join(map(str, [k] + [rng.randint(0, n) for _ in range(k)])))
        return f"{n} {m}\n" + "\n".join(lines)
    return None


def stream(task: Task, rng: random.Random, count: int = 90) -> Iterator[str]:
    if not task.samples:
        return
    found = shape(_lines(task.samples[0]))
    if found is None:
        return
    mode, _, cases = found
    big = "TLE" in task.statement or "2 секунды" in task.statement
    for index in range(count):
        if index < count // 2:
            big_now = False
        else:
            big_now = big and index % 7 == 0
        texts = []
        for case in cases:
            text = _case_text(case, rng, big_now)
            if text is None:
                texts = []
                break
            texts.append(text)
        if not texts:
            return
        if mode == "multi":
            yield f"{len(texts)}\n" + "\n".join(texts) + "\n"
        else:
            yield texts[0] + "\n"
