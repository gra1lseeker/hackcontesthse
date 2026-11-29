"""Детекторы семейств багов: читают код решения и строят вход из найденного паттерна.

Никаких знаний о номере задачи: только константы модулей и степеней десятки из кода,
границы из условия и числовые позиции в примерах. Валидность проверяет валидатор задачи.
"""
from __future__ import annotations

import itertools
import re
import sys
from collections.abc import Iterator

from .models import Program, Task

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

NUMBER = re.compile(r"(?<![\w.])([+-]?\d{1,18})(?![\w.])")
PERCENT = re.compile(r"%\s*(\d{2,})")
POWER = re.compile(r"10\s*\*\*\s*(\d{1,2})(?:\s*\+\s*(\d+))?")
POWER_CARET = re.compile(r"10\s*\^\s*(\d{1,2})")
INT64 = 2**63 - 1


def _powers(text: str) -> set[int]:
    found: set[int] = set()
    for base, extra in POWER.findall(text):
        exponent = int(base)
        if exponent <= 18:
            found.add(10**exponent + (int(extra) if extra else 0))
    for base in POWER_CARET.findall(text):
        exponent = int(base)
        if exponent <= 18:
            found.add(10**exponent)
    return found


def moduli(code: str) -> list[int]:
    values = {int(item) for item in PERCENT.findall(code)}
    values |= _powers(code)
    return sorted(value for value in values if 2 <= value <= INT64)


def limits(statement: str) -> list[int]:
    return sorted(value for value in _powers(statement) if 1 <= value <= INT64)


def _variants(sample: str, start: int, end: int, original: int, replacements: Iterator[int]) -> Iterator[str]:
    seen: set[int] = set()
    for value in replacements:
        if value == original or value in seen or abs(value) > INT64:
            continue
        seen.add(value)
        yield f"detector_{abs(value)}", sample[:start] + str(value) + sample[end:]




def numbers(sample: str) -> list[int] | None:
    stripped = sample.strip()
    if not stripped or re.fullmatch(r"[0-9+\- \t\r\n]*", stripped) is None:
        return None
    return [int(token) for token in stripped.split()]


def layout(samples: list[str]) -> dict | None:
    parsed = [value for value in (numbers(sample) for sample in samples) if value]
    if not parsed:
        return None
    first = parsed[0]
    for header in (1, 2, 3):
        if len(first) <= header or first[0] < 1:
            continue
        body = len(first) - header
        if body <= 0 or body % first[0]:
            continue
        width = body // first[0]
        if 1 <= width <= 8 and all(len(values) > header and (len(values) - header) % width == 0
                                   for values in parsed):
            return {"header": header, "width": width, "rows": [values[0] for values in parsed],
                    "single_line": len(samples[0].strip().splitlines()) <= 2}
    return None


def render(count: int, header: list[int], body: list[list[int]], single_line: bool) -> str:
    head = " ".join(map(str, [count, *header]))
    rows = [" ".join(map(str, row)) for row in body]
    return head + "\n" + (" ".join(rows) if single_line else "\n".join(rows)) + "\n"


def proposals(task: Task, program: Program) -> Iterator[tuple[str, str]]:
    """Пары (стратегия, вход): коллизии по модулю, границы из условия, соседние значения."""
    code = program.path.read_text(encoding="utf-8", errors="replace")
    mods = moduli(code)
    caps = limits(task.statement)
    for sample in task.samples[:2]:
        for match in NUMBER.finditer(sample):
            original = int(match.group(1))
            replacements: list[int] = []
            for modulus in mods[:4]:
                replacements.extend((original + modulus, original + 2 * modulus, original - modulus))
            replacements.extend(caps[:4])
            replacements.extend((original + 1, original - 1, 0, 1))
            for strategy, data in _variants(sample, match.start(), match.end(), original, iter(replacements)):
                yield strategy, data


def repeats(task: Task) -> Iterator[tuple[str, str]]:
    """Повторяет строку входа до большого n и подставляет числа предельной длины."""
    shape = layout(task.samples)
    if shape is None:
        return
    header, width, single_line = shape["header"], shape["width"], shape["single_line"]
    for sample in task.samples[:1]:
        values = numbers(sample)
        if not values:
            continue
        count = (len(values) - header) // width
        if count < 1:
            continue
        rows = [values[header + index * width: header + (index + 1) * width] for index in range(count)]
        header_values = values[1:header]
        for size in (64, 512, 4096, 16000, 50000):
            if size * width > 60000:
                break
            yield "detector_repeat", render(size, header_values, [rows[-1]] * size, single_line)
        huge = [int("1" + "0" * 4999)] * width
        for size in (32, 128, 256):
            yield "detector_huge", render(size, header_values, [huge] * size, single_line)


def graph_chains(task: Task) -> Iterator[tuple[str, str]]:
    """Строит длинную цепь для формата «n m», m строк по два числа, затем s t."""
    lines = [line.split() for line in task.samples[0].strip().splitlines()]
    if len(lines) < 4 or len(lines[0]) != 2 or len(lines[-1]) != 2:
        return
    try:
        n, m = int(lines[0][0]), int(lines[0][1])
    except ValueError:
        return
    if len(lines) != 2 + m or any(len(line) != 2 for line in lines[1:1 + m]):
        return
    caps = limits(task.statement) or [100000]
    top = min(100000, max(caps))
    for size in (64, 1024, 20000, 50000):
        if size > top or size < 2:
            continue
        edges = [(index, index + 1) for index in range(1, size)]
        body = [f"{size} {len(edges)}"] + [f"{a} {b}" for a, b in edges] + [f"1 {size}"]
        yield "detector_chain", "\n".join(body) + "\n"


def strings(task: Task) -> Iterator[tuple[str, str]]:
    """Растягивает строковые токены примера до предельных длин."""
    for sample in task.samples[:2]:
        for match in re.finditer(r"[A-Za-z]{2,}", sample):
            for size in (16, 64, 512, 2000):
                token = ("a" if match.group()[0].islower() else "A") * size
                yield "detector_string", sample[:match.start()] + token + sample[match.end():]


def reversed_rows(task: Task) -> Iterator[tuple[str, str]]:
    """Меняет порядок строк тела: обратный и сортированный."""
    shape = layout(task.samples)
    if shape is None:
        return
    header, width, single_line = shape["header"], shape["width"], shape["single_line"]
    values = numbers(task.samples[0])
    if not values:
        return
    count = (len(values) - header) // width
    if count < 2:
        return
    rows = [values[header + index * width: header + (index + 1) * width] for index in range(count)]
    for label, order in (("reverse", list(reversed(rows))), ("sorted", sorted(rows))):
        yield f"detector_{label}", render(count, values[1:header], order, single_line)


ANCHORS = (0, 1, 2, 10**9, 10**9 + 7, 998244353, 2**31 - 1, 999999937)


def anchors(task: Task) -> Iterator[tuple[str, str]]:
    """Подставляет опорные константы: простые, модули, пределы."""
    for sample in task.samples[:2]:
        for match in NUMBER.finditer(sample):
            original = int(match.group(1))
            for value in ANCHORS:
                if value != original:
                    yield "detector_anchor", sample[:match.start()] + str(value) + sample[match.end():]


def char_variants(task: Task) -> Iterator[tuple[str, str]]:
    """Меняет символы строк на служебные: вопросы, нули, девятки, крайние буквы."""
    for sample in task.samples[:2]:
        for match in re.finditer(r"[A-Za-z0-9]{1,}", sample):
            token = match.group()
            for position in dict.fromkeys((0, len(token) // 2, len(token) - 1)):
                for char in "?09zA":
                    if token[position] == char:
                        continue
                    changed = token[:position] + char + token[position + 1:]
                    yield "detector_char", sample[:match.start()] + changed + sample[match.end():]


def short_strings(task: Task) -> Iterator[tuple[str, str]]:
    """Перебирает короткие строки из символов примера: подходит для задач с |s| <= 8."""
    for sample in task.samples[:2]:
        for line in sample.splitlines():
            line = line.strip()
            if not line or len(line) > 8 or not re.fullmatch(r"[0-9_Xa-zA-Z]+", line):
                continue
            alphabet = sorted(set(line) | set("0123456789_X"))
            for length in range(1, min(3, len(line)) + 1):
                for combo in itertools.product(alphabet, repeat=length):
                    yield "detector_short_string", "".join(combo) + "\n"


def binary_strings(task: Task) -> Iterator[tuple[str, str]]:
    """Пробует крайние бинарные строки той же длины: нули, единицы, чередование, реверс."""
    for sample in task.samples[:2]:
        for line in sample.splitlines():
            line = line.strip()
            if len(line) < 1 or len(line) > 400 or set(line) - {"0", "1"}:
                continue
            variants = ("0" * len(line), "1" * len(line),
                        "01" * (len(line) // 2) + "0" * (len(line) % 2),
                        "10" * (len(line) // 2) + "1" * (len(line) % 2),
                        line[::-1])
            for variant in dict.fromkeys(variants):
                yield "detector_binary_string", sample.replace(line, variant, 1)


def equal_values(task: Task) -> Iterator[tuple[str, str]]:
    """Уравнивает все числа тела: крайние значения и медиана."""
    shape = layout(task.samples)
    if shape is None:
        return
    header, width, single_line = shape["header"], shape["width"], shape["single_line"]
    values = numbers(task.samples[0])
    if not values or len(values) <= header:
        return
    count = (len(values) - header) // width
    for value in (1, 100000, max(values[header:])):
        rows = [[value] * width for _ in range(count)]
        yield f"detector_equal_{value}", render(count, values[1:header], rows, single_line)


def _blocks(task: Task):
    """Разбирает пример как мультитест: t, затем t блоков «n и n чисел»."""
    for sample in task.samples[:2]:
        lines = [line.strip() for line in sample.strip().splitlines() if line.strip()]
        if not lines:
            continue
        try:
            t = int(lines[0].split()[0])
        except ValueError:
            continue
        tokens = []
        for line in lines[1:]:
            tokens.extend(line.split())
        blocks, index, ok = [], 0, True
        for _ in range(t):
            if index >= len(tokens):
                ok = False
                break
            try:
                n = int(tokens[index])
            except ValueError:
                ok = False
                break
            index += 1
            if index + n > len(tokens):
                ok = False
                break
            try:
                values = [int(item) for item in tokens[index:index + n]]
            except ValueError:
                ok = False
                break
            index += n
            blocks.append((n, values))
        if ok and index == len(tokens) and blocks:
            yield blocks


def multitest(task: Task) -> Iterator[tuple[str, str]]:
    """Пробует мультитестовые варианты: один большой блок, много малых, краевые значения."""
    for blocks in _blocks(task):
        largest = max(n for n, _ in blocks)
        smallest = min(n for n, _ in blocks)
        variants = [
            ("multi_single", 1, [(largest, [0] * largest)]),
            ("multi_two_max", 1, [(2, [largest, largest])]),
            ("multi_pair_edge", 1, [(2, [0, largest])]),
            ("multi_many", min(1000, 1000), [(2, [1, 2])] * min(1000, 1000)),
        ]
        for strategy, count, template in variants:
            rows = template if count == len(template) else template * (count // len(template) + 1)
            rows = rows[:count]
            body = [str(len(rows))]
            for n, values in rows:
                body.append(str(n))
                body.append(" ".join(str(value) for value in values))
            yield strategy, "\n".join(body) + "\n"
