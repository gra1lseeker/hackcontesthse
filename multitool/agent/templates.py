"""Типизированные шаблоны входа: структура берётся из сэмплов, значения — из доменов.

Идея из Typed Template Fuzzing: один раз выучить форму входа (строки, позиции чисел,
их диапазоны) и дальше мутировать только значения, не ломая структуру.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Iterator

NUMBER = re.compile(r"-?\d+")


@dataclass(frozen=True)
class Domain:
    low: int
    high: int


class Template:
    def __init__(self, lines: list[str], domains: dict[tuple[int, int], Domain]):
        self.lines = lines
        self.domains = domains

    def generate(self, rng: random.Random, count: int = 40) -> Iterator[str]:
        positions = sorted(self.domains)
        if not positions:
            return
        for _ in range(count):
            changes = rng.sample(positions, k=min(len(positions), rng.randint(1, 3)))
            replacements: dict[tuple[int, int], int] = {}
            for key in changes:
                domain = self.domains[key]
                replacements[key] = rng.randint(domain.low, domain.high)
            text = []
            for line_index, line in enumerate(self.lines):
                counter = -1

                def repl(match: re.Match, line_index=line_index) -> str:
                    nonlocal counter
                    counter += 1
                    return str(replacements.get((line_index, counter), int(match.group())))

                text.append(NUMBER.sub(repl, line))
            yield "\n".join(text) + "\n"


def build(samples: list[str], guard=None) -> Template | None:
    if not samples:
        return None
    parsed = []
    for sample in samples:
        lines = sample.strip("\n").split("\n")
        rows = [[int(m.group()) for m in NUMBER.finditer(line)] for line in lines]
        parsed.append((lines, rows))
    base_lines, base_rows = parsed[0]
    collected: dict[tuple[int, int], list[int]] = {}
    for lines, rows in parsed:
        if len(lines) != len(base_lines):
            continue
        for line_index, (row, base_row) in enumerate(zip(rows, base_rows)):
            if len(row) != len(base_row):
                continue
            for token_index, value in enumerate(row):
                collected.setdefault((line_index, token_index), []).append(value)
    if not collected:
        return None
    domains = {}
    for key, values in collected.items():
        low, high = min(values), max(values)
        if guard is not None:
            if guard.floor is not None:
                low = max(low, guard.floor)
                high = max(high, guard.floor)
            if guard.high is not None:
                high = min(high, guard.high)
                low = min(low, high)
        if high <= low:
            high = low + max(1, abs(low) // 2)
        domains[key] = Domain(low, high)
    return Template(base_lines, domains)
