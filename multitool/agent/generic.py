"""Стратегии, не знающие ничего о конкретной задаче: только текст входа."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Iterator

from . import templates

NUMBER = re.compile(r"-?\d+")


@dataclass(frozen=True)
class Candidate:
    strategy: str
    data: str


def values(text: str) -> list[int]:
    return [int(m.group()) for m in NUMBER.finditer(text)]


def boundaries(text: str, mode: str = "aggressive", guard=None) -> list[int]:
    seen = values(text)
    if not seen:
        return [1]
    top = max((abs(v) for v in seen), default=1) or 1
    if mode == "safe":
        low, high = min(seen), max(seen)
        pool = {low, high, low + 1, high - 1, (low + high) // 2}
        return sorted(v for v in pool if low <= v <= high)
    pool = {0, 1, 2, 10, 100, 1000, 100000, 1000000, 1000000000,
            top, top + 1, top * 2, max(1, top // 2), -1 if any(v < 0 for v in seen) else 1}
    if guard is not None:
        pool = {v for v in pool if guard.clip(v) == v}
    return sorted(pool)


def replace_numbers(text: str, mode: str = "aggressive", guard=None) -> Iterator[Candidate]:
    matches = list(NUMBER.finditer(text))
    pool = boundaries(text, mode, guard)
    for match in matches:
        for value in pool:
            if str(value) == match.group():
                continue
            yield Candidate("replace_numbers", text[:match.start()] + str(value) + text[match.end():])


def random_numbers(text: str, rng: random.Random, rounds: int = 40, guard=None) -> Iterator[Candidate]:
    matches = list(NUMBER.finditer(text))
    pool = [0, 1, 2, 3, 10, 99, 100, 10**3, 10**5, 10**6, 10**9]
    for _ in range(rounds):
        pieces, last = [], 0
        for match in matches:
            if rng.random() < 0.5:
                pieces.append(text[last:match.start()])
                original = int(match.group())
                bound = max(1, abs(original) * 2)
                value = rng.choice(pool) if rng.random() < 0.3 else rng.randint(0, bound)
                if guard is not None:
                    value = guard.clip(value)
                pieces.append(str(value))
                last = match.end()
        pieces.append(text[last:])
        yield Candidate("random_numbers", "".join(pieces))


def line_ops(text: str, rng: random.Random, rounds: int = 30) -> Iterator[Candidate]:
    lines = text.splitlines()
    if len(lines) < 2:
        return
    for _ in range(rounds):
        copy = list(lines)
        op = rng.choice(["dup", "drop", "swap"])
        i = rng.randrange(len(copy))
        if op == "dup":
            copy.insert(i, copy[i])
        elif op == "drop":
            copy.pop(i)
        else:
            j = rng.randrange(len(copy))
            copy[i], copy[j] = copy[j], copy[i]
        yield Candidate("line_ops", "\n".join(copy) + "\n")


def stream(samples: list[str], rng: random.Random, mode: str = "aggressive", guard=None) -> Iterator[Candidate]:
    for sample in samples:
        yield Candidate("sample", sample)
    template = templates.build(samples, guard)
    if template is not None:
        for text in template.generate(rng, count=60):
            yield Candidate("template", text)
    for sample in samples:
        yield from replace_numbers(sample, mode, guard)
    for sample in samples:
        yield from random_numbers(sample, rng, guard=guard)
    for sample in samples:
        yield from line_ops(sample, rng)
