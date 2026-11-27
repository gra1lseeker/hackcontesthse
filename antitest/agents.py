from __future__ import annotations

import ast
import itertools
import random
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from .models import IntegerDomain, Program, Task


@dataclass(frozen=True)
class Hypothesis:
    id: str
    reason: str


@dataclass(frozen=True)
class Proposal:
    input: str
    strategy: str
    hypothesis: str


class ProblemAnalyst:
    def analyze(self, task: Task) -> dict:
        return {
            "domain": task.domain.kind if task.domain else None,
            "external_validator": task.validator is not None,
            "official_seeds": sum(seed.official for seed in task.seeds),
            "comparison": task.comparison,
        }


class CodeAnalyst:
    def analyze(self, program: Program) -> tuple[Hypothesis, ...]:
        hints = []
        if program.language == "python3":
            nodes = ast.walk(ast.parse(program.code))
            forms = Counter(type(node).__name__ for node in nodes)
            if forms["For"] or forms["While"]:
                hints.append(Hypothesis("boundaries", "Loops may omit or mishandle endpoints"))
            if forms["Compare"] or forms["Subscript"]:
                hints.append(Hypothesis("order", "Comparisons or indexing may depend on order"))
        else:
            if re.search(r"\b(?:for|while)\s*\(", program.code):
                hints.append(Hypothesis("boundaries", "Loops may omit or mishandle endpoints"))
            if re.search(r"\bint\b", program.code):
                hints.append(Hypothesis("extremes", "Narrow integers may overflow at large values"))
        if not any(hint.id == "extremes" for hint in hints):
            hints.append(Hypothesis("extremes", "Try equal values and signed endpoints"))
        return tuple(hints)


class ComplexityAgent:
    def analyze(self, program: Program, task: Task) -> dict:
        loops = len(re.findall(r"\b(?:for|while)\b", program.code))
        return {"loops_detected": loops, "max_size": task.domain.max_size if task.domain else None,
                "priority": loops >= 2}

    def proposals(self, domain: IntegerDomain) -> Iterator[Proposal]:
        sizes = dict.fromkeys(
            min(domain.max_size, max(size, domain.min_size))
            for size in (64, 1024, 8192, domain.max_size)
        )
        for size in sizes:
            if domain.distinct:
                values = tuple(domain.minimum + i for i in range(size))
            else:
                values = (domain.maximum,) * size
            yield Proposal(domain.write(values), "stress", "complexity")
            if domain.distinct:
                yield Proposal(domain.write(values[::-1]), "stress", "complexity")
            elif domain.maximum > domain.minimum:
                values = tuple(domain.minimum if i % 2 else domain.maximum for i in range(size))
                yield Proposal(domain.write(values), "stress", "complexity")

    def extend(self, domain: IntegerDomain, data: str) -> Proposal | None:
        values = domain.read(data)
        if not values or domain.distinct or len(values) >= domain.max_size:
            return None
        larger = (values + values)[:domain.max_size]
        return Proposal(domain.write(larger), "stress_feedback", "complexity")


def points(domain: IntegerDomain) -> tuple[int, ...]:
    return tuple(dict.fromkeys(
        number for number in (domain.minimum, domain.maximum, 0, -1, 1,
                              (domain.minimum + domain.maximum) // 2)
        if domain.minimum <= number <= domain.maximum
    ))


class GeneratorAgent:
    def seeds(self, task: Task) -> Iterator[Proposal]:
        for seed in sorted(task.seeds, key=lambda seed: not seed.official):
            yield Proposal(seed.input, seed.origin, "known_inputs")

    def edges(self, domain: IntegerDomain) -> Iterator[Proposal]:
        sizes = dict.fromkeys(
            size for size in (domain.min_size, domain.min_size + 1, 2, 3, 4, 8)
            if domain.min_size <= size <= domain.max_size
        )
        for size in sizes:
            for point in points(domain):
                if domain.distinct:
                    start = min(point, domain.maximum - size + 1)
                    values = tuple(range(start, start + size))
                else:
                    values = (point,) * size
                yield Proposal(domain.write(values), "edge", "extremes")
                yield Proposal(domain.write(values[::-1]), "edge", "order")

    def exhaustive(self, domain: IntegerDomain) -> Iterator[Proposal]:
        pool = points(domain)
        # The complete domain is enumerated when both its value and size ranges are small.
        if domain.maximum - domain.minimum <= 8:
            pool = tuple(range(domain.minimum, domain.maximum + 1))
        for size in range(domain.min_size, min(5, domain.max_size) + 1):
            generator = itertools.permutations(pool, size) if domain.distinct else itertools.product(
                pool, repeat=size
            )
            for values in generator:
                yield Proposal(domain.write(values), "exhaustive", "boundaries")

    def random_cases(self, domain: IntegerDomain, seed: int) -> Iterator[Proposal]:
        rng = random.Random(seed)
        pool = points(domain)
        for _ in range(1000):
            size = rng.randint(domain.min_size, min(domain.max_size, domain.min_size + 64))
            if domain.distinct:
                width = domain.maximum - domain.minimum + 1
                chosen = set()
                offsets = []
                # Floyd sampling handles the full int64 range without materializing it.
                for index in range(width - size, width):
                    value = rng.randrange(index + 1)
                    offset = index if value in chosen else value
                    chosen.add(offset)
                    offsets.append(offset)
                rng.shuffle(offsets)
                values = tuple(domain.minimum + offset for offset in offsets)
            else:
                values = tuple(
                    rng.choice(pool) if rng.randrange(2) else rng.randint(domain.minimum, domain.maximum)
                    for _ in range(size)
                )
            yield Proposal(domain.write(values), "random", "boundaries")

    def mutations(self, task: Task) -> Iterator[Proposal]:
        domain = task.domain
        if domain is None:
            return
        for seed in task.seeds[:32]:
            values = domain.read(seed.input)
            if values is None:
                continue
            alternatives = (values[::-1], tuple(sorted(values)), tuple(sorted(values, reverse=True)))
            for variant in alternatives:
                yield Proposal(domain.write(variant), "mutate", "order")
            for index in range(min(len(values), 16)):
                for point in points(domain):
                    variant = values[:index] + (point,) + values[index + 1:]
                    yield Proposal(domain.write(variant), "mutate", "extremes")


def interleave(streams: Iterable[Iterable[Proposal]]) -> Iterator[Proposal]:
    active = [iter(stream) for stream in streams]
    while active:
        remaining = []
        for stream in active:
            entry = next(stream, None)
            if entry is not None:
                yield entry
                remaining.append(stream)
        active = remaining


def shrink(domain: IntegerDomain, data: str) -> Iterator[str]:
    values = domain.read(data)
    if values is None:
        return
    if len(values) > domain.min_size:
        chunk = max(1, len(values) // 2)
        while chunk:
            for start in range(0, len(values), chunk):
                variant = values[:start] + values[start + chunk:]
                if len(variant) >= domain.min_size:
                    yield domain.write(variant)
            chunk //= 2
    for index, old in enumerate(values):
        midpoint = (abs(old) // 2) * (-1 if old < 0 else 1)
        for value in dict.fromkeys((0, -1, 1, midpoint, domain.minimum, domain.maximum)):
            if abs(value) < abs(old) and domain.minimum <= value <= domain.maximum:
                yield domain.write(values[:index] + (value,) + values[index + 1:])
