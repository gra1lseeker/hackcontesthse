"""Планировщик: гоняет стратегии по бюджету, фиксирует попадания."""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field

from . import adapters, generic, runner, structgen
from .models import Task


@dataclass
class Hit:
    cell: str
    verdict: str
    strategy: str
    data: str
    elapsed: float


@dataclass
class Outcome:
    hits: list[Hit] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    inputs: int = 0
    valid: int = 0
    unresolved: list[str] = field(default_factory=list)


def search(task: Task, budget: int = 150, seconds: float = 120.0, seed: int = 0,
           mode: str = "aggressive", adapter=None, guard=None, checker=None,
           validator=None) -> Outcome:
    rng = random.Random(seed)
    def cell_name(program):
        parts = program.path.stem.split("-")
        return f"{task.tid}-{parts[1]}" if len(parts) > 1 else program.path.stem

    pending = {cell_name(program): program for program in task.candidates}
    outcome = Outcome()
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"inputs": 0, "valid": 0, "hits": 0})
    seen: set[str] = set()
    started = time.monotonic()

    def generated():
        if adapter is not None:
            broken = 0
            for index in range(budget):
                try:
                    text = adapters.bounded(lambda: adapter.gen(rng, index + 1), 3.0)
                except Exception:  # noqa: BLE001
                    broken += 1
                    if broken > 20:
                        break
                    continue
                broken = 0
                yield generic.Candidate("adapter_gen", text)
        base = generic.stream(task.samples, rng, mode, guard)
        structured = structgen.stream(task, rng, count=int(os.environ.get("AGENT_STRUCT_COUNT", "30")))
        order = os.environ.get("AGENT_STRUCT_MODE", "mixed")
        if os.environ.get("AGENT_NO_STRUCT") == "1":
            yield from base
        elif order == "before":
            for text in structured:
                yield generic.Candidate("struct", text)
            yield from base
        elif order == "mixed":
            for index, candidate in enumerate(base):
                if index % 2 == 0:
                    text = next(structured, None)
                    if text is not None:
                        yield generic.Candidate("struct", text)
                yield candidate
            for text in structured:
                yield generic.Candidate("struct", text)
        else:
            yield from base
            for text in structured:
                yield generic.Candidate("struct", text)

    for candidate in generated():
        if not pending:
            break
        if outcome.inputs >= budget or time.monotonic() - started > seconds:
            break
        data = candidate.data
        key = hashlib.sha1(data.encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        outcome.inputs += 1
        stats[candidate.strategy]["inputs"] += 1

        if adapter is not None and not adapter.validate(data):
            stats[candidate.strategy]["rejected"] = stats[candidate.strategy].get("rejected", 0) + 1
            continue
        if validator is not None:
            try:
                input_valid = validator(data)
            except Exception:  # noqa: BLE001
                input_valid = False
            if not input_valid:
                stats[candidate.strategy]["invalid"] = stats[candidate.strategy].get("invalid", 0) + 1
                continue

        try:
            reference = runner.run(task.correct, data, task.limits.time_s, task.limits.memory_mb)
        except RuntimeError:
            continue
        if reference.verdict != "OK" or reference.elapsed > task.limits.time_s:
            continue
        outcome.valid += 1
        stats[candidate.strategy]["valid"] += 1

        for cell, program in list(pending.items()):
            try:
                got = runner.run(program, data, task.limits.time_s, task.limits.memory_mb)
            except RuntimeError:
                continue
            verdict = runner.judge(got, reference, task.limits.time_s)
            if verdict == "WA" and checker is not None and got.verdict == "OK":
                case = json.dumps({"input": data, "output": reference.out, "answer": got.out},
                                  ensure_ascii=False)
                if runner.run(checker, case, 8.0, 256).verdict == "OK":
                    verdict = "PASS"
            if verdict == "PASS":
                continue
            outcome.hits.append(Hit(cell, verdict, candidate.strategy, data, got.elapsed))
            stats[candidate.strategy]["hits"] += 1
            pending.pop(cell)

    outcome.stats = {k: dict(v) for k, v in stats.items()}
    outcome.unresolved = sorted(pending)
    return outcome
