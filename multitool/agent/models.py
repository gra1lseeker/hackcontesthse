"""Абстрактная модель задачи: условие, эталон, проверяемые решения, лимиты."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

PAIR = re.compile(
    r"\*\*Ввод\*\*\s*```[^\n]*\n(.*?)```\s*\*\*Вывод\*\*\s*```[^\n]*\n(.*?)```",
    re.S,
)


@dataclass(frozen=True)
class Limits:
    time_s: float
    memory_mb: int = 256


@dataclass(frozen=True)
class Program:
    path: Path
    language: str


@dataclass
class Task:
    tid: int
    root: Path
    statement: str
    samples: list[str]
    limits: Limits
    correct: Program
    candidates: list[Program]
    checker: Program | None = None


def language(path: Path) -> str:
    return {".py": "python3", ".cpp": "cpp17"}.get(path.suffix, "unknown")


def parse_limits(statement: str) -> Limits:
    time_s = 2.0
    match = re.search(r"Ограничение времени:\s*\**\s*([\d]+(?:[.,]\d+)?)", statement)
    if match:
        time_s = float(match.group(1).replace(",", "."))
    memory_mb = 256
    match = re.search(r"Ограничение памяти:\s*\**\s*([\d]+)", statement)
    if match:
        memory_mb = int(match.group(1))
    return Limits(time_s, memory_mb)


def parse_samples(statement: str) -> list[str]:
    return [src for src, _ in PAIR.findall(statement)]


def load(root: Path) -> Task:
    tid = int(root.name)
    statement = (root / "statement.md").read_text(encoding="utf-8")
    correct = None
    candidates = []
    for path in sorted(root.iterdir()):
        if path.suffix not in {".py", ".cpp"}:
            continue
        stem = path.stem
        if stem == f"{tid}-correct":
            correct = Program(path, language(path))
        elif stem.startswith(f"{tid}-") and len(stem.split("-")) > 1 and stem.split("-")[1].isdigit():
            candidates.append(Program(path, language(path)))
    if correct is None:
        raise FileNotFoundError(f"нет эталона в {root}")
    candidates.sort(key=lambda p: int(p.path.stem.split("-")[1]))
    return Task(tid, root, statement, parse_samples(statement),
                parse_limits(statement), correct, candidates)
