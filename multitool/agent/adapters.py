"""Контракт адаптера под задачу: генератор, валидатор, чекер, самопроверка.

Адаптер пишется отдельно (человеком или моделью) и подключается как модуль.
Система не знает о задаче ничего, кроме этого контракта и эталона.
"""
from __future__ import annotations

import importlib.util
import random
import signal
import sys
from pathlib import Path
from typing import Protocol, runtime_checkable

from . import runner
from .models import Task

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)


@runtime_checkable
class Adapter(Protocol):
    def gen(self, rng: random.Random, size: int) -> str: ...
    def validate(self, text: str) -> bool: ...


class ModuleAdapter:
    """Обёртка над Python-модулем с функциями gen/validate/[check]/[mutate]."""

    def __init__(self, module, name: str = "adapter"):
        self.module = module
        self.name = name

    @classmethod
    def load(cls, path: Path) -> "ModuleAdapter":
        spec = importlib.util.spec_from_file_location(f"adapter_{path.stem}", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"не загружается: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not hasattr(module, "gen") or not hasattr(module, "validate"):
            raise AttributeError(f"{path}: нужны функции gen и validate")
        return cls(module, path.stem)

    def gen(self, rng: random.Random, size: int = 1) -> str:
        return self.module.gen(rng, size)

    def validate(self, text: str) -> bool:
        try:
            return bool(self.module.validate(text))
        except Exception:
            return False

    def check(self, data: str, out: str, ans: str) -> bool | None:
        function = getattr(self.module, "check", None)
        if function is None:
            return None
        try:
            return bool(function(data, out, ans))
        except Exception:
            return False

    def mutate(self, text: str, rng: random.Random) -> str | None:
        function = getattr(self.module, "mutate", None)
        if function is None:
            return None
        try:
            return function(text, rng)
        except Exception:
            return None


class GenTimeout(RuntimeError):
    """Генератор адаптера не уложился в отведённое время."""


def bounded(call, seconds: float = 3.0):
    """Вызов с жёстким таймаутом: защита от бесконечных циклов в адаптере."""
    if not hasattr(signal, "SIGALRM"):
        return call()

    def handler(signum, frame):
        raise GenTimeout(f"генератор не уложился в {seconds:.0f} с")

    previous = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return call()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def selfcheck(adapter: ModuleAdapter, task: Task, count: int = 20, seed: int = 0,
              log=None, limit: float = 3.0) -> dict:
    """Проверяет адаптер на самой задаче: генерирует, валидирует, гоняет эталон."""
    rng = random.Random(seed)
    stats = {"generated": 0, "valid": 0, "reference_ok": 0, "failures": []}
    timeouts = 0
    for index in range(count):
        try:
            text = bounded(lambda: adapter.gen(rng, index + 1), limit)
        except Exception as exc:  # noqa: BLE001
            stats["failures"].append(["gen", f"{type(exc).__name__}: {exc}"])
            timeouts += 1
            if log:
                log(f"  вход {index + 1}/{count}: генератор не ответил — {type(exc).__name__}")
            if timeouts >= 3:
                if log:
                    log("  три зависания генератора подряд — адаптер отвергаю")
                break
            continue
        stats["generated"] += 1
        if not adapter.validate(text):
            stats["failures"].append(["validate", text[:200]])
            if log:
                log(f"  вход {index + 1}/{count}: валидатор отверг {text[:60]!r}")
            continue
        stats["valid"] += 1
        result = runner.run(task.correct, text, task.limits.time_s, task.limits.memory_mb)
        if result.verdict != "OK" or result.elapsed > task.limits.time_s:
            stats["failures"].append(["reference", text[:200]])
            if log:
                log(f"  вход {index + 1}/{count}: эталон не прошёл ({result.verdict})")
            continue
        stats["reference_ok"] += 1
    stats["ok"] = stats["generated"] > 0 and stats["valid"] == stats["generated"] \
        and stats["reference_ok"] == stats["valid"]
    return stats
