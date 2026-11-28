"""Агент валидатора: модель пишет валидатор, система его проверяет и калибрует.

Контракт простой: программа читает вход целиком из stdin и завершается с кодом 0,
если вход допустим по условию. Никаких знаний о конкретной задаче в коде агента.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import prompts, runner
from .models import Program, Task

FENCE = re.compile(r"```(?:python3?)?[ \t]*\n(.*?)```", re.S)
GARBAGE = "__INVALID_GARBAGE__\n"


def extract(reply: str) -> str:
    match = FENCE.search(reply)
    return (match.group(1) if match else reply).strip() + "\n"


def json_object(reply: str) -> dict | None:
    match = re.search(r"\{.*\}", reply, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def write_validator(code: str, task: Task, work: Path, name: str) -> Program:
    path = work / f"validator_{task.tid}_{name}.py"
    path.write_text(code, encoding="utf-8")
    return Program(path, "python3")


def accepts(program: Program, data: str, seconds: float = 6.0) -> bool:
    try:
        return runner.run(program, data, seconds, 256).verdict == "OK"
    except RuntimeError:
        return False


def sample_error(program: Program, task: Task, check_extra: bool) -> str | None:
    for index, sample in enumerate(task.samples[:3]):
        if not accepts(program, sample):
            return f"валидатор отверг официальный пример #{index + 1}"
    if check_extra and task.samples:
        probe = task.samples[0].rstrip() + "\n999999999999 999999999999\n"
        if accepts(program, probe):
            return "валидатор принял вход с лишними токенами в конце файла"
    if accepts(program, GARBAGE):
        return "валидатор принял мусорный вход"
    return None


def calibrate(program: Program, task: Task, client, work: Path) -> Program:
    """Один раунд двусторонней калибровки: модель предлагает ложные входы."""
    try:
        reply = client.chat([
            {"role": "system", "content": prompts.VALIDATOR_CALIBRATE_SYSTEM},
            {"role": "user", "content": f"Условие:\n{task.statement}\n\nvalidator.py:\n```python\n"
                                        f"{program.path.read_text(encoding='utf-8')}```"},
        ], 0.2, 2000)
    except Exception:  # noqa: BLE001
        return program
    payload = json_object(reply) or {}
    probes = payload.get("probes")
    if not isinstance(probes, list) or not probes:
        return program
    mismatches = []
    for item in probes[:4]:
        if not isinstance(item, dict) or not isinstance(item.get("input"), str):
            continue
        text = item["input"] if item["input"].endswith("\n") else item["input"] + "\n"
        kind = item.get("kind")
        if kind == "false_positive" and accepts(program, text):
            mismatches.append(f"принял невалидный вход ({item.get('reason', '')}): {text[:120]!r}")
        elif kind == "false_negative" and not accepts(program, text):
            mismatches.append(f"отверг валидный вход ({item.get('reason', '')}): {text[:120]!r}")
    if not mismatches:
        return program
    refine = (f"Условие:\n{task.statement}\n\nvalidator.py:\n```python\n"
              f"{program.path.read_text(encoding='utf-8')}```\n\nРасхождения:\n" + "\n".join(mismatches) +
              "\nИсправь валидатор, не сломав официальные примеры.")
    try:
        fixed = extract(client.chat([{"role": "system", "content": prompts.VALIDATOR_SYSTEM},
                                     {"role": "user", "content": refine}], 0.2, 3000))
    except Exception:  # noqa: BLE001
        return program
    candidate = write_validator(fixed, task, work, "calibrated")
    return candidate if sample_error(candidate, task, False) is None else program


def build_validator(task: Task, client, work: Path, attempts: int = 5, log=None) -> Program | None:
    work.mkdir(parents=True, exist_ok=True)
    samples = "\n---\n".join(task.samples[:3])
    base = f"Условие задачи:\n{task.statement}\n\nОфициальные примеры ввода (обязаны проходить):\n{samples}"
    feedback = ""
    for attempt in range(attempts):
        message = base if not feedback else f"{base}\n\nПрошлая версия не прошла проверку: {feedback}"
        try:
            reply = client.chat([{"role": "system", "content": prompts.VALIDATOR_SYSTEM},
                                 {"role": "user", "content": message}], 0.2, 3000)
        except Exception as error:  # noqa: BLE001
            if log:
                log(f"валидатор: модель не ответила — {type(error).__name__}")
            return None
        program = write_validator(extract(reply), task, work, f"try{attempt}")
        problem = sample_error(program, task, check_extra=attempt < 2)
        if problem is None:
            if log:
                log(f"валидатор: принят с попытки {attempt + 1}")
            return calibrate(program, task, client, work)
        feedback = problem
        if log:
            log(f"валидатор: попытка {attempt + 1} — {problem}")
    return None
