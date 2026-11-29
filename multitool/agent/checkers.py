"""Агент чекера: обнаруживает задачи с неединственным ответом и строит проверялку.

Контракт чекера наш, без файлов: на stdin приходит JSON
{"input": ..., "output": ..., "answer": ...} — вход, эталонный вывод и проверяемый.
Код возврата 0 означает «ответы эквивалентны».
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import prompts, runner
from .models import Program, Task

FENCE = re.compile(r"```(?:python3?)?[ \t]*\n(.*?)```", re.S)
MULTI = re.compile(
    r"люб(?:ой|ую|ое|ого|ые|ом\s+порядке)|произвольн|одн(?:у|о|ого)\s+из\s+(?:возможных|подходящих|оптимальных)|"
    r"несколько\s+(?:правильных|возможных|оптимальных)|in\s+any\s+order|"
    r"(?:print|output|find)\s+any\b|any\s+(?:valid|correct|possible|such|of\s+them)|"
    r"multiple\s+(?:valid|correct|possible|answers|solutions)|absolute\s+or\s+relative\s+error",
    re.I,
)

SYSTEM = (
    "Ты пишешь КОРОТКИЙ чекер эквивалентности ответов олимпиадной задачи на Python 3. "
    "Задача может иметь несколько правильных ответов, поэтому сравнивать вывод побайтово нельзя. "
    "Чекер читает из stdin один JSON-объект с полями input, output (эталонный ответ), answer (проверяемый). "
    "Если ответ answer допустим при данном input, заверши программу с кодом 0, иначе с кодом 1. "
    "НЕ решай задачу с нуля. Если ответ — последовательность действий (нажатия, ходы, маршрут) или конструкция, "
    "просимулируй корректность answer на input и сравни его длину или стоимость с output. "
    "Если output равен -1/NO/IMPOSSIBLE, answer обязан означать то же самое. "
    "Для чисел с плавающей точкой: abs(a-b) <= eps * max(1.0, abs(b)). "
    "Не читай файлы и не используй сеть. Ответ — один блок кода без пояснений."
)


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


def multiple_answers(task: Task, client) -> bool:
    if MULTI.search(task.statement):
        return True
    try:
        reply = client.chat([{"role": "system", "content": prompts.CHECKER_DETECT_SYSTEM},
                             {"role": "user", "content": task.statement[:2800]}], 0.0, 200)
    except Exception:  # noqa: BLE001
        return False
    payload = json_object(reply) or {}
    value = payload.get("multiple_answers")
    return bool(value) if value is not None else bool(re.search(r'"multiple_answers"\s*:\s*true', reply, re.I))


def write_checker(code: str, task: Task, work: Path, name: str) -> Program:
    path = work / f"checker_{task.tid}_{name}.py"
    path.write_text(code, encoding="utf-8")
    return Program(path, "python3")


def _verdict(program: Program, payload: dict) -> str:
    return runner.run(program, json.dumps(payload, ensure_ascii=False), 8.0, 256).verdict


def _probe(program: Program, task: Task) -> tuple[str | None, str]:
    """Чекер обязан принять эталонный ответ и отвергнуть мусор на том же входе."""
    for sample in task.samples[:2]:
        reference = runner.run(task.correct, sample, task.limits.time_s, task.limits.memory_mb)
        if reference.verdict != "OK":
            continue
        good = {"input": sample, "output": reference.out, "answer": reference.out}
        result = runner.run(program, json.dumps(good, ensure_ascii=False), 8.0, 256)
        if result.verdict != "OK":
            return "чекер упал или отверг эталонный ответ", result.err.strip()[-600:]
        bad = {"input": sample, "output": reference.out, "answer": "__INVALID_GARBAGE__"}
        if _verdict(program, bad) == "OK":
            return "чекер принял мусорный ответ", ""
    return None, ""


def build_checker(task: Task, client, work: Path, attempts: int = 4, log=None) -> Program | None:
    work.mkdir(parents=True, exist_ok=True)
    samples = "\n\n".join(f"Вход:\n{s}" for s in task.samples[:2])
    base = (f"Условие задачи:\n{task.statement}\n\nПримеры входа:\n{samples}\n\n"
            "Эталонный ответ эта задача не приводит в явном виде в примерах, поэтому опирайся на условие.")
    feedback = ""
    for attempt in range(attempts):
        message = base if not feedback else f"{base}\n\nПрошлая версия не прошла проверку: {feedback}"
        try:
            reply = client.chat([{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": message}], 0.2, 3000)
        except Exception as error:  # noqa: BLE001
            if log:
                log(f"чекер: модель не ответила — {type(error).__name__}")
            return None
        program = write_checker(extract(reply), task, work, f"try{attempt}")
        problem, detail = _probe(program, task)
        if problem is None:
            if log:
                log(f"чекер: принят с попытки {attempt + 1}")
            return program
        feedback = problem + (("\nВывод программы:\n" + detail) if detail else "")
        if log:
            log(f"чекер: попытка {attempt + 1} — {problem}")
    return None
