"""Волновой добор из ветки llm-agent-rag: edge, stress, TLE и аналитик.

Идея ветки: 79% взломов дают дешёвые волны — краевые тесты, стресс и переиспользование
входов на всех решениях, — а модель тратится только на оставшиеся упрямые клетки.
Здесь это работает на нашем раннере, наших валидаторах и нашем клиенте модели.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import detectors, prompts, rag, runner
from .models import Program, Task

_CHECKER = None
FENCE = re.compile(r"```(?:python3?)?[ \t]*\n(.*?)```", re.S)


@dataclass
class Hit:
    cell: str
    verdict: str
    strategy: str
    data: str
    elapsed: float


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


def write_program(code: str, root: Path, name: str) -> Program:
    path = root / f"gen_{name}.py"
    path.write_text(code, encoding="utf-8")
    return Program(path, "python3")


def check_input(data: str, task: Task, pending: dict, hits: list[Hit], strategy: str,
                time_s: float, checker=None) -> bool:
    checker = checker or _CHECKER
    if not data or len(data.encode()) > 4 * 1024 * 1024:
        return False
    try:
        reference = runner.run(task.correct, data, time_s, task.limits.memory_mb)
    except RuntimeError:
        return False
    if reference.verdict != "OK" or reference.elapsed > time_s:
        return False
    changed = False
    for cell, program in list(pending.items()):
        try:
            got = runner.run(program, data, time_s, task.limits.memory_mb)
        except RuntimeError:
            continue
        verdict = runner.judge(got, reference, time_s)
        if verdict == "WA" and checker is not None and got.verdict == "OK":
            case = json.dumps({"input": data, "output": reference.out, "answer": got.out},
                              ensure_ascii=False)
            try:
                checker_ok = runner.run(checker, case, 8.0, 256).verdict == "OK"
            except RuntimeError:
                checker_ok = False
            if checker_ok:
                verdict = "PASS"
        if verdict == "PASS":
            continue
        hits.append(Hit(cell, verdict, strategy, data, got.elapsed))
        pending.pop(cell)
        changed = True
    return changed


def run_variants(program: Program, variants: int, task: Task, pending: dict, hits: list[Hit],
                 strategy: str, validator, time_s: float, deadline: float) -> dict:
    stats = {"generated": 0, "valid": 0}
    for variant in range(variants):
        if not pending or time.monotonic() > deadline:
            break
        extra = (str(variant), str(1 + variant % 20)) if strategy == "wave2_stress" else (str(variant),)
        generated = runner.run(program, "", 6.0, 256, args=extra)
        if generated.verdict != "OK" or not generated.out.strip():
            continue
        stats["generated"] += 1
        data = generated.out
        if validator is not None and not validator(data):
            continue
        stats["valid"] += 1
        check_input(data, task, pending, hits, strategy, time_s)
    return stats


def stage(client, system: str, task: Task, user: str, variants: int, strategy: str,
          pending: dict, hits: list[Hit], validator, time_s: float, deadline: float,
          root: Path, max_tokens: int = 2400) -> dict:
    if not pending or time.monotonic() > deadline:
        return {"skipped": True}
    try:
        reply = client.chat([{"role": "system", "content": system},
                             {"role": "user", "content": user}], 0.3, max_tokens)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    code = None
    payload = json_object(reply)
    if isinstance(payload, dict) and isinstance(payload.get("generator_code"), str):
        code = extract(payload["generator_code"])
    if not code:
        code = extract(reply)
    if "def " not in code and "print(" not in code:
        return {"error": "в ответе нет кода генератора"}
    program = write_program(code, root, f"{task.tid}_{strategy}_{int(time.monotonic()) % 100000}")
    stats = run_variants(program, variants, task, pending, hits, strategy, validator, time_s, deadline)
    stats["found"] = sum(1 for hit in hits if hit.strategy == strategy)
    return stats


def collect(task: Task, pending: dict, client, validator, seconds: float,
            root: Path, checker=None) -> tuple[list[Hit], dict]:
    """Прогоняет волны на нерешённых клетках задачи."""
    global _CHECKER
    _CHECKER = checker
    hits: list[Hit] = []
    root.mkdir(parents=True, exist_ok=True)
    try:
        from .rag_db import RagDB
        _db = RagDB(Path(os.environ.get("RAG_DB", "rag.sqlite")))
    except Exception:  # noqa: BLE001
        _db = None

    def cards_for(code: str, exclude=frozenset()):
        if _db is not None:
            try:
                found = _db.search(task.statement, code, top_k=6, exclude_ids=exclude)
                _db.record_shown([card.id for card in found])
                return found
            except Exception:  # noqa: BLE001
                pass
        return rag.retrieve(task.statement, code, top_k=6, exclude_ids=exclude)
    deadline = time.monotonic() + seconds
    time_s = task.limits.time_s
    samples = "\n---\n".join(task.samples[:3]) or "(примеров нет)"
    base = f"### Условие\n{task.statement[:3800]}\n\n### Примеры\n{samples}\n"
    log = {}

    detector_seen: set[str] = set()
    detector_stats = {"generated": 0, "valid": 0, "found": 0}
    detector_pool = list(detectors.repeats(task))
    for program in list(pending.values()):
        detector_pool.extend(detectors.proposals(task, program))
    detector_pool.extend(detectors.strings(task))
    detector_pool.extend(detectors.reversed_rows(task))
    detector_pool.extend(detectors.anchors(task))
    detector_pool.extend(detectors.char_variants(task))
    detector_pool.extend(detectors.short_strings(task))
    detector_pool.extend(detectors.binary_strings(task))
    detector_pool.extend(detectors.equal_values(task))
    detector_pool.extend(detectors.graph_chains(task))
    before = len(hits)
    for strategy, data in detector_pool:
        if not pending or time.monotonic() > deadline:
            break
        if data in detector_seen or len(data.encode()) > 4 * 1024 * 1024:
            continue
        detector_seen.add(data)
        if validator is not None and not validator(data):
            continue
        detector_stats["generated"] += 1
        if check_input(data, task, pending, hits, strategy, time_s, checker):
            detector_stats["found"] += 1
    detector_stats["generated"] = len(detector_seen)
    log["detectors"] = detector_stats

    log["edge"] = stage(client, prompts.EDGE_GENERATOR_SYSTEM, task, base, 16, "wave1_edge",
                        pending, hits, validator, time_s,
                        min(deadline, time.monotonic() + max(8.0, seconds * 0.25)), root)
    log["stress"] = stage(client, prompts.STRESS_GENERATOR_SYSTEM, task, base, 40, "wave2_stress",
                          pending, hits, validator, time_s,
                          min(deadline, time.monotonic() + max(8.0, seconds * 0.2)), root)

    for index, (cell, program) in enumerate(list(pending.items())[:3]):
        if not pending or time.monotonic() > deadline:
            break
        code_text = program.path.read_text(encoding="utf-8", errors="replace")
        cards = cards_for(code_text)
        hint = rag.format_hints(cards)
        user = (base + f"\n### Код кандидата\n```\n{code_text[:3000]}\n```"
                f"\n### Подсказки STAB и RAG\n{hint}")
        before_hits = len(hits)
        log[f"tle_{cell}"] = stage(client, prompts.TLE_GENERATOR_SYSTEM, task, user, 6, "wave_tle",
                                   pending, hits, validator, time_s, deadline, root, max_tokens=2200)
        if _db is not None and len(hits) > before_hits:
            _db.record_outcome([card.id for card in cards], hit=True,
                               experience={"task": task.tid, "stage": "tle"})

    for round_index in range(2):
        if not pending or time.monotonic() > deadline:
            break
        for cell, program in list(pending.items())[:2]:
            if not pending or time.monotonic() > deadline:
                break
            code_text = program.path.read_text(encoding="utf-8", errors="replace")
            cards = cards_for(code_text)
            user = (base + f"\n### Код кандидата\n```\n{code_text[:3000]}\n```"
                    f"\n### Подсказки RAG\n{rag.format_hints(cards)}"
                    f"\n### Что уже не сработало\n{json.dumps(log, ensure_ascii=False)[:1200]}")
            before_hits = len(hits)
            log[f"analyst_{round_index}_{cell}"] = stage(
                client, prompts.ANALYST_SYSTEM, task, user, 10, f"wave3_round{round_index + 1}",
                pending, hits, validator, time_s, deadline, root, max_tokens=2600)
            if _db is not None and len(hits) > before_hits:
                _db.record_outcome([card.id for card in cards], hit=True,
                                   experience={"task": task.tid, "stage": "analyst"})
    if _db is not None:
        _db.close()
    return hits, log
