"""Итоговый прогон: наш планировщик с адаптером плюс волновой добор из ветки RAG."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from agent import adapters, checkers, constraints, llm, models, planner, rag, runner, validators_agent, waves


def rag_db_hints(db, task) -> str:
    cards = db.search(task.statement, "", top_k=4)
    db.record_shown([card.id for card in cards])
    return rag.format_hints(cards)
from agent.llm import Client

import validators


def pending_map(task: models.Task, unresolved: list[str]) -> dict:
    by_stem = {program.path.stem: program for program in task.candidates}
    result = {}
    for cell in unresolved:
        stem = f"{task.tid}-{cell.split('-')[-1]}"
        if stem in by_stem:
            result[cell] = by_stem[stem]
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", default=str(Path.home() / "Downloads/problems"))
    parser.add_argument("--tasks", default="")
    parser.add_argument("--planner-seconds", type=float, default=60.0)
    parser.add_argument("--waves-seconds", type=float, default=60.0)
    parser.add_argument("--budget", type=int, default=150)
    parser.add_argument("--out", default="best_out")
    parser.add_argument("--adapters", default="llm_out",
                        help="каталог готовых адаптеров; пустой — генерировать моделью")
    parser.add_argument("--no-model", action="store_true",
                        help="работать без модели: только бесплатные стратегии")
    parser.add_argument("--no-hand-validators", action="store_true",
                        help="строить валидатор моделью, как на закрытых задачах")
    args = parser.parse_args()

    client = Client.from_env()
    if not client.available():
        if not args.no_model:
            print("нет ключа модели")
            return 2
        client = None

    root = Path(args.problems)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    task_ids = ([int(item) for item in args.tasks.split(",")] if args.tasks
                else sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()))

    totals = {"cells": 0, "planner": 0, "waves": 0}
    rows = []
    for tid in task_ids:
        task = models.load(root / str(tid))
        adapter = None
        path = Path(args.adapters) / f"{tid}-adapter.py"
        if path.exists():
            candidate = adapters.ModuleAdapter.load(path)
            if adapters.selfcheck(candidate, task)["ok"]:
                adapter = candidate
        if adapter is None and not args.no_model:
            try:
                hints = ""
                try:
                    from agent.rag_db import RagDB
                    with RagDB(Path("rag.sqlite")) as db:
                        hints = rag_db_hints(db, task)
                except Exception:  # noqa: BLE001
                    hints = ""
                messages = llm.adapter_prompt(task)
                if hints:
                    messages = messages + [{"role": "user",
                                            "content": f"Подсказки каталога багов:\n{hints}"}]
                generated = checkers.extract(client.chat(messages, 0.2, 2400))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(generated, encoding="utf-8")
                candidate = adapters.ModuleAdapter.load(path)
                if adapters.selfcheck(candidate, task)["ok"]:
                    adapter = candidate
                print(f"задача {tid}: адаптер сгенерирован моделью")
            except Exception as error:  # noqa: BLE001
                print(f"задача {tid}: адаптер не сгенерирован — {type(error).__name__}")
        low, high = constraints.bounds(task.statement)
        guard = constraints.RangeGuard(low, high)
        known = getattr(validators, "VALIDATORS", {})
        if tid in known and not args.no_hand_validators:
            validator = lambda text, tid=tid: validators.validate(tid, text)[0]
        elif args.no_model:
            def validator(text, task=task):
                try:
                    result = runner.run(task.correct, text, task.limits.time_s, task.limits.memory_mb)
                except RuntimeError:
                    return False
                return result.verdict == "OK" and result.elapsed <= task.limits.time_s
            print(f"задача {tid}: режим без модели, валидатор по эталону")
        else:
            built = validators_agent.build_validator(task, client, out / f"val{tid}", log=print)
            validator = ((lambda text, program=built: runner.run(program, text, 6.0, 256).verdict == "OK")
                         if built is not None else None)
            if built is None:
                def fallback(text, task=task):
                    result = runner.run(task.correct, text, task.limits.time_s, task.limits.memory_mb)
                    return result.verdict == "OK" and result.elapsed <= task.limits.time_s
                validator = fallback
                print(f"задача {tid}: валидатор моделью не построен, беру запасной по эталону")
            else:
                print(f"задача {tid}: валидатор построен моделью")
        checker = None
        if not args.no_model and checkers.multiple_answers(task, client):
            checker = checkers.build_checker(task, client, out / f"val{tid}")
            print(f"задача {tid}: чекер {'построен' if checker else 'не построен'}")
        started = time.monotonic()
        outcome = planner.search(task, args.budget, args.planner_seconds, 0, "aggressive",
                                 adapter, guard, checker=checker, validator=validator)
        planner_hits = {hit.cell: hit.strategy for hit in outcome.hits}
        pending = pending_map(task, outcome.unresolved)
        wave_hits, log = waves.collect(task, pending, client, validator, args.waves_seconds,
                                       out / f"gen{tid}", checker=checker)
        extra = {hit.cell: hit.strategy for hit in wave_hits}
        cells = len(planner_hits) + len(extra)
        totals["cells"] += len(task.candidates)
        totals["planner"] += len(planner_hits)
        totals["waves"] += len(extra)
        cells_dir = out / "cells"
        cells_dir.mkdir(exist_ok=True)
        for hit in outcome.hits:
            (cells_dir / f"{hit.cell}.in").write_text(hit.data, encoding="utf-8")
        for hit in wave_hits:
            (cells_dir / f"{hit.cell}.in").write_text(hit.data, encoding="utf-8")
        rows.append({"tid": tid, "cells": cells, "planner": planner_hits, "waves": extra,
                     "unresolved": [cell for cell in outcome.unresolved if cell not in extra],
                     "seconds": round(time.monotonic() - started, 1), "log": log})
        print(f"задача {tid}: {cells}/{len(task.candidates)} за {time.monotonic() - started:.0f} с "
              f"(планировщик {len(planner_hits)}, волны {len(extra)})")

    (out / "results.json").write_text(json.dumps({"rows": rows, "totals": totals},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"итого: {totals['planner'] + totals['waves']}/{totals['cells']} клеток "
          f"(планировщик {totals['planner']}, волны {totals['waves']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
