"""Итоговый прогон: наш планировщик с адаптером плюс волновой добор из ветки RAG."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from agent import adapters, checkers, constraints, inputcheck, llm, models, planner, rag, runner, validators_agent, waves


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


def _normalize(folder: Path, target: Path, tid: int) -> bool:
    statement = folder / "statement.md"
    if not statement.is_file():
        return False
    files = [item for item in folder.iterdir() if item.suffix in {".py", ".cpp"}]
    correct = [item for item in files if "correct" in item.stem.lower()]
    if not correct:
        return False
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(statement, target / "statement.md")
    shutil.copy(correct[0], target / f"{tid}-correct{correct[0].suffix}")
    index = 0
    for item in sorted(files):
        if item == correct[0]:
            continue
        index += 1
        shutil.copy(item, target / f"{tid}-{index}{item.suffix}")
    return True


def prepare_root(path: Path) -> Path:
    if path.suffix.lower() == ".zip":
        unpacked = Path(tempfile.mkdtemp(prefix="tasks-"))
        with zipfile.ZipFile(path) as archive:
            archive.extractall(unpacked)
        path = unpacked
        for candidate in [path, *[item for item in path.iterdir() if item.is_dir()]]:
            if (candidate / "statement.md").is_file() or any(
                    item.is_dir() and (item / "statement.md").is_file() for item in candidate.iterdir()):
                path = candidate
                break
    if (path / "statement.md").is_file():
        temp = Path(tempfile.mkdtemp(prefix="task-"))
        return temp if _normalize(path, temp / "1", 1) else path
    children = [item for item in path.iterdir() if item.is_dir() and (item / "statement.md").is_file()]
    if not children:
        return path
    if all(item.name.isdigit() and any(item.glob(f"{item.name}-correct.*")) for item in children):
        return path
    temp = Path(tempfile.mkdtemp(prefix="tasks-"))
    for index, folder in enumerate(sorted(children, key=lambda item: item.name), 1):
        _normalize(folder, temp / str(index), index)
    return temp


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
    parser.add_argument("--total-minutes", type=float, default=30.0,
                        help="общий лимит прогона, как на закрытых тестах")
    parser.add_argument("--per-task-minutes", type=float, default=6.0,
                        help="лимит на одну задачу")
    parser.add_argument("--submit", action="store_true",
                        help="собрать submission.zip и отправить через client.py")
    parser.add_argument("--client", default=os.environ.get("CLIENT_PY", str(Path.home() / "Downloads/client.py")),
                        help="путь к client.py организаторов (или CLIENT_PY)")
    parser.add_argument("--key", default="", help="ключ идемпотентности для повторной отправки")
    args = parser.parse_args()

    client = Client.from_env()
    if not client.available():
        if not args.no_model:
            print("ключа модели нет — продолжаю без модели, только бесплатные стратегии")
            args.no_model = True
        client = None

    root = prepare_root(Path(args.problems))
    if False:
        unpacked = Path(tempfile.mkdtemp(prefix="tasks-"))
        with zipfile.ZipFile(root) as archive:
            archive.extractall(unpacked)
        for candidate in [unpacked, *[item for item in unpacked.iterdir() if item.is_dir()]]:
            if any(item.is_dir() and item.name.isdigit() for item in candidate.iterdir()):
                root = candidate
                break
        else:
            root = unpacked
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    task_ids = ([int(item) for item in args.tasks.split(",")] if args.tasks
                else sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()))

    totals = {"cells": 0, "planner": 0, "waves": 0}
    rows = []
    run_deadline = time.monotonic() + args.total_minutes * 60
    for tid in task_ids:
        left_total = run_deadline - time.monotonic()
        if left_total <= 5:
            print(f"общий лимит {args.total_minutes:.0f} мин исчерпан, останавливаюсь")
            break
        task_started = time.monotonic()
        per_task = min(args.per_task_minutes * 60, left_total)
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
        plan_seconds = min(args.planner_seconds, max(5.0, per_task * 0.55))
        outcome = planner.search(task, args.budget, plan_seconds, 0, "aggressive",
                                 adapter, guard, checker=checker, validator=validator)
        planner_hits = {hit.cell: hit.strategy for hit in outcome.hits}
        pending = pending_map(task, outcome.unresolved)
        wave_seconds = min(args.waves_seconds, max(5.0, per_task - (time.monotonic() - task_started) - 3))
        wave_hits, log = waves.collect(task, pending, client, validator, wave_seconds,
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
    if args.submit:
        submit(out, args.client, args.key, root)
    return 0


def cell_order(path: Path) -> tuple[int, int]:
    parts = path.stem.split("-")
    return (int(parts[0]), int(parts[-1]))


def find_client(value: str) -> Path | None:
    for candidate in (value, os.environ.get("CLIENT_PY", "")):
        if candidate and Path(candidate).expanduser().is_file():
            return Path(candidate).expanduser()
    for candidate in (Path.cwd() / "client.py", Path.home() / "Downloads/client.py", Path("/client.py")):
        if candidate.is_file():
            return candidate
    return None


def submit(out: Path, client: str, key: str, root: Path | None = None) -> None:
    resolved = find_client(client)
    if resolved is None:
        print(f"client.py не найден ({client}); укажите --client или CLIENT_PY")
        return
    client = str(resolved)
    files = sorted((out / "cells").glob("*.in"), key=cell_order)
    kept = []
    for path in files:
        if root is not None:
            try:
                tid = int(path.stem.split("-")[0])
                task = models.load(root / str(tid))
                if inputcheck.check(path.read_text(encoding="utf-8"), task) is False:
                    print(f"пропускаю {path.name}: вход нарушает условие")
                    continue
            except Exception:  # noqa: BLE001
                pass
        kept.append(path)
    files = kept
    if not files:
        print("нет валидных входов для отправки")
        return
    archive_path = out / "submission.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.name)
    command = [sys.executable, client, "submit", str(archive_path)]
    if key:
        command += ["--key", key]
    env = dict(os.environ)
    try:
        import certifi
        env.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass
    proc = subprocess.run(command, capture_output=True, text=True, env=env)
    print((proc.stdout or proc.stderr).strip())
    print(f"отправлено {len(files)} входов из {archive_path}")


if __name__ == "__main__":
    raise SystemExit(main())
