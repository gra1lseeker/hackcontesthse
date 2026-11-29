"""CLI для пакетного запуска LLM-агента на задачах формата ФКН x Avito и сборки submission.zip."""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from . import llm
from .blackboard import Blackboard
from .hackathon_io import load_problems_input, pack_counterexamples_zip
from .llm_agents import FAILURES, attack_candidate, prepare_task_session, sweep_shared_waves
from .oracle import OracleAgent
from .rag_db import RagDB
from .retry import LLMUnavailable, too_large
from .runner import Runner
from .shrinker import shrink_witness


def _save_outputs(
    out_dir: Path,
    found_inputs: dict[str, str],
    results: list[dict],
    total_targets: int,
) -> Path:
    zip_path = pack_counterexamples_zip(found_inputs, out_dir / "submission.zip")
    by_strategy: dict[str, int] = {}
    by_verdict: dict[str, int] = {}
    false_positives = 0
    controls_checked = 0
    for row in results:
        st = str(row.get("strategy", "unknown"))
        vd = str(row.get("status", "unknown"))
        if vd in FAILURES:
            by_strategy[st] = by_strategy.get(st, 0) + 1
        by_verdict[vd] = by_verdict.get(vd, 0) + 1
        if "control_verdict" in row:
            controls_checked += 1
            if row["control_verdict"] in FAILURES:
                false_positives += 1

    report = {
        "total_targets": total_targets,
        "hacked": len(found_inputs),
        "controls_checked": controls_checked,
        "false_positives": false_positives,
        "by_strategy": by_strategy,
        "by_verdict": by_verdict,
        "usage": llm.usage_summary(),
        "results": results,
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Отчёт прогона antitest",
        "",
        f"- Взломано: **{report['hacked']} / {report['total_targets']}**",
        f"- Контроли (AC-эталоны): проверено `{controls_checked}`, ложных срабатываний (FP): `{false_positives}`",
        f"- По вердиктам: `{by_verdict}`",
        f"- По стратегиям (успешные): `{by_strategy}`",
        f"- Расход LLM (всего): `{report['usage']['total']}`",
        "",
        "| Задача | Решение | Статус | Стратегия | Время (мс) |",
        "|---|---|---|---|---|",
    ]
    for row in results:
        md_lines.append(
            f"| {row.get('task_id')} | {row.get('candidate')} | {row.get('status')} | "
            f"{row.get('strategy')} | {row.get('elapsed_ms', 0)} |"
        )
    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return zip_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Запуск LLM-агента по папке задач ФКН x Avito или JSONL-корпусу (Codeforces)")
    parser.add_argument("problems_dir", type=Path, help="Папка задач (work/problems) или датасет .jsonl/.json/.parquet")
    parser.add_argument("--out", type=Path, default=Path("work/hack_out"), help="Папка для результатов и ZIP")
    parser.add_argument("--tasks", default="", help="Фильтр задач через запятую, например 1,4,7 или codecontests/1900A")
    parser.add_argument("--max-tasks", type=int, default=0, help="Ограничить число задач из датасета (0 = все)")
    parser.add_argument("--max-candidates", type=int, default=0, help="Макс. решений на задачу для JSONL (0 = по умолчанию 5 для JSONL / все для папки)")
    parser.add_argument("--split", default="", help="Фильтр split для JSONL (train/dev/test)")
    parser.add_argument("--testlib", type=Path, default=None, help="Путь к testlib.h для C++ валидаторов/чекеров")
    parser.add_argument("--check-controls", action="store_true", help="Отложить 1 AC-эталон в контроль и проверять найденные тесты на FP")
    parser.add_argument("--stress-count", type=int, default=150, help="Сколько стресс-тестов (size=1..20) на задачу (0 доп. токенов)")
    parser.add_argument("--max-rounds", type=int, default=2, help="Число раундов цикла доработки LLM")
    parser.add_argument("--per-task-seconds", type=float, default=240.0, help="Бюджет времени на задачу, сек")
    parser.add_argument("--token-budget", type=int, default=0, help="Мягкий лимит токенов (prompt+completion) на прогон, 0=без лимита")
    parser.add_argument("--calibrate", action="store_true", help="Включить доп. раунд калибровки валидатора")
    parser.add_argument("--cache-dir", type=Path, default=Path("work/llm_cache"), help="Кэш ответов LLM")
    parser.add_argument("--rag-db", default="work/rag.sqlite", help="Путь к SQLite FTS5 БД RAG (пусто = без БД)")
    parser.add_argument("--resume", action="store_true", help="Подхватить уже найденные .in из <out>/witnesses")
    args = parser.parse_args(argv)

    if args.cache_dir:
        os.environ.setdefault("LLM_CACHE_DIR", str(args.cache_dir))

    selected = {t.strip() for t in args.tasks.split(",") if t.strip()}
    max_cands = args.max_candidates if args.max_candidates > 0 else (0 if args.problems_dir.is_dir() else 5)
    all_problems = load_problems_input(
        args.problems_dir,
        max_tasks=0 if selected else args.max_tasks,
        max_candidates=max_cands,
        split=args.split,
    )
    problems = all_problems
    if selected:
        problems = [(t, c) for t, c in all_problems if t.id in selected or any(t.id.endswith(s) for s in selected)]
        if args.max_tasks > 0:
            problems = problems[: args.max_tasks]

    default_testlib = Path(__file__).resolve().parents[1] / "tools" / "testlib.h"
    testlib_path = args.testlib if args.testlib is not None else (default_testlib if default_testlib.is_file() else None)

    out_dir = args.out
    witnesses_dir = out_dir / "witnesses"
    witnesses_dir.mkdir(parents=True, exist_ok=True)

    found_inputs: dict[str, str] = {}
    results: list[dict] = []
    if args.resume:
        for wfile in sorted(witnesses_dir.glob("*.in")):
            found_inputs[wfile.stem] = wfile.read_text(encoding="utf-8")
            results.append({"task_id": wfile.stem.rsplit("-", 1)[0], "candidate": wfile.stem, "status": "RESUMED", "strategy": "resume", "elapsed_ms": 0})
        if found_inputs:
            print(f"Подхвачено из witnesses/: {len(found_inputs)} решений")

    total_targets = sum(len(c) for _, c in (all_problems if (args.resume and selected) else problems))
    zip_path = out_dir / "submission.zip"

    from contextlib import ExitStack

    with ExitStack() as stack:
        rag_db: RagDB | None = None
        if args.rag_db:
            rag_db = stack.enter_context(RagDB(Path(args.rag_db)))
            rag_db.sync_knowledge_dir()
            default_train = Path(__file__).resolve().parents[1] / "reports" / "offline" / "train.verified.jsonl"
            if default_train.is_file() and rag_db.stats()["by_source"].get(f"train:{default_train.name}", 0) == 0:
                rag_db.ingest_train_verified(default_train)
        tmp = stack.enter_context(TemporaryDirectory(prefix="antitest-hack-"))
        board = stack.enter_context(Blackboard(out_dir / "trace.sqlite"))
        runner = Runner(Path(tmp), testlib=testlib_path)
        for task, candidates in problems:
            if all(name in found_inputs for name in candidates):
                print(f"\n=== Задача {task.id}: все {len(candidates)} решений уже взломаны, пропуск ===")
                continue

            control_prog = None
            active_task = task
            if args.check_controls and len(task.references) >= 2:
                control_prog = task.references[-1]
                active_task = replace(task, references=task.references[:-1])

            u_tot = llm.usage_summary()["total"]
            used_tokens = u_tot["prompt"] + u_tot["completion"]
            if args.token_budget > 0 and used_tokens >= args.token_budget:
                print(f"\n[!] Достигнут бюджет токенов ({used_tokens} >= {args.token_budget}), останавливаюсь до задачи {task.id}.")
                break

            print(f"\n=== Задача {task.id} (решений: {len(candidates)}, лимит {active_task.limits.time_ms} мс, токены: {used_tokens}) ===")
            task_deadline = time.monotonic() + args.per_task_seconds
            try:
                session = prepare_task_session(active_task, candidates, runner, board, calibrate=args.calibrate, rag_db=rag_db)
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, LLMUnavailable) or too_large(exc):
                    print(f"  [!] Ошибка подготовки задачи {task.id}: {exc}")
                    results.append({"task_id": task.id, "candidate": f"{task.id}-*", "status": "LLM_ERROR", "strategy": "prepare", "detail": str(exc)[:200]})
                    zip_path = _save_outputs(out_dir, found_inputs, results, total_targets)
                    continue
                raise
            print(f"  validator={'ok' if session.task.validator else 'NONE'}, comparison={session.task.comparison}")

            oracle = OracleAgent(session.task, runner, min_references=1)
            pending_names = [name for name in candidates if name not in found_inputs]
            shared_deadline = min(task_deadline, time.monotonic() + min(90.0, args.per_task_seconds * 0.45))
            shared_hits, shared_seen, shared_history = sweep_shared_waves(
                session,
                pending_names,
                oracle,
                stress_count=args.stress_count,
                deadline=shared_deadline,
            )
            for cand_name in pending_names:
                if cand_name not in shared_hits:
                    continue
                res = shared_hits[cand_name]
                res["task_id"] = task.id
                if res["status"] in FAILURES and "input" in res:
                    shrunk = shrink_witness(res["input"], res["status"], oracle, candidates[cand_name], max_steps=10, max_seconds=2.5)
                    res["input"] = shrunk
                    if control_prog is not None:
                        res["control_verdict"] = oracle.judge(shrunk, control_prog).verdict
                    found_inputs[cand_name] = shrunk
                    (witnesses_dir / f"{cand_name}.in").write_text(shrunk, encoding="utf-8")
                results.append(res)
                ctrl_note = f", control={res['control_verdict']}" if "control_verdict" in res else ""
                print(f"  [{cand_name}] -> {res['status']} ({res.get('strategy')}, {res.get('elapsed_ms')} мс{ctrl_note})")

            remaining_list = [n for n in candidates if n not in found_inputs and n not in shared_hits]
            for pos, cand_name in enumerate(remaining_list):
                if cand_name in found_inputs or cand_name in shared_hits:
                    continue
                if session.task.validator is None and session.task.domain is None:
                    res = {"candidate": cand_name, "status": "NO_RESULT", "strategy": "no_validator", "elapsed_ms": 0}
                    res["task_id"] = task.id
                    results.append(res)
                    print(f"  [{cand_name}] -> NO_RESULT (no_validator, 0 мс)")
                    continue
                remaining_cands = sum(1 for n in remaining_list[pos:] if n not in found_inputs and n not in shared_hits)
                now = time.monotonic()
                rem_sec = max(0.0, task_deadline - now)
                cand_deadline = min(task_deadline, now + max(35.0, rem_sec / max(1, remaining_cands)))
                try:
                    res = attack_candidate(
                        session,
                        cand_name,
                        stress_count=args.stress_count,
                        max_rounds=args.max_rounds,
                        deadline=cand_deadline,
                        skip_shared_waves=True,
                        initial_seen=shared_seen,
                        initial_history=shared_history,
                    )
                except Exception as exc:  # noqa: BLE001
                    if isinstance(exc, LLMUnavailable) or too_large(exc):
                        res = {"candidate": cand_name, "status": "LLM_ERROR", "strategy": "llm_error", "detail": str(exc)[:200], "elapsed_ms": 0}
                    else:
                        raise
                res["task_id"] = task.id
                if res["status"] in FAILURES and "input" in res and control_prog is not None:
                    cj = oracle.judge(res["input"], control_prog)
                    res["control_verdict"] = cj.verdict
                results.append(res)
                ctrl_note = f", control={res['control_verdict']}" if "control_verdict" in res else ""
                print(f"  [{cand_name}] -> {res['status']} ({res.get('strategy')}, {res.get('elapsed_ms')} мс{ctrl_note})")

                if res["status"] in FAILURES and "input" in res:
                    raw_witness = res["input"]
                    witness = shrink_witness(raw_witness, res["status"], oracle, candidates[cand_name], max_steps=10, max_seconds=2.5)
                    res["input"] = witness
                    if control_prog is not None:
                        res["control_verdict"] = oracle.judge(witness, control_prog).verdict
                    found_inputs[cand_name] = witness
                    (witnesses_dir / f"{cand_name}.in").write_text(witness, encoding="utf-8")

                    for other_name, other_prog in candidates.items():
                        if other_name in found_inputs or other_name in shared_hits:
                            continue
                        for candidate_witness in (witness, raw_witness):
                            j = oracle.judge(candidate_witness, other_prog)
                            if j.verdict in FAILURES and oracle.judge(candidate_witness, other_prog).verdict == j.verdict:
                                found_inputs[other_name] = candidate_witness
                                (witnesses_dir / f"{other_name}.in").write_text(candidate_witness, encoding="utf-8")
                                results.append({
                                    "task_id": task.id,
                                    "candidate": other_name,
                                    "status": j.verdict,
                                    "strategy": f"cross_from_{cand_name}",
                                    "elapsed_ms": 0,
                                })
                                print(f"  [{other_name}] -> {j.verdict} (кросс-взлом от {cand_name}!)")
                                break

            zip_path = _save_outputs(out_dir, found_inputs, results, total_targets)

    print(f"\nИТОГО взломано: {len(found_inputs)} / {total_targets}")
    print(f"ZIP сохранён: {zip_path}")
    print(f"Расход LLM: {llm.usage_summary()['total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
