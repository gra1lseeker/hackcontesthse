from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sqlite3
import statistics
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from . import contest_cli, datasets
from .models import Limits, Program, Task
from .runner import BuildError, Runner, SandboxError
from .search import FAILURES, Budget, run_search


def save_text(path: Path, contents) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.writelines(contents)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def emit(data: dict, path: Path | None = None) -> None:
    combined = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if path is None:
        print(combined, end="")
    else:
        save_text(path, (combined,))


def normalize(args) -> None:
    mapping = json.loads(args.mapping.read_text(encoding="utf-8")) if args.mapping else None
    if args.format == "mapped" and mapping is None:
        raise ValueError("mapped format requires --mapping")
    if args.format != "mapped" and mapping is not None:
        raise ValueError("--mapping applies only to mapped format")
    rejected = 0
    with TemporaryDirectory(prefix="antitest-import-") as directory, closing(
        sqlite3.connect(Path(directory) / "import.sqlite")
    ) as staging:
        staging.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        for path in args.input:
            for line, row in enumerate(itertools.islice(datasets.rows(path), args.max_rows), start=1):
                try:
                    if args.format == "native":
                        task = Task.from_dict(row)
                    elif args.format == "mapped":
                        task = datasets.mapped(row, mapping, args.source or "mapped")
                    else:
                        task = datasets.ADAPTERS[args.format](row, args.solution_cap)
                    if args.split:
                        task = replace(task, metadata={**task.metadata, "split": args.split})
                    if args.compare:
                        if task.comparison == "checker" and args.compare != "checker":
                            raise ValueError("refusing to override a supplied checker")
                        task = replace(task, comparison=args.compare)
                    previous = staging.execute("SELECT payload FROM tasks WHERE id=?", (task.id,)).fetchone()
                    if previous:
                        task = datasets.merge(Task.from_dict(json.loads(previous[0])), task)
                    payload = json.dumps(task.as_dict(), ensure_ascii=True)
                    staging.execute(
                        "INSERT INTO tasks VALUES (?, ?) ON CONFLICT (id) DO UPDATE SET payload=excluded.payload",
                        (task.id, payload),
                    )
                except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
                    rejected += 1
                    if rejected <= 12:
                        print(f"{path}:{line}: {error}", file=sys.stderr)
        count = staging.execute("SELECT count(*) FROM tasks").fetchone()[0]
        if not count:
            raise ValueError("no tasks could be normalized")
        save_text(args.out, (row[0] + "\n" for row in
                             staging.execute("SELECT payload FROM tasks ORDER BY rowid")))
    emit({"tasks": count, "rejected_rows": rejected, "output": str(args.out)})

def choose_id(entries, key, label):
    if key is None:
        entry = next(iter(entries), None)
        if entry is not None:
            return entry
    else:
        for entry in entries:
            if entry.id == key:
                return entry
    raise ValueError(f"{label} not found: {key or '(default)'}")


def get_budget(args) -> Budget:
    return Budget(args.max_tests, args.seconds, args.shrink_steps, args.min_references, args.seed)


def search(args) -> None:
    tasks = datasets.load(args.dataset)
    if args.task is None:
        first = next(tasks, None)
        if first is None or next(tasks, None) is not None:
            raise ValueError("use --task for a dataset with multiple tasks")
        tasks = iter((first,))
    task = choose_id(tasks, args.task, "task")
    if args.candidate_file:
        language = args.language or {".py": "python3", ".cpp": "cpp17",
                                     ".cc": "cpp17", ".cxx": "cpp17"}.get(
                                         args.candidate_file.suffix.lower()
                                     )
        if not language:
            raise ValueError("set --language for an unrecognized filename extension")
        candidate = Program(language, args.candidate_file.read_text(encoding="utf-8"))
    else:
        candidate = choose_id(task.candidates, args.candidate, "candidate")
    stdin = None
    if args.input is not None:
        with args.input.open(encoding="utf-8", newline="") as file:
            stdin = file.read()
    result = run_search(task, candidate, get_budget(args), db=args.db, testlib=args.testlib,
                        single_input=stdin)
    if args.counterexample and result["counterexample"] is not None:
        save_text(args.counterexample, (result["counterexample"]["input"],))
    emit(result, args.out)


def rate(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def bench(args) -> None:
    tasks = list(itertools.islice(datasets.load(args.dataset), args.max_tasks))
    runs = []
    skipped = 0
    for task in tasks:
        if not task.candidates:
            skipped += 1
        for candidate in task.candidates[:args.per_task]:
            runs.append({"role": "incorrect", **run_search(
                task, candidate, get_budget(args), db=args.db, testlib=args.testlib
            )})
        if not args.no_controls:
            candidate_ids = {program.id for program in task.candidates}
            control = next((reference for reference in task.references
                            if reference.id not in candidate_ids), None)
            if control is not None:
                runs.append({"role": "correct", **run_search(
                    task, control, get_budget(args), db=args.db, testlib=args.testlib
                )})
    incorrect = [row for row in runs if row["role"] == "incorrect"]
    correct = [row for row in runs if row["role"] == "correct"]
    found = [row for row in incorrect if row["status"] in ("WA", "RE")]
    local_tle = [row for row in incorrect if row["status"] == "TLE_LOCAL"]
    controls = [row for row in correct if sum(
        row["verdict_counts"].get(verdict, 0) for verdict in FAILURES | {"PASS"}
    ) > 0]
    test_count = sum(row["tested"] for row in runs)
    metrics = {
        "tasks": len(tasks), "tasks_without_candidates": skipped,
        "incorrect_runs": len(incorrect), "correct_runs": len(correct),
        "judgeable_controls": len(controls), "confirmed_wa_re": len(found),
        "reproduced_local_tle": len(local_tle),
        "solve_rate_wa_re": rate(len(found), len(incorrect)),
        "solve_rate_including_local_tle": rate(len(found) + len(local_tle), len(incorrect)),
        "false_positive_rate_wa_re": rate(sum(row["status"] in ("WA", "RE")
                                              for row in controls), len(controls)),
        "valid_test_rate": rate(sum(row["valid"] for row in runs), test_count),
        "median_time_to_confirm_ms": statistics.median(
            row["time_to_counterexample_ms"] for row in found
        ) if found else None,
        "llm_calls": 0,
    }
    emit({"metrics": metrics, "runs": runs}, args.out)


def doctor(args) -> None:
    with TemporaryDirectory(prefix="antitest-doctor-") as path:
        runner = Runner(Path(path), args.testlib)
        results = {"sandbox": "ok"}
        probes = (
            Program("python3", 'print("ok")'),
            Program("cpp17", '#include <iostream>\nint main() { std::cout << "ok"; }'),
            Program("python3", "import socket\ntry:\n socket.socket()\n"
                    "except PermissionError:\n print('ok')"),
        )
        for name, program in zip(("python3", "cpp17", "network_block"), probes):
            try:
                result = runner.run(program, Limits(1500, 256))
                results[name] = "ok" if result.status == "ok" and result.stdout.strip() == "ok" else "failed"
            except BuildError:
                results[name] = "failed"
        emit(results)
        if "failed" in results.values():
            raise SystemExit(1)


def positive(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("use a positive integer")
    return parsed


def nonnegative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("use a nonnegative integer")
    return parsed


def seconds(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("use a finite positive number of seconds")
    return parsed


def main() -> int:
    root = argparse.ArgumentParser(prog="antitest", description=__doc__)
    command = root.add_subparsers(required=True, dest="action")
    from . import unified
    unified.configure(command.add_parser("solve", help="statement + solution -> countertests"))
    ingest = command.add_parser("normalize", help="unify exported datasets into JSONL")
    ingest.add_argument("--format", required=True, choices=(*datasets.ADAPTERS, "native", "mapped"))
    ingest.add_argument("--input", type=Path, action="append", required=True)
    ingest.add_argument("--out", type=Path, required=True)
    ingest.add_argument("--mapping", type=Path)
    ingest.add_argument("--source")
    ingest.add_argument("--split")
    ingest.add_argument("--compare", choices=("tokens", "exact", "checker"))
    ingest.add_argument("--solution-cap", type=positive, default=8)
    ingest.add_argument("--max-rows", type=positive)
    ingest.set_defaults(function=normalize)

    find = command.add_parser("search", help="find or replay a counterexample")
    suite = command.add_parser("bench", help="measure search on wrong and accepted submissions")
    for parser in (find, suite):
        parser.add_argument("dataset", type=Path)
        parser.add_argument("--max-tests", type=positive, default=64)
        parser.add_argument("--seconds", type=seconds, default=20)
        parser.add_argument("--shrink-steps", type=nonnegative, default=24)
        parser.add_argument("--min-references", type=positive, default=2)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--db", type=Path)
        parser.add_argument("--out", type=Path)
        parser.add_argument("--testlib", type=Path, help="local testlib.h for C++ tooling")
    find.add_argument("--task")
    select = find.add_mutually_exclusive_group()
    select.add_argument("--candidate", help="program id from an earlier run")
    select.add_argument("--candidate-file", type=Path)
    find.add_argument("--language", choices=("python3", "cpp17"))
    find.add_argument("--input", type=Path, help="replay a single stdin file")
    find.add_argument("--counterexample", type=Path, help="write confirmed stdin to this file")
    find.set_defaults(function=search)

    suite.add_argument("--max-tasks", type=positive)
    suite.add_argument("--per-task", type=positive, default=1)
    suite.add_argument("--no-controls", action="store_true")
    suite.set_defaults(function=bench)

    preflight = command.add_parser("doctor", help="check sandbox and supported runtimes")
    preflight.add_argument("--testlib", type=Path)
    preflight.set_defaults(function=doctor)

    contest_cli.configure(command, positive=positive, nonnegative=nonnegative, seconds=seconds)

    from .pipeline import configure
    configure(command, positive, nonnegative, seconds)
    from . import sources
    sources.configure(command, positive)
    hack_pack = command.add_parser("hack-pack", help="run adaptive wave+RAG agent on HSE problems dir or CF JSONL dataset")
    hack_pack.add_argument("problems_dir", type=Path)
    hack_pack.add_argument("--out", type=Path, default=Path("work/hack_out"))
    hack_pack.add_argument("--tasks", default="")
    hack_pack.add_argument("--max-tasks", type=int, default=0)
    hack_pack.add_argument("--max-candidates", type=int, default=0)
    hack_pack.add_argument("--split", default="")
    hack_pack.add_argument("--testlib", type=Path, default=None)
    hack_pack.add_argument("--check-controls", action="store_true")
    hack_pack.add_argument("--stress-count", type=int, default=150)
    hack_pack.add_argument("--max-rounds", type=int, default=2)
    hack_pack.add_argument("--per-task-seconds", type=float, default=240.0)
    hack_pack.add_argument("--token-budget", type=int, default=0)
    hack_pack.add_argument("--calibrate", action="store_true")
    hack_pack.add_argument("--cache-dir", type=Path, default=Path("work/llm_cache"))
    hack_pack.add_argument("--rag-db", default="work/rag.sqlite")
    hack_pack.add_argument("--resume", action="store_true")

    def _run_hack_pack(a):
        from . import hack_runner
        argv = [
            str(a.problems_dir), "--out", str(a.out), "--tasks", a.tasks,
            "--max-tasks", str(a.max_tasks), "--max-candidates", str(a.max_candidates),
            "--split", a.split,
            "--stress-count", str(a.stress_count), "--max-rounds", str(a.max_rounds),
            "--per-task-seconds", str(a.per_task_seconds), "--token-budget", str(a.token_budget),
            "--cache-dir", str(a.cache_dir), "--rag-db", a.rag_db,
        ]
        if a.testlib is not None:
            argv.extend(["--testlib", str(a.testlib)])
        if a.check_controls:
            argv.append("--check-controls")
        if a.calibrate:
            argv.append("--calibrate")
        if a.resume:
            argv.append("--resume")
        raise SystemExit(hack_runner.main(argv))

    hack_pack.set_defaults(function=_run_hack_pack)

    rag_sync = command.add_parser("rag-sync", help="sync SQLite FTS5 RAG database from knowledge JSONL, train corpus, CF corpus, reports and CF hacks")
    rag_sync.add_argument("--db", type=Path, default=Path("work/rag.sqlite"))
    rag_sync.add_argument("--train", type=Path, action="append", default=[])
    rag_sync.add_argument("--corpus", type=Path, action="append", default=[])
    rag_sync.add_argument("--max-corpus", type=int, default=2500)
    rag_sync.add_argument("--report", type=Path, action="append", default=[])
    rag_sync.add_argument("--cf-hacks", type=Path, action="append", default=[])
    rag_sync.add_argument("--export-gz", type=Path, default=None, help="export CF precedents into compact .jsonl.gz for Git")

    def _run_rag_sync(a):
        from .rag_db import RagDB

        with RagDB(a.db, auto_sync=False) as db:
            summary = {"kb": db.sync_knowledge_dir(), "train": 0, "corpus": 0, "report": 0, "cf_hacks": 0, "exported_gz": 0}
            for p in a.train:
                summary["train"] += db.ingest_train_verified(p)
            for p in a.corpus:
                summary["corpus"] += db.ingest_codecontests_corpus(p, max_cards=a.max_corpus)
            for p in a.report:
                summary["report"] += db.ingest_report(p)
            for p in a.cf_hacks:
                summary["cf_hacks"] += db.ingest_cf_hacks(p)
            if a.export_gz is not None:
                summary["exported_gz"] = db.export_precedents_gz(a.export_gz)
            emit({"ingested": summary, "stats": db.stats()})

    rag_sync.set_defaults(function=_run_rag_sync)

    rag_stats = command.add_parser("rag-stats", help="show SQLite FTS5 RAG database statistics")
    rag_stats.add_argument("--db", type=Path, default=Path("work/rag.sqlite"))

    def _run_rag_stats(a):
        from .rag_db import RagDB

        with RagDB(a.db) as db:
            emit(db.stats())

    rag_stats.set_defaults(function=_run_rag_stats)

    rag_train = command.add_parser("rag-train", help="train SQLite FTS5 RAG on custom-dataset precedent cards and verified hits")
    rag_train.add_argument("--db", type=Path, default=Path("work/rag.sqlite"))
    rag_train.add_argument("--dataset", type=Path, default=Path("custom-dataset"))
    rag_train.add_argument("--bench", type=Path, default=Path("bench_final.jsonl"))
    rag_train.add_argument("--cards-out", type=Path, default=Path("antitest/knowledge/precedents/custom_cf_cards.jsonl"))

    def _run_rag_train(a):
        from . import rag_train
        from .rag_db import RagDB

        cards = rag_train.build_cards(a.dataset, a.cards_out)
        report = rag_train.train(a.db, a.dataset, a.bench)
        with RagDB(a.db) as db:
            stats = db.stats()
        emit({"cards_written": cards, **report, "stats": stats})

    rag_train.set_defaults(function=_run_rag_train)
    args = root.parse_args()
    try:
        args.function(args)
    except (OSError, ValueError, TypeError, KeyError, SandboxError) as error:
        print(f"antitest: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
