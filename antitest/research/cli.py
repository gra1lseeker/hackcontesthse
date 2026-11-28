from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .. import datasets
from ..models import Program, Task
from .client import QwenAPI
from .engine import ResearchEngine
from .store import ResearchStore


def _emit(data: dict[str, Any], output: Path | None = None) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if output is None:
        print(text, end="")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")


def _select_task(tasks: list[Task], task_id: str | None) -> Task:
    if task_id is None:
        if len(tasks) != 1:
            raise ValueError("use --task when the dataset contains multiple tasks")
        return tasks[0]
    for task in tasks:
        if task.id == task_id:
            return task
    raise ValueError(f"task not found: {task_id}")


def _select_candidate(task: Task, candidate_id: str | None) -> Program:
    if candidate_id is None:
        if not task.candidates:
            raise ValueError(f"task {task.id} has no candidate solutions")
        return task.candidates[0]
    for candidate in task.candidates:
        if candidate.id == candidate_id:
            return candidate
    raise ValueError(f"candidate not found: {candidate_id}")


def run(args) -> None:
    if args.research_action == "stats":
        with ResearchStore(args.db) as store:
            _emit(store.stats(), args.out)
        return
    if args.research_action == "export":
        if args.out is None:
            raise ValueError("research export requires --out")
        with ResearchStore(args.db) as store:
            count = store.export_sft(args.out)
        _emit({"exported_verified_examples": count, "output": str(args.out)})
        return

    tasks = list(datasets.load(args.dataset))
    if args.research_action == "generate":
        task = _select_task(tasks, args.task)
        candidate = _select_candidate(task, args.candidate)
        with ResearchStore(args.db) as store:
            engine = ResearchEngine(
                QwenAPI(), store, testlib=args.testlib, min_references=args.min_references
            )
            result = engine.generate(
                task, candidate, samples=args.samples, seconds=args.seconds,
                shrink_steps=args.shrink_steps,
            )
        _emit(result, args.out)
        return

    if args.research_action == "optimize":
        validation = [
            task for task in tasks
            if task.metadata.get("split") == args.split and task.candidates
        ][:args.max_tasks]
        if not validation:
            raise ValueError(
                f"no tasks marked metadata.split={args.split!r}; create a validation split first"
            )
        with ResearchStore(args.db) as store:
            engine = ResearchEngine(
                QwenAPI(), store, testlib=args.testlib, min_references=args.min_references
            )
            result = engine.optimize(
                validation, variants=args.variants, samples_per_task=args.samples_per_task,
                seconds=args.seconds, shrink_steps=args.shrink_steps,
            )
        _emit(result, args.out)
        return

    raise ValueError(f"unknown research action: {args.research_action}")
