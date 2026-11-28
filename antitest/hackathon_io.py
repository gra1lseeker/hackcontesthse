"""Загрузка задач формата ФКН x Avito (problems.zip) и упаковка решений в ZIP."""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .models import Limits, Program, Seed, Task

DEFAULT_TIME_MS = 2000
DEFAULT_MEMORY_MB = 256

_LIMITS_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*секунд\w*.*?(\d+)\s*МиБ", re.S | re.I)
_SAMPLE_RE = re.compile(
    r"\*\*Ввод\*\*\s*```[^\n]*\n(.*?)```\s*\*\*Вывод\*\*\s*```[^\n]*\n(.*?)```",
    re.S,
)
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_task_stem(task_id: str) -> str:
    return _SAFE_STEM_RE.sub("_", task_id).strip("_") or "task"


@dataclass(frozen=True)
class SubmissionTarget:
    task_id: str
    candidate_name: str  # например "1-1"
    program: Program


def _lang(path: Path) -> str:
    if path.suffix == ".py":
        return "python3"
    if path.suffix in (".cpp", ".cc", ".cxx"):
        return "cpp17"
    raise ValueError(f"Неподдерживаемое расширение файла: {path}")


def _parse_limits(statement: str) -> Limits:
    match = _LIMITS_RE.search(statement)
    if not match:
        return Limits(DEFAULT_TIME_MS, DEFAULT_MEMORY_MB)
    time_s = float(match.group(1).replace(",", "."))
    mem_mb = int(match.group(2))
    return Limits(time_ms=max(100, min(60000, round(time_s * 1000))), memory_mb=max(16, min(4096, mem_mb)))


def _parse_samples(statement: str) -> tuple[Seed, ...]:
    seeds = []
    for inp, out in _SAMPLE_RE.findall(statement):
        clean_in = inp.rstrip("\r\n") + "\n" if inp.strip() else inp
        clean_out = out.rstrip("\r\n") + "\n" if out.strip() else out
        seeds.append(Seed(input=clean_in, output=clean_out, origin="sample", official=True))
    return tuple(seeds)


def load_problem_dir(problem_dir: Path) -> tuple[Task, dict[str, Program]]:
    """Читает одну папку задачи (например work/problems/1) -> (Task, {candidate_name: Program})."""
    task_id = problem_dir.name
    statement_path = problem_dir / "statement.md"
    if not statement_path.is_file():
        raise FileNotFoundError(f"Нет statement.md в {problem_dir}")
    statement = statement_path.read_text(encoding="utf-8")

    references: list[Program] = []
    candidates_map: dict[str, Program] = {}
    for file in sorted(problem_dir.iterdir()):
        if not file.is_file() or file.suffix not in (".py", ".cpp", ".cc", ".cxx"):
            continue
        stem = file.stem
        prog = Program(_lang(file), file.read_text(encoding="utf-8"))
        if stem.endswith("-correct") or stem == "correct":
            references.append(prog)
        else:
            candidates_map[stem] = prog

    task = Task(
        id=task_id,
        statement=statement,
        source="hackcontest",
        candidates=tuple(candidates_map.values()),
        references=tuple(references),
        seeds=_parse_samples(statement),
        limits=_parse_limits(statement),
        comparison="tokens",
        metadata={"dir": str(problem_dir)},
    )
    return task, candidates_map


def load_problems_root(root: Path) -> list[tuple[Task, dict[str, Program]]]:
    """Читает все задачи из папки problems (сортировка числовая, если имена 1..10)."""
    dirs = [d for d in root.iterdir() if d.is_dir() and (d / "statement.md").is_file()]
    dirs.sort(key=lambda d: (0, int(d.name)) if d.name.isdigit() else (1, d.name))
    return [load_problem_dir(d) for d in dirs]


def load_problems_input(
    source: Path,
    *,
    max_tasks: int = 0,
    max_candidates: int = 0,
    split: str = "",
) -> list[tuple[Task, dict[str, Program]]]:
    """Читает либо папку задач HSE, либо датасет задач (.jsonl/.json/.parquet), например с Codeforces."""
    if source.is_dir():
        loaded = load_problems_root(source)
        return loaded[:max_tasks] if max_tasks > 0 else loaded

    from .datasets import load as load_dataset
    from .learning import public_task

    items: list[tuple[Task, dict[str, Program]]] = []
    for raw_task in load_dataset(source):
        if split and str(raw_task.metadata.get("split", "")) != split:
            continue
        if not raw_task.references or not raw_task.candidates:
            continue
        task = public_task(raw_task)
        cands = task.candidates[:max_candidates] if max_candidates > 0 else task.candidates
        stem = _safe_task_stem(task.id)
        cand_map = {f"{stem}-{idx}": prog for idx, prog in enumerate(cands, start=1)}
        items.append((task, cand_map))
        if max_tasks > 0 and len(items) >= max_tasks:
            break
    return items


def pack_counterexamples_zip(counterexamples: dict[str, str], zip_path: Path) -> Path:
    """Упаковывает {<candidate_name>: <input_text>} в корень ZIP как <candidate_name>.in."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(counterexamples):
            content = counterexamples[name]
            if not content.endswith("\n"):
                content += "\n"
            zf.writestr(f"{name}.in", content.encode("utf-8"))
    return zip_path
