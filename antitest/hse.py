from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .datasets import language
from .models import IntegerDomain, Limits, Program, Seed, Task


SERVER = "https://hack-contest.hse-hack-club.ru"
UPLOAD_LIMIT = 15 * 1024 * 1024
PROBLEM_ID = re.compile(r"[0-9]+(?:-[0-9]+)*\Z")
SOLUTION_ID = re.compile(r"[1-5]\Z")


class ClientError(RuntimeError):
    pass


@dataclass(frozen=True)
class Pair:
    id: str
    program: Program
    explicit_id: bool = True


@dataclass(frozen=True)
class ContestTask:
    task: Task
    pairs: tuple[Pair, ...]

    @cached_property
    def fingerprint(self) -> str:
        value = {"task": self.task.as_dict(), "pairs": [
            (pair.id, pair.program.id, pair.explicit_id) for pair in self.pairs
        ]}
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def token(client: Path | None) -> str | None:
    environment = os.environ.get("HACK_TOKEN") or os.environ.get("TEAM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if environment:
        return environment.strip()
    location = os.environ.get("HACK_TOKEN_FILE")
    if location is None and client is not None:
        location = str(client.resolve().parent / ".secrets/participant.token")
    if location and Path(location).is_file():
        return Path(location).read_text(encoding="utf-8").strip()
    return None


class OfficialClient:
    def __init__(self, path: Path, key: str):
        self.path = path.resolve(strict=True)
        self.key = key

    def run(self, *args: str) -> dict | list:
        result = subprocess.run(
            [sys.executable, str(self.path), "--server", SERVER, *args],
            env={**os.environ, "HACK_TOKEN": self.key},
            capture_output=True, text=True, timeout=40, check=False,
        )
        try:
            data = json.loads(result.stdout)
        except ValueError as error:
            raise ClientError(f"client.py {args[0]} returned no JSON (exit {result.returncode})") from error
        if result.returncode or isinstance(data, dict) and data.get("error"):
            details = data.get("error", {}) if isinstance(data, dict) else {}
            details = details if isinstance(details, dict) else {}
            values = [str(details[key]) for key in ("code", "http_status") if key in details]
            safe_diagnostics = re.sub(r"[^A-Za-z0-9_ -]", "", " ".join(values))[:80]
            raise ClientError(f"client.py {args[0]} failed ({safe_diagnostics or result.returncode})")
        if not isinstance(data, (dict, list)):
            raise ClientError(f"client.py {args[0]} returned an unexpected JSON value")
        return data

    def submit(self, archive: Path) -> dict | list:
        key = "antitest-" + hashlib.sha256(archive.read_bytes()).hexdigest()[:48]
        return self.run("submit", str(archive.resolve()), "--key", key)


def field(data: dict, *names: str):
    for name in names:
        if name in data and data[name] is not None:
            return data[name]
    return None


def problem_id(value) -> str:
    name = str(value)
    if len(name) > 16 or PROBLEM_ID.fullmatch(name) is None:
        raise ValueError("contest problem id must be numeric or hyphen-separated numeric")
    return name


def object_list(payload, *names: str) -> list:
    while isinstance(payload, dict):
        array = field(payload, *names, "data", "items", "results")
        if array is None:
            return [payload]
        payload = array
    if isinstance(payload, list):
        return payload
    raise ValueError("expected a problem object or list")


def _program(value, default_language=None) -> Program:
    if isinstance(value, str):
        code, lang, filename = value, default_language, None
    elif isinstance(value, dict):
        code = field(value, "code", "source_code", "source", "content", "solution", "text")
        lang = field(value, "language", "lang", "compiler", "programming_language") or default_language
        filename = field(value, "filename", "name", "file")
        if isinstance(code, dict):
            return _program(code, lang)
    else:
        raise ValueError("expected program source")
    aliases = {"py": "python3", "py311": "python3", "py312": "python3",
               "cxx": "cpp17", "gnu++17": "cpp17", "gnu++20": "cpp17"}
    name = str(lang).lower()
    parsed = aliases.get(name) or language(lang)
    if parsed is None and lang is None and isinstance(code, str):
        suffix = Path(str(filename or "")).suffix.lower()
        parsed = {".cpp": "cpp17", ".cc": "cpp17", ".cxx": "cpp17", ".py": "python3"}.get(suffix)
        parsed = parsed or ("cpp17" if re.search(r"#\s*include|\bint\s+main\s*\(", code) else "python3")
    if not isinstance(code, str) or parsed is None:
        raise ValueError("expected source in Python 3 or C++17")
    return Program(parsed, code)


def _pairs(raw, task_id: str, default_language) -> tuple[Pair, ...]:
    if isinstance(raw, dict):
        entries = list(raw.items())
    elif isinstance(raw, list):
        entries = [(None, value) for value in raw]
    else:
        raise ValueError(f"problem {task_id}: no candidate solutions")
    pairs = []
    for index, (key, item) in enumerate(entries, 1):
        explicit = key
        if explicit is None and isinstance(item, dict):
            explicit = field(item, "solution_number", "submission_number", "number", "solution_id",
                             "idx", "index", "id")
            if explicit is None:
                filename = str(field(item, "filename", "name", "file") or "")
                match = re.fullmatch(r"(?:wrong[-_]?)?([1-5])\.(?:cpp|cc|cxx|py)", filename)
                if match:
                    explicit = match[1]
        identity = str(explicit if explicit is not None else index).removeprefix(task_id + "-")
        if SOLUTION_ID.fullmatch(identity) is None:
            raise ValueError(f"problem {task_id}: solution number must be 1..5")
        pairs.append(Pair(identity, _program(item, default_language), explicit is not None))
    if not pairs or len({pair.id for pair in pairs}) != len(pairs):
        raise ValueError(f"problem {task_id}: missing or duplicate solution numbers")
    return tuple(pairs)


def _samples(raw) -> tuple[Seed, ...]:
    if raw is None:
        return ()
    if isinstance(raw, dict):
        inputs, outputs = field(raw, "inputs", "input"), field(raw, "outputs", "output")
        if isinstance(inputs, list):
            if outputs is None:
                outputs = [None] * len(inputs)
            if not isinstance(outputs, list) or len(inputs) != len(outputs):
                raise ValueError("sample input/output counts differ")
            raw = [{"input": a, "output": b} for a, b in zip(inputs, outputs)]
        else:
            raw = [raw]
    if not isinstance(raw, list):
        raise ValueError("expected a samples list")
    seeds = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("expected sample input/output objects")
        stdin, stdout = field(item, "input", "stdin", "in"), field(item, "output", "stdout", "out")
        if not isinstance(stdin, str) or stdout is not None and not isinstance(stdout, str):
            raise ValueError("sample input and output must be literal strings")
        seeds.append(Seed(stdin, stdout, "contest_sample", True))
    return tuple(seeds)


def parse_problem(raw: dict, fallback_id: str | None = None) -> ContestTask:
    if not isinstance(raw, dict):
        raise ValueError("expected contest problem object")
    for key in ("data", "problem", "task"):
        if isinstance(raw.get(key), dict):
            raw = {**raw, **raw[key]}
    identity = problem_id(field(raw, "number", "problem_id", "task_id", "id") or fallback_id)
    if fallback_id is not None and identity != fallback_id:
        raise ValueError(f"client returned problem {identity} when {fallback_id} was requested")
    statement = field(raw, "statement", "statement_md", "statement_text", "problem_statement",
                      "description", "condition", "markdown", "text")
    if isinstance(statement, dict):
        statement = field(statement, "markdown", "text", "content", "html")
    if not isinstance(statement, str) or not statement.strip():
        raise ValueError(f"problem {identity}: no text statement")
    lang = field(raw, "language", "lang")
    author = field(raw, "author_solution", "author_code", "correct_solution", "correct_code",
                   "reference_solution", "reference_code", "reference", "official_solution", "correct", "references")
    if not isinstance(author, list):
        author = [author]
    references = tuple(_program(value, lang) for value in author)
    candidates = field(raw, "incorrect_solutions", "wrong_solutions", "bad_solutions",
                       "solutions_to_hack", "target_solutions", "incorrect", "wrong", "candidates", "solutions")
    pairs = _pairs(candidates, identity, lang)
    limits = raw.get("limits") or {}
    ms = field(limits, "time_ms", "time_limit_ms") or field(raw, "time_ms", "time_limit_ms")
    if ms is None:
        seconds = field(limits, "time_seconds", "time_limit_seconds") or field(
            raw, "time_seconds", "time_limit_seconds"
        )
        ms = round(float(seconds) * 1000) if seconds is not None else None
    mb = field(limits, "memory_mb", "memory_limit_mb") or field(raw, "memory_mb", "memory_limit_mb")
    if ms is None:
        match = re.search(r"(?:time limit(?: per test)?|ограничение времени|лимиты соревнования)\D{0,20}"
                          r"([0-9]+(?:[.,][0-9]+)?)\s*(ms|мс|seconds?|секунд[а-я]*|s|с)\b",
                          statement, flags=re.IGNORECASE)
        if match:
            factor = 1 if match[2].lower() in {"ms", "мс"} else 1000
            ms = round(float(match[1].replace(",", ".")) * factor)
    if mb is None:
        memory = re.search(r"(?:memory limit|ограничение памяти|лимиты соревнования)"
                           r"[^\n]*?\b(\d+)\s*(?:Mi?B|Ми?Б)\b", statement, re.I)
        if memory:
            mb = int(memory[1])
    limit = Limits(int(ms or 1500), int(mb or 256))
    samples = _samples(field(raw, "samples", "sample_tests", "examples", "public_tests", "tests"))
    validator = raw.get("validator")
    checker = raw.get("checker")
    validator_code = _program(validator) if validator is not None else None
    checker_code = _program(checker) if checker is not None else None
    domain = IntegerDomain(**raw["domain"]) if raw.get("domain") is not None else None
    comparison = raw.get("comparison") or ("checker" if checker_code else "unknown")
    task = Task(
        identity, statement, "hse-avito", tuple(pair.program for pair in pairs), references,
        samples, limit, domain, comparison, validator_code, checker_code,
        metadata={"local_time_assumed": ms is None, "local_memory_assumed": mb is None},
    )
    return ContestTask(task, pairs)


def atomic_json(path: Path, data) -> None:
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_submission(path: Path, witnesses: dict[str, str]) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        with ZipFile(temporary, "w") as archive:
            for name, data in sorted(witnesses.items()):
                if not name.endswith(".in"):
                    raise ValueError("submission entry must end in .in")
                task, solution = name[:-3].rsplit("-", 1)
                problem_id(task)
                if not SOLUTION_ID.fullmatch(solution):
                    raise ValueError("invalid solution number in submission")
                entry = ZipInfo(name)
                archive.writestr(entry, data.encode(), compress_type=ZIP_DEFLATED, compresslevel=5)
        if temporary.stat().st_size > UPLOAD_LIMIT:
            raise ValueError("submission exceeds 15 MiB")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
