from __future__ import annotations

import csv
import json
import math
import re
import shlex
from collections.abc import Iterable, Iterator
from pathlib import Path

from .models import IntegerDomain, Limits, Program, Seed, Task


def rows(path: Path) -> Iterator[dict]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        try:
            from pyarrow.parquet import ParquetFile
        except ImportError as error:
            raise ValueError("Parquet requires pyarrow; JSONL and CSV work without it") from error
        for batch in ParquetFile(path).iter_batches(batch_size=16):
            yield from batch.to_pylist()
        return
    with path.open(encoding="utf-8-sig", newline="") as file:
        if suffix == ".csv":
            csv.field_size_limit(64 * 1024 * 1024)
            yield from csv.DictReader(file)
        elif suffix == ".json":
            records = json.load(file)
            yield from records if isinstance(records, list) else [records]
        elif suffix in (".jsonl", ".ndjson"):
            for line_number, line in enumerate(file, start=1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"{path}:{line_number}: {error.msg}") from error
        else:
            raise ValueError(f"unsupported dataset extension: {suffix}")


def decoded(value, default):
    if value is None or value == "":
        return default
    return json.loads(value) if isinstance(value, str) else value


def language(value, *, deepmind: bool = False) -> str | None:
    if deepmind:
        value = {"1": "python2", "2": "cpp17", "3": "python3"}.get(str(value), value)
    name = str(value).lower().strip()
    if "python2" in name.replace(" ", "") or "pypy2" in name.replace(" ", ""):
        return None
    if any(alias in name for alias in ("python 2","pypy 2")):
        return None
    if name in ("python3", "python 3", "py3", "python") or (
        ("python" in name or "pypy" in name) and re.search(r"(?:python|pypy)\s*3(?:\D|$)", name)
    ):
        return "python3"
    if any(cpp in name for cpp in ("c++", "cpp", "g++")):
        return "cpp17"
    return None


def programs(
    data, cap: int, *, deepmind: bool = False, default_language: str | None = None
) -> tuple[Program, ...]:
    data = decoded(data, [])
    if isinstance(data, dict):
        codes = data.get("solution", data.get("code", []))
        langs = data.get("language", [])
        if len(codes) != len(langs):
            raise ValueError("solution and language columns have different sizes")
        data = ({"language": lang, "code": code} for lang, code in zip(langs, codes))
    result = {}
    for item in data:
        if isinstance(item, str):
            code, lang = item, default_language
        else:
            code = item.get("code", item.get("solution"))
            lang = language(item.get("language", item.get("lang")), deepmind=deepmind)
            if not lang and not item.get("language") and not item.get("lang"):
                lang = default_language
                if not lang and isinstance(code, str) and "#include" in code:
                    lang = "cpp17"
        if lang and isinstance(code, str) and code.strip():
            entry = Program(lang, code)
            result.setdefault(entry.id, entry)
            if len(result) >= cap:
                break
    return tuple(result.values())


def test_pairs(inputs, outputs, origin: str, official: bool) -> Iterable[Seed]:
    if len(inputs) != len(outputs):
        raise ValueError(f"{origin}: input/output counts differ")
    for stdin, stdout in zip(inputs, outputs):
        if isinstance(stdin, str) and isinstance(stdout, str):
            yield Seed(stdin, stdout, origin, official)


def codecontests(row: dict, cap: int) -> Task:
    if row.get("input_file") or row.get("output_file"):
        raise ValueError("file I/O task; runner supports stdin/stdout")
    name = str(row["name"])
    contest, index = row.get("cf_contest_id"), row.get("cf_index")
    key = f"{contest}{index}" if contest and index else f"{row.get('source', 'unknown')}/{name}"
    time = row.get("time_limit") or {}
    if hasattr(time, "total_seconds"):
        ms = math.ceil(time.total_seconds() * 1000)
    elif isinstance(time, str) and time.endswith("s"):
        ms = math.ceil(float(time[:-1]) * 1000)
    else:
        ms = math.ceil((time.get("seconds") or 0) * 1000 + (time.get("nanos") or 0) / 1_000_000)
    mb = math.ceil((row.get("memory_limit_bytes") or 0) / (1024 * 1024))
    seeds = []
    for group in ("public_tests", "private_tests", "generated_tests"):
        values = row.get(group) or {}
        if isinstance(values, list):
            values = {"input":[v.get("input") for v in values], "output":[v.get("output") for v in values]}
        seeds.extend(test_pairs(values.get("input", []), values.get("output", []),
                                group, group != "generated_tests"))
    return Task(
        f"codecontests/{key}", row["description"], "CodeContests",
        candidates=programs(row.get("incorrect_solutions"), cap, deepmind=True),
        references=programs(row.get("solutions"), cap, deepmind=True),
        seeds=tuple(seeds), limits=Limits(ms or 1500, mb or 256),
        metadata={"title": name, "platform": row.get("source"), "tags": row.get("cf_tags", [])},
    )


def generator_arguments(commands: str) -> tuple[tuple[str, ...], ...]:
    accepted = []
    for line in commands.splitlines():
        try:
            words = shlex.split(line, comments=True)
        except ValueError:
            continue
        if not words or words[0] not in ("./gen", "gen", "./generator", "generator"):
            continue
        if words[-2:] == [">", "$"]:
            words = words[:-2]
        if any(word in {"|", "||", "&", "&&", ";", ">", "<", ">>"} for word in words[1:]):
            continue
        accepted.append(tuple(words[1:]))
    return tuple(dict.fromkeys(accepted))


def codecontests_plus(row: dict, cap: int) -> Task:
    def utility(key: str) -> Program | None:
        code = row.get(key)
        if isinstance(code, str) and ("#include" in code or "int main(" in code):
            return Program("cpp17", code)
        return None

    checker = utility("checker")
    return Task(
        f"codecontests-plus/{row['source']}/{row['id']}", row["description"], "CodeContests+",
        candidates=programs(row.get("incorrect_submissions"), cap),
        references=programs(row.get("correct_submissions"), cap),
        limits=Limits(int(row.get("time_limit") or 1500), int(row.get("memory_limit") or 256)),
        comparison="checker" if checker else "unknown",
        validator=utility("validator"), checker=checker, generator=utility("generator"),
        generator_args=generator_arguments(row.get("generator_cmd") or ""),
        metadata={"title": row.get("title"), "platform": row["source"],
                  "checker_name": row.get("checker") if checker is None else None},
    )


def apps(row: dict, cap: int) -> Task:
    io = decoded(row.get("input_output"), {})
    identity = row.get("problem_id", row.get("id"))
    if identity is None:
        raise ValueError("APPS row missing problem ID")
    if io.get("fn_name"):
        raise ValueError("APPS call-based entry; runner supports stdin/stdout")
    return Task(
        f"apps/{identity}", row["question"], "APPS",
        candidates=programs(row.get("incorrect_solutions"), cap, default_language="python3"),
        references=programs(row.get("solutions"), cap, default_language="python3"),
        seeds=tuple(test_pairs(io.get("inputs", []), io.get("outputs", []), "apps", True)),
        metadata={"url": row.get("url"), "difficulty": row.get("difficulty")},
    )


def mapped(row: dict, mapping: dict, source: str) -> Task:
    def get(key: str, default=None):
        value = row.get(mapping.get(key, ""))
        return default if value is None or value == "" else value

    def program(role: str) -> tuple[Program, ...]:
        code = get(f"{role}_code")
        if not code:
            return ()
        requested = get(f"{role}_language", mapping.get("language"))
        lang = language(requested)
        if lang is None:
            raise ValueError(f"{role}_language unsupported or missing: {requested}")
        return (Program(lang, code),)

    seeds = ()
    stdin = row.get(mapping.get("test_input", ""))
    if stdin is not None:
        stdout = row.get(mapping.get("test_output", ""))
        seeds = (Seed(str(stdin), str(stdout) if stdout is not None else None,
                      source, mapping.get("official_tests", False) is True),)
    key, statement = get("id"), get("statement")
    if key is None or statement is None:
        raise ValueError("mapped data requires id and statement columns")
    return Task(
        f"{source}/{key}", statement, source, candidates=program("candidate"),
        references=program("reference"), seeds=seeds,
        comparison=mapping.get("comparison", "unknown"),
        limits=Limits(int(get("time_ms", 1500)), int(get("memory_mb", 256))),
        domain=IntegerDomain(**mapping["domain"]) if "domain" in mapping else None,
        metadata={"upstream_id": str(key)},
    )


def merge(first: Task, second: Task) -> Task:
    from dataclasses import replace

    if first.as_dict() | {"candidates": (), "references": (), "seeds": ()} != (
        second.as_dict() | {"candidates": (), "references": (), "seeds": ()}
    ):
        raise ValueError(f"conflicting definitions for {first.id}")
    return replace(
        first, candidates=tuple(dict.fromkeys((*first.candidates, *second.candidates))),
        references=tuple(dict.fromkeys((*first.references, *second.references))),
        seeds=tuple(dict.fromkeys((*first.seeds, *second.seeds))),
    )


ADAPTERS = {"codecontests": codecontests, "codecontests-plus": codecontests_plus, "apps": apps}


def load(path: Path) -> Iterator[Task]:
    for row in rows(path):
        yield Task.from_dict(row)
