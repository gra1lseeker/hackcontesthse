from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice

from .models import Limits, Program, Seed, Task
from .runner import MAX_INPUT_BYTES, BuildError, Runner


TOOL_LIMITS = Limits(3000, 512)
JUDGE_OUTPUT_LIMIT = 4 * 1024 * 1024


@dataclass(frozen=True)
class Judgement:
    verdict: str
    valid: bool
    expected: str | None = None
    observed: str | None = None
    elapsed_ms: float | None = None
    detail: str | None = None


class OracleAgent:
    def __init__(self, task: Task, runner: Runner, min_references: int):
        self.task = task
        self.runner = runner
        self.min_references = min_references
        self.validation_cache: OrderedDict[str, tuple[bool, str | None]] = OrderedDict()
        self.reference_cache: OrderedDict[tuple[str, str], tuple[str | None, str | None, bool]] = OrderedDict()
        self.reference_ids = {program.id for program in task.references}
        self.seeds: dict[str, list[Seed]] = {}
        for seed in task.seeds:
            if seed.official:
                self.seeds.setdefault(seed.input, []).append(seed)

    def compare(self, data: str, expected: str, observed: str) -> bool | None:
        match self.task.comparison:
            case "tokens":
                return expected.split() == observed.split()
            case "exact":
                return expected == observed
            case "unknown":
                return True if expected == observed else None
            case "checker":
                checker = self.task.checker
                assert checker is not None
                result = self.runner.run(
                    checker, TOOL_LIMITS, args=("/cases/input", "/cases/output", "/cases/answer"),
                    files={"input": data, "output": observed, "answer": expected},
                )
                if result.status == "ok":
                    return True
                if result.status == "error" and result.returncode in (1, 2):
                    return False
        return None

    def validate(self, data: str) -> tuple[bool, str | None]:
        key = self.cache_key(data)
        if key not in self.validation_cache:
            self.validation_cache[key] = self._validate(data)
            if len(self.validation_cache) > 32:
                self.validation_cache.popitem(last=False)
        return self.validation_cache[key]

    @staticmethod
    def cache_key(data: str) -> str:
        return data if len(data) <= 65536 else "sha256\0" + sha256(data.encode()).hexdigest()

    def _validate(self, data: str) -> tuple[bool, str | None]:
        task = self.task
        if len(data.encode()) > MAX_INPUT_BYTES:
            return False, "input exceeds runner limit"
        if task.domain and task.domain.read(data) is None:
            return False, "outside declared input domain"
        if task.validator:
            result = self.runner.run(task.validator, TOOL_LIMITS, data)
            if result.status == "ok":
                return True, None
            return False, "validator rejected input or failed"
        if task.domain or data in self.seeds:
            return True, None
        return False, "no validator for an unseen input"

    def reference_outputs(self, data: str, candidate: Program):
        for program in dict.fromkeys(self.task.references):
            if program == candidate:
                continue
            try:
                result = self.runner.run(program, self.task.limits, data, output_limit=JUDGE_OUTPUT_LIMIT)
            except BuildError:
                continue
            if result.status == "ok":
                yield result.stdout

    def expected_output(
        self, data: str, candidate: Program,
    ) -> tuple[str | None, str | None, bool]:
        identity = candidate.id if candidate.id in self.reference_ids else ""
        key = (self.cache_key(data), identity)
        if key not in self.reference_cache:
            self.reference_cache[key] = self._expected_output(data, candidate)
            if len(self.reference_cache) > 16:
                self.reference_cache.popitem(last=False)
        return self.reference_cache[key]

    def evict(self, data: str) -> None:
        data_key = self.cache_key(data)
        self.validation_cache.pop(data_key, None)
        for key in tuple(self.reference_cache):
            if key[0] == data_key:
                del self.reference_cache[key]

    def _expected_output(
        self, data: str, candidate: Program,
    ) -> tuple[str | None, str | None, bool]:
        official = [seed.output for seed in self.seeds.get(data, ()) if seed.output is not None]
        if official:
            reference = official[0]
            if any(other != reference and self.compare(data, reference, other) is not True
                   for other in official[1:]):
                return None, "official answers disagree", False
            if self.task.checker and self.task.comparison == "checker":
                if self.compare(data, reference, reference) is not True:
                    return None, "checker rejected the official answer", False
            return reference, None, False

        outputs = list(islice(self.reference_outputs(data, candidate), self.min_references))
        if len(outputs) < self.min_references:
            return None, "not enough independent references ran successfully", False
        if any(other != outputs[0] and self.compare(data, outputs[0], other) is not True
               for other in outputs[1:]):
            return None, "references disagree", False
        if self.task.comparison == "checker" and self.compare(data, outputs[0], outputs[0]) is not True:
            return None, "checker rejected the primary reference", False
        return outputs[0], None, True

    def judge(self, data: str, candidate: Program) -> Judgement:
        try:
            valid, reason = self.validate(data)
            if not valid:
                return Judgement("INVALID", False, detail=reason)
            expected, reason, reference_ran = self.expected_output(data, candidate)
            if expected is None:
                return Judgement("UNVERIFIED", True, detail=reason)
            actual = self.runner.run(candidate, self.task.limits, data, output_limit=JUDGE_OUTPUT_LIMIT)
            if actual.status == "ok":
                comparison = self.compare(data, expected, actual.stdout)
                verdict = {True: "PASS", False: "WA", None: "UNVERIFIED"}[comparison]
                detail = "comparison or checker unavailable" if comparison is None else None
            else:
                verdict = {"error": "RE", "timeout": "TLE_LOCAL"}.get(actual.status, "UNVERIFIED")
                detail = actual.stderr.strip()[:300] or actual.status
                if verdict == "TLE_LOCAL" and not reference_ran:
                    if not any(
                        observed == expected or self.compare(data, expected, observed) is True
                        for observed in self.reference_outputs(data, candidate)
                    ):
                        verdict = "UNVERIFIED"
                        detail = "no accepted reference finished within the same time limit"
            return Judgement(verdict, True, expected, actual.stdout, actual.elapsed_ms, detail)
        except BuildError as error:
            return Judgement("UNVERIFIED", False, detail=str(error)[:300])
