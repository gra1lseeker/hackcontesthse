from __future__ import annotations

import hashlib
import itertools
import json
import re
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .agents import CodeAnalyst, ComplexityAgent, Proposal, interleave, shrink
from .hse import ContestTask, Pair, atomic_json, write_submission
from .models import Program, Task
from .oracle import TOOL_LIMITS, Judgement, OracleAgent
from .qwen import Plan, Qwen, QwenError
from .runner import MAX_INPUT_BYTES, BudgetExpired, BuildError, Runner


FAILURES = {"WA", "RE", "TLE_LOCAL"}


@dataclass(frozen=True)
class ContestBudget:
    tests: int = 72
    seconds: float = 120
    rounds: int = 2
    max_tokens: int = 4096
    qwen_timeout: float = 40
    generator_runs: int = 12
    shrink_steps: int = 8
    seed: int = 0
    profile: str = "balanced"
    min_references: int = 1


def excerpt(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n[... omitted ...]\n" + text[-half:]


class ContestSearch:
    def __init__(self, problem: ContestTask, runner: Runner, budget: ContestBudget,
                 model: Qwen | None, solved: set[str], save: Callable[[str, dict], None],
                 *, trusted_only: bool):
        self.problem = problem
        self.runner = runner
        self.budget = budget
        self.model = model
        self.save = save
        self.trusted_only = trusted_only
        self.task = problem.task
        self.remaining = {pair.id: pair for pair in problem.pairs if pair.id not in solved}
        self.oracle = OracleAgent(self.task, runner, budget.min_references)
        self.visited: set[str] = set()
        self.feedback: deque[dict] = deque(maxlen=12)
        self.counts: Counter = Counter()
        self.rounds_log = []
        self.first: dict[str, float] = {}
        self.round_by_pair: Counter = Counter()
        self.failures: Counter = Counter()
        self.qwen_errors: list[str] = []
        self.qwen_calls = self.tokens = self.checked_inputs = 0
        self.started = time.monotonic()
        self.validator_source = ("provided" if self.task.validator
                                 else "domain" if self.task.domain else "official_samples")
        self.comparison_source = "provided" if self.task.comparison != "unknown" else "unknown"

    def run(self) -> dict:
        self.runner.deadline = self.started + self.budget.seconds
        stop = "strategies exhausted"
        try:
            for pair in tuple(self.remaining.values()):
                try:
                    self.runner.prepare(pair.program)
                except BuildError as error:
                    self.failures[f"{pair.id}:CE"] += 1
                    self.feedback.append({"solution": pair.id, "reason": "compile error",
                                          "detail": excerpt(str(error), 400)})
                    del self.remaining[pair.id]
            self.check(Proposal(seed.input, "official_sample", "sample") for seed in self.task.seeds)
            if self.remaining and self.model and self.budget.rounds and self.checked_inputs < self.budget.tests:
                self.qwen_round(0)
            if self.remaining:
                first_heuristic_batch = max(8, self.budget.tests // 3)
                self.check(self.heuristics(), limit=first_heuristic_batch)
            if self.model:
                for index in range(1, self.budget.rounds):
                    if not self.remaining or self.checked_inputs >= self.budget.tests:
                        break
                    self.qwen_round(index)
            if self.remaining:
                self.check(self.heuristics(offset=1))
        except BudgetExpired:
            stop = "time budget exhausted"
        if not self.remaining:
            stop = "no runnable unsolved pairs"
        elif self.checked_inputs >= self.budget.tests:
            stop = "test budget exhausted"
        return {
            "problem_id": self.task.id, "stop": stop, "tested_inputs": self.checked_inputs,
            "solver_checks": sum(self.counts.values()), "verdicts_by_strategy": dict(self.counts),
            "confirmed_by_strategy": dict(self.round_by_pair), "compile_errors": dict(self.failures),
            "qwen_calls": self.qwen_calls, "qwen_tokens": self.tokens,
            "qwen_errors": self.qwen_errors, "rounds": self.rounds_log, "last_feedback": list(self.feedback),
            "first_counterexample_ms": self.first,
            "remaining": list(self.remaining), "elapsed_ms": round((time.monotonic() - self.started) * 1000),
        }

    def check(self, proposals: Iterable[Proposal], limit: int | None = None) -> None:
        tested_here = 0
        for proposal in proposals:
            if not self.remaining or self.checked_inputs >= self.budget.tests:
                return
            if limit is not None and tested_here >= limit:
                return
            if time.monotonic() >= self.runner.deadline:
                raise BudgetExpired
            input_key = hashlib.sha256(proposal.input.encode()).hexdigest()
            if input_key in self.visited:
                continue
            self.checked_inputs += 1
            tested_here += 1
            self.visited.add(input_key)
            self.score(proposal, tested_here)

    def score(self, proposal: Proposal, index: int) -> None:
        data = proposal.input
        if not self.oracle.validate(data)[0]:
            self.counts[f"{proposal.strategy}:INVALID"] += 1
            if index <= 3:
                self.report_feedback(proposal, "INVALID", detail="validator rejected input")
            return
        for pair in tuple(self.remaining.values()):
            result = self.oracle.judge(data, pair.program)
            self.counts[f"{proposal.strategy}:{result.verdict}"] += 1
            if result.verdict not in FAILURES:
                if result.verdict == "UNVERIFIED" or index <= 2:
                    self.report_feedback(proposal, result.verdict, pair.id, result.detail, result.elapsed_ms)
                continue
            if result.verdict == "TLE_LOCAL" and self.task.metadata.get("local_time_assumed"):
                self.report_feedback(proposal, "TLE_UNCONFIRMED", pair.id, "official time limit missing",
                                     result.elapsed_ms)
                continue
            self.oracle.evict(data)
            confirmed = self.oracle.judge(data, pair.program)
            if confirmed.verdict != result.verdict:
                self.report_feedback(proposal, "UNSTABLE", pair.id, confirmed.verdict, confirmed.elapsed_ms)
                continue
            filename = f"{self.task.id}-{pair.id}.in"
            witness = self.witness(proposal, confirmed, pair)
            if self.trusted_only and witness["provisional"]:
                self.report_feedback(proposal, "PROVISIONAL_" + confirmed.verdict, pair.id)
                continue
            self.save(filename, witness)
            self.first[pair.id] = round((time.monotonic() - self.started) * 1000)
            self.round_by_pair[proposal.strategy] += 1
            del self.remaining[pair.id]
            self.report_feedback(proposal, confirmed.verdict, pair.id, confirmed.detail, confirmed.elapsed_ms)
            smaller = self.minimize(proposal, pair, confirmed.verdict)
            if smaller is not None:
                self.save(filename, smaller)

    def witness(self, proposal: Proposal, result: Judgement, pair: Pair) -> dict:
        official = any(seed.official and seed.input == proposal.input for seed in self.task.seeds)
        validation = self.validator_source if not official else "official_sample"
        comparison = self.comparison_source if result.verdict == "WA" else None
        provisional = validation == "qwen" or comparison == "qwen"
        return {
            "input": proposal.input, "verdict": result.verdict, "solution_id": pair.id,
            "problem_id": self.task.id, "fingerprint": self.problem.fingerprint,
            "explicit_id": pair.explicit_id, "strategy": proposal.strategy,
            "validation": validation, "comparison": comparison, "provisional": provisional,
            "expected_excerpt": excerpt(result.expected or "", 300),
            "observed_excerpt": excerpt(result.observed or "", 300), "elapsed_ms": result.elapsed_ms,
            "reproduced": True, "input_sha256": hashlib.sha256(proposal.input.encode()).hexdigest(),
        }

    def minimize(self, proposal: Proposal, pair: Pair, verdict: str) -> dict | None:
        from .learning import reviewed
        fmt = reviewed(self.task)
        if (self.task.domain is None and fmt is None) or verdict == "TLE_LOCAL":
            return None
        used = {proposal.input}
        best = None
        attempted = 0
        while attempted < self.budget.shrink_steps:
            updated = False
            variants = (v.decode() for v in fmt.reductions(proposal.input.encode())) if fmt else shrink(self.task.domain, proposal.input)
            for smaller in variants:
                if attempted >= self.budget.shrink_steps:
                    break
                if smaller in used:
                    continue
                used.add(smaller)
                attempted += 1
                if self.oracle.judge(smaller, pair.program).verdict != verdict:
                    continue
                self.oracle.evict(smaller)
                second = self.oracle.judge(smaller, pair.program)
                if second.verdict == verdict:
                    proposal = replace(proposal, input=smaller)
                    best = self.witness(proposal, second, pair)
                    updated = True
                    break
            if not updated:
                break
        return best

    def report_feedback(self, proposal: Proposal, verdict: str, pair: str | None = None,
                        detail: str | None = None, elapsed_ms: float | None = None) -> None:
        self.feedback.append({
            "strategy": proposal.strategy, "verdict": verdict, "solution": pair,
            "input": excerpt(proposal.input, 256), "detail": detail, "elapsed_ms": elapsed_ms,
        })

    def use_plan(self, plan: Plan) -> None:
        task = self.task
        if not task.validator and not task.domain and plan.validator is not None:
            try:
                proposed = Program("python3", plan.validator)
                if self.validator_works(proposed, plan):
                    self.validator_source = "qwen"
                    task = replace(task, validator=proposed)
                else:
                    self.qwen_errors.append("validator failed sanity checks")
                    self.feedback.append({"strategy": "qwen_validator", "verdict": "REJECTED",
                                          "detail": "failed valid or malformed control inputs"})
            except (ValueError, BuildError, UnicodeError) as error:
                self.qwen_errors.append(f"validator rejected: {type(error).__name__}")
        if task.comparison == "unknown" and plan.token_comparison_safe:
            if self.token_comparison_works():
                self.comparison_source = "qwen"
                task = replace(task, comparison="tokens")
            else:
                self.qwen_errors.append("token comparison disagrees with official samples")
        elif task.comparison == "unknown" and not plan.token_comparison_safe and plan.checker is not None:
            try:
                chk = Program("python3", plan.checker)
                if self.checker_works(chk):
                    self.comparison_source = "qwen"
                    task = replace(task, comparison="checker", checker=chk)
                else:
                    self.qwen_errors.append("checker failed sanity checks")
            except (ValueError, BuildError, UnicodeError) as error:
                self.qwen_errors.append(f"checker rejected: {type(error).__name__}")
        if task is not self.task:
            self.task = task
            self.oracle = OracleAgent(task, self.runner, self.budget.min_references)
            self.visited.clear()

    def validator_works(self, program: Program, plan: Plan) -> bool:
        official = [seed.input for seed in self.task.seeds if seed.official][:8]
        if official:
            if any(self.runner.run(program, TOOL_LIMITS, data).status != "ok" for data in official):
                return False
        elif not self.task.references:
            return False
        else:
            possible = itertools.islice(plan.tests, 6)
            reference = self.task.references[0]
            if not any(self.runner.run(program, TOOL_LIMITS, data).status == "ok"
                       and self.runner.run(reference, self.task.limits, data).status == "ok"
                       for data in possible):
                return False
        invalid = tuple(dict.fromkeys((*plan.invalid_inputs, "\x00\n")))
        return all(self.runner.run(program, TOOL_LIMITS, data).status == "error" for data in invalid)

    def token_comparison_works(self) -> bool:
        if not self.task.references:
            return False
        reference = self.task.references[0]
        try:
            for seed in self.task.seeds[:8]:
                if seed.output is None:
                    continue
                result = self.runner.run(reference, self.task.limits, seed.input)
                if result.status != "ok" or result.stdout.split() != seed.output.split():
                    return False
        except BuildError:
            return False
        return True

    def checker_works(self, checker: Program) -> bool:
        self.runner.prepare(checker)
        checked = 0
        for seed in self.task.seeds[:8]:
            if seed.output is None:
                continue
            good = self.runner.run(
                checker, TOOL_LIMITS, args=("/cases/input", "/cases/output", "/cases/answer"),
                files={"input": seed.input, "output": seed.output, "answer": seed.output},
            )
            if good.status != "ok":
                return False
            bad = self.runner.run(
                checker, TOOL_LIMITS, args=("/cases/input", "/cases/output", "/cases/answer"),
                files={"input": seed.input, "output": "___INVALID_GARBAGE___\n", "answer": seed.output},
            )
            if bad.status == "ok":
                return False
            checked += 1
        return checked > 0

    def qwen_round(self, index: int) -> None:
        remaining_seconds = self.runner.deadline - time.monotonic()
        if remaining_seconds < 1:
            raise BudgetExpired
        context = {
            "round": index + 1, "statement": excerpt(self.task.statement, 28000),
            "author_source": excerpt(self.task.references[0].code, 18000) if self.task.references else "",
            "group": self.task.metadata.get("group_key"),
            "candidates": [{"solution": pair.id, "language": pair.program.language,
                            "static_hints": [h.reason for h in CodeAnalyst().analyze(pair.program)],
                            "complexity": ComplexityAgent().analyze(pair.program, self.task),
                            "code": excerpt(pair.program.code, 15000)}
                           for pair in self.remaining.values()],
            "limits": {"time_ms": self.task.limits.time_ms, "memory_mb": self.task.limits.memory_mb},
            "samples": [{"input": excerpt(seed.input, 2000),
                         "output": excerpt(seed.output or "", 1000)} for seed in self.task.seeds[:5]],
            "validator_needed": self.task.validator is None and self.task.domain is None,
            "comparison": self.task.comparison,
            "feedback": list(self.feedback),
        }
        self.qwen_calls += 1
        try:
            plan = self.model.plan(context, min(self.budget.qwen_timeout, remaining_seconds), self.budget.max_tokens)
        except QwenError as error:
            self.qwen_errors.append(str(error))
            return
        self.tokens += plan.tokens
        self.rounds_log.append({"round":index+1,"tokens":plan.tokens,"unresolved_before":list(self.remaining),
                                "proposed_literals":len(plan.tests),"strategy":plan.strategy})
        previous_task = self.task
        self.use_plan(plan)
        if self.task is not previous_task:
            self.check(Proposal(seed.input, "official_sample", "sample") for seed in self.task.seeds)
        label = f"qwen_round_{index + 1}"
        if plan.strategy:
            self.feedback.append({"strategy": label, "hypothesis": plan.strategy})
        literals = (Proposal(data, label, "literal") for data in plan.tests)
        generated = self.generate(plan.generator, index, label)
        quota = max(4, self.budget.tests // max(2, self.budget.rounds + 1))
        self.check(interleave((literals, generated)), limit=quota)

    def generate(self, code: str | None, index: int, label: str) -> Iterator[Proposal]:
        if code is None or not self.remaining:
            return
        try:
            program = Program("python3", code)
            for offset in range(self.budget.generator_runs):
                if not self.remaining or self.checked_inputs >= self.budget.tests:
                    break
                seed = str(self.budget.seed + index * self.budget.generator_runs + offset)
                execution = self.runner.run(
                    program, TOOL_LIMITS, args=(seed,), output_limit=MAX_INPUT_BYTES,
                )
                if execution.status == "ok":
                    yield Proposal(execution.stdout, f"{label}_generator", "generator")
                else:
                    self.qwen_errors.append(f"{label} generator {execution.status}")
        except (BuildError, UnicodeError, ValueError) as error:
            self.qwen_errors.append(f"{label} generator rejected: {type(error).__name__}")

    def heuristics(self, offset: int = 0) -> Iterator[Proposal]:
        from .learning import proposals
        streams = [proposals(self.task, self.budget.profile, self.budget.seed + offset)]
        if self.task.generator:
            args = self.task.generator_args or ((),)
            def supplied():
                for argv in args[:self.budget.generator_runs]:
                    try:
                        run = self.runner.run(self.task.generator, TOOL_LIMITS, args=argv)
                    except BuildError:
                        return
                    if run.status == "ok":
                        yield Proposal(run.stdout, "dataset_generator", "generator")
            streams.append(supplied())
        if self.task.validator:
            streams.append(self.mutate_samples())
        yield from interleave(streams)

    def mutate_samples(self) -> Iterator[Proposal]:
        for seed in self.task.seeds[:6]:
            if len(seed.input) > 20000:
                continue
            for match in itertools.islice(re.finditer(r"(?<!\S)[+-]?[0-9]{1,18}(?!\S)", seed.input), 16):
                old = int(match[0])
                for value in dict.fromkeys((0, 1, -1, old - 1, old + 1, -old)):
                    if old != value:
                        yield Proposal(seed.input[:match.start()] + str(value) + seed.input[match.end():],
                                       "sample_mutation", "boundary")


class Campaign:
    def __init__(self, out: Path):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.path = out / "witnesses.json"
        self.witnesses: dict[str, dict] = {}
        if self.path.exists():
            self.witnesses = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(self.witnesses, dict):
                raise ValueError("invalid witnesses checkpoint")

    def save(self, filename: str, witness: dict) -> None:
        self.witnesses[filename] = witness
        atomic_json(self.path, self.witnesses)

    def run(self, problems: list[ContestTask], budget: ContestBudget, model: Qwen | None, *,
            testlib: Path | None, trusted_only: bool) -> tuple[Path, dict]:
        fingerprints = {problem.task.id: problem.fingerprint for problem in problems}
        reports = []
        archive = self.out / "submission.zip"
        for problem in problems:
            solved = {row["solution_id"] for row in self.witnesses.values()
                      if row["fingerprint"] == problem.fingerprint
                      and (not trusted_only or not row["provisional"])}
            with TemporaryDirectory(prefix="antitest-hse-") as scratch:
                runner = Runner(Path(scratch), testlib)
                reports.append(ContestSearch(problem, runner, budget, model, solved, self.save,
                                             trusted_only=trusted_only).run())
            self.export(archive, fingerprints, trusted_only)
            atomic_json(self.out / "report.json", self.summary(reports, fingerprints, trusted_only))
        return archive, self.summary(reports, fingerprints, trusted_only)

    def current(self, fingerprints: dict, trusted_only: bool) -> Iterator[tuple[str, dict]]:
        for name, row in self.witnesses.items():
            if fingerprints.get(row["problem_id"]) == row["fingerprint"] and (
                not trusted_only or not row["provisional"]
            ):
                yield name, row

    def export(self, archive: Path, fingerprints: dict, trusted_only: bool) -> None:
        write_submission(archive, {name: row["input"]
                                   for name, row in self.current(fingerprints, trusted_only)})

    def summary(self, reports: list[dict], fingerprints: dict, trusted_only: bool) -> dict:
        witnesses = {name: {key: value for key, value in row.items() if key != "input"}
                     for name, row in self.current(fingerprints, trusted_only)}
        return {
            "archive_entries": len(witnesses), "problem_count": len(fingerprints),
            "provisional_entries": sum(row["provisional"] for row in witnesses.values()),
            "inferred_ids": [name for name, row in witnesses.items() if not row["explicit_id"]],
            "verdicts": dict(Counter(row["verdict"] for row in witnesses.values())),
            "qwen_calls": sum(row["qwen_calls"] for row in reports),
            "qwen_tokens": sum(row["qwen_tokens"] for row in reports),
            "entries": witnesses, "problems": reports,
        }
