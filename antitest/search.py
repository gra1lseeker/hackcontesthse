from __future__ import annotations

import itertools
import time
from collections import Counter, deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .agents import (
    CodeAnalyst, ComplexityAgent, GeneratorAgent, ProblemAnalyst, Proposal, interleave, shrink,
)
from .blackboard import Blackboard
from .models import Program, Task
from .oracle import TOOL_LIMITS, Judgement, OracleAgent
from .runner import BudgetExpired, BuildError, Runner


FAILURES = frozenset({"WA", "RE", "TLE_LOCAL"})


@dataclass(frozen=True)
class Budget:
    max_tests: int = 64
    seconds: float = 20
    shrink_steps: int = 24
    min_references: int = 2
    seed: int = 0


class Orchestrator:
    def __init__(self, task: Task, candidate: Program, budget: Budget, board: Blackboard):
        self.task = task
        self.candidate = candidate
        self.budget = budget
        self.board = board
        self.counts = Counter()
        self.notes = Counter()
        self.seen: set[str] = set()
        self.first_failure_ms = None
        self.initial_input = None
        self.best: tuple[Proposal, Judgement] | None = None
        self.shrink_attempts = 0

    def search(self, runner: Runner, single_input: str | None = None) -> dict:
        runner.deadline = self.board.started + self.budget.seconds
        oracle = OracleAgent(self.task, runner, self.budget.min_references)
        self.board.post("orchestrator", "start", task=self.task.id,
                        candidate=self.candidate.id, budget=asdict(self.budget))
        try:
            runner.prepare(self.candidate)
        except BuildError as error:
            return self.result("CE", str(error)[:1500])
        except BudgetExpired:
            return self.result("NO_RESULT", "time budget expired while preparing candidate")

        with ThreadPoolExecutor(max_workers=3) as pool:
            problem = pool.submit(ProblemAnalyst().analyze, self.task)
            code = pool.submit(CodeAnalyst().analyze, self.candidate)
            complexity = ComplexityAgent()
            complexity_plan = pool.submit(complexity.analyze, self.candidate, self.task)
            self.board.post("problem_analyst", "plan", **problem.result())
            hints = code.result()
            self.board.post("code_analyst", "hypotheses", items=[asdict(hint) for hint in hints])
            plan = complexity_plan.result()
            self.board.post("complexity_agent", "plan", **plan)

        if single_input is not None:
            proposals = iter((Proposal(single_input, "manual", "replay"),))
        else:
            proposals = self.proposals(runner, {hint.id for hint in hints}, plan["priority"])
        budget_reason = "strategies exhausted"
        pending = deque()
        try:
            while True:
                if len(self.seen) >= self.budget.max_tests:
                    budget_reason = "test budget exhausted"
                    break
                if time.monotonic() >= runner.deadline:
                    raise BudgetExpired
                proposal = pending.popleft() if pending else next(proposals, None)
                if proposal is None:
                    break
                if proposal.input in self.seen:
                    continue
                self.seen.add(proposal.input)
                judgement = oracle.judge(proposal.input, self.candidate)
                self.record(proposal, judgement, "search")
                if (
                    single_input is None and self.task.domain and judgement.verdict == "PASS"
                    and judgement.elapsed_ms is not None
                    and judgement.elapsed_ms >= self.task.limits.time_ms * 0.65
                ):
                    larger = complexity.extend(self.task.domain, proposal.input)
                    if larger is not None and larger.input not in self.seen:
                        pending.append(larger)
                        self.board.post("complexity_agent", "feedback",
                                        elapsed_ms=judgement.elapsed_ms, strategy=proposal.strategy)
                if judgement.verdict in FAILURES:
                    oracle.evict(proposal.input)
                    confirmed = oracle.judge(proposal.input, self.candidate)
                    self.record(proposal, confirmed, "confirmation")
                    if confirmed.verdict == judgement.verdict:
                        self.first_failure_ms = self.elapsed()
                        self.initial_input = proposal.input
                        self.best = (proposal, confirmed)
                        if single_input is None:
                            self.minimize(oracle)
                        break
        except BudgetExpired:
            budget_reason = "time budget exhausted"
        if self.best:
            return self.result(self.best[1].verdict)
        return self.result("NO_RESULT", budget_reason)

    def proposals(self, runner: Runner, hints: set[str], stress_first: bool) -> Iterator[Proposal]:
        generator = GeneratorAgent()
        seeds = generator.seeds(self.task)
        yield from itertools.islice(seeds, min(5, max(1, self.budget.max_tests // 4)))
        streams = [seeds, self.external(runner)]
        domain = self.task.domain
        if domain is not None:
            boundary = [generator.edges(domain), generator.exhaustive(domain)]
            ordered = [generator.mutations(self.task), *boundary] if "order" in hints else boundary + [
                generator.mutations(self.task)
            ]
            stress = ComplexityAgent().proposals(domain)
            structured = [*ordered, generator.random_cases(domain, self.budget.seed)]
            streams = ([stress, *structured] if stress_first else [*structured, stress]) + streams
        yield from interleave(streams)

    def external(self, runner: Runner) -> Iterator[Proposal]:
        if self.task.generator is None:
            return
        for args in self.task.generator_args or ((),):
            try:
                execution = runner.run(self.task.generator, TOOL_LIMITS, args=args)
            except BuildError as error:
                self.notes["dataset generator could not compile"] += 1
                self.board.post("generator_agent", "build_error", detail=str(error)[:500])
                return
            if execution.status == "ok":
                yield Proposal(execution.stdout, "dataset_generator", "dataset_generator")
            else:
                self.notes[f"dataset generator {execution.status}"] += 1

    def minimize(self, oracle: OracleAgent) -> None:
        domain = self.task.domain
        if not domain or not self.best:
            return
        tried = {self.best[0].input}
        while self.shrink_attempts < self.budget.shrink_steps:
            previous, verdict = self.best
            improved = False
            for data in shrink(domain, previous.input):
                if self.shrink_attempts >= self.budget.shrink_steps:
                    return
                if time.monotonic() >= oracle.runner.deadline:
                    raise BudgetExpired
                if data in tried:
                    continue
                tried.add(data)
                self.shrink_attempts += 1
                proposal = Proposal(data, "minimize", previous.hypothesis)
                judgement = oracle.judge(data, self.candidate)
                self.record(proposal, judgement, "minimize")
                if judgement.verdict != verdict.verdict:
                    continue
                oracle.evict(data)
                confirmation = oracle.judge(data, self.candidate)
                self.record(proposal, confirmation, "confirmation")
                if confirmation.verdict == verdict.verdict:
                    self.best = (proposal, confirmation)
                    improved = True
                    break
            if not improved:
                break

    def record(self, proposal: Proposal, judgement: Judgement, phase: str) -> None:
        if phase == "search":
            self.counts["judged"] += 1
            self.counts["valid"] += int(judgement.valid)
            self.counts[judgement.verdict] += 1
            if judgement.detail:
                self.notes[judgement.detail] += 1
        self.board.post("oracle_agent", phase, strategy=proposal.strategy,
                        hypothesis=proposal.hypothesis, verdict=judgement.verdict,
                        valid=judgement.valid, bytes=len(proposal.input.encode()),
                        elapsed_ms=judgement.elapsed_ms, detail=judgement.detail)

    def elapsed(self) -> int:
        return round((time.monotonic() - self.board.started) * 1000)

    def result(self, status: str, reason: str | None = None) -> dict:
        witness = None
        if self.best:
            proposal, judgement = self.best
            witness = {**asdict(judgement), "input": proposal.input,
                       "original_input": self.initial_input, "strategy": proposal.strategy,
                       "hypothesis": proposal.hypothesis, "reproduced": True}
        result = {
            "run_id": self.board.run_id, "task_id": self.task.id,
            "candidate_id": self.candidate.id, "status": status, "reason": reason,
            "counterexample": witness, "time_to_counterexample_ms": self.first_failure_ms,
            "elapsed_ms": self.elapsed(), "shrink_attempts": self.shrink_attempts,
            "tested": self.counts["judged"], "valid": self.counts["valid"],
            "verdict_counts": {key: value for key, value in self.counts.items()
                               if key not in ("judged", "valid")},
            "notes": dict(self.notes.most_common(8)), "limits": asdict(self.task.limits),
        }
        self.board.post("orchestrator", "finish", status=status, reason=reason,
                        tested=result["tested"], shrink_attempts=self.shrink_attempts)
        return result


def run_search(
    task: Task, candidate: Program, budget: Budget, *, db: Path | None = None,
    testlib: Path | None = None, single_input: str | None = None,
) -> dict:
    with TemporaryDirectory(prefix="antitest-") as temporary, Blackboard(db) as board:
        runner = Runner(Path(temporary), testlib)
        return Orchestrator(task, candidate, budget, board).search(runner, single_input)
