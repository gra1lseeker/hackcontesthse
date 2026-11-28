from __future__ import annotations

import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..agents import shrink
from ..models import Program, Task
from ..oracle import OracleAgent
from ..runner import BudgetExpired, Runner
from ..search import FAILURES
from .client import QwenAPI, parse_json_object
from .prompts import (
    DEFAULT_TEACHER_PROMPT,
    PROMPT_OPTIMIZER_SYSTEM,
    generation_request,
    optimizer_request,
)
from .store import ResearchStore


class ResearchEngine:
    """Qwen teacher + existing Antitest oracle/sandbox + persistent experience store."""

    def __init__(
        self,
        client: QwenAPI,
        store: ResearchStore,
        *,
        testlib: Path | None = None,
        min_references: int = 2,
    ):
        self.client = client
        self.store = store
        self.testlib = testlib
        self.min_references = min_references

    def current_prompt(self) -> str:
        current = self.store.best_prompt()
        if current is not None:
            return current[1]
        self.store.register_prompt(DEFAULT_TEACHER_PROMPT, name="baseline")
        self.store.evaluate_prompt(
            self.store.prompt_hash(DEFAULT_TEACHER_PROMPT), 0.0,
            {"source": "default"}, accepted=True,
        )
        return DEFAULT_TEACHER_PROMPT

    def _minimize(
        self, task: Task, candidate: Program, oracle: OracleAgent,
        initial: str, verdict: str, max_steps: int,
    ) -> str:
        if task.domain is None or max_steps <= 0:
            return initial
        current = initial
        tried = {initial}
        steps = 0
        while steps < max_steps:
            improved = False
            for value in shrink(task.domain, current):
                if value in tried:
                    continue
                tried.add(value)
                steps += 1
                try:
                    result = oracle.judge(value, candidate)
                    if not result.valid or result.verdict != verdict:
                        if steps >= max_steps:
                            break
                        continue
                    confirmation = oracle.judge(value, candidate)
                    if confirmation.valid and confirmation.verdict == verdict:
                        current = value
                        improved = True
                        break
                except BudgetExpired:
                    return current
                if steps >= max_steps:
                    break
            if not improved:
                break
        return current

    def generate(
        self,
        task: Task,
        candidate: Program,
        *,
        samples: int = 12,
        seconds: float = 60,
        shrink_steps: int = 12,
        prompt: str | None = None,
        use_replay: bool = True,
    ) -> dict[str, Any]:
        prompt = prompt or self.current_prompt()
        prompt_hash = self.store.register_prompt(prompt)
        task_text = task.statement + "\n" + candidate.code
        examples = self.store.retrieve_examples(task_text) if use_replay else []
        user_prompt = generation_request(task, candidate, samples, examples)
        raw, usage = self.client.complete(prompt, user_prompt, temperature=0.35, max_tokens=4096)
        payload = parse_json_object(raw)
        cases = payload.get("cases", payload.get("candidates", []))
        if not isinstance(cases, list):
            raise ValueError("Qwen JSON field 'cases' must be an array")

        results: list[dict[str, Any]] = []
        best: dict[str, Any] | None = None
        seen: set[str] = set()
        hypotheses = payload.get("hypotheses", [])
        with TemporaryDirectory(prefix="antitest-research-") as directory:
            runner = Runner(Path(directory), self.testlib)
            runner.deadline = time.monotonic() + seconds
            runner.prepare(candidate)
            oracle = OracleAgent(task, runner, self.min_references)
            for item in cases[:samples]:
                if not isinstance(item, dict):
                    continue
                stdin = item.get("input")
                if not isinstance(stdin, str) or not stdin or stdin in seen:
                    continue
                if len(stdin.encode("utf-8")) > 256 * 1024:
                    continue
                seen.add(stdin)
                bug_class = str(item.get("bug_class") or "unspecified")[:80]
                strategy = str(item.get("strategy") or "teacher_generated")[:160]
                judgement = oracle.judge(stdin, candidate)
                confirmed = False
                minimized = stdin
                confirmation = None
                if judgement.valid and judgement.verdict in FAILURES:
                    try:
                        confirmation = oracle.judge(stdin, candidate)
                        confirmed = (
                            confirmation.valid and confirmation.verdict == judgement.verdict
                        )
                    except BudgetExpired:
                        confirmation = None
                    if confirmed:
                        minimized = self._minimize(
                            task, candidate, oracle, stdin, judgement.verdict, shrink_steps
                        )
                final_judgement = confirmation if confirmed and confirmation is not None else judgement
                target = {
                    "hypotheses": [{
                        "bug_class": bug_class,
                        "reason": "A verified counterexample was found for this bug class."
                        if confirmed else "Candidate hypothesis; not yet verified.",
                        "strategy": strategy,
                    }],
                    "cases": [{"input": minimized if confirmed else stdin,
                               "bug_class": bug_class, "strategy": strategy}],
                }
                record = {
                    "task_id": task.id,
                    "candidate_id": candidate.id,
                    "prompt_hash": prompt_hash,
                    "bug_class": bug_class,
                    "strategy": strategy,
                    "input": stdin,
                    "minimized_input": minimized if confirmed else None,
                    "verdict": final_judgement.verdict,
                    "valid": final_judgement.valid,
                    "confirmed": confirmed,
                    "expected": final_judgement.expected,
                    "observed": final_judgement.observed,
                    "detail": final_judgement.detail,
                    "task_text": task_text,
                    "teacher_user": user_prompt,
                    "prompt_text": prompt,
                    "assistant_target": json.dumps(target, ensure_ascii=False),
                    "usage": usage,
                }
                self.store.record_attempt(record)
                result = {
                    "input": stdin,
                    "minimized_input": minimized if confirmed else None,
                    "bug_class": bug_class,
                    "strategy": strategy,
                    "verdict": final_judgement.verdict,
                    "valid": final_judgement.valid,
                    "confirmed": confirmed,
                    "expected": final_judgement.expected,
                    "observed": final_judgement.observed,
                }
                results.append(result)
                if confirmed and (
                    best is None or len(minimized) < len(best["minimized_input"] or best["input"])
                ):
                    best = result
        return {
            "task_id": task.id,
            "candidate_id": candidate.id,
            "model": "Qwen/Qwen3-Coder-Next",
            "prompt_hash": prompt_hash,
            "llm_calls": 1,
            "usage": usage,
            "hypotheses": hypotheses if isinstance(hypotheses, list) else [],
            "attempts": len(results),
            "confirmed": sum(bool(row["confirmed"]) for row in results),
            "results": results,
            "best": best,
        }

    def _propose_prompt_variants(
        self, current_prompt: str, *, count: int, failures: list[dict]
    ) -> list[dict[str, str]]:
        raw, _ = self.client.complete(
            PROMPT_OPTIMIZER_SYSTEM,
            optimizer_request(current_prompt, failures, count),
            temperature=0.7,
            max_tokens=6000,
        )
        payload = parse_json_object(raw)
        variants = payload.get("variants", [])
        if not isinstance(variants, list):
            raise ValueError("Qwen prompt optimizer must return a 'variants' array")
        cleaned = []
        seen = {current_prompt}
        for item in variants:
            if not isinstance(item, dict):
                continue
            prompt = item.get("prompt")
            if not isinstance(prompt, str) or not 200 <= len(prompt) <= 12000 or prompt in seen:
                continue
            seen.add(prompt)
            cleaned.append({
                "name": str(item.get("name") or f"variant_{len(cleaned) + 1}")[:80],
                "prompt": prompt,
            })
            if len(cleaned) >= count:
                break
        return cleaned

    def _evaluate_prompt(
        self, tasks: list[Task], prompt: str, *, samples_per_task: int,
        seconds: float, shrink_steps: int,
    ) -> dict[str, Any]:
        solved = 0
        attempts = 0
        valid = 0
        confirmed = 0
        calls = 0
        per_task = []
        for task in tasks:
            if not task.candidates:
                continue
            result = self.generate(
                task, task.candidates[0], samples=samples_per_task, seconds=seconds,
                shrink_steps=shrink_steps, prompt=prompt, use_replay=False,
            )
            calls += result["llm_calls"]
            attempts += result["attempts"]
            valid += sum(bool(row["valid"]) for row in result["results"])
            confirmed += result["confirmed"]
            solved += int(result["best"] is not None)
            per_task.append({
                "task_id": task.id,
                "solved": result["best"] is not None,
                "attempts": result["attempts"],
                "confirmed": result["confirmed"],
            })
        total = len(per_task)
        solve_rate = solved / total if total else 0.0
        valid_rate = valid / attempts if attempts else 0.0
        score = 0.9 * solve_rate + 0.1 * valid_rate
        return {
            "score": round(score, 6),
            "solve_rate": round(solve_rate, 6),
            "valid_rate": round(valid_rate, 6),
            "solved_pairs": solved,
            "evaluated_pairs": total,
            "attempts": attempts,
            "confirmed_tests": confirmed,
            "llm_calls": calls,
            "per_task": per_task,
        }

    def optimize(
        self,
        tasks: list[Task],
        *,
        variants: int = 4,
        samples_per_task: int = 8,
        seconds: float = 45,
        shrink_steps: int = 0,
    ) -> dict[str, Any]:
        tasks = [task for task in tasks if task.candidates]
        if not tasks:
            raise ValueError("prompt optimization needs validation tasks with candidates")
        current_prompt = self.current_prompt()
        current_hash = self.store.register_prompt(current_prompt, name="baseline")
        failures = self.store.failure_summary()
        proposed = self._propose_prompt_variants(
            current_prompt, count=variants, failures=failures
        )
        candidates = [{"name": "baseline", "prompt": current_prompt, "hash": current_hash}]
        for variant in proposed:
            digest = self.store.register_prompt(
                variant["prompt"], name=variant["name"], parent_hash=current_hash
            )
            candidates.append({**variant, "hash": digest})

        evaluations = []
        for candidate_prompt in candidates:
            metrics = self._evaluate_prompt(
                tasks, candidate_prompt["prompt"], samples_per_task=samples_per_task,
                seconds=seconds, shrink_steps=shrink_steps,
            )
            evaluations.append({**candidate_prompt, **metrics})

        winner = max(evaluations, key=lambda row: (row["score"], row["solve_rate"], row["valid_rate"]))
        baseline = next(row for row in evaluations if row["name"] == "baseline")
        promoted = winner if winner["score"] > baseline["score"] else baseline
        for row in evaluations:
            self.store.evaluate_prompt(
                row["hash"], row["score"], row,
                accepted=(row["hash"] == promoted["hash"]),
            )
        return {
            "promoted": promoted["name"],
            "promoted_prompt_hash": promoted["hash"],
            "baseline_score": baseline["score"],
            "best_score": winner["score"],
            "changed": promoted["hash"] != baseline["hash"],
            "evaluations": evaluations,
            "note": "Evaluation used only the supplied validation tasks; keep a separate untouched test split.",
        }
