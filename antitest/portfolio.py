"""Bounded, feedback-driven cooperation between deterministic search agents."""
from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from itertools import islice

from .agents import GeneratorAgent, Proposal


@dataclass
class AgentStats:
    proposed: int = 0
    evaluated: int = 0
    valid: int = 0
    witnesses: int = 0
    reward: float = 0.0


class Portfolio:
    """UCB-inspired exploration/exploitation. One sandbox execution loop owns the judge."""
    def __init__(self):
        self.stats = {}
        self.recent = deque(maxlen=8)

    def schedule(self, streams, max_per_agent=256):
        active = {name: iter(islice(stream, max_per_agent)) for name, stream in streams.items()}
        for name in active:
            self.stats.setdefault(name, AgentStats())
        while active:
            total = sum(s.proposed for s in self.stats.values()) + 1
            def priority(name):
                s = self.stats[name]
                if not s.proposed:
                    return float("inf")
                return s.reward / s.proposed + math.sqrt(2 * math.log(total + 1) / s.proposed)
            name = max(active, key=priority)
            item = next(active[name], None)
            if item is None:
                del active[name]
                continue
            self.stats[name].proposed += 1
            yield Proposal(item.input, f"portfolio:{name}:{item.strategy}", item.hypothesis)

    def observe(self, proposal, verdicts, witness=False):
        parts = proposal.strategy.split(":", 2)
        valid = bool(verdicts & {"PASS", "WA", "RE", "TLE_LOCAL", "UNVERIFIED"})
        if valid and len(proposal.input) <= 20000 and proposal.input not in self.recent:
            self.recent.append(proposal.input)
        if len(parts) != 3 or parts[0] != "portfolio":
            return
        s = self.stats[parts[1]]
        s.evaluated += 1
        s.valid += int(valid)
        s.witnesses += int(witness)
        # Reward new verified failures more than valid coverage; penalize invalid inputs.
        s.reward += 3.0 if witness else 0.2 if valid else -0.4

    def report(self):
        return {name: vars(s).copy() for name, s in self.stats.items()}

    def feedback_cases(self, task):
        from dataclasses import replace
        from .models import Seed
        # Snapshot bounded actual inputs rather than guessing from output text.
        seen = set()
        for _ in range(4):
            fresh = [data for data in self.recent if data not in seen]
            if not fresh:
                return
            seen.update(fresh)
            if task.domain:
                derived = replace(task, seeds=tuple(Seed(data) for data in fresh))
                yield from islice(GeneratorAgent().mutations(derived), 64)
            else:
                from .unified import framework_proposals
                yield from islice(framework_proposals(tuple(Seed(data) for data in fresh), 0), 64)


MANDATES = {
    "specification": "Derive exact grammar and bounds from the complete condition. Check global constraints, legal minima, and output equivalence. Prioritize a complete validator and checker if requested.",
    "logic": "Trace candidate and reference side by side. Find the first state that diverges, then hand-simulate the smallest valid input that reaches it. Prioritize concrete literals, including combinations of boundary conditions.",
    "structure": "Construct input families aimed at different invariants. Map generator seeds to distinct structures, independently vary density, order and ties, and reserve large instances for a specific asymptotic or overflow hypothesis.",
    "critic": "Use execution feedback to discard weak hypotheses and switch to a distinct failure mechanism. Trace surviving candidates and propose cases that differ meaningfully from passing or invalid cases.",
}


class SpecialistModel:
    """Different roles, one pinned Qwen endpoint, at most one request per search round."""
    def __init__(self, model):
        self.model = model
        self.history = []

    def plan(self, context, timeout, max_tokens):
        index = max(0, int(context.get("round", 1)) - 1)
        feedback = context.get("feedback", ())
        invalid = sum(item.get("verdict") == "INVALID" for item in feedback)
        if context.get("specialist") in MANDATES:
            role = context["specialist"]
        elif index == 0:
            role = "specification"
        elif context.get("validator_needed") and invalid:
            role = "specification"
        else:
            role = ("logic", "structure", "critic")[(index - 1) % 3]
        self.history.append(role)
        return self.model.plan({**context, "specialist": role,
                                "specialist_mandate": MANDATES[role]}, timeout, max_tokens)
