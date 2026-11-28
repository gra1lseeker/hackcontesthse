from __future__ import annotations

import unittest

from antitest.agents import Proposal
from antitest.portfolio import Portfolio, SpecialistModel


class PortfolioTests(unittest.TestCase):
    def test_exploration_reward_and_report(self):
        p = Portfolio()
        def stream(label):
            for i in range(50):
                yield Proposal(f"{label}{i}", label, "fixture")
        gen = p.schedule({"good": stream("g"), "bad": stream("b")})
        for _ in range(20):
            item = next(gen)
            good = item.input.startswith("g")
            p.observe(item, {"WA"} if good else {"INVALID"}, witness=good)
        stats = p.report()
        self.assertGreater(stats["good"]["proposed"], stats["bad"]["proposed"])
        self.assertGreater(stats["bad"]["proposed"], 0)
        self.assertEqual(stats["good"]["witnesses"], stats["good"]["evaluated"])

    def test_bounded_streams(self):
        p = Portfolio()
        rows = list(p.schedule({"x": (Proposal(str(i), "x", "") for i in range(1000))}, 3))
        self.assertEqual(len(rows), 3)

    def test_feedback_and_roles(self):
        class Stub:
            def __init__(self):
                self.contexts = []
            def plan(self, context, timeout, max_tokens):
                self.contexts.append(context)
                return None
        stub = Stub()
        model = SpecialistModel(stub)
        for i in range(1, 5):
            model.plan({"round": i, "feedback": [{"verdict": "PASS"}]}, 2, 100)
        self.assertEqual(model.history, ["specification", "logic", "structure", "critic"])
        self.assertEqual(stub.contexts[-1]["feedback"], [{"verdict": "PASS"}])
        self.assertIn("specialist_mandate", stub.contexts[-1])
        model.plan({"round": 5, "validator_needed": True, "feedback": [{"verdict": "INVALID"}]}, 2, 100)
        self.assertEqual(model.history[-1], "specification")


if __name__ == "__main__":
    unittest.main()
