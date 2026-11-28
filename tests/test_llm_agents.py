from __future__ import annotations

import unittest
from unittest.mock import patch

from antitest import llm_agents
from antitest.models import Program, Seed, Task


class LlmAgentsParsingTests(unittest.TestCase):
    def test_extract_python_code(self):
        raw = "Вот код:\n```python\nprint(1 + 2)\n```\nГотово."
        self.assertEqual(llm_agents.extract_python_code(raw), "print(1 + 2)\n")
        self.assertEqual(llm_agents.extract_python_code("```python3\nprint(42)\n```"), "print(42)\n")

    def test_parse_json_object(self):
        raw = 'Ответ:\n```json\n{"multiple_answers": true, "reason": "любой"}\n```'
        obj = llm_agents._parse_json_object(raw)
        self.assertEqual(obj, {"multiple_answers": True, "reason": "любой"})

    def test_detect_checker_skips_single_answer_without_llm(self):
        task = Task(id="1", statement="Выведите одно число", source="test", comparison="tokens", seeds=(Seed("1\n", "1\n", official=True),))
        with patch.object(llm_agents.llm, "chat", side_effect=AssertionError("LLM must not be called")):
            class FakeBoard:
                def post(self, *_a, **_kw):
                    pass
            res = llm_agents.detect_checker_if_needed(task, None, FakeBoard())  # type: ignore[arg-type]
        self.assertEqual(res.comparison, "tokens")

    def test_strategy_router_skips_tle_on_simple_code(self):
        task = Task(id="1", statement="Числа до 100", source="test")
        simple_prog = Program("python3", "print(int(input()) + 1)")
        order, info = llm_agents.choose_strategy_order(task, simple_prog, [])
        self.assertEqual(order, ["edge", "stress", "analyst"])
        self.assertFalse(info["tle_needed"])

    def test_strategy_router_prioritizes_tle_on_nested_loops_and_large_n(self):
        task = Task(id="2", statement="n <= 10^5", source="test")
        slow_prog = Program("cpp17", "for(int i=0;i<n;i++) for(int j=0;j<n;j++) {}")
        order, info = llm_agents.choose_strategy_order(task, slow_prog, [])
        self.assertEqual(order[1], "tle_stab")
        self.assertTrue(info["large_n"])
        self.assertTrue(info["tle_needed"])

    def test_check_generator_syntax_rejects_stdin_readers(self):
        self.assertIn("stdin", llm_agents._check_generator_syntax("import sys\nprint(sys.stdin.read())\n") or "")
        self.assertIn("input()", llm_agents._check_generator_syntax("n = int(input())\nprint(n)\n") or "")
        self.assertIsNone(llm_agents._check_generator_syntax("print('1 2\\n3 4')\n"))

    def test_detect_checker_promotes_unknown_single_answer_to_tokens(self):
        task = Task(
            id="cf/1900A",
            statement="Given n integers, output a single integer — the minimum number of operations.",
            source="CodeContests+",
            comparison="unknown",
            seeds=(Seed("1\n3\n", "1\n", official=True),),
        )
        with patch.object(llm_agents.llm, "chat", side_effect=AssertionError("LLM must not be called")):
            class FakeBoard:
                def post(self, *_a, **_kw):
                    pass
            res = llm_agents.detect_checker_if_needed(task, None, FakeBoard())  # type: ignore[arg-type]
        self.assertEqual(res.comparison, "tokens")

    def test_multi_markers_match_english_cf_statements(self):
        self.assertIsNotNone(llm_agents._MULTI_MARKERS_RE.search("Print the elements in any order."))
        self.assertIsNotNone(llm_agents._MULTI_MARKERS_RE.search("If there are multiple valid answers, print any of them."))
        self.assertIsNotNone(llm_agents._MULTI_MARKERS_RE.search("Your answer is accepted if its absolute or relative error does not exceed 10^-6."))

    def test_load_problems_input_reads_jsonl_dataset(self):
        from pathlib import Path
        from antitest.hackathon_io import load_problems_input

        benchmark = Path(__file__).resolve().parents[1] / "data" / "benchmark.jsonl"
        loaded = load_problems_input(benchmark, max_tasks=3, max_candidates=2)
        self.assertEqual(len(loaded), 3)
        for task, cands in loaded:
            self.assertGreaterEqual(len(cands), 1)
            self.assertLessEqual(len(cands), 2)
            for seed in task.seeds:
                self.assertIn(seed.origin, {"sample", "contest_sample", "public_tests", "statement_sample"})
            for name in cands:
                self.assertNotIn("/", name)

    def test_sweep_shared_waves_breaks_multiple_candidates_with_progressive_size(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from antitest.blackboard import Blackboard
        from antitest.oracle import OracleAgent
        from antitest.runner import Runner

        ref = Program("python3", "n = int(input())\nprint(n * n)\n")
        bad1 = Program("python3", "n = int(input())\nprint(n * n if n != 3 else 0)\n")
        bad2 = Program("python3", "n = int(input())\nprint(n * n if n != 5 else -1)\n")
        val = Program("python3", "import sys\nn = int(sys.stdin.read().strip())\nsys.exit(0 if 1 <= n <= 20 else 1)\n")
        stress = Program("python3", "import sys\nprint(int(sys.argv[2]))\n")
        task = Task(
            id="t1",
            statement="Read n (1..20), print n^2.",
            source="test",
            references=(ref,),
            validator=val,
            comparison="tokens",
            seeds=(Seed("1\n", "1\n", official=True),),
        )
        with TemporaryDirectory(prefix="antitest-sweep-") as tmp, Blackboard(Path(tmp) / "b.sqlite") as board:
            runner = Runner(Path(tmp))
            session = llm_agents.TaskSession(
                task=task,
                candidates={"t1-1": bad1, "t1-2": bad2},
                runner=runner,
                board=board,
                stress_gen=stress,
                stress_attempted=True,
            )
            oracle = OracleAgent(task, runner, min_references=1)
            hits, seen, _hist = llm_agents.sweep_shared_waves(session, ["t1-1", "t1-2"], oracle, stress_count=10)
            self.assertEqual(set(hits.keys()), {"t1-1", "t1-2"})
            self.assertEqual(hits["t1-1"]["status"], "WA")
            self.assertEqual(hits["t1-2"]["status"], "WA")
            self.assertGreaterEqual(len(seen), 5)


if __name__ == "__main__":
    unittest.main()
