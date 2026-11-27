from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from antitest.datasets import apps, codecontests, codecontests_plus, load, mapped, rows
from antitest.models import IntegerDomain, Program, Seed, Task
from antitest.search import Budget, run_search


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class DatasetTests(unittest.TestCase):
    def test_codecontests_keeps_vocab_and_seed_provenance(self):
        task = codecontests(next(rows(EXAMPLES / "codecontests.jsonl")), 8)
        self.assertEqual({program.language for program in task.references}, {"python3"})
        self.assertEqual(task.candidates[0].language, "cpp17")
        self.assertEqual(task.limits.time_ms, 700)
        self.assertEqual([seed.official for seed in task.seeds], [True, True, False])
        self.assertEqual(Task.from_dict(json.loads(json.dumps(task.as_dict()))), task)

    def test_plus_parser_keeps_literal_generator_arguments(self):
        row = next(rows(EXAMPLES / "codecontests-plus.jsonl"))
        row["generator_cmd"] += "./gen 1 2 | other\nother 1 2\n"
        task = codecontests_plus(row, 8)
        self.assertEqual(task.generator_args, (("0", "0"), ("2", "3")))
        self.assertEqual(task.comparison, "checker")

    def test_apps_call_format_is_rejected(self):
        row = next(rows(EXAMPLES / "apps.jsonl"))
        self.assertEqual(len(apps(row, 8).seeds), 1)
        row["input_output"] = '{"fn_name": "solve", "inputs": [], "outputs": []}'
        with self.assertRaisesRegex(ValueError, "call-based"):
            apps(row, 8)

    def test_mapped_csv_can_carry_both_submissions_and_official_test(self):
        mapping = json.loads((EXAMPLES / "mapping.json").read_text(encoding="utf-8"))
        task = mapped(next(rows(EXAMPLES / "mapped.csv")), mapping, "kaggle")
        self.assertEqual(task.candidates[0].language, "python3")
        self.assertEqual(task.seeds[0], Seed("2\n-7 -4\n", "-4\n", "kaggle", True))


@unittest.skipUnless(shutil.which("bwrap"), "Bubblewrap required for integration tests")
class SearchTests(unittest.TestCase):
    def test_generated_cpp_wa_is_shrunk_replayed_and_traced(self):
        task = next(load(EXAMPLES / "demo.jsonl"))
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "trace.sqlite"
            result = run_search(task, task.candidates[0], Budget(), db=database)
            self.assertEqual(result["status"], "WA")
            witness = result["counterexample"]
            self.assertEqual(witness["input"], "1\n-1\n")
            self.assertNotEqual(witness["input"], witness["original_input"])
            self.assertTrue(witness["reproduced"])
            with sqlite3.connect(database) as db:
                events = db.execute("SELECT agent, event FROM events WHERE run_id=?",
                                    (result["run_id"],)).fetchall()
            self.assertIn(("code_analyst", "hypotheses"), events)
            self.assertIn(("oracle_agent", "confirmation"), events)
            replay = run_search(task, task.candidates[0], Budget(), single_input=witness["input"])
            self.assertEqual(replay["status"], "WA")

    def test_plus_generator_validator_and_checker_execute(self):
        task = codecontests_plus(next(rows(EXAMPLES / "codecontests-plus.jsonl")), 8)
        result = run_search(task, task.candidates[0], Budget())
        self.assertEqual(result["status"], "WA")
        self.assertEqual(result["counterexample"]["strategy"], "dataset_generator")
        self.assertEqual(result["counterexample"]["input"], "2 3\n")
        invalid = run_search(task, task.candidates[0], Budget(), single_input="12 4\n")
        self.assertEqual(invalid["status"], "NO_RESULT")
        self.assertEqual(invalid["verdict_counts"], {"INVALID": 1})

    def test_re_and_local_tle_are_reproduced(self):
        _, runtime, _ = tuple(load(EXAMPLES / "demo.jsonl"))
        result = run_search(runtime, runtime.candidates[0], Budget(shrink_steps=0))
        self.assertEqual(result["status"], "RE")
        looping = Program("python3", "while True:\n pass")
        task = replace(runtime, seeds=(Seed("1\n0\n", "0\n", "sample", True),))
        result = run_search(task, looping, Budget(shrink_steps=0), single_input="1\n0\n")
        self.assertEqual(result["status"], "TLE_LOCAL")
        self.assertTrue(result["counterexample"]["reproduced"])

    def test_unknown_comparison_and_reference_disagreement_do_not_claim_wa(self):
        task = next(load(EXAMPLES / "demo.jsonl"))
        candidate = Program("python3", "print(123)")
        fixed = "1\n-1\n"
        unknown = run_search(replace(task, comparison="unknown"), candidate, Budget(), single_input=fixed)
        self.assertEqual(unknown["status"], "NO_RESULT")
        refs = (Program("python3", "print(7)"), Program("python3", "print(8)"))
        conflict = run_search(replace(task, references=refs), candidate, Budget(), single_input=fixed)
        self.assertEqual(conflict["verdict_counts"], {"UNVERIFIED": 1})
        self.assertIn("references disagree", conflict["notes"])

    def test_no_proof_on_unseen_input_and_no_false_positive_on_correct(self):
        task = codecontests(next(rows(EXAMPLES / "codecontests.jsonl")), 8)
        task = replace(task, comparison="tokens")
        result = run_search(task, task.candidates[0], Budget(), single_input="2\n-2 -1\n")
        self.assertEqual(result["verdict_counts"], {"INVALID": 1})
        accepted = run_search(task, task.references[0], Budget(max_tests=8))
        self.assertEqual(accepted["status"], "NO_RESULT")
        self.assertGreater(accepted["verdict_counts"]["PASS"], 0)

    def test_truncated_search_budget_cannot_be_reported_as_tle(self):
        task = next(load(EXAMPLES / "demo.jsonl"))
        looping = Program("python3", "while True:\n pass")
        result = run_search(task, looping, Budget(seconds=.2), single_input=task.seeds[0].input)
        self.assertEqual(result["status"], "NO_RESULT")
        self.assertEqual(result["reason"], "time budget exhausted")


if __name__ == "__main__":
    unittest.main()
