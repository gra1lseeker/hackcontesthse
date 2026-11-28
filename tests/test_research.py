from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from antitest.research.client import parse_json_object
from antitest.research.store import ResearchStore


class ResearchLayerTests(unittest.TestCase):
    def test_parse_json_with_markdown_fence(self):
        value = parse_json_object('```json\n{"cases": [{"input": "1\\n"}]}\n```')
        self.assertEqual(value["cases"][0]["input"], "1\n")

    def test_parse_json_after_commentary(self):
        value = parse_json_object('Here is the result:\n{"variants": []}\nDone.')
        self.assertEqual(value, {"variants": []})

    def test_verified_only_sft_export(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "research.sqlite"
            out = Path(directory) / "verified.jsonl"
            with ResearchStore(db) as store:
                prompt_hash = store.register_prompt("x" * 240, name="test")
                base = {
                    "task_id": "demo/task",
                    "candidate_id": "candidate-1",
                    "prompt_hash": prompt_hash,
                    "bug_class": "off_by_one",
                    "strategy": "boundary",
                    "input": "1\\n0\\n",
                    "minimized_input": "1\\n0\\n",
                    "verdict": "WA",
                    "valid": True,
                    "confirmed": True,
                    "expected": "1\\n",
                    "observed": "0\\n",
                    "detail": None,
                    "task_text": "sum array",
                    "teacher_user": "problem and source",
                    "prompt_text": "x" * 240,
                    "assistant_target": "{}",
                    "usage": {"total_tokens": 12},
                }
                store.record_attempt(base)
                rejected = dict(base, confirmed=False, verdict="PASS", input="2\\n")
                store.record_attempt(rejected)
                self.assertEqual(store.export_sft(out), 1)
                rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows), 1)
                self.assertTrue(rows[0]["metadata"]["verified"])
                self.assertEqual(rows[0]["metadata"]["verdict"], "WA")
                self.assertEqual(store.stats()["verified_counterexamples"], 1)

    def test_prompt_versions_are_content_addressed(self):
        with ResearchStore(":memory:") as store:
            first = store.register_prompt("prompt A")
            second = store.register_prompt("prompt A")
            third = store.register_prompt("prompt B")
            self.assertEqual(first, second)
            self.assertNotEqual(first, third)


if __name__ == "__main__":
    unittest.main()
