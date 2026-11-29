from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from zipfile import ZipFile

from antitest.contest import Campaign, ContestBudget
from antitest.contest_cli import read_local, submit
from antitest.hse import SERVER, OfficialClient, parse_problem, write_submission
from antitest.qwen import COMPLETIONS, MODEL, Plan, Qwen, QwenError, parse_plan


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples/contest.json"


class CompletionTransport:
    def __init__(self):
        self.requests = []

    def open(self, request, timeout):
        from io import BytesIO

        payload = json.loads(request.data)
        self.requests.append((request.full_url, payload, timeout))
        body = {"choices": [{"message": {"content": '{"tests":["1"]}'}}],
                "usage": {"total_tokens": 37}}
        return BytesIO(json.dumps(body).encode())


class TwoRoundModel:
    def __init__(self):
        self.contexts = []

    def plan(self, context, _timeout, _max_tokens):
        self.contexts.append(context)
        if len(self.contexts) == 1:
            validator = """import sys
parts = list(map(int, sys.stdin.read().split()))
n, *a = parts
assert 1 <= n <= 5 and len(a) == n and all(-9 <= x <= 9 for x in a)
"""
            return Plan(validator, ("2\n1\n",), True, "Try small samples",
                        ("1\n8\n", "3\n1\n"), None, 100)
        generator = 'import sys\nprint("1" if int(sys.argv[1]) >= 3 else "2")\nprint("-8")\n'
        return Plan(None, (), True, "Try negative totals", (), generator, 120)


class CampaignTests(unittest.TestCase):
    def test_parallel_qwen_roles_share_runner_feedback(self):
        raw = json.loads(FIXTURE.read_text())["problems"][0]
        raw.pop("domain")
        raw.pop("comparison")
        raw["wrong_solutions"] = raw["wrong_solutions"][:1]
        raw["samples"] = []
        serial = TwoRoundModel()

        class ConcurrentModel:
            def __init__(self):
                self.barrier = threading.Barrier(3, timeout=3)
                self.contexts = {}

            def plan(self, context, timeout, max_tokens):
                index = context["round"]
                self.contexts[index] = context
                self.barrier.wait()
                if index == 1:
                    return serial.plan(context, timeout, max_tokens)
                if index == 4:
                    return Plan(None, (), False, "Negative singleton", ("1\n-8\n",), None, 120)
                return Plan(None, (), False, "", (), None, 20)

        model = ConcurrentModel()
        budget = ContestBudget(tests=60, seconds=20, rounds=6, qwen_parallel=3, shrink_steps=0)
        with tempfile.TemporaryDirectory() as tmp:
            campaign = Campaign(Path(tmp))
            archive, report = campaign.run([parse_problem(raw)], budget, model,
                                           testlib=None, trusted_only=False)
            self.assertEqual(report["qwen_calls"], 6)
            self.assertEqual([model.contexts[i]["specialist"] for i in (1, 2, 3)],
                             ["specification", "logic", "structure"])
            self.assertEqual(model.contexts[4]["specialist"], "critic")
            self.assertTrue(any(row.get("verdict") == "INVALID" for row in model.contexts[4]["feedback"]))
            with ZipFile(archive) as zip_file:
                self.assertEqual(zip_file.read("4-1.in"), b"1\n-8\n")

    def test_special_output_requires_checker_for_wa(self):
        raw = {
            "id": 7, "statement": "Read 1. Print any valid answer.",
            "samples": [{"input": "1\n", "output": "1\n"}],
            "reference": "print(1)", "wrong_solutions": {"1": "print(2)"},
        }

        class Model:
            def plan(self, context, _timeout, _max_tokens):
                self.special = context["special_output_detected"]
                return Plan(None, (), True, "", (), None, 20)

        model = Model()
        with tempfile.TemporaryDirectory() as tmp:
            _, report = Campaign(Path(tmp)).run([parse_problem(raw)], ContestBudget(rounds=1), model,
                                                testlib=None, trusted_only=False)
        self.assertTrue(model.special)
        self.assertEqual(report["archive_entries"], 0)

    def test_numbered_zip_loads_artifacts_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "problems.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("wrapper/2/statement.md", "Лимиты соревнования: 2 секунды CPU, 128 МиБ памяти.\n"
                                 "**Ввод**\n\n```\n1\n```\n\n**Вывод**\n\n```\n1\n```\n")
                archive.writestr("wrapper/2/2-correct.py", "print(1)\n")
                archive.writestr("wrapper/2/2-3.cpp", "int main() {}\n")
                archive.writestr("wrapper/2/validator.py", "import sys\n")
                archive.writestr("../2/2-4.py", "ignored")
            [problem] = map(parse_problem, read_local(path))
        self.assertEqual(problem.task.limits.time_ms, 2000)
        self.assertEqual(problem.task.limits.memory_mb, 128)
        self.assertEqual([(pair.id, pair.explicit_id) for pair in problem.pairs], [("3", True)])
        self.assertEqual(problem.task.seeds[0].output, "1\n")
        self.assertIsNotNone(problem.task.validator)

    def test_offline_cli_finds_five_pairs_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            command = [sys.executable, "-m", "antitest", "contest", "--input", str(FIXTURE),
                       "--offline", "--out-dir", str(out), "--seconds", "30"]
            subprocess.run(command, cwd=ROOT, capture_output=True, check=True, text=True)
            archive = out / "submission.zip"
            before = archive.read_bytes()
            with ZipFile(archive) as zip_file:
                self.assertEqual(zip_file.namelist(), [f"4-{index}.in" for index in range(1, 6)])
                self.assertIsNone(zip_file.testzip())
            subprocess.run(command, cwd=ROOT, capture_output=True, check=True, text=True)
            self.assertEqual(archive.read_bytes(), before)
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["archive_entries"], 5)
            self.assertEqual(report["problems"][0]["tested_inputs"], 0)

    def test_generated_validator_and_feedback_pipeline(self):
        raw = json.loads(FIXTURE.read_text())["problems"][0]
        raw.pop("domain")
        raw.pop("comparison")

        raw["wrong_solutions"] = raw["wrong_solutions"][:1]
        raw["samples"] = []
        task = parse_problem(raw)
        model = TwoRoundModel()
        with tempfile.TemporaryDirectory() as tmp:
            campaign = Campaign(Path(tmp))
            arc, report = campaign.run([task], ContestBudget(rounds=2, generator_runs=3, tests=18),
                                       model, testlib=None, trusted_only=False)
            self.assertEqual(report["qwen_calls"], 2)
            self.assertEqual(report["qwen_tokens"], 220)
            self.assertEqual(report["provisional_entries"], 1)
            self.assertTrue(any(row.get("verdict") == "INVALID"
                                for row in model.contexts[1]["feedback"]))
            with ZipFile(arc) as archive:
                self.assertEqual(archive.read("4-1.in"), b"1\n-8\n")
            model = TwoRoundModel()
            arc, trusted = campaign.run([task], ContestBudget(rounds=2, generator_runs=3, tests=18),
                                        model, testlib=None, trusted_only=True)
            self.assertEqual(trusted["archive_entries"], 0)
            with ZipFile(arc) as archive:
                self.assertEqual(archive.namelist(), [])

    def test_qwen_is_pinned_and_rejects_non_json(self):
        model = Qwen("fixture-credential")
        transport = CompletionTransport()
        model.transport = transport
        response = model.plan({"task": "safe fixture"}, 3, 700)
        self.assertEqual(response.tests, ("1",))
        url, payload, timeout = transport.requests[0]
        self.assertEqual((url, payload["model"], timeout), (COMPLETIONS, MODEL, 3))
        self.assertEqual(payload["max_tokens"], 700)
        with self.assertRaises(QwenError):
            parse_plan("prose", 0)

    def test_official_client_gets_scoped_args_and_stable_idempotency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stub = root / "client.py"
            stub.write_text(
                "import json, os, sys\n"
                'assert os.environ["HACK_TOKEN"] == "fixture-credential"\n'
                'print(json.dumps({"argv": sys.argv[1:]}))\n',
                encoding="utf-8",
            )
            path = root / "submission.zip"
            write_submission(path, {"4-1.in": "1\n-3\n"})
            client = OfficialClient(stub, "fixture-credential")
            first = client.submit(path)["argv"]
            self.assertEqual(first[:3], ["--server", SERVER, "submit"])
            self.assertEqual(first[3:5], [str(path), "--key"])
            self.assertEqual(first, client.submit(path)["argv"])

    def test_submission_rejects_modified_input(self):
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "submission.zip"
            write_submission(archive, {"4-1.in": "1\n-4\n"})
            report = {"archive_entries": 1, "inferred_ids": [], "entries": {
                "4-1.in": {"input_sha256": hashlib.sha256(b"1\n-3\n").hexdigest()}
            }}
            with self.assertRaisesRegex(ValueError, "differs"):
                submit(None, archive, report, root)


if __name__ == "__main__":
    unittest.main()
