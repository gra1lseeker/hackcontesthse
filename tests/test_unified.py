import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from antitest.models import Seed, Program, IntegerDomain
from antitest.contest import ContestBudget
from antitest.runner import Runner, SandboxError
from antitest.unified import solve
from antitest.unified import archive_inputs, framework_proposals, samples


class UnifiedTests(unittest.TestCase):
    def test_samples(self):
        fence = chr(96) * 3
        text = "**Ввод**\n\n" + fence + "\n3\n-2 7 3\n" + fence + "\n\n**Вывод**\n\n" + fence + "\n7\n" + fence
        # Markdown often contains a blank line before each fence.
        self.assertEqual(samples(text)[0].input, "3\n-2 7 3\n")
        self.assertEqual(samples(text)[0].output, "7\n")

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.zip"
            with ZipFile(path, "w") as z:
                z.writestr("solutions/1-1.in", "1\n")
                z.writestr("solutions/10-1.in", "10\n")
                z.writestr("solutions/1-2.in", "2\n")
                z.writestr("solutions/submit.zip", "ignore")
            self.assertEqual(list(archive_inputs(path, "1")), ["1\n", "2\n"])

    def test_framework_proposals(self):
        rows = list(framework_proposals([Seed("3\n-2 7 3\n")], 0))
        self.assertTrue(any(r.strategy == "framework_template" for r in rows))
        self.assertTrue(any(r.strategy == "framework_boundary" for r in rows))


class UnifiedIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                Runner(Path(tmp))
            except SandboxError as error:
                raise unittest.SkipTest(str(error))

    def test_multiple_failures_and_correct_control(self):
        bad = Program("python3", "n=int(input())\na=list(map(int,input().split()))\nprint(max([0]+a))")
        good = Program("python3", "n=int(input())\na=list(map(int,input().split()))\nprint(max(a))")
        independent = Program("python3", "import sys\nn,*a=map(int,sys.stdin.read().split())\nprint(sorted(a)[-1])")
        kwargs = dict(domain=IntegerDomain("int_vector", -4, 4, 1, 5), comparison="tokens",
                      budget=ContestBudget(tests=48, seconds=25, rounds=0, shrink_steps=0),
                      trusted_only=True, count=2)
        result = solve("Read n and n integers; print their maximum.", bad, references=(good,), **kwargs)
        rows = result["countertests"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(len({r["input"] for r in rows}), 2)
        self.assertTrue(all(r["verdict"] == "WA" and not r["provisional"] for r in rows))
        self.assertEqual(result["report"]["trusted_count"], 2)
        control = solve("Read n and n integers; print their maximum.", good,
                        references=(independent,), **kwargs)
        self.assertEqual(control["countertests"], [])


if __name__ == "__main__":
    unittest.main()
