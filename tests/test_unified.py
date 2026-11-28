import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from antitest.models import Seed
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


if __name__ == "__main__":
    unittest.main()
