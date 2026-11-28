import unittest

from cf_hacks import Client, FetchError, collect, public_links, submission_source


class FixtureClient:
    def api(self, method, **params):
        base = {"problem": {"index": "A"}, "verdict": "HACK_SUCCESSFUL", "test": "2\n"}
        return [
            dict(base, id=1, judgeProtocol={"manual": "true"}),
            dict(base, id=2, judgeProtocol={"manual": "false"}),
            dict(base, id=3, verdict="INVALID_INPUT"),
            dict(base, id=1, test="duplicate"),
            dict(base, id=4),
        ]

    def get(self, path):
        if "/hacks?" in path:
            return b'<tr data-hack-id="1"><td><a href="/contest/42/submission/111">code</a></td></tr>'
        if "/submission/" in path:
            return b'<a href="/contest/42/problem/A">A</a><pre id="program-source-text">x &lt; 2\n</pre>'
        return b'<div class="problem-statement"><div>Example</div>Body</div>'


class ParserTests(unittest.TestCase):
    def test_triplet_and_dedup(self):
        unknown, generated, manual = list(collect(FixtureClient(), 42, 10, True, {}))
        self.assertIsNone(unknown["test_input"])
        self.assertIsNone(generated["test_input"])
        self.assertEqual(manual["test_input"], "2\n")
        self.assertEqual(manual["submission_id"], 111)
        self.assertEqual(manual["source"], "x < 2\n")
        self.assertTrue(manual["has_triplet"])
        self.assertFalse(generated["has_triplet"])
        self.assertEqual(manual["statement_html"], '<div class="problem-statement"><div>Example</div>Body</div>')

    def test_no_external_or_cross_contest_link(self):
        html = b'''<tr><td>8</td><td><a href="/contest/42/submission/12">yes</a>
        <a href="/contest/42/submission/15">ambiguous</a>
        <a href="https://example.org/contest/42/submission/41">foreign</a>
        <a href="/contest/43/submission/90">wrong contest</a></td></tr>'''
        self.assertEqual(public_links(html, 42), {8: {12, 15}})

    def test_source_must_match_problem(self):
        fixture = FixtureClient()
        self.assertIsNone(submission_source(fixture.get("/submission/111"), 42, "B"))

    def test_api_status_and_malformed_payload(self):
        for data in (b"[]", b"HTML", b'{"status":"FAILED","comment":"Call limit exceeded"}'):
            with self.assertRaises(FetchError):
                Client.decode_api(data)
        self.assertEqual(Client.decode_api(b'{"status":"OK","result":[]}'), [])

    def test_api_only(self):
        manual, = list(collect(FixtureClient(), 42, 3, False, {}))[-1:]
        self.assertEqual(manual["test_input"], "2\n")
        self.assertFalse(manual["has_triplet"])


if __name__ == "__main__":
    unittest.main()
