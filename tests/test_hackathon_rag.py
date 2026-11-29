from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from antitest import hackathon_io, learning, qwen, rag


class RagTests(unittest.TestCase):
    def test_knowledge_base_loads_full_pool(self):
        cards = rag.load_knowledge_base()
        self.assertGreaterEqual(len(cards), 110)
        ids = {c.id for c in cards}
        self.assertIn("stab_quicksort_naive_pivot", ids)
        self.assertIn("bug_int32_sum", ids)
        self.assertIn("cf_sort_non_strict_comparator", ids)

    def test_retrieve_overflow_and_tle_cards(self):
        cards = rag.retrieve("Даны числа до 10^9, найти сумму", "int sum = 0; for (int x : a) sum += x;", top_k=6)
        ids = [c.id for c in cards]
        self.assertIn("bug_int32_sum", ids)

    def test_retrieve_python_recursion_and_gcd(self):
        cards = rag.retrieve("Дано дерево из N вершин", "def dfs(v):\n    for u in adj[v]: dfs(u)", top_k=8)
        ids = [c.id for c in cards]
        self.assertTrue(any("dfs_recursive" in cid or "recursion" in cid for cid in ids))

        gcd_cards = rag.retrieve("Найти НОД двух чисел", "unordered_map<int,int> mp; return __gcd(a, b);", top_k=8)
        gcd_ids = [c.id for c in gcd_cards]
        self.assertTrue(any("euclidean" in cid or "euclid" in cid for cid in gcd_ids))
        self.assertTrue(any("hashtable" in cid or "hash" in cid for cid in gcd_ids))

    def test_rotation_excludes_seen_ids(self):
        first = rag.retrieve("Задача на сортировку и сумму", "int sum = 0; sort(a.begin(), a.end());", top_k=5)
        seen = {c.id for c in first}
        second = rag.retrieve("Задача на сортировку и сумму", "int sum = 0; sort(a.begin(), a.end());", top_k=5, exclude_ids=seen)
        self.assertEqual(len(second), 5)
        self.assertTrue(seen.isdisjoint({c.id for c in second}))

    def test_custom_jsonl_pool_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            extra = Path(tmp) / "custom.jsonl"
            extra.write_text(
                json.dumps({"id": "custom_xyz", "category": "bug", "title": "Спецтест xyz", "hint": "Проверка xyz", "keywords": ["xyz"], "code_tokens": ["xyz_fn"]}) + "\n",
                encoding="utf-8",
            )
            retriever = rag.HypothesisRetriever(rag.load_knowledge_base((Path(tmp),)))
            res = retriever.retrieve("Задача про xyz", "xyz_fn()", top_k=1)
            self.assertEqual(res[0].id, "custom_xyz")

    def test_learning_enrich_injects_and_rotates_rag_hypotheses(self):
        ctx1 = {
            "round": 1,
            "statement": "Дано дерево из n вершин, найти путь",
            "candidates": [{"code": "def dfs(v):\n    for u in adj[v]: dfs(u)"}],
        }
        e1 = learning.enrich(ctx1, "balanced", [])
        self.assertIn("rag_hypotheses", e1)
        self.assertGreaterEqual(len(e1["rag_hypotheses"]), 3)
        e2 = learning.enrich({**ctx1, "round": 2}, "balanced", [])
        ids1 = {h["id"] for h in e1["rag_hypotheses"]}
        ids2 = {h["id"] for h in e2["rag_hypotheses"]}
        self.assertNotEqual(ids1, ids2)

    def test_qwen_parse_plan_supports_optional_checker(self):
        p = qwen.parse_plan('{"token_comparison_safe": false, "checker": "import sys\\nsys.exit(0)"}', 12)
        self.assertEqual(p.checker, "import sys\nsys.exit(0)")
        p2 = qwen.parse_plan('{"token_comparison_safe": true}', 5)
        self.assertIsNone(p2.checker)


class HackathonIoTests(unittest.TestCase):
    def test_parse_limits_and_samples_and_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "4"
            pdir.mkdir()
            (pdir / "statement.md").write_text(
                "Лимиты первого этапа: 0,5 секунды CPU, 256 МиБ памяти.\n\n"
                "**Ввод**\n```\n12\n14\n```\n\n**Вывод**\n```\n2\n```\n",
                encoding="utf-8",
            )
            (pdir / "4-correct.py").write_text("print(2)\n", encoding="utf-8")
            (pdir / "4-1.py").write_text("print(1)\n", encoding="utf-8")
            task, cands = hackathon_io.load_problem_dir(pdir)
            self.assertEqual(task.id, "4")
            self.assertEqual(task.limits.time_ms, 500)
            self.assertEqual(len(task.seeds), 1)
            self.assertEqual(task.seeds[0].input, "12\n14\n")
            self.assertIn("4-1", cands)

            zip_path = Path(tmp) / "out.zip"
            hackathon_io.pack_counterexamples_zip({"4-1": "12\n14"}, zip_path)
            self.assertTrue(zip_path.is_file())


class RagDbTests(unittest.TestCase):
    def test_sqlite_fts5_sync_search_ingest_and_feedback(self):
        from antitest.rag_db import RagDB

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "rag.sqlite"
            with RagDB(db_path) as db:
                self.assertGreaterEqual(db.count_cards(), 110)

                hits = db.search(
                    "Sort strings in C++ using custom comparator",
                    "sort(a.begin(), a.end(), [](auto x, auto y){ return x <= y; });",
                    top_k=5,
                )
                self.assertIn("cf_sort_non_strict_comparator", [c.id for c in hits])

                train_file = Path(__file__).resolve().parents[1] / "reports" / "offline" / "train.verified.jsonl"
                if train_file.is_file():
                    ingested = db.ingest_train_verified(train_file)
                    self.assertGreater(ingested, 0)

                db.record_shown(["cf_sort_non_strict_comparator"])
                db.record_outcome(
                    ["cf_sort_non_strict_comparator"],
                    hit=True,
                    experience={
                        "task_id": "3",
                        "candidate": "3-2",
                        "language": "cpp17",
                        "verdict": "RE",
                        "strategy": "wave3_round1",
                        "hypothesis": "std::sort non-strict <= comparator crashes on 32 equal strings",
                        "code_signals": ["sort"],
                        "witness_preview": "32 equal lines",
                    },
                )
                st = db.stats()
                self.assertEqual(st["experiences"], 1)
                self.assertEqual(st["top_cards"][0]["id"], "cf_sort_non_strict_comparator")
                self.assertEqual(st["top_cards"][0]["hits"], 1)

                via_rag = rag.retrieve("std::sort <= equal strings", "sort(a.begin(), a.end());", top_k=5, db_path=db_path)
                self.assertGreaterEqual(len(via_rag), 1)

                bench = Path(__file__).resolve().parents[1] / "data" / "benchmark.jsonl"
                corp_n = db.ingest_codecontests_corpus(bench, max_cards=10)
                self.assertGreater(corp_n, 0)
                gz_out = Path(tmp) / "cf_corpus.jsonl.gz"
                exported = db.export_precedents_gz(gz_out)
                self.assertGreaterEqual(exported, corp_n)
                self.assertTrue(gz_out.is_file())

                tiered = db.search("Find shortest path in graph or sort array", "deque<int> q; sort(a.begin(), a.end());", top_k=4)
                self.assertEqual(len(tiered), 4)
                # Минимум 3 карточки из экспертного яруса (не заглушаются прецедентами)
                self.assertGreaterEqual(sum(1 for c in tiered if not c.id.startswith("cfcorp_")), 3)

                db2_path = Path(tmp) / "rag2.sqlite"
                with RagDB(db2_path, auto_sync=False) as db2:
                    self.assertGreaterEqual(db2.ingest_cards_jsonl_gz(gz_out), corp_n)


if __name__ == "__main__":
    unittest.main()
