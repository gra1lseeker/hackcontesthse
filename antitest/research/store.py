from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]{2,}|[а-яА-ЯёЁ]{3,}")


class ResearchStore:
    """Persistent store for prompt versions, teacher attempts, and verified examples."""

    def __init__(self, path: str | Path):
        raw_path = str(path)
        if raw_path != ":memory:":
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(raw_path)
        self.connection.row_factory = sqlite3.Row
        if raw_path != ":memory:":
            self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS prompts (
                prompt_hash TEXT PRIMARY KEY,
                prompt TEXT NOT NULL,
                name TEXT NOT NULL,
                parent_hash TEXT,
                score REAL,
                metrics_json TEXT,
                accepted INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL,
                candidate_id TEXT NOT NULL,
                prompt_hash TEXT NOT NULL,
                bug_class TEXT NOT NULL,
                strategy TEXT NOT NULL,
                input TEXT NOT NULL,
                minimized_input TEXT,
                verdict TEXT NOT NULL,
                valid INTEGER NOT NULL,
                confirmed INTEGER NOT NULL,
                expected TEXT,
                observed TEXT,
                detail TEXT,
                task_text TEXT NOT NULL,
                teacher_user TEXT NOT NULL,
                prompt_text TEXT NOT NULL,
                assistant_target TEXT NOT NULL,
                usage_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS attempts_verified_idx
                ON attempts(confirmed, bug_class, created_at);
            CREATE INDEX IF NOT EXISTS attempts_task_idx
                ON attempts(task_id, candidate_id);
            """
        )
        self.connection.commit()

    def __enter__(self) -> ResearchStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()

    @staticmethod
    def prompt_hash(prompt: str) -> str:
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]

    def register_prompt(
        self, prompt: str, *, name: str = "teacher", parent_hash: str | None = None
    ) -> str:
        digest = self.prompt_hash(prompt)
        with self.connection:
            self.connection.execute(
                """INSERT OR IGNORE INTO prompts
                   (prompt_hash, prompt, name, parent_hash, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (digest, prompt, name, parent_hash, datetime.now(timezone.utc).isoformat()),
            )
        return digest

    def evaluate_prompt(
        self, prompt_hash: str, score: float, metrics: dict[str, Any], *, accepted: bool
    ) -> None:
        with self.connection:
            self.connection.execute(
                "UPDATE prompts SET score=?, metrics_json=?, accepted=? WHERE prompt_hash=?",
                (score, json.dumps(metrics, ensure_ascii=False), int(accepted), prompt_hash),
            )

    def best_prompt(self) -> tuple[str, str] | None:
        row = self.connection.execute(
            """SELECT prompt_hash, prompt FROM prompts
               WHERE accepted=1 ORDER BY score DESC, created_at DESC LIMIT 1"""
        ).fetchone()
        if row is None:
            return None
        return row["prompt_hash"], row["prompt"]

    def record_attempt(self, record: dict[str, Any]) -> None:
        fields = (
            "task_id", "candidate_id", "prompt_hash", "bug_class", "strategy", "input",
            "minimized_input", "verdict", "valid", "confirmed", "expected", "observed",
            "detail", "task_text", "teacher_user", "prompt_text", "assistant_target", "usage",
        )
        values = [record.get(field) for field in fields]
        values[8] = int(bool(values[8]))
        values[9] = int(bool(values[9]))
        values[17] = json.dumps(values[17] or {}, ensure_ascii=False)
        with self.connection:
            self.connection.execute(
                """INSERT INTO attempts (
                    task_id, candidate_id, prompt_hash, bug_class, strategy, input,
                    minimized_input, verdict, valid, confirmed, expected, observed,
                    detail, task_text, teacher_user, prompt_text, assistant_target,
                    usage_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (*values, datetime.now(timezone.utc).isoformat()),
            )

    def retrieve_examples(self, task_text: str, *, limit: int = 4) -> list[dict[str, str]]:
        rows = self.connection.execute(
            """SELECT bug_class, strategy, minimized_input, input, task_text
               FROM attempts WHERE confirmed=1
               ORDER BY created_at DESC LIMIT 500"""
        ).fetchall()
        query = set(_TOKEN_RE.findall(task_text.lower()))
        ranked = []
        for row in rows:
            tokens = set(_TOKEN_RE.findall(row["task_text"].lower()))
            overlap = len(query & tokens) / max(1, len(query | tokens))
            ranked.append((overlap, row))
        ranked.sort(key=lambda item: (item[0], item[1]["bug_class"]), reverse=True)
        selected = [row for score, row in ranked if score > 0][:limit]
        if not selected:
            selected = [row for _, row in ranked[: min(limit, len(ranked))]]
        return [
            {
                "bug_class": row["bug_class"],
                "strategy": row["strategy"],
                "verified_input_pattern": row["minimized_input"] or row["input"],
            }
            for row in selected
        ]

    def failure_summary(self, *, limit: int = 40) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """SELECT verdict, strategy, bug_class, COUNT(*) AS count
               FROM attempts WHERE confirmed=0
               GROUP BY verdict, strategy, bug_class
               ORDER BY count DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def export_sft(self, output: str | Path) -> int:
        rows = self.connection.execute(
            """SELECT * FROM attempts WHERE confirmed=1
               ORDER BY created_at, id"""
        ).fetchall()
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with path.open("w", encoding="utf-8") as file:
            for row in rows:
                target = {
                    "hypotheses": [{
                        "bug_class": row["bug_class"],
                        "reason": "A verified counterexample was found for this bug class.",
                        "strategy": row["strategy"],
                    }],
                    "cases": [{
                        "input": row["minimized_input"] or row["input"],
                        "bug_class": row["bug_class"],
                        "strategy": row["strategy"],
                    }],
                }
                sample = {
                    "messages": [
                        {"role": "system", "content": row["prompt_text"]},
                        {"role": "user", "content": row["teacher_user"]},
                        {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
                    ],
                    "metadata": {
                        "task_id": row["task_id"],
                        "candidate_id": row["candidate_id"],
                        "verdict": row["verdict"],
                        "verified": True,
                        "prompt_hash": row["prompt_hash"],
                    },
                }
                file.write(json.dumps(sample, ensure_ascii=False) + "\n")
                count += 1
        return count

    def stats(self) -> dict[str, Any]:
        total = self.connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
        verified = self.connection.execute(
            "SELECT COUNT(*) FROM attempts WHERE confirmed=1"
        ).fetchone()[0]
        prompts = self.connection.execute("SELECT COUNT(*) FROM prompts").fetchone()[0]
        by_verdict = {
            row["verdict"]: row["count"]
            for row in self.connection.execute(
                "SELECT verdict, COUNT(*) AS count FROM attempts GROUP BY verdict"
            )
        }
        return {
            "attempts": total,
            "verified_counterexamples": verified,
            "prompt_versions": prompts,
            "by_verdict": by_verdict,
        }
