from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from uuid import uuid4


class Blackboard:
    def __init__(self, path: Path | None):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path) if path is not None else ":memory:")
        if path is not None:
            self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                run_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                elapsed_ms INTEGER NOT NULL,
                agent TEXT NOT NULL,
                event TEXT NOT NULL,
                payload TEXT NOT NULL,
                PRIMARY KEY (run_id, seq)
            );
        """)
        self.run_id = uuid4().hex
        self.started = time.monotonic()
        self.sequence = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.connection.close()

    def post(self, agent: str, event: str, **payload) -> None:
        self.sequence += 1
        with self.connection:
            self.connection.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?)",
                (self.run_id, self.sequence, int((time.monotonic() - self.started) * 1000),
                 agent, event, json.dumps(payload, ensure_ascii=True)),
            )
