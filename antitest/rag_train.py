"""Дообучение RAG на custom-dataset: карточки-прецеденты и проверенные находки."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .rag import KnowledgeCard, _extract_code_signals, _tokenize
from .rag_db import RagDB

NUMBER = re.compile(r"-?\d+")


def _statement_hint(text: str, limit: int = 420) -> str:
    body = text.split("## Примеры")[0]
    body = re.sub(r"[#*`>]", " ", body)
    body = " ".join(body.split())
    return body[:limit]


def _code(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def build_cards(root: Path, out: Path) -> int:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    lines = []
    for problem in manifest["problems"]:
        tid = int(problem["id"])
        folder = root / str(tid)
        statement = (folder / "statement.md").read_text(encoding="utf-8")
        reference = next(folder.glob(f"{tid}-correct.*"), None)
        signals: set[str] = set()
        if reference is not None:
            signals |= _extract_code_signals(_code(reference))
        for candidate in sorted(folder.glob(f"{tid}-[0-9].*")):
            signals |= _extract_code_signals(_code(candidate))
        tags = [str(tag) for tag in problem.get("tags") or ()]
        keywords = list(dict.fromkeys(
            [tag.lower() for tag in tags]
            + [word.lower() for word in _tokenize(problem.get("title", ""))[:12]]
            + [word.lower() for word in _tokenize(problem.get("category", ""))[:8]]
        ))
        lines.append(json.dumps({
            "id": f"custom_cf_{problem['problem_id'].lower().replace('-', '_')}",
            "category": "bug",
            "title": f"{problem.get('title', '')} — {problem.get('category', '')} ({problem.get('rating', '')})",
            "hint": _statement_hint(statement),
            "keywords": keywords,
            "code_tokens": sorted(signals)[:24],
            "scenario": str(problem.get("category", "")),
            "vulnerability_class": "custom_precedent",
        }, ensure_ascii=False))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def train(db_path: Path, root: Path, bench: Path, top_k: int = 3) -> dict:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    meta = {int(p["id"]): p for p in manifest["problems"]}
    rows = {}
    if bench.is_file():
        for line in bench.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                row = json.loads(line)
                rows[int(row["tid"])] = row
    db = RagDB(db_path)
    trained = 0
    try:
        for tid, row in rows.items():
            hits = row.get("hits") or []
            if not hits:
                continue
            problem = meta.get(tid, {})
            folder = root / str(tid)
            statement = (folder / "statement.md").read_text(encoding="utf-8")
            reference = next(folder.glob(f"{tid}-correct.*"), None)
            ref_code = _code(reference) if reference else ""
            cards = db.search(statement, ref_code, top_k=top_k)
            ids = [card.id for card in cards]
            if not ids:
                continue
            db.record_shown(ids)
            tags = ", ".join(str(tag) for tag in problem.get("tags") or ())
            for cell in hits:
                program = folder / f"{cell}.py"
                language = "python3"
                if not program.exists():
                    program = folder / f"{cell}.cpp"
                    language = "cpp17"
                code = _code(program)
                verdict = str((row.get("verdicts") or {}).get(cell, "WA"))
                signals = sorted(_extract_code_signals(code))
                hypothesis = (
                    f"{problem.get('title', cell)}: {verdict} на структурном входе; "
                    f"категория {problem.get('category', '')}, теги {tags}"
                )
                db.record_outcome(ids, hit=True, experience={
                    "task_id": str(tid),
                    "candidate": cell,
                    "language": language,
                    "verdict": verdict,
                    "strategy": "struct_mixed",
                    "hypothesis": hypothesis,
                    "code_signals": signals[:16],
                    "witness_preview": "",
                })
                trained += 1
    finally:
        db.close()
    return {"tasks": len(rows), "hits": trained}


def main() -> int:
    parser = argparse.ArgumentParser(description="Дообучение RAG на custom-dataset")
    parser.add_argument("--dataset", type=Path, default=Path("custom-dataset"))
    parser.add_argument("--bench", type=Path, default=Path("bench_final.jsonl"))
    parser.add_argument("--db", type=Path, default=Path("work/rag.sqlite"))
    parser.add_argument("--cards-out", type=Path, default=Path("antitest/knowledge/precedents/custom_cf_cards.jsonl"))
    args = parser.parse_args()
    cards = build_cards(args.dataset, args.cards_out)
    report = train(args.db, args.dataset, args.bench)
    with RagDB(args.db) as db:
        stats = db.stats()
    print(json.dumps({"cards_written": cards, **report, "db_cards": stats.get("cards"),
                      "experiences": stats.get("experiences")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
