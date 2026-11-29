"""Персистентная SQLite + FTS5 база знаний и опыта для гибридного RAG."""
from __future__ import annotations

import gzip
import json
import re
import sqlite3
import time
from pathlib import Path

from .rag import (
    _DEFAULT_KB_DIR,
    KnowledgeCard,
    _extract_code_signals,
    _tokenize,
    load_knowledge_base,
)

_FTS_WORD_RE = re.compile(r"[a-zа-яё0-9_]{2,}", re.I)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cards (
    id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    hint TEXT NOT NULL,
    keywords TEXT NOT NULL DEFAULT '[]',
    code_tokens TEXT NOT NULL DEFAULT '[]',
    scenario TEXT NOT NULL DEFAULT '',
    vulnerability_class TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'kb',
    created_at REAL NOT NULL DEFAULT 0
);

CREATE VIRTUAL TABLE IF NOT EXISTS cards_fts USING fts5(
    id UNINDEXED,
    title,
    hint,
    keywords,
    code_tokens,
    scenario,
    vulnerability_class,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS card_stats (
    card_id TEXT PRIMARY KEY,
    shown_count INTEGER NOT NULL DEFAULT 0,
    hit_count INTEGER NOT NULL DEFAULT 0,
    last_used_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS experiences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    candidate TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT '',
    verdict TEXT NOT NULL,
    strategy TEXT NOT NULL,
    hypothesis TEXT NOT NULL DEFAULT '',
    code_signals TEXT NOT NULL DEFAULT '[]',
    witness_preview TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
"""


def _fts_query(text: str, max_terms: int = 24) -> str:
    seen: list[str] = []
    seen_set: set[str] = set()
    for m in _FTS_WORD_RE.finditer(text.lower()):
        w = m.group(0)
        if w in seen_set or w in {"and", "or", "not", "near"}:
            continue
        seen_set.add(w)
        seen.append(f'"{w}"')
        if len(seen) >= max_terms:
            break
    return " OR ".join(seen)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class RagDB:
    """SQLite + FTS5 хранилище карточек STAB/CP/CF и накопленного опыта взломов."""

    def __init__(self, path: Path, *, auto_sync: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        if auto_sync and self.count_cards() == 0:
            self.sync_knowledge_dir()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "RagDB":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def count_cards(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS c FROM cards").fetchone()
        return int(row["c"]) if row else 0

    def upsert_card(self, card: KnowledgeCard, *, source: str = "kb") -> None:
        kw_json = json.dumps(list(card.keywords), ensure_ascii=False)
        ct_json = json.dumps(list(card.code_tokens), ensure_ascii=False)
        kw_text = " ".join(card.keywords)
        ct_text = " ".join(card.code_tokens)
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO cards (id, category, title, hint, keywords, code_tokens, scenario, vulnerability_class, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    category=excluded.category,
                    title=excluded.title,
                    hint=excluded.hint,
                    keywords=excluded.keywords,
                    code_tokens=excluded.code_tokens,
                    scenario=excluded.scenario,
                    vulnerability_class=excluded.vulnerability_class,
                    source=excluded.source
                """,
                (
                    card.id,
                    card.category,
                    card.title,
                    card.hint,
                    kw_json,
                    ct_json,
                    card.scenario,
                    card.vulnerability_class,
                    source,
                    time.time(),
                ),
            )
            self.conn.execute("DELETE FROM cards_fts WHERE id = ?", (card.id,))
            self.conn.execute(
                """
                INSERT INTO cards_fts (id, title, hint, keywords, code_tokens, scenario, vulnerability_class)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (card.id, card.title, card.hint, kw_text, ct_text, card.scenario, card.vulnerability_class),
            )

    def sync_knowledge_dir(self, kb_dir: Path = _DEFAULT_KB_DIR) -> int:
        cards = load_knowledge_base((kb_dir,))
        for card in cards:
            self.upsert_card(card, source="kb")
        total = len(cards)
        precedents = kb_dir / "precedents"
        if precedents.is_dir():
            for card in load_knowledge_base((precedents,)):
                self.upsert_card(card, source="custom_precedent")
                total += 1
        if kb_dir.is_dir():
            for gz_path in sorted(kb_dir.glob("*.jsonl.gz")):
                total += self.ingest_cards_jsonl_gz(gz_path)
        return total

    def ingest_cards_jsonl_gz(self, path: Path) -> int:
        """Загружает упакованную базу карточек (.jsonl.gz) без внешних зависимостей (для Git / офлайн-жюри)."""
        if not path.is_file():
            return 0
        added = 0
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    continue
                card = KnowledgeCard(
                    id=str(raw["id"]),
                    category=str(raw.get("category", "bug")),
                    title=str(raw["title"]),
                    hint=str(raw["hint"]),
                    keywords=tuple(str(x) for x in raw.get("keywords", ())),
                    code_tokens=tuple(str(x) for x in raw.get("code_tokens", ())),
                    scenario=str(raw.get("scenario", "")),
                    vulnerability_class=str(raw.get("vulnerability_class", "")),
                )
                self.upsert_card(card, source=str(raw.get("source", f"gz:{path.name}")))
                added += 1
        return added

    def ingest_codecontests_corpus(self, path: Path, *, max_cards: int = 2500) -> int:
        """Индексирует тысячи реальных задач Codeforces из JSONL (fetch-corpus codecontests/codecontests-plus)."""
        if not path.is_file():
            return 0
        from .datasets import load as load_dataset

        added = 0
        for task in load_dataset(path):
            if added >= max_cards:
                break
            if not task.candidates:
                continue
            tags = [str(t) for t in (task.metadata.get("tags") or ()) if str(t).strip()]
            title = str(task.metadata.get("title") or task.id)
            sig_counts: dict[str, int] = {}
            langs: set[str] = set()
            for cand in task.candidates[:5]:
                langs.add(cand.language)
                for sig in _extract_code_signals(cand.code):
                    sig_counts[sig] = sig_counts.get(sig, 0) + 1
            top_signals = tuple(k for k, _ in sorted(sig_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:12])
            stmt_snippet = re.sub(r"\s+", " ", task.statement).strip()[:220]
            sample_preview = ""
            for s in task.seeds:
                if s.official and s.origin in {"public_tests", "sample"}:
                    sample_preview = s.input.strip().replace("\n", "\\n")[:100]
                    break
            cid = f"cfcorp_{re.sub(r'[^a-z0-9_]+', '_', task.id.lower())}"
            is_tle_hint = bool(re.search(r"10\^[56789]|200000|100000", task.statement)) and any(
                s in top_signals for s in ("nested_loops", "unordered_map", "unordered_set", "recursion", "endl")
            )
            hint_parts = [f"Похожая задача CF ({title}; теги: {', '.join(tags) or 'general'}; TL {task.limits.time_ms}мс)."]
            if top_signals:
                hint_parts.append(f"Типичные сигналы в багнутых решениях ({'/'.join(sorted(langs))}): {', '.join(top_signals[:8])}.")
            if sample_preview:
                hint_parts.append(f"Формат входа: {sample_preview}")
            hint_parts.append(f"Контекст: {stmt_snippet}")
            kw = tuple(dict.fromkeys([*tags, *langs, *_tokenize(title)[:10], *_tokenize(stmt_snippet)[:14]]))
            card = KnowledgeCard(
                id=cid,
                category="tle" if is_tle_hint else "bug",
                title=f"CF прецедент: {title}" + (f" [{', '.join(tags[:3])}]" if tags else ""),
                hint=" ".join(hint_parts),
                keywords=kw,
                code_tokens=top_signals,
                scenario="cf_corpus",
                vulnerability_class=tags[0] if tags else "cf_problem",
            )
            self.upsert_card(card, source="cf_corpus")
            added += 1
        return added

    def export_precedents_gz(self, out_path: Path, *, sources: tuple[str, ...] = ("cf_corpus",), limit: int = 3000) -> int:
        """Экспортирует прецедентные карточки из БД в компактный .jsonl.gz для Git (офлайн-работа на компе жюри)."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        placeholders = ",".join("?" for _ in sources)
        rows = self.conn.execute(
            f"SELECT * FROM cards WHERE source IN ({placeholders}) OR source LIKE 'cf_hacks:%' ORDER BY id LIMIT ?",
            (*sources, limit),
        ).fetchall()
        written = 0
        with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=9) as fh:
            for r in rows:
                obj = {
                    "id": r["id"],
                    "category": r["category"],
                    "title": r["title"],
                    "hint": r["hint"],
                    "keywords": json.loads(r["keywords"]),
                    "code_tokens": json.loads(r["code_tokens"]),
                    "scenario": r["scenario"],
                    "vulnerability_class": r["vulnerability_class"],
                    "source": r["source"],
                }
                fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
                written += 1
        return written

    def ingest_train_verified(self, path: Path) -> int:
        """Импортирует подтверждённые кейсы из train.verified.jsonl в БД как experience-карточки."""
        if not path.is_file():
            return 0
        added = 0
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            verdict = str(row.get("verdict", "")).upper()
            if verdict not in {"WA", "RE", "TLE_LOCAL", "TLE"}:
                continue
            task_id = str(row.get("task", f"train_{idx}"))
            group = str(row.get("group", "general"))
            strategy = str(row.get("strategy", "local"))
            code = str(row.get("candidate_excerpt", ""))
            inp = str(row.get("input", "")).strip().replace("\n", "\\n")[:140]
            signals = sorted(_extract_code_signals(code))
            terms = [str(t) for t in (row.get("terms") or []) if len(str(t)) >= 2][:20]
            cid = f"train_{re.sub(r'[^a-z0-9_]+', '_', task_id.lower())}_{str(row.get('candidate', idx))[:8]}"
            card = KnowledgeCard(
                id=cid,
                category="tle" if "TLE" in verdict else "bug",
                title=f"Опыт ({group}/{verdict}): {task_id}",
                hint=(
                    f"Подтверждённый {verdict} (стратегия {strategy}) на похожей задаче ({group}). "
                    f"Пример сработавшего входа: {inp}"
                ),
                keywords=tuple(dict.fromkeys([group, verdict.lower(), strategy, *terms])),
                code_tokens=tuple(signals),
                scenario=group,
                vulnerability_class=f"verified_{verdict.lower()}",
            )
            self.upsert_card(card, source=f"train:{path.name}")
            added += 1
        return added

    def ingest_report(self, path: Path) -> int:
        """Извлекает подтверждённые гипотезы из work/*/report.json в БД RAG."""
        if not path.is_file():
            return 0
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return 0
        added = 0
        for row in data.get("results", []):
            verdict = str(row.get("status", "")).upper()
            hyp = str(row.get("hypothesis", "")).strip()
            if verdict not in {"WA", "RE", "TLE_LOCAL"} or not hyp:
                continue
            task_id = str(row.get("task_id", "unknown"))
            cand = str(row.get("candidate", "cand"))
            strat = str(row.get("strategy", "wave3"))
            inp = str(row.get("input", "")).strip().replace("\n", "\\n")[:120]
            cid = f"exp_{re.sub(r'[^a-z0-9_]+', '_', cand.lower())}_{verdict.lower()}"
            card = KnowledgeCard(
                id=cid,
                category="tle" if "TLE" in verdict else "bug",
                title=f"Успешная гипотеза ({verdict}, {task_id})",
                hint=f"{hyp} (пример входа: {inp})" if inp else hyp,
                keywords=tuple(dict.fromkeys(_tokenize(hyp)[:16])),
                code_tokens=(),
                scenario=strat,
                vulnerability_class=f"report_{verdict.lower()}",
            )
            self.upsert_card(card, source=f"report:{path.parent.name}")
            added += 1
        return added

    def ingest_cf_hacks(self, path: Path) -> int:
        """Импортирует успешные хаки Codeforces из tools/cf-hacks/cf_hacks.py JSONL."""
        if not path.is_file():
            return 0
        added = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("verdict") != "HACK_SUCCESSFUL":
                continue
            hack_id = str(row.get("hack_id", added))
            pname = str(row.get("problem_name") or f"CF {row.get('contest_id')}{row.get('problem_index')}")
            code = str(row.get("source") or "")
            signals = sorted(_extract_code_signals(code))
            inp = str(row.get("test_input") or "").strip().replace("\n", "\\n")[:140]
            kind = str(row.get("test_kind", "unknown"))
            if not signals and not inp:
                continue
            card = KnowledgeCard(
                id=f"cfhack_{hack_id}",
                category="tle" if kind == "generator" else "bug",
                title=f"CF Hack #{hack_id}: {pname}",
                hint=(
                    f"Успешный хак на Codeforces ({pname}, тип {kind}). "
                    + (f"Фрагмент входа: {inp}" if inp else f"Сигналы кода: {', '.join(signals[:8])}")
                ),
                keywords=tuple(dict.fromkeys(["codeforces", kind, *_tokenize(pname)[:12]])),
                code_tokens=tuple(signals),
                scenario="codeforces_hack",
                vulnerability_class="cf_hack",
            )
            self.upsert_card(card, source=f"cf_hacks:{path.name}")
            added += 1
        return added

    def record_shown(self, card_ids: list[str] | tuple[str, ...]) -> None:
        if not card_ids:
            return
        now = time.time()
        with self.conn:
            for cid in card_ids:
                self.conn.execute(
                    """
                    INSERT INTO card_stats (card_id, shown_count, hit_count, last_used_at)
                    VALUES (?, 1, 0, ?)
                    ON CONFLICT(card_id) DO UPDATE SET
                        shown_count = shown_count + 1,
                        last_used_at = excluded.last_used_at
                    """,
                    (cid, now),
                )

    def record_outcome(
        self,
        card_ids: list[str] | tuple[str, ...],
        *,
        hit: bool,
        experience: dict | None = None,
    ) -> None:
        now = time.time()
        with self.conn:
            if hit:
                for cid in card_ids:
                    self.conn.execute(
                        """
                        INSERT INTO card_stats (card_id, shown_count, hit_count, last_used_at)
                        VALUES (?, 1, 1, ?)
                        ON CONFLICT(card_id) DO UPDATE SET
                            hit_count = hit_count + 1,
                            last_used_at = excluded.last_used_at
                        """,
                        (cid, now),
                    )
            if experience is not None:
                signals = experience.get("code_signals") or []
                self.conn.execute(
                    """
                    INSERT INTO experiences (task_id, candidate, language, verdict, strategy, hypothesis, code_signals, witness_preview, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(experience.get("task_id", "")),
                        str(experience.get("candidate", "")),
                        str(experience.get("language", "")),
                        str(experience.get("verdict", "")),
                        str(experience.get("strategy", "")),
                        str(experience.get("hypothesis", ""))[:300],
                        json.dumps(list(signals), ensure_ascii=False),
                        str(experience.get("witness_preview", ""))[:200],
                        now,
                    ),
                )
        if hit and experience and str(experience.get("hypothesis", "")).strip():
            hyp = str(experience["hypothesis"]).strip()
            verdict = str(experience.get("verdict", "WA")).upper()
            cand = str(experience.get("candidate", "live"))
            cid = f"live_{re.sub(r'[^a-z0-9_]+', '_', cand.lower())}_{verdict.lower()}"
            signals = tuple(str(s) for s in (experience.get("code_signals") or ()))
            self.upsert_card(
                KnowledgeCard(
                    id=cid,
                    category="tle" if "TLE" in verdict else "bug",
                    title=f"Боевой опыт ({verdict}): {experience.get('task_id', '')}",
                    hint=hyp,
                    keywords=tuple(dict.fromkeys(_tokenize(hyp)[:16])),
                    code_tokens=signals,
                    scenario=str(experience.get("strategy", "live")),
                    vulnerability_class=f"live_{verdict.lower()}",
                ),
                source="live_experience",
            )

    @staticmethod
    def _row_to_card(row: sqlite3.Row) -> KnowledgeCard:
        return KnowledgeCard(
            id=row["id"],
            category=row["category"],
            title=row["title"],
            hint=row["hint"],
            keywords=tuple(json.loads(row["keywords"])),
            code_tokens=tuple(json.loads(row["code_tokens"])),
            scenario=row["scenario"],
            vulnerability_class=row["vulnerability_class"],
        )

    def search(
        self,
        statement: str,
        code: str = "",
        *,
        top_k: int = 5,
        exclude_ids: set[str] | frozenset[str] = frozenset(),
        category: str | None = None,
        mmr_lambda: float = 0.72,
    ) -> list[KnowledgeCard]:
        """Двухъярусный гибридный поиск: FTS5 BM25 + AST/code-сигналы + hit-rate + MMR (экспертные + CF-прецеденты)."""
        code_signals = _extract_code_signals(code)
        q_tokens = _tokenize(statement + "\n" + code)
        q_set = set(q_tokens)
        fts_q = _fts_query(statement + " " + " ".join(sorted(code_signals)))

        fts_scores: dict[str, float] = {}
        if fts_q:
            try:
                rows = self.conn.execute(
                    "SELECT id, bm25(cards_fts) AS rank FROM cards_fts WHERE cards_fts MATCH ? ORDER BY rank LIMIT 120",
                    (fts_q,),
                ).fetchall()
                for r in rows:
                    fts_scores[r["id"]] = max(0.0, -float(r["rank"]))
            except sqlite3.OperationalError:
                fts_scores = {}

        # Быстрая выборка: все экспертные карточки (~120) + только топ FTS5-совпадения из тысяч прецедентов!
        cat_clause = " AND c.category = ?" if category else ""
        cat_args: tuple = (category,) if category else ()

        expert_rows = self.conn.execute(
            "SELECT c.*, COALESCE(s.shown_count, 0) AS shown_count, COALESCE(s.hit_count, 0) AS hit_count "
            "FROM cards c LEFT JOIN card_stats s ON c.id = s.card_id "
            f"WHERE (c.source = 'kb' OR c.source = 'live_experience' OR c.source LIKE 'report:%') "
            f"AND COALESCE(c.vulnerability_class, '') != 'custom_precedent'{cat_clause}",
            cat_args,
        ).fetchall()

        precedent_rows: list[sqlite3.Row] = []
        if fts_scores:
            fts_ids = [cid for cid in fts_scores if cid not in exclude_ids]
            if fts_ids:
                ph = ",".join("?" for _ in fts_ids)
                precedent_rows = self.conn.execute(
                    "SELECT c.*, COALESCE(s.shown_count, 0) AS shown_count, COALESCE(s.hit_count, 0) AS hit_count "
                    "FROM cards c LEFT JOIN card_stats s ON c.id = s.card_id "
                    f"WHERE c.id IN ({ph}) AND (NOT (c.source = 'kb' OR c.source = 'live_experience' OR c.source LIKE 'report:%') "
                    f"OR c.vulnerability_class = 'custom_precedent'){cat_clause}",
                    (*fts_ids, *cat_args),
                ).fetchall()

        def score_pool(rows: list[sqlite3.Row]) -> list[tuple[float, KnowledgeCard, set[str]]]:
            out: list[tuple[float, KnowledgeCard, set[str]]] = []
            low_code = code.lower()
            for row in rows:
                cid = row["id"]
                if cid in exclude_ids:
                    continue
                card = self._row_to_card(row)
                score = fts_scores.get(cid, 0.0)
                if card.code_tokens and code_signals:
                    matched_code = sum(1 for ct in card.code_tokens if ct.lower() in code_signals or ct.lower() in low_code)
                    score += 2.2 * matched_code
                if card.keywords:
                    matched_kw = sum(1 for kw in card.keywords if any(tok in q_set for tok in _tokenize(kw)))
                    score += 1.1 * matched_kw
                shown = int(row["shown_count"])
                hits = int(row["hit_count"])
                if shown > 0:
                    score += 1.5 * ((hits + 0.5) / (shown + 2.0) - 0.25)
                card_toks = set(_tokenize(f"{card.title} {card.hint} {' '.join(card.keywords)}"))
                out.append((score, card, card_toks))
            out.sort(key=lambda item: (-item[0], item[1].id))
            return out

        def pick_mmr(
            scored: list[tuple[float, KnowledgeCard, set[str]]],
            limit: int,
            selected: list[KnowledgeCard],
            selected_toks: list[set[str]],
            used: set[str],
        ) -> None:
            if not scored or limit <= 0:
                return
            top_score = scored[0][0] if scored[0][0] > 0 else 1.0
            cands = scored[: max(limit * 5, 25)]
            added_here = 0
            while added_here < limit:
                best_item = None
                best_mmr = -1e9
                for raw_score, card, toks in cands:
                    if card.id in used:
                        continue
                    rel = raw_score / top_score
                    max_sim = max((_jaccard(toks, st) for st in selected_toks), default=0.0)
                    mmr = mmr_lambda * rel - (1.0 - mmr_lambda) * max_sim
                    if mmr > best_mmr:
                        best_mmr = mmr
                        best_item = (card, toks)
                if best_item is None:
                    break
                selected.append(best_item[0])
                selected_toks.append(best_item[1])
                used.add(best_item[0].id)
                added_here += 1

        expert_scored = score_pool(expert_rows)
        prec_scored = score_pool(precedent_rows)

        # Резервируем слоты: до 1–2 релевантных CF-прецедентов, остальные — проверенные экспертные карточки STAB/CP/CF
        prec_slots = (1 if top_k <= 5 else 2) if (prec_scored and top_k >= 3) else 0
        expert_slots = top_k - prec_slots

        selected: list[KnowledgeCard] = []
        selected_toks: list[set[str]] = []
        used: set[str] = set()
        pick_mmr(expert_scored, expert_slots, selected, selected_toks, used)
        pick_mmr(prec_scored, prec_slots, selected, selected_toks, used)
        if len(selected) < top_k:
            pick_mmr(expert_scored, top_k - len(selected), selected, selected_toks, used)
        if len(selected) < top_k:
            pick_mmr(prec_scored, top_k - len(selected), selected, selected_toks, used)
        return selected

    def stats(self) -> dict:
        total = self.count_cards()
        by_source = {
            r["source"]: int(r["c"])
            for r in self.conn.execute("SELECT source, COUNT(*) AS c FROM cards GROUP BY source ORDER BY c DESC").fetchall()
        }
        by_cat = {
            r["category"]: int(r["c"])
            for r in self.conn.execute("SELECT category, COUNT(*) AS c FROM cards GROUP BY category ORDER BY c DESC").fetchall()
        }
        exp_row = self.conn.execute("SELECT COUNT(*) AS c FROM experiences").fetchone()
        top_hits = [
            {"id": r["card_id"], "hits": int(r["hit_count"]), "shown": int(r["shown_count"]), "title": r["title"]}
            for r in self.conn.execute(
                "SELECT s.card_id, s.hit_count, s.shown_count, COALESCE(c.title, s.card_id) AS title "
                "FROM card_stats s LEFT JOIN cards c ON c.id = s.card_id "
                "ORDER BY s.hit_count DESC, s.shown_count DESC LIMIT 10"
            ).fetchall()
        ]
        return {
            "db_path": str(self.path),
            "total_cards": total,
            "by_source": by_source,
            "by_category": by_cat,
            "experiences": int(exp_row["c"]) if exp_row else 0,
            "top_cards": top_hits,
        }
