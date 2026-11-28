"""Гибридный RAG по большому пулу гипотез: BM25 + Code/AST-сигналы + MMR-диверсификация + ротация по раундам."""
from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class KnowledgeCard:
    id: str
    category: str  # "bug" | "tle"
    title: str
    hint: str
    keywords: tuple[str, ...] = ()
    code_tokens: tuple[str, ...] = ()
    scenario: str = ""
    vulnerability_class: str = ""


_TOKEN_RE = re.compile(r"[a-zа-яё0-9_]+", re.I)
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_DEFAULT_KB_DIR = Path(__file__).with_name("knowledge")


def _stem(tok: str) -> str:
    # Лёгкая нормализация окончаний для русского и английского без внешних библиотек
    if len(tok) > 5 and any("\u0400" <= ch <= "\u04ff" for ch in tok):
        return tok[:5]
    return tok


def _tokenize(text: str) -> list[str]:
    expanded = _CAMEL_RE.sub(r"\1 \2", text).replace("_", " ")
    raw = _TOKEN_RE.findall(expanded.lower())
    return [_stem(t) for t in raw if len(t) >= 2]


def _extract_code_signals(code: str) -> set[str]:
    """Извлекает точные синтаксические/AST-признаки из Python и C++ кода."""
    signals: set[str] = set()
    low = code.lower()
    for token in (
        "unordered_map", "unordered_set", "gp_hash_table", "multiset", "priority_queue",
        "endl", "int_max", "llong_min", "1e9", "1<<", "1 <<", ".size() - 1", ".erase(",
        "double", "float", "sqrt", "pow", "abs", "memset", "lower_bound", "upper_bound",
        "bisect", "heapq", "deque", "lru_cache", "gcd", "__gcd", "split(' ')", "split(\" \")",
        "sys.setrecursionlimit", "dfs", "bfs", "dijkstra", "spfa", "quicksort", "qsort",
    ):
        if token in low:
            signals.add(token)

    if re.search(r"\bint\b", code):
        signals.add("int")
    if "//" in code:
        signals.add("//")
    if "%" in code:
        signals.add("%")
    if "*" in code:
        signals.add("*")
    if "+=" in code:
        signals.add("+=")
    if "==" in code:
        signals.add("==")
    if re.search(r"\bsort(?:ed)?\b", low):
        signals.add("sort")
    if re.search(r"\bfor\b[\s\S]{0,200}\bfor\b|\bwhile\b[\s\S]{0,200}\bwhile\b", low):
        signals.add("nested_loops")

    # Python AST для точных структурных признаков
    try:
        tree = ast.parse(code)
    except SyntaxError:
        tree = None
    if tree is not None:
        func_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in func_names:
                signals.add("recursion")
            if isinstance(node, ast.Subscript):
                signals.add("subscript")
    return signals


def load_knowledge_base(kb_dirs: tuple[Path, ...] = (_DEFAULT_KB_DIR,)) -> tuple[KnowledgeCard, ...]:
    """Загружает все .jsonl файлы из директорий базы знаний (дедупликация по id)."""
    seen_ids: set[str] = set()
    cards: list[KnowledgeCard] = []
    for directory in kb_dirs:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                cid = str(raw["id"])
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                cards.append(
                    KnowledgeCard(
                        id=cid,
                        category=str(raw.get("category", "bug")),
                        title=str(raw["title"]),
                        hint=str(raw["hint"]),
                        keywords=tuple(str(x) for x in raw.get("keywords", ())),
                        code_tokens=tuple(str(x) for x in raw.get("code_tokens", ())),
                        scenario=str(raw.get("scenario", "")),
                        vulnerability_class=str(raw.get("vulnerability_class", "")),
                    )
                )
    return tuple(cards)


class HypothesisRetriever:
    """Okapi BM25 + Code/AST matcher + MMR диверсификация поверх JSONL-пула гипотез."""

    def __init__(self, cards: tuple[KnowledgeCard, ...] | None = None):
        self.cards: tuple[KnowledgeCard, ...] = cards if cards is not None else load_knowledge_base()
        self._doc_tokens: list[Counter[str]] = []
        self._doc_token_sets: list[set[str]] = []
        self._doc_lens: list[int] = []
        self._idf: dict[str, float] = {}
        self._avg_len: float = 1.0
        self._build_index()

    def _build_index(self) -> None:
        df: Counter[str] = Counter()
        for card in self.cards:
            full = f"{card.title} {card.hint} {' '.join(card.keywords)} {' '.join(card.code_tokens)} {card.scenario}"
            toks = _tokenize(full)
            cnt = Counter(toks)
            self._doc_tokens.append(cnt)
            self._doc_token_sets.append(set(cnt))
            self._doc_lens.append(len(toks))
            for term in cnt:
                df[term] += 1
        n_docs = max(1, len(self.cards))
        self._avg_len = sum(self._doc_lens) / n_docs if self._doc_lens else 1.0
        for term, freq in df.items():
            self._idf[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))

    def _bm25(self, query_terms: list[str], idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        doc_cnt = self._doc_tokens[idx]
        dl = self._doc_lens[idx]
        score = 0.0
        for term in query_terms:
            tf = doc_cnt.get(term, 0)
            if not tf:
                continue
            idf = self._idf.get(term, 0.0)
            denom = tf + k1 * (1.0 - b + b * dl / max(1.0, self._avg_len))
            score += idf * (tf * (k1 + 1.0)) / denom
        return score

    def _code_bonus(self, card: KnowledgeCard, code: str, signals: set[str]) -> float:
        bonus = 0.0
        code_low = code.lower()
        for tok in card.code_tokens:
            tl = tok.lower()
            if tl in signals:
                bonus += 2.2
            elif len(tl) >= 3 and tl in code_low:
                bonus += 1.5
        if "nested_loops" in signals and card.category == "tle":
            bonus += 1.0
        if "recursion" in signals and ("recurs" in card.id or "bamboo" in card.hint.lower()):
            bonus += 2.0
        return bonus

    def retrieve(
        self,
        statement: str,
        candidate_code: str,
        *,
        top_k: int = 6,
        exclude_ids: set[str] | frozenset[str] = frozenset(),
        mmr_lambda: float = 0.72,
    ) -> list[KnowledgeCard]:
        """Возвращает топ-K релевантных и разнообразных гипотез (BM25 + код-сигналы + MMR)."""
        if not self.cards:
            return []
        signals = _extract_code_signals(candidate_code)
        query_terms = _tokenize(f"{statement} {candidate_code} {' '.join(signals)}")
        stmt_low = statement.lower()

        raw_scores: list[tuple[int, float]] = []
        for idx, card in enumerate(self.cards):
            if card.id in exclude_ids:
                continue
            bm25 = self._bm25(query_terms, idx)
            c_bonus = self._code_bonus(card, candidate_code, signals)
            kw_bonus = sum(1.1 for kw in card.keywords if kw.lower() in stmt_low)
            total = bm25 + c_bonus + kw_bonus
            if total > 0:
                raw_scores.append((idx, total))

        if not raw_scores:
            return [c for c in self.cards if c.id not in exclude_ids][:top_k]

        max_score = max(s for _, s in raw_scores) or 1.0
        pool = [(idx, s / max_score) for idx, s in sorted(raw_scores, key=lambda x: -x[1])[: max(30, top_k * 5)]]

        selected: list[int] = []
        remaining = list(pool)
        while remaining and len(selected) < top_k:
            best_pos = 0
            best_mmr = -1e9
            for pos, (idx, rel) in enumerate(remaining):
                if not selected:
                    mmr = rel
                else:
                    toks_i = self._doc_token_sets[idx]
                    max_sim = max(
                        len(toks_i & self._doc_token_sets[s_idx]) / max(1, len(toks_i | self._doc_token_sets[s_idx]))
                        for s_idx in selected
                    )
                    mmr = mmr_lambda * rel - (1.0 - mmr_lambda) * max_sim
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_pos = pos
            chosen_idx, _ = remaining.pop(best_pos)
            selected.append(chosen_idx)

        return [self.cards[idx] for idx in selected]


_DEFAULT_RETRIEVER: HypothesisRetriever | None = None


def get_retriever() -> HypothesisRetriever:
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None:
        _DEFAULT_RETRIEVER = HypothesisRetriever()
    return _DEFAULT_RETRIEVER


def retrieve(
    statement: str,
    candidate_code: str,
    *,
    top_k: int = 6,
    exclude_ids: set[str] | frozenset[str] = frozenset(),
    db_path: Path | None = None,
) -> list[KnowledgeCard]:
    import os

    resolved = db_path
    if resolved is None and os.environ.get("ANTITEST_RAG_DB"):
        resolved = Path(os.environ["ANTITEST_RAG_DB"])
    if resolved is not None:
        from .rag_db import RagDB

        with RagDB(resolved) as db:
            return db.search(statement, candidate_code, top_k=top_k, exclude_ids=exclude_ids)
    return get_retriever().retrieve(statement, candidate_code, top_k=top_k, exclude_ids=exclude_ids)


def format_hints(cards: list[KnowledgeCard]) -> str:
    if not cards:
        return "Специфических паттернов не найдено."
    return "\n".join(f"- [{c.id} | {c.category.upper()}] {c.title}: {c.hint}" for c in cards)
