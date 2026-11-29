"""Универсальный Delta Debugging shrinker (минимизация WA/RE контрпримеров через OracleAgent)."""
from __future__ import annotations

import re
import time

from .models import Program
from .oracle import OracleAgent

_INT_RE = re.compile(r"-?\d+")


def _candidate_shrinks(text: str) -> list[str]:
    """Генерирует более короткие/простые варианты входа без знания формата (валидность проверит OracleAgent)."""
    variants: list[str] = []
    lines = text.splitlines()

    # 1. Если первая строка — одно число n, а ниже n строк, пробуем урезать n пополам (ddmin)
    if len(lines) >= 4:
        first_toks = lines[0].split()
        if len(first_toks) == 1 and first_toks[0].isdigit():
            n = int(first_toks[0])
            body = lines[1:]
            if n == len(body) and n >= 2:
                half = n // 2
                for sub in (body[:half], body[half:], body[:-1]):
                    if sub:
                        variants.append(f"{len(sub)}\n" + "\n".join(sub) + "\n")
            elif len(body) == 1:
                arr = body[0].split()
                if n == len(arr) and n >= 2:
                    half = n // 2
                    for sub in (arr[:half], arr[half:], arr[:-1]):
                        if sub:
                            variants.append(f"{len(sub)}\n" + " ".join(sub) + "\n")
        elif len(lines) >= 3:
            # Пробуем выкинуть половину или последнюю строку (для задач без явного n)
            half_l = len(lines) // 2
            variants.append("\n".join(lines[:half_l]) + "\n")
            variants.append("\n".join(lines[:-1]) + "\n")

    # 2. Уменьшаем крупные числа к 0, 1, x // 2 (не трогаем первую строку-счётчик)
    matches = list(_INT_RE.finditer(text))
    start_idx = 1 if (len(lines) >= 2 and len(lines[0].split()) == 1 and lines[0].strip().isdigit()) else 0
    for m in matches[start_idx : start_idx + 12]:
        val = int(m.group(0))
        if abs(val) <= 2:
            continue
        for target in (0, 1, val // 2):
            if abs(target) < abs(val):
                variants.append(text[: m.start()] + str(target) + text[m.end() :])
    return list(dict.fromkeys(v for v in variants if v and len(v) <= len(text)))


def shrink_witness(
    witness: str,
    verdict: str,
    oracle: OracleAgent,
    candidate: Program,
    *,
    max_steps: int = 12,
    max_seconds: float = 3.0,
) -> str:
    """Сжимает подтверждённый WA/RE контрпример, сохраняя валидность и точный вердикт (TLE не сжимает)."""
    if verdict not in {"WA", "RE"}:
        return witness
    if len(witness) <= 20 or len(witness) > 16384:
        return witness

    best = witness
    tried: set[str] = {witness}
    steps = 0
    deadline = time.monotonic() + max_seconds

    while steps < max_steps and time.monotonic() < deadline:
        improved = False
        for cand_in in _candidate_shrinks(best):
            if steps >= max_steps or time.monotonic() >= deadline:
                break
            if cand_in in tried:
                continue
            tried.add(cand_in)
            steps += 1
            j = oracle.judge(cand_in, candidate)
            if j.verdict != verdict:
                continue
            oracle.evict(cand_in)
            confirm = oracle.judge(cand_in, candidate)
            if confirm.verdict == verdict:
                best = cand_in
                improved = True
                break
        if not improved:
            break
    return best
