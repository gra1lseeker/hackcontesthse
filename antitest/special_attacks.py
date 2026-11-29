"""Спец-детекторы уязвимостей и генераторы атак (идеи CodeHacker: rolling hash, GCC anti-hash, sort <=)."""
from __future__ import annotations

import random
import re


_UNORDERED_RE = re.compile(r"\bunordered_(?:map|set)\b")
_CUSTOM_HASH_RE = re.compile(r"splitmix64|chrono::steady_clock|custom_hash|fixed_random", re.I)
_SORT_NONSTRICT_RE = re.compile(r"\bsort\s*\([^;]{0,300}(?:<=|>=)", re.S)
_POLY_MOD_RE = re.compile(r"\b(1000000007|1000000009|998244353|1000000000\s*\+\s*7|1000000000\s*\+\s*9|1e9\s*\+\s*7|1e9\s*\+\s*9)\b")
_POLY_BASE_RE = re.compile(r"\b(29|31|37|53|131|137|239|257|311|911382323)\b")
_HASH_NAME_RE = re.compile(r"\b(?:hash|hsh|pref_h|poly|p_pow|pow_p)\w*\b", re.I)


def thue_morse_pair(length: int = 2048, chars: tuple[str, str] = ("a", "b")) -> tuple[str, str]:
    """Пара строк длины 2^k, дающая коллизию для любого полиномиального хэша по модулю 2^64 (unsigned long long)."""
    a, b = chars
    s1, s2 = [a], [b]
    while len(s1) < length:
        prev1, prev2 = list(s1), list(s2)
        s1.extend(prev2)
        s2.extend(prev1)
    return "".join(s1[:length]), "".join(s2[:length])


def birthday_hash_collision(
    base: int,
    mod: int,
    *,
    length: int = 12,
    alphabet: str = "abcdefghijklmnopqrstuvwxyz",
    max_attempts: int = 120000,
    seed: int = 0,
) -> tuple[str, str] | None:
    """Быстрый поиск коллизии полиномиального хэша (birthday attack) для малых/средних модулей."""
    if mod <= 1 or mod > 2_000_000_000:
        return None
    rng = random.Random(seed)
    seen: dict[int, str] = {}
    for _ in range(max_attempts):
        s = "".join(rng.choice(alphabet) for _ in range(length))
        h = 0
        for ch in s:
            h = (h * base + (ord(ch) - ord("a") + 1)) % mod
        prev = seen.get(h)
        if prev is not None and prev != s:
            return prev, s
        seen[h] = s
    return None


def diagnose_code_vulnerabilities(code: str, language: str = "") -> list[str]:
    """Бесплатная (0 токенов) спец-диагностика кода кандидата для инъекции в промпт TLE/аналитика."""
    notes: list[str] = []

    if _UNORDERED_RE.search(code) and not _CUSTOM_HASH_RE.search(code):
        notes.append(
            "[ANTI-HASH GCC] Обнаружен std::unordered_map/unordered_set без кастомного хэша (splitmix64). "
            "Для TLE генерируй N максимального размера из чисел вида k * 107897 или k * 126271 (либо k * 262147) — все ключи упадут в один бакет (O(N^2))."
        )

    if _SORT_NONSTRICT_RE.search(code) or (
        "sort(" in code and re.search(r"return\s+[^;]{1,80}(?:<=|>=)\s*[^;]{1,80};", code)
    ):
        notes.append(
            "[SORT UB] В коде есть sort() и нестрогое сравнение <= / >= в компараторе! "
            "C++ std::sort (introsort) падает с RE/SEGV или зацикливается, если подать >= 32 ОДИНАКОВЫХ элементов/строк (N > 16)."
        )

    if _HASH_NAME_RE.search(code):
        if re.search(r"unsigned\s+long\s+long|\buint64_t\b|\bull\b", code) and not _POLY_MOD_RE.search(code):
            notes.append(
                "[ROLLING HASH 2^64] Обнаружен полиномиальный хэш по модулю 2^64 (unsigned long long без явного простого модуля). "
                "Строки Туэ–Морса длины 2048 ('abbabaab...' и её инверсия 'baababba...') гарантированно дают точную коллизию!"
            )
        else:
            mods = _POLY_MOD_RE.findall(code)
            bases = _POLY_BASE_RE.findall(code)
            if len(set(mods)) == 1:
                notes.append(
                    f"[SINGLE POLY HASH] Обнаружен одинарный полиномиальный хэш (модуль {mods[0]}"
                    + (f", база {bases[0]}" if bases else "")
                    + "). Для коллизии или birthday-атаки подай много (~50 000) случайных строк длины 10–15 или одинаковых префиксов."
                )

    if language == "cpp17" and re.search(r"\bcin\b", code) and "sync_with_stdio" not in code:
        notes.append(
            "[SLOW IO] C++ использует std::cin без ios::sync_with_stdio(false)/cin.tie(nullptr) — на входе 10^5–10^6 чисел возможен TLE."
        )

    if re.search(r"std::(?:lower|upper)_bound\s*\(\s*\w+\.begin\(\)", code) and re.search(r"\b(?:multi)?set<|\bmap<", code):
        notes.append(
            "[SET LINEAR LOWER_BOUND] Обнаружен std::lower_bound/upper_bound(s.begin(), s.end(), x) на std::set/map — "
            "это работает за O(N) вместо O(log N)! Подай максимальное N и максимальное число запросов."
        )

    if re.search(r"\bbisect\.insort\b|\.insert\s*\(\s*0\s*,", code):
        notes.append(
            "[PYTHON O(N^2) LIST INSERT] Обнаружен bisect.insort / list.insert(0, ...) в цикле — это O(N^2) сдвигов списка ТОЛЬКО при вставке в НАЧАЛО! "
            "Для гарантированного TLE подай МАКСИМАЛЬНОЕ N из условия с СТРОГО УБЫВАЮЩИМИ ключами (но сохраняя a < b для интервалов, например lo = 2*(N-i), hi = lo + 1 — возрастающие ключи вставляются в конец за O(1)!)."
        )

    if re.search(r"\bsetprecision\s*\(\s*\d+\s*\)", code) and "fixed" not in code:
        notes.append(
            "[FLOAT PRECISION WITHOUT FIXED] C++ использует setprecision(k) БЕЗ std::fixed (печатает k значащих цифр, а не k знаков после запятой)! "
            "Подай крайние координаты/числа, чтобы ответ был большим (>= 1000) с дробной частью — точность после запятой упадёт ниже 10^-6 (WA)."
        )

    m_bound = re.search(r"\b(?:right|rb|hi|r)\s*=\s*(\d{3,6})\b", code)
    if m_bound and re.search(r"\bwhile\b|\bbin", code):
        notes.append(
            f"[BINSEARCH UPPER BOUND] В двоичном поиске задана фиксированная верхняя граница ({m_bound.group(0)}). "
            "Проверь, может ли истинный ответ превысить её на максимально удалённых/крайних координатах (например (-max, -max) и (max, max))!"
        )

    m_win = re.search(r"min\s*\(\s*\w+\s*,\s*\w+\s*\+\s*(\d{2,5})\s*\)", code)
    if m_win:
        notes.append(
            f"[BOUNDED WINDOW HEURISTIC] Вложенный цикл ограничен окном длины {m_win.group(1)} ({m_win.group(0)}). "
            f"Сразу две атаки: (1) TLE при максимальном N (N * {m_win.group(1)} операций); (2) WA, если оптимальный отрезок длиннее {m_win.group(1)}."
        )

    return notes
