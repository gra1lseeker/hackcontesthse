"""Ограничения, вытащенные из текста условия: только числа и неравенства.

Система не знает о задаче ничего, кроме statement.md. Извлечённые границы
используются консервативно: нижняя граница поднимает минимум генерируемых
значений (чтобы не сыпать нулями там, где числа положительные), верхняя —
только для отчёта.
"""
from __future__ import annotations

import re

LE = r"(?:≤|<=|\\leq|\\le|\\leqslant|⩽)"
GE = r"(?:≥|>=|\\geq|\\ge|\\geqslant|⩾)"
PAIR = re.compile(r"(\d+)\s*" + LE + r"\s*[^\d\n]{0,30}?" + LE + r"\s*(\d+)")
FROM_TO = re.compile(r"от\s*(\d+)\s*до\s*(\d+)")
CAP = re.compile(
    r"(?:не превышает|не превышают|не превосходит|не превосходят|не более"
    r"|не превышающее|не превышающих)\s*\$?\s*(\d+)"
)
FLOOR = re.compile(r"(?:не менее|не меньше)\s*(\d+)")
POSITIVE = re.compile(r"положительн|натуральн", re.I)
NONNEGATIVE = re.compile(r"неотрицательн", re.I)


def normalize(statement: str) -> str:
    text = statement.replace("\\,", "").replace("\\ ", " ").replace("\u00a0", " ")
    text = text.replace("$", " ")
    text = re.sub(r"10\s*\^\s*(\d+)", lambda m: str(10 ** int(m.group(1))), text)
    text = re.sub(r"10\s*\*\*\s*(\d+)", lambda m: str(10 ** int(m.group(1))), text)
    text = re.sub(r"(\d)\s+(\d{3})\b", r"\1\2", text)
    return text


def bounds(statement: str) -> tuple[int | None, int | None]:
    text = normalize(statement)
    lows: list[int] = []
    highs: list[int] = []
    for low, high in PAIR.findall(text):
        lows.append(int(low))
        highs.append(int(high))
    for low, high in FROM_TO.findall(text):
        lows.append(int(low))
        highs.append(int(high))
    highs.extend(int(value) for value in CAP.findall(text))
    lows.extend(int(value) for value in FLOOR.findall(text))
    if POSITIVE.search(text):
        lows.append(1)
    if NONNEGATIVE.search(text):
        lows.append(0)
    low = min(lows) if lows else None
    high = max(highs) if highs else None
    return low, high


class RangeGuard:
    """Нижняя граница значений; верхняя хранится для отчёта и не отсекает входы."""

    def __init__(self, low: int | None, high: int | None):
        self.low = low
        self.high = high
        self.floor = low if low is not None and low > 0 else None

    def clip(self, value: int) -> int:
        if self.floor is not None and value < self.floor:
            return self.floor
        return value

    def __repr__(self) -> str:
        return f"RangeGuard(низ={self.low}, верх={self.high})"
