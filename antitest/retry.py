"""Повторы запросов к LLM: временный сбой (429, 5xx, обрыв сети) не должен ронять поиск."""
from __future__ import annotations

import time
from typing import Callable

MAX_ATTEMPTS = 6
BASE_DELAY_S = 2.0
MAX_DELAY_S = 60.0
MAX_WAIT_S = 120.0


class LLMUnavailable(RuntimeError):
    """LLM недоступна и повторы не помогли."""


class RoleUnavailable(LLMUnavailable):
    """Модель дополнительной роли недоступна."""


def classify(err: BaseException, network_errors: tuple = ()) -> str:
    status = getattr(err, "status_code", None)
    if too_large(err):
        return "fatal"
    if status == 429:
        return "rate"
    if isinstance(status, int) and (status >= 500 or status in (408, 409)):
        return "retry"
    if isinstance(err, (ConnectionError, TimeoutError) + tuple(network_errors)):
        return "retry"
    return "fatal"


def too_large(err: BaseException) -> bool:
    text = str(err).lower()
    return getattr(err, "status_code", None) == 413 or "request too large" in text or "reduce max_tokens" in text


def retry_after(err: BaseException) -> float | None:
    headers = getattr(getattr(err, "response", None), "headers", None)
    if not headers:
        return None
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            return max(0.0, float(value) * scale)
        except (TypeError, ValueError):
            return None
    return None


def call_with_retries(
    fn: Callable[[], str],
    *,
    network_errors: tuple = (),
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> str:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return fn()
        except Exception as err:  # noqa: BLE001
            kind = classify(err, network_errors)
            if kind == "fatal":
                raise
            hint = retry_after(err) if kind == "rate" else None
            if hint is not None and hint > MAX_WAIT_S:
                raise LLMUnavailable(f"лимит LLM исчерпан надолго (ждать {hint:.0f} с): {err}") from err
            if attempt == MAX_ATTEMPTS:
                raise LLMUnavailable(f"LLM не ответила после {MAX_ATTEMPTS} попыток: {err}") from err
            delay = max(1.0, hint) if hint is not None else min(BASE_DELAY_S * 2 ** (attempt - 1), MAX_DELAY_S)
            what = "лимит запросов" if kind == "rate" else "временный сбой"
            log(f"[LLM] {what} ({type(err).__name__}); жду {delay:.0f} с, попытка {attempt + 1}/{MAX_ATTEMPTS}")
            sleep(delay)
    raise AssertionError("unreachable")
