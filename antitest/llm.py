"""OpenAI-совместимый клиент LLM с ретраями, управлением thinking-режимом Qwen и учётом токенов."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from .retry import LLMUnavailable, call_with_retries

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - опционально, можно задать env напрямую
    def load_dotenv(*_args, **_kwargs):
        return False

try:
    from openai import APIConnectionError, OpenAI
except ImportError:  # pragma: no cover - проверяется при первом реальном вызове
    APIConnectionError = ConnectionError  # type: ignore[misc, assignment]
    OpenAI = None  # type: ignore[misc, assignment]


DEFAULTS_FILE = Path(__file__).with_name("llm_defaults.cfg")
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
PREFILL_RE = re.compile(r"^\s*<think>\s*</think>\s*")
NO_THINK_SUFFIX = "\n/no_think"
PREFILL_TEXT = "<think>\n\n</think>\n\n"
THINKING_BODY_KEYS = ("chat_template_kwargs", "continue_final_message", "add_generation_prompt")
ROLE_FIELDS = ("calls", "prompt", "completion", "reasoning", "seconds", "reasoning_chars", "no_think_retries")

_ENV_LOADED = False
_LOCK = threading.Lock()
_CLIENT = None
_REJECTED_SAMPLING: set[str] = set()
_REJECTED_THINKING: set[str] = set()
_REJECTED_REASONING: set[str] = set()

USAGE: dict[str, int] = {"calls": 0, "prompt": 0, "completion": 0, "reasoning": 0}
USAGE_BY_ROLE: dict[str, dict[str, float | int]] = {}


def _env(name: str) -> str | None:
    return os.environ.get(name, "").strip() or None


def ensure_env_loaded() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    with _LOCK:
        if _ENV_LOADED:
            return
        load_dotenv()
        load_dotenv(DEFAULTS_FILE, override=False)
        os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
        os.environ.setdefault("no_proxy", os.environ["NO_PROXY"])
        _ENV_LOADED = True


def _flag(name: str) -> bool | None:
    value = (_env(name) or "").lower()
    if value in ("1", "true", "yes", "on", "да"):
        return True
    if value in ("0", "false", "no", "off", "нет"):
        return False
    return None


def _num(name: str, kind=float):
    raw = _env(name)
    if not raw:
        return None
    try:
        return kind(raw)
    except ValueError:
        return None


def base_url() -> str | None:
    ensure_env_loaded()
    return _env("OPENAI_BASE_URL") or _env("LLM_BASE_URL")


def api_key() -> str:
    ensure_env_loaded()
    return _env("OPENAI_API_KEY") or _env("LLM_API_KEY") or "none"


def model_for(role: str = "main") -> str | None:
    ensure_env_loaded()
    return _env(f"LLM_MODEL_{role.upper()}") or _env("OPENAI_MODEL") or _env("LLM_MODEL")


def thinking_for(role: str = "main") -> bool | None:
    ensure_env_loaded()
    specific = _flag(f"LLM_THINKING_{role.upper()}")
    if specific is not None:
        return specific
    return _flag("LLM_THINKING")


def timeout_for(role: str = "main", thinking: bool | None = None) -> float:
    ensure_env_loaded()
    own = _num(f"LLM_TIMEOUT_{role.upper()}")
    if own:
        return own
    fast = _num("LLM_TIMEOUT_FAST")
    if thinking is False and fast:
        return fast
    return _num("LLM_TIMEOUT") or 300.0


def config_problem() -> str:
    url = base_url()
    model = model_for("main")
    missing = [name for name, val in (("OPENAI_BASE_URL", url), ("OPENAI_MODEL", model)) if not val]
    if not missing:
        return ""
    return f"Не заданы {', '.join(missing)} (проверь .env или переменные окружения)."


def _get_client():
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    with _LOCK:
        if _CLIENT is not None:
            return _CLIENT
        problem = config_problem()
        if problem:
            raise RuntimeError(problem)
        if OpenAI is None:
            raise RuntimeError("Не установлен пакет 'openai' (pip install openai python-dotenv).")
        _CLIENT = OpenAI(
            base_url=base_url(),
            api_key=api_key(),
            timeout=timeout_for("main"),
            max_retries=0,
        )
        return _CLIENT


def _with_no_think(messages: list[dict], *, text: bool = True, prefill: bool = False) -> list[dict]:
    out = [dict(m) for m in messages]
    if text:
        for msg in reversed(out):
            if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                if not msg["content"].rstrip().endswith("/no_think"):
                    msg["content"] = msg["content"] + NO_THINK_SUFFIX
                break
    if prefill and not (out and out[-1].get("role") == "assistant"):
        out.append({"role": "assistant", "content": PREFILL_TEXT})
    return out


def _record_usage(usage, role: str) -> None:
    if usage is None:
        return
    details = getattr(usage, "completion_tokens_details", None)
    delta = {
        "calls": 1,
        "prompt": getattr(usage, "prompt_tokens", 0) or 0,
        "completion": getattr(usage, "completion_tokens", 0) or 0,
        "reasoning": (getattr(details, "reasoning_tokens", 0) or 0) if details is not None else 0,
    }
    with _LOCK:
        per_role = USAGE_BY_ROLE.setdefault(role, {k: 0 for k in ROLE_FIELDS})
        for key, value in delta.items():
            USAGE[key] += value
            per_role[key] += value


def usage_summary() -> dict:
    with _LOCK:
        return {
            "total": dict(USAGE),
            "by_role": {role: dict(stats) for role, stats in USAGE_BY_ROLE.items()},
        }


def chat(
    messages: list[dict],
    *,
    temperature: float = 0.2,
    role: str = "main",
    max_tokens: int | None = None,
) -> str:
    """Один запрос к LLM с ретраями и защитой от обрыва по длине рассуждения."""
    ensure_env_loaded()
    started = time.monotonic()
    try:
        return _chat(messages, temperature=temperature, role=role, max_tokens=max_tokens)
    finally:
        with _LOCK:
            per_role = USAGE_BY_ROLE.setdefault(role, {k: 0 for k in ROLE_FIELDS})
            per_role["seconds"] += time.monotonic() - started


def _chat(
    messages: list[dict],
    *,
    temperature: float,
    role: str,
    max_tokens: int | None,
) -> str:
    model = model_for(role)
    if not model:
        raise RuntimeError(config_problem() or f"Не задана модель для роли {role!r}")
    thinking = thinking_for(role)
    temp_override = _num("LLM_TEMPERATURE")
    if temp_override is not None:
        temperature = temp_override
    top_p = _num("LLM_TOP_P")
    sampling_extra = {
        key: val
        for key, val in (
            ("top_k", _num("LLM_TOP_K", int)),
            ("min_p", _num("LLM_MIN_P")),
            ("repetition_penalty", _num("LLM_REPEAT_PENALTY")),
        )
        if val is not None
    }
    no_think_text = _flag("LLM_NO_THINK_TEXT") is not False
    no_think_prefill = _flag("LLM_NO_THINK_PREFILL") is not False
    effort = (_env(f"LLM_REASONING_{role.upper()}") or _env("LLM_REASONING_EFFORT") or "").lower() or None

    last_meta: dict = {}

    def call(think: bool | None = thinking) -> str:
        cache_dir = _env("LLM_CACHE_DIR")
        cache_file: Path | None = None
        if cache_dir:
            key_data = json.dumps(
                {"model": model, "messages": messages, "temperature": temperature, "think": think, "effort": effort, "max_tokens": max_tokens},
                ensure_ascii=False,
                sort_keys=True,
            )
            digest = hashlib.sha256(key_data.encode("utf-8")).hexdigest()[:24]
            cache_file = Path(cache_dir) / f"{digest}.json"
            if cache_file.is_file():
                try:
                    cached = json.loads(cache_file.read_text(encoding="utf-8"))
                    if isinstance(cached.get("reply"), str) and cached.get("finish_reason") != "length":
                        return cached["reply"]
                except (OSError, ValueError):
                    pass

        for _ in range(4):
            extra: dict = {}
            if effort and model not in _REJECTED_REASONING:
                extra["reasoning_effort"] = effort
            if top_p is not None:
                extra["top_p"] = top_p
            if max_tokens is not None:
                extra["max_tokens"] = max_tokens
            body = dict(sampling_extra) if (sampling_extra and model not in _REJECTED_SAMPLING) else {}
            prefill = think is False and no_think_prefill
            if think is not None and model not in _REJECTED_THINKING:
                body["chat_template_kwargs"] = {"enable_thinking": think}
                if prefill:
                    body.update(continue_final_message=True, add_generation_prompt=False)
            if body:
                extra["extra_body"] = body
            sent = _with_no_think(messages, text=no_think_text, prefill=prefill) if think is False else messages
            try:
                response = _get_client().chat.completions.create(
                    model=model,
                    messages=sent,
                    temperature=temperature,
                    timeout=timeout_for(role, think),
                    **extra,
                )
                break
            except Exception as exc:  # noqa: BLE001
                if getattr(exc, "status_code", None) not in (400, 422):
                    raise
                err_text = str(exc).lower()
                if "reasoning_effort" in extra and "reasoning" in err_text and "chat_template" not in err_text:
                    with _LOCK:
                        _REJECTED_REASONING.add(model)
                elif any(k in body for k in THINKING_BODY_KEYS) and any(
                    w in err_text for w in ("chat_template", "enable_thinking", "thinking", "continue_final_message")
                ):
                    with _LOCK:
                        _REJECTED_THINKING.add(model)
                elif sampling_extra and any(k in body for k in sampling_extra):
                    with _LOCK:
                        _REJECTED_SAMPLING.add(model)
                elif any(k in body for k in THINKING_BODY_KEYS):
                    with _LOCK:
                        _REJECTED_THINKING.add(model)
                else:
                    raise
        else:
            raise RuntimeError(f"LLM {model}: запрос отклонён и без дополнительных параметров")

        _record_usage(getattr(response, "usage", None), role)
        choice = response.choices[0]
        content = choice.message.content or ""
        if think is False:
            content = PREFILL_RE.sub("", content)
        reasoning = str(
            getattr(choice.message, "reasoning", None)
            or getattr(choice.message, "reasoning_content", None)
            or ""
        )
        with _LOCK:
            per_role = USAGE_BY_ROLE.setdefault(role, {k: 0 for k in ROLE_FIELDS})
            per_role["reasoning_chars"] += len(reasoning) + sum(len(m) for m in THINK_RE.findall(content))
        last_meta["finish_reason"] = getattr(choice, "finish_reason", None)
        if cache_file is not None and content.strip():
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(
                    json.dumps({"model": model, "reply": content, "finish_reason": last_meta["finish_reason"]}, ensure_ascii=False),
                    encoding="utf-8",
                )
            except OSError:
                pass
        return content

    text = call_with_retries(call, network_errors=(APIConnectionError,))
    empty = not THINK_RE.sub("", text).strip()
    cut = last_meta.get("finish_reason") == "length"
    if (empty or cut) and thinking is not False and model not in _REJECTED_THINKING:
        with _LOCK:
            USAGE_BY_ROLE.setdefault(role, {k: 0 for k in ROLE_FIELDS})["no_think_retries"] += 1
        text = call_with_retries(lambda: call(think=False), network_errors=(APIConnectionError,))
    return THINK_RE.sub("", text).strip()


def probe(prompt: str = "Ответь одним словом: OK") -> dict:
    """Быстрая проверка подключения к API модели."""
    started = time.monotonic()
    reply = chat([{"role": "user", "content": prompt}], temperature=0.0, role="probe", max_tokens=32)
    return {
        "model": model_for("probe"),
        "base_url": base_url(),
        "elapsed_ms": round((time.monotonic() - started) * 1000),
        "reply": reply,
        "usage": usage_summary(),
    }
