"""Клиент выданной модели и заготовка генерации адаптера под задачу."""
from __future__ import annotations

import json
import os
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .models import Task

DEFAULT_HOST = "https://hack-contest.hse-hack-club.ru/v1"
DEFAULT_MODEL = "Qwen/Qwen3-Coder-Next"


class NotConfigured(RuntimeError):
    """Нет ключа или адреса модели."""


def context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


@dataclass
class Client:
    base_url: str
    api_key: str
    model: str = DEFAULT_MODEL
    timeout: float = 120.0

    @classmethod
    def from_env(cls) -> "Client":
        host = os.environ.get("HACK_LLM_URL", DEFAULT_HOST).rstrip("/")
        key = os.environ.get("TEAM_API_KEY") or os.environ.get("HACK_TOKEN") or ""
        if not key:
            token_file = Path(os.environ.get(
                "HACK_TOKEN_FILE", str(Path.home() / "Downloads/.secrets/participant.token")))
            if token_file.exists():
                key = token_file.read_text(encoding="utf-8").strip()
        model = os.environ.get("HACK_MODEL", DEFAULT_MODEL)
        return cls(host, key, model)

    def available(self) -> bool:
        return bool(self.api_key)

    def endpoint(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def chat(self, messages: list[dict], temperature: float = 0.2, max_tokens: int = 2000) -> str:
        if not self.available():
            raise NotConfigured("нет ключа команды: HACK_TOKEN или participant.token")
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }).encode()
        request = urllib.request.Request(
            self.endpoint(),
            data=payload,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout, context=context()) as response:
                body = json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"модель ответила {error.code}: {error.read()[:500]!r}") from error
        return body["choices"][0]["message"]["content"]


SYSTEM = (
    "Ты пишешь адаптер для системы поиска контрпримеров к решениям олимпиадных задач. "
    "Адаптер — это Python-модуль без внешних зависимостей с двумя функциями:\n"
    "def gen(rng, size): возвращает строку с валидным входом задачи; "
    "size — целое от 1 до 20, задаёт желаемый масштаб входа (например, число элементов), "
    "и всегда не меньше единицы: size=1 — один элемент, size=20 — двадцать; "
    "если формат требует сначала количество элементов, за ним должно идти ровно столько строк; "
    "вход не должен превышать лимит размера из условия, а gen обязан завершаться меньше чем за секунду;\n"
    "def validate(text): возвращает True, только если вход удовлетворяет формату и ограничениям.\n"
    "Не пиши решение задачи и не выводи ответы. Только генератор валидных входов и валидатор. "
    "Ответ — один блок кода ```python ... ``` без пояснений."
)


def adapter_prompt(task: Task) -> list[dict]:
    samples = "\n---\n".join(task.samples) if task.samples else "(примеров нет)"
    user = (
        f"Условие задачи:\n{task.statement}\n\n"
        f"Примеры входа:\n{samples}\n\n"
        f"Лимиты: {task.limits.time_s} с, {task.limits.memory_mb} МиБ."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def generate_adapter(task: Task, client: Client) -> str:
    """Возвращает исходник адаптера. Проверку и починку делает пайплайн, не эта функция."""
    return client.chat(adapter_prompt(task))


if __name__ == "__main__":
    client = Client.from_env()
    print(f"адрес: {client.base_url}, модель: {client.model}, ключ: {'есть' if client.available() else 'нет'}")
