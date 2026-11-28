from __future__ import annotations

import json
import os
from typing import Any


MODEL = "Qwen/Qwen3-Coder-Next"
DEFAULT_BASE_URL = "https://hack-contest.hse-hack-club.ru/v1"


def parse_json_object(content: str) -> dict[str, Any]:
    """Parse a JSON object even if the model wraps it in Markdown or commentary."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("Qwen response does not contain a valid JSON object")


class QwenAPI:
    """OpenAI-compatible client pinned to the contest-provided Qwen model."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any | None = None,
    ):
        if client is None:
            key = api_key or os.environ.get("TEAM_API_KEY")
            if not key:
                raise RuntimeError("TEAM_API_KEY is not set")
            try:
                from openai import OpenAI
            except ImportError as error:
                raise RuntimeError("Install the OpenAI SDK: pip install openai") from error
            client = OpenAI(
                base_url=base_url or os.environ.get("ANTITEST_API_BASE_URL", DEFAULT_BASE_URL),
                api_key=key,
            )
        self.client = client

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> tuple[str, dict[str, int]]:
        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Qwen returned an empty response")
        usage = getattr(response, "usage", None)
        usage_data = {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        }
        return content, usage_data
