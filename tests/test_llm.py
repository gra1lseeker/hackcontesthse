from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from antitest import llm, retry


class RetryTests(unittest.TestCase):
    def test_classify_rate_retry_and_fatal(self):
        self.assertEqual(retry.classify(SimpleNamespace(status_code=429)), "rate")
        self.assertEqual(retry.classify(SimpleNamespace(status_code=503)), "retry")
        self.assertEqual(retry.classify(SimpleNamespace(status_code=401)), "fatal")
        self.assertEqual(retry.classify(SimpleNamespace(status_code=413)), "fatal")

    def test_call_with_retries_recovers(self):
        attempts = {"n": 0}

        def flaky():
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise TimeoutError("transient")
            return "ok"

        self.assertEqual(retry.call_with_retries(flaky, sleep=lambda _: None, log=lambda _: None), "ok")
        self.assertEqual(attempts["n"], 3)


class LlmTests(unittest.TestCase):
    def test_strip_think_and_no_think_retry(self):
        calls = []

        class FakeCompletions:
            def create(self, **kwargs):
                calls.append(kwargs)
                if len(calls) == 1:
                    msg = SimpleNamespace(content="<think>long</think>", reasoning="")
                    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="length")], usage=None)
                msg = SimpleNamespace(content="<think>\n\n</think>\n\nOK", reasoning="")
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
                )

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        with patch.dict("os.environ", {"OPENAI_BASE_URL": "http://localhost/v1", "OPENAI_MODEL": "qwen-test", "LLM_THINKING": "1"}):
            with patch.object(llm, "_get_client", return_value=fake_client):
                reply = llm.chat([{"role": "user", "content": "ping"}], role="test_role")
        self.assertEqual(reply, "OK")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["extra_body"]["chat_template_kwargs"], {"enable_thinking": False})


if __name__ == "__main__":
    unittest.main()
