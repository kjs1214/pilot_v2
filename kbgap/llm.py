"""Chat client for any OpenAI-compatible endpoint (vLLM, SGLang, hosted APIs)."""
from __future__ import annotations

import time

from openai import BadRequestError, OpenAI

from .errors import ContextOverflow

_OVERFLOW_MARKERS = ("maximum context length", "context length", "too many tokens", "too long",
                     "max_tokens", "maximum input length")


class ChatLLM:
    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1",
                 api_key: str = "EMPTY", temperature: float = 0.0, max_tokens: int = 768,
                 no_thinking: bool = False, timeout: float = 180.0, max_retries: int = 4):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        # Qwen3-style chat templates: disable the <think> block for cheaper, comparable runs.
        self.extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if no_thinking else None
        self.max_retries = max_retries

    def chat(self, messages, meta=None) -> str:
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=self.temperature,
                    max_tokens=self.max_tokens, extra_body=self.extra_body)
                return resp.choices[0].message.content or ""
            except BadRequestError as e:
                # a 400 is never fixed by retrying; a context overflow ends the episode cleanly
                if any(m in str(e).lower() for m in _OVERFLOW_MARKERS):
                    raise ContextOverflow(str(e)[:300]) from e
                raise
            except Exception:
                if attempt == self.max_retries:
                    raise
                time.sleep(delay)
                delay *= 2
        return ""
