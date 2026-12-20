"""Chat client for any OpenAI-compatible endpoint (vLLM, SGLang, hosted APIs)."""
from __future__ import annotations

import json
import threading
import time

from openai import BadRequestError, OpenAI

from .errors import ContextOverflow

_OVERFLOW_MARKERS = ("maximum context length", "context length", "too many tokens", "too long",
                     "max_tokens", "maximum input length")
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def split_thinking(content, reasoning=None):
    """(thoughts, reply, cut) of one model output in thinking mode.

    The thoughts end at the last </think> (as Qwen's own parsing takes them); the reply is what follows. A server
    that separates the thoughts itself (vLLM --reasoning-parser) hands them over as `reasoning`. An output that
    opens <think> and never closes it ran out of tokens inside the thoughts: no reply (cut)."""
    text = content or ""
    if reasoning:
        return str(reasoning), text, False
    if THINK_CLOSE in text:
        head, tail = text.rsplit(THINK_CLOSE, 1)
        return head.replace(THINK_OPEN, "", 1).strip(), tail.lstrip("\n"), False
    if THINK_OPEN in text:
        return text.split(THINK_OPEN, 1)[1].strip(), "", True
    return "", text, False


class ChatLLM:
    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1",
                 api_key: str = "EMPTY", temperature: float = 0.0, max_tokens: int = 768,
                 no_thinking: bool = False, timeout: float = 180.0, max_retries: int = 4,
                 thinking: dict | None = None):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        # Qwen3-style chat templates: disable the <think> block for cheaper, comparable runs.
        self.extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if no_thinking else None
        self.max_retries = max_retries
        # Thinking mode (scripts/think.sh, DESIGN 13.23). `thinking` holds the settings of that mode: temperature,
        # top_p, top_k (the model card's; it advises against greedy decoding there), max_tokens (thoughts and reply
        # of one call), seed, log (a file that gets one line per call). The thoughts are cut off the output before
        # anything reads it, so they are never parsed and never sent back in the conversation.
        self.thinking = None
        if thinking and not no_thinking:
            self.thinking = dict(thinking)
            self.temperature = float(self.thinking.get("temperature", 0.6))
            self.max_tokens = int(self.thinking.get("max_tokens", 4096))
            self.extra_body = {"chat_template_kwargs": {"enable_thinking": True},
                               "top_k": int(self.thinking.get("top_k", 20)), "min_p": 0.0}
            self._lock = threading.Lock()

    def _note(self, meta, resp, thoughts, reply, cut, seconds, room, tagged):
        path = self.thinking.get("log")
        if not path:
            return
        inst = (meta or {}).get("inst")
        us = getattr(resp, "usage", None)
        row = {"key": getattr(inst, "key", None), "condition": (meta or {}).get("condition"),
               "think_chars": len(thoughts), "reply_chars": len(reply), "cut": bool(cut), "tagged": bool(tagged),
               "finish": getattr(resp.choices[0], "finish_reason", None),
               "prompt_tokens": int(getattr(us, "prompt_tokens", 0) or 0),
               "completion_tokens": int(getattr(us, "completion_tokens", 0) or 0), "seconds": round(seconds, 2),
               "room": room}
        with self._lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    def _chat_thinking(self, messages, meta) -> str:
        """One call in thinking mode. A conversation too long for the full room (thoughts + reply) is asked again
        with less room, down to the room the other runs have, so that this mode ends no episode on the context limit
        that the other runs would have continued."""
        rooms = [self.max_tokens] + [r for r in (2048, 768) if r < self.max_tokens]
        for i, room in enumerate(rooms):
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=self.temperature,
                    top_p=float(self.thinking.get("top_p", 0.95)), seed=int(self.thinking.get("seed", 0)),
                    max_tokens=room, extra_body=self.extra_body)
            except BadRequestError as e:
                if i + 1 < len(rooms) and any(m in str(e).lower() for m in _OVERFLOW_MARKERS):
                    continue
                raise
            msg = resp.choices[0].message
            apart = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
            thoughts, reply, cut = split_thinking(msg.content, apart)
            # tagged: the output had a thinking block at all (an empty one too) - the sign that the switch is on
            tagged = bool(apart) or THINK_CLOSE in (msg.content or "") or THINK_OPEN in (msg.content or "")
            self._note(meta, resp, thoughts, reply, cut, time.time() - t0, room, tagged)
            return reply
        return ""

    def chat(self, messages, meta=None) -> str:
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                if self.thinking is None:
                    resp = self.client.chat.completions.create(
                        model=self.model, messages=messages, temperature=self.temperature,
                        max_tokens=self.max_tokens, extra_body=self.extra_body)
                    return resp.choices[0].message.content or ""
                return self._chat_thinking(messages, meta)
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
