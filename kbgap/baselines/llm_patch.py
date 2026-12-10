"""Point every OpenAI client a method creates at our vLLM server, and count the calls per question.

The methods were written for hosted APIs (GPT-3.5, DeepSeek, Qwen-Max): each builds its own
`openai.OpenAI(base_url=..., api_key=...)` from its own config and names its own model. install() patches
the client class, so whatever they configure:
  * base_url / api_key  -> our server;
  * model               -> the served model (the methods rename models: DoM maps every "qwen" to
                           "qwen2.5-72b-instruct");
  * Qwen3               -> chat_template_kwargs enable_thinking=False, as in every other run;
  * sampling            -> what the method sets is kept. What it leaves to the API's default gets the
                           OpenAI default (temperature 1, top_p 1), not the model's generation_config,
                           which vLLM would otherwise apply (top_k 20, repetition_penalty 1.05, ...);
  * max_tokens          -> a cap of SAFETY_MAX_TOKENS when the method sets none (a hosted model stops by
                           itself; without a cap a looping local model could write until the context ends).
Call counts and token use are recorded per question: the runner names the question of the current thread
with `question(key)`.
"""
from __future__ import annotations

import contextlib
import os
import threading
import time
from collections import defaultdict

SAFETY_MAX_TOKENS = int(os.environ.get("BASELINE_MAX_TOKENS", 1024))
# Some methods retry a failed call forever (GoG: `while True`, 5 s apart). If the server has not answered any call
# for this long, the runner process exits (code 3) instead of hanging the job; finished questions are kept.
DEAD_AFTER_S = 60 * float(os.environ.get("BASELINE_DEAD_MIN", 10))
_last_ok = [time.time()]
OPENAI_DEFAULTS = {"temperature": 1.0, "top_p": 1.0}
VLLM_NEUTRAL = {"top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}

_local = threading.local()
_lock = threading.Lock()
USAGE: dict[str, dict] = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                              "errors": 0, "seconds": 0.0})
_CFG: dict = {}


def set_question(key):
    _local.key = key


def current_question():
    return getattr(_local, "key", None)


@contextlib.contextmanager
def question(key):
    old = current_question()
    set_question(key)
    try:
        yield
    finally:
        set_question(old)


def usage_of(key) -> dict:
    with _lock:
        return dict(USAGE.get(key) or {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0,
                                         "seconds": 0.0})


def _sampling(kw: dict) -> dict:
    for k, v in OPENAI_DEFAULTS.items():
        if kw.get(k) is None:
            kw[k] = v
    eb = dict(kw.get("extra_body") or {})
    for k, v in VLLM_NEUTRAL.items():
        eb.setdefault(k, v)
    if _CFG.get("no_thinking"):
        ctk = dict(eb.get("chat_template_kwargs") or {})
        ctk["enable_thinking"] = False
        eb["chat_template_kwargs"] = ctk
    kw["extra_body"] = eb
    if not kw.get("max_tokens") and not kw.get("max_completion_tokens"):
        kw["max_tokens"] = SAFETY_MAX_TOKENS
    kw["model"] = _CFG["model"]
    return kw


def install(base_url: str, model: str, api_key: str = "EMPTY", no_thinking: bool = False, timeout: float = 900.0):
    """Patch openai.OpenAI (and the async client) process-wide. Call before the method's modules import openai
    clients; patching the class covers clients created at import time too, as long as they are created after."""
    import openai
    from openai.resources.chat import completions as chat_mod

    _CFG.update(base_url=base_url, model=model, api_key=api_key, no_thinking=no_thinking)
    if getattr(openai.OpenAI, "_kbgap_patched", False):
        return

    orig_init = openai.OpenAI.__init__

    def init(self, *a, **kw):
        kw["base_url"] = _CFG["base_url"]
        kw["api_key"] = _CFG["api_key"]
        kw.pop("organization", None)
        kw["http_client"] = None
        kw.setdefault("timeout", timeout)
        kw.setdefault("max_retries", 2)
        orig_init(self, *a, **kw)

    openai.OpenAI.__init__ = init
    openai.OpenAI._kbgap_patched = True

    orig_create = chat_mod.Completions.create

    def create(self, *a, **kw):
        kw = _sampling(kw)
        key = current_question()
        t0 = time.time()
        try:
            resp = orig_create(self, *a, **kw)
        except Exception as e:
            with _lock:
                USAGE[key]["errors"] += 1
            if time.time() - _last_ok[0] > DEAD_AFTER_S:
                print(f"[baselines] no answer from the model server for {DEAD_AFTER_S / 60:.0f} min "
                      f"(last error: {type(e).__name__}: {str(e)[:200]}); stopping this run", flush=True)
                os._exit(3)
            raise
        _last_ok[0] = time.time()
        with _lock:
            u = USAGE[key]
            u["calls"] += 1
            u["seconds"] += time.time() - t0
            us = getattr(resp, "usage", None)
            if us is not None:
                u["prompt_tokens"] += int(getattr(us, "prompt_tokens", 0) or 0)
                u["completion_tokens"] += int(getattr(us, "completion_tokens", 0) or 0)
        return resp

    chat_mod.Completions.create = create
    # some code reads the key / url from the environment instead
    os.environ["OPENAI_BASE_URL"] = base_url
    os.environ["OPENAI_API_KEY"] = api_key
