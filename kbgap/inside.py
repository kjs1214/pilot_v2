"""The model's hidden state at the moment it chooses its next move: read it, and add a vector to it.

Used by scripts/inside.py (scripts/inside.sh). The model runs here with transformers: the episodes of the
other jobs go through vLLM, which cannot change hidden states. torch and transformers come with vLLM;
nothing else in the package imports this module.

Layer l is the output of decoder block l (0-based): the residual stream after that block.
Decoding is greedy, as in the runs (temperature 0); the repetition penalty of the model's
generation_config is applied the way vLLM applies it by default (Qwen2.5: 1.05; over prompt and output).
"""
from __future__ import annotations

import gc
import inspect
import queue
import threading
import time

import numpy as np

from .errors import ContextOverflow

STOP_TAGS = ("</action>", "</answer>")


def find_layers(model) -> list:
    for path in ("model.layers", "transformer.h", "model.decoder.layers", "gpt_neox.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
        except AttributeError:
            continue
        if len(obj):
            return list(obj)
    raise ValueError("could not find the decoder blocks of this model")


def is_oom(e: Exception) -> bool:
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


class Engine:
    def __init__(self, model_name: str, device: str | None = None, max_len: int = 16384,
                 no_thinking: bool = True, max_batch: int = 16, log=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.log = log or (lambda s: print(s, flush=True))
        self.name, self.max_len, self.no_thinking, self.max_batch = model_name, max_len, no_thinking, max_batch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        # on a GPU: the checkpoint's own type (bf16), as vLLM loads it; with accelerate the weights go straight
        # to the GPU instead of through host memory. If that way of loading fails, the plain way is tried.
        ways = []
        if self.device.startswith("cuda"):
            try:
                import accelerate  # noqa: F401
                ways.append({"torch_dtype": "auto", "device_map": {"": 0}})
            except Exception:  # noqa: BLE001
                self.log("[inside] accelerate is not usable here: the weights pass through host memory")
            ways.append({"torch_dtype": "auto"})
        else:
            ways.append({"torch_dtype": torch.float32})
        model, used, err = None, None, None
        for way in ways:
            for name in ("torch_dtype", "dtype"):               # the argument was renamed in newer versions
                kw = {(name if k == "torch_dtype" else k): v for k, v in way.items()}
                try:
                    model, used = AutoModelForCausalLM.from_pretrained(model_name, **kw), kw
                    break
                except TypeError as e:
                    err = e
                except Exception as e:  # noqa: BLE001
                    err = e
                    if is_oom(e):
                        raise
                    self.log(f"[inside] loading with {sorted(kw)} failed: {type(e).__name__}: {str(e)[:160]}")
                    break
            if model is not None:
                break
        if model is None:
            raise err
        if "device_map" not in used:
            model.to(self.device)
        self.model = model.eval()
        self.base = model.base_model
        self.head = model.get_output_embeddings()
        self.layers = find_layers(model)
        self.n_layers, self.d = len(self.layers), int(model.config.hidden_size)
        params = inspect.signature(self.base.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"
        gen = getattr(model, "generation_config", None)
        eos = getattr(gen, "eos_token_id", None)
        eos = list(eos) if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else [])
        self.eos = {int(t) for t in eos + [self.tok.eos_token_id] if t is not None}
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else next(iter(self.eos))
        self.rep_pen = float(getattr(gen, "repetition_penalty", None) or 1.0)
        self.dtype = next(model.parameters()).dtype
        self.budget = self._token_budget()
        self._steer = None          # {layer: tensor (batch, d)}: added to the last position of that layer's output
        self._cap = None            # dict(layers, mode, mask, out)
        self._hooks = [blk.register_forward_hook(self._hook(i)) for i, blk in enumerate(self.layers)]
        self.log(f"[inside] {model_name}: {self.n_layers} layers, width {self.d}, {self.dtype} on {self.device}, "
                 f"repetition penalty {self.rep_pen}, about {self.budget} tokens per batch "
                 f"(loaded in {time.time() - t0:.0f}s)")

    # ---------------------------------------------------------------- prompts
    def render(self, messages: list[dict]) -> str:
        """The prompt the server built for these messages: the model's chat template, generation prompt added,
        thinking switched off the way the runs did (a template without that switch ignores it)."""
        kw = {"enable_thinking": False} if self.no_thinking else {}
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)

    def encode(self, prompt: str) -> list[int]:
        """Token ids of a rendered prompt (the template already holds every special token)."""
        return self.tok(prompt, add_special_tokens=False)["input_ids"]

    def text_ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    # ---------------------------------------------------------------- memory
    def _token_budget(self) -> int:
        """Tokens (longest prompt x batch size) one batch may hold: from the free GPU memory, the size of
        the key/value cache per token and a generous allowance for what a forward pass holds on top."""
        torch, cfg = self.torch, self.model.config
        if not self.device.startswith("cuda"):
            return 4000
        free, _ = torch.cuda.mem_get_info()
        nb = 2 if self.dtype in (torch.bfloat16, torch.float16) else 4
        heads = int(cfg.num_attention_heads)
        kv_heads = int(getattr(cfg, "num_key_value_heads", None) or heads)
        head_dim = int(getattr(cfg, "head_dim", None) or self.d // heads)
        kv = 2 * self.n_layers * kv_heads * head_dim * nb
        act = (12 * self.d + 3 * int(getattr(cfg, "intermediate_size", None) or 4 * self.d)) * nb
        return max(2000, int(0.6 * free / (kv + act)))

    def _free(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()

    def _batches(self, lengths: list[int], extra: int, fn, what: str = "") -> list:
        """fn(indices) -> one result per index. Longest prompts first, batch size from the token budget;
        a batch that does not fit is retried smaller (the budget stays reduced)."""
        n = len(lengths)
        order = sorted(range(n), key=lambda i: -lengths[i])
        res, i, t0, last = [None] * n, 0, time.time(), time.time()
        while i < n:
            longest = lengths[order[i]] + extra
            bs = max(1, min(self.max_batch, self.budget // max(longest, 1), n - i))
            idx = order[i:i + bs]
            out = None
            try:
                out = fn(idx)
            except Exception as e:  # noqa: BLE001
                if not is_oom(e) or bs == 1:
                    raise
            if out is None:              # out of memory: clean up outside the except block (the traceback
                self._steer = self._cap = None     # still holds the tensors there), then try a smaller batch
                gc.collect()
                self._free()
                self.budget = max(longest, int(self.budget * 0.6))
                self.log(f"[inside] a batch of {bs} did not fit in memory: now about {self.budget} tokens per batch")
                continue
            for j, o in zip(idx, out):
                res[j] = o
            i += bs
            if what and (time.time() - last > 60 or i == n):
                last = time.time()
                self.log(f"[inside] {what}: {i}/{n} ({time.time() - t0:.0f}s)")
        return res

    # ---------------------------------------------------------------- forward
    def _hook(self, idx: int):
        def fn(module, inputs, output):
            hs = output[0] if isinstance(output, tuple) else output
            st = self._steer
            if st is not None and idx in st:
                hs[:, -1, :].add_(st[idx].to(hs.dtype))     # in place: the blocks after this one read it
            cap = self._cap
            if cap is not None and idx in cap["layers"]:
                if cap["mode"] == "last":
                    cap["out"][idx] = hs[:, -1, :].float().cpu()
                else:                                       # mean over the marked positions (all near the end)
                    m = cap["mask"].to(hs.device)
                    tail = hs[:, -m.shape[1]:, :].float()
                    cap["out"][idx] = ((tail * m[..., None]).sum(1) / m.sum(1, keepdim=True)).cpu()
        return fn

    def _pad(self, rows: list[list[int]]):
        """Left padding, so that the last position is the last real token of every row."""
        torch = self.torch
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for b, r in enumerate(rows):
            ids[b, width - len(r):] = torch.tensor(r, dtype=torch.long)
            mask[b, width - len(r):] = 1
        return ids.to(self.device), mask.to(self.device)

    def _forward(self, ids, mask, cache=None, use_cache=True):
        kw = {self._cache_kw: cache} if cache is not None else {}
        out = self.base(input_ids=ids, attention_mask=mask, use_cache=use_cache, **kw)
        if not use_cache:
            return out.last_hidden_state, None
        return out.last_hidden_state, (out["cache"] if "cache" in out.keys() else out.past_key_values)

    # ---------------------------------------------------------------- reading
    def states_last(self, rows: list[list[int]], layers: list[int], what: str = "") -> np.ndarray:
        """The state at the last prompt token (the position that produces the first token of the reply),
        for each of `layers`: array (rows, layers, width), float32."""
        torch = self.torch

        def fn(idx):
            ids, mask = self._pad([rows[i] for i in idx])
            self._cap = dict(layers=set(layers), mode="last", out={})
            try:
                with torch.no_grad():
                    self._forward(ids, mask, use_cache=False)
                out = self._cap["out"]
            finally:
                self._cap = None
            x = torch.stack([out[l] for l in layers], 1).numpy()
            return list(x)
        return np.stack(self._batches([len(r) for r in rows], 0, fn, what)).astype(np.float32)

    def states_span(self, rows: list[list[int]], conts: list[list[int]], layers: list[int], what: str = "") -> np.ndarray:
        """The model reads prompt + continuation (its own saved reply, cut before the tool name); the state is
        averaged over the positions that produce the continuation's tokens: the last prompt token and every
        continuation token but the last. Array (rows, layers, width), float32."""
        torch = self.torch
        full = [r + c for r, c in zip(rows, conts)]

        def fn(idx):
            ids, mask = self._pad([full[i] for i in idx])
            width = max(len(conts[i]) for i in idx) + 1                  # the rows are right-aligned
            span = torch.zeros((len(idx), width), dtype=torch.float32)
            for b, i in enumerate(idx):
                n = len(conts[i])
                if n:
                    span[b, width - n - 1: width - 1] = 1.0
                else:                                                    # nothing to read back: the last prompt token
                    span[b, width - 1] = 1.0
            self._cap = dict(layers=set(layers), mode="span", mask=span, out={})
            try:
                with torch.no_grad():
                    self._forward(ids, mask, use_cache=False)
                out = self._cap["out"]
            finally:
                self._cap = None
            return list(torch.stack([out[l] for l in layers], 1).numpy())
        return np.stack(self._batches([len(r) for r in full], 0, fn, what)).astype(np.float32)

    # ---------------------------------------------------------------- writing
    def _generate(self, rows, max_new, steer, push, stop_tags, capture=None):
        torch = self.torch
        ids, mask = self._pad(rows)
        n = len(rows)
        if steer is not None:
            on = torch.tensor([1.0 if (push is None or push[b]) else 0.0 for b in range(n)], device=self.device)
            self._steer = {}
            for layer, vec in (steer if isinstance(steer, list) else [steer]):
                v = torch.as_tensor(np.asarray(vec, dtype=np.float32), device=self.device)
                self._steer[int(layer)] = on[:, None] * v[None, :]
        if capture is not None:
            self._cap = dict(layers=set(capture), mode="last", out={})
        out_ids, done, first = [[] for _ in range(n)], [False] * n, None
        try:
            with torch.no_grad():
                h, cache = self._forward(ids, mask)
                if capture is not None:
                    first = {l: self._cap["out"][l].clone() for l in capture}
                    self._cap = None
                logits = self.head(h[:, -1, :]).float()
                seen = None
                if self.rep_pen != 1.0:
                    seen = torch.zeros(logits.shape, dtype=torch.bool, device=logits.device)
                    for b, r in enumerate(rows):
                        seen[b, torch.tensor(sorted(set(r)), dtype=torch.long, device=logits.device)] = True
                rng = torch.arange(n, device=logits.device)
                for _ in range(max_new):
                    if seen is not None:
                        logits = torch.where(seen, torch.where(logits > 0, logits / self.rep_pen,
                                                               logits * self.rep_pen), logits)
                    nxt = logits.argmax(-1)
                    for b, t in enumerate(nxt.tolist()):
                        if done[b]:
                            continue
                        if t in self.eos:
                            done[b] = True
                            continue
                        out_ids[b].append(t)
                        if stop_tags:
                            tail = self.tok.decode(out_ids[b][-16:], skip_special_tokens=True)
                            done[b] = any(tag in tail for tag in stop_tags)
                    if all(done):
                        break
                    if seen is not None:
                        seen[rng, nxt] = True
                    mask = torch.cat([mask, mask.new_ones((n, 1))], 1)
                    h, cache = self._forward(nxt[:, None], mask, cache)
                    logits = self.head(h[:, -1, :]).float()
        finally:
            self._steer = self._cap = None
        texts = [self.tok.decode(o, skip_special_tokens=True) for o in out_ids]
        return texts if capture is None else (texts, first)

    def generate(self, rows: list[list[int]], max_new: int = 256, steer=None, push=None, stop_tags=STOP_TAGS,
                 what: str = "") -> list[str]:
        """Greedy replies. steer = (layer, vector), or a list of such pairs for several layers at once: the
        vector is added to that layer's output at the last prompt token and at every token the model writes;
        push (one bool per row) limits it to some rows.
        stop_tags: a reply ends at the first of these (the first action or answer is all that is needed)."""
        def fn(idx):
            return self._generate([rows[i] for i in idx], max_new, steer,
                                  None if push is None else [push[i] for i in idx], stop_tags)
        return self._batches([len(r) for r in rows], max_new, fn, what)

    def close(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []


class _Req:
    __slots__ = ("ids", "push", "event", "text", "error")

    def __init__(self, ids, push):
        self.ids, self.push = ids, push
        self.event, self.text, self.error = threading.Event(), None, None


class HFChat:
    """llm.chat() for episodes that run in worker threads. serve() answers the pending calls in batches from
    the thread that owns the model. A call whose meta has push=True gets the vector for that turn."""

    def __init__(self, engine: Engine, max_tokens: int = 768, steer=None, wait: float = 2.0, gap: float = 0.3):
        self.engine, self.max_tokens, self.steer, self.wait, self.gap = engine, max_tokens, steer, wait, gap
        self.q: queue.Queue = queue.Queue()
        self._tok_lock = threading.Lock()        # the tokenizer is used by one thread at a time
        self.n_calls = self.n_batches = self.n_pushed = 0

    def chat(self, messages, meta=None) -> str:
        with self._tok_lock:
            ids = self.engine.encode(self.engine.render(messages))
        if len(ids) + self.max_tokens > self.engine.max_len:
            raise ContextOverflow(f"{len(ids)} prompt tokens + {self.max_tokens} > {self.engine.max_len}")
        req = _Req(ids, bool(meta and meta.get("push")) and self.steer is not None)
        self.q.put(req)
        req.event.wait()
        if req.error is not None:
            raise req.error
        return req.text

    def serve(self, active, until=None) -> None:
        """Answers the pending calls in batches. Returns when active() is 0 and nothing is pending, or once
        the time `until` has passed (calls pending then stay in the queue for the next serve()).
        active(): the number of episodes still running - it must not be used to make serve() come back
        (a 0 from it while calls keep coming would mean batches of one). A batch is started when each
        running episode is waiting for a reply, when no further call has come in for `gap` seconds (the
        others are still busy with a tool), or `wait` seconds after the batch's first call."""
        eng = self.engine
        while True:
            if until is not None and time.time() >= until:
                return
            n_active = active()
            if n_active == 0 and self.q.empty():
                return
            try:
                batch = [self.q.get(timeout=0.2)]
            except queue.Empty:
                continue
            first = last = time.time()
            while len(batch) < min(max(active(), 1), eng.max_batch * 4):
                now = time.time()
                if now - first >= self.wait or now - last >= self.gap:
                    break
                try:
                    batch.append(self.q.get(timeout=0.02))
                    last = time.time()
                except queue.Empty:
                    continue
            try:
                texts = eng.generate([r.ids for r in batch], self.max_tokens, self.steer,
                                     [r.push for r in batch], stop_tags=None)
                for r, t in zip(batch, texts):
                    r.text = t
            except Exception as e:  # noqa: BLE001      hand the error to the callers, keep serving
                for r in batch:
                    r.error = e
            self.n_calls += len(batch)
            self.n_batches += 1
            self.n_pushed += sum(r.push for r in batch)
            for r in batch:
                r.event.set()
