"""What every baseline runner shares: questions, environment, records, stubs for imports nobody calls.

Records go to runs/<model>-w18/baselines/episodes.jsonl in the format of our own episodes (key, condition,
question, gold, prediction, em, alias, unknown, ...), so that scripts/rescore.py scores them with the same
judge and the report pairs them with 2r / 4u / 4p by key. The full trace of each question goes to
runs/<model>-w18/baselines/<method>.traces.jsonl.
"""
from __future__ import annotations

import importlib.machinery
import json
import os
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..pipeline import load_workspace, read_jsonl
from ..text import contains_match, exact_match, is_unknown, norm

CATS = ("NP", "NA", "NB", "NN")


# ------------------------------------------------------------------ imports the methods make but never use
def stub_module(name: str, force: bool = False, **attrs) -> types.ModuleType:
    """Install an empty module (and its parents) under `name` unless the real one imports (force: always)."""
    if not force:
        try:
            __import__(name)
            return sys.modules[name]
        except Exception:          # noqa: BLE001 - missing package or a package that fails at import
            pass
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        sub = ".".join(parts[:i])
        have = sys.modules.get(sub)
        if have is not None and getattr(have, "_kbgap_stub", False) and i < len(parts):
            continue                   # a parent stubbed before
        if have is None or i == len(parts) or force:
            mod = types.ModuleType(sub)
            mod.__path__ = []          # a package, so that submodules can be stubbed too
            # a spec, so that importlib.util.find_spec(name) works (transformers probes optional packages so);
            # with no package metadata behind it, such probes still report the package as absent
            mod.__spec__ = importlib.machinery.ModuleSpec(sub, None, is_package=True)
            mod._kbgap_stub = True
            sys.modules[sub] = mod
            if i > 1:
                setattr(sys.modules[".".join(parts[:i - 1])], parts[i - 1], mod)
    mod = sys.modules[name]
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


class _Unused:
    """Stands in for a class the method imports but never calls on our path; fails loudly if called."""

    def __init__(self, *a, **k):
        raise RuntimeError(f"{type(self).__name__}: not available in the baseline environment")


def fix_sklearn_logger():
    """GoG does `from sklearn import logger`, which newer scikit-learn no longer has."""
    import logging
    try:
        import sklearn
        if not hasattr(sklearn, "logger"):
            sklearn.logger = logging.getLogger("sklearn")
    except ImportError:
        stub_module("sklearn", logger=logging.getLogger("sklearn"))


def ensure_tiktoken():
    """GoG counts prompt tokens and DoM chunks pages with tiktoken's gpt-3.5 encoding. Without it the run stops,
    unless KBGAP_TIKTOKEN_FALLBACK=1 (offline smoke tests): then ~4 characters count as a token."""
    try:
        import tiktoken
        tiktoken.encoding_for_model("gpt-3.5-turbo")
        return True
    except Exception as e:  # noqa: BLE001
        if os.environ.get("KBGAP_TIKTOKEN_FALLBACK") != "1":
            raise SystemExit(f"[baselines] tiktoken cannot load the gpt-3.5 encoding ({type(e).__name__}: {e}); "
                             "the methods need it (scripts/baselines.sh installs and checks it)")
        print(f"[baselines] WARNING: tiktoken gpt-3.5 encoding unavailable ({type(e).__name__}); "
              "using ~4 characters per token. Never use such a run as a result.", flush=True)

    class _Enc:
        def encode(self, text, **k):
            text = text or ""
            return [text[i:i + 4] for i in range(0, len(text), 4)]

        def decode(self, toks, **k):
            return "".join(toks)

    enc = _Enc()
    stub = types.ModuleType("tiktoken")
    stub.encoding_for_model = lambda name: enc
    stub.get_encoding = lambda name: enc
    sys.modules["tiktoken"] = stub
    return False


# ------------------------------------------------------------------ environment
class Env:
    """The train-only KB workspace, the reference KB (scoring only) and the search engine."""

    def __init__(self, data_dir: str, ref_data_dir: str | None = None):
        t0 = time.time()
        self.ws = load_workspace(data_dir)
        self.kb = self.ws.kb
        self.search = self.ws.search
        self.ref_kb = None
        if ref_data_dir and os.path.exists(os.path.join(ref_data_dir, "kb_triples.json")):
            from ..kb import KnowledgeBase
            with open(os.path.join(ref_data_dir, "kb_triples.json"), encoding="utf-8") as f:
                triples = [tuple(t) for t in json.load(f)]
            with open(os.path.join(ref_data_dir, "aliases.json"), encoding="utf-8") as f:
                self.ref_kb = KnowledgeBase(triples, json.load(f))
        self.side = {r["qid"]: r for r in read_jsonl(os.path.join(data_dir, "trainkb.jsonl"))}
        print(f"[baselines] KB {len(self.kb.triples):,} triples, search {type(self.search).__name__} "
              f"({len(self.search.docs):,} passages), {time.time() - t0:.0f}s", flush=True)

    def instance(self, qid: str, cat: str):
        return self.ws.instances[qid][(cat, "R+")]

    # passages in the corpus's own text (Search-R1 formats the raw "contents" line)
    def raw_contents(self, pid: int) -> str:
        docs = self.search.docs
        if hasattr(docs, "raw"):
            d = json.loads(bytes(docs.raw(pid)).decode("utf-8", errors="replace"))
            if "contents" in d:
                return d["contents"]
            return f"\"{d.get('title', '')}\"\n{d.get('text', '')}"
        d = docs[pid]
        return f"\"{d.get('title', '')}\"\n{d.get('text', '')}"

    def top_ids(self, query: str, k: int) -> list[int]:
        if not query or not query.strip():
            return []
        return list(self.search.top_ids(query, k))[:k]

    def page_ids(self, pid: int, cap: int = 400) -> list[int]:
        """The passages of pid's article: wiki-18 keeps an article's passages next to each other, so the
        article is the run of neighbouring passages with the same title (at most `cap` of them)."""
        docs = self.search.docs
        title = docs[pid]["title"]
        lo = pid
        while lo > 0 and pid - lo < cap and docs[lo - 1]["title"] == title:
            lo -= 1
        hi = pid
        n = len(docs)
        while hi + 1 < n and hi - lo + 1 < cap and docs[hi + 1]["title"] == title:
            hi += 1
        return list(range(lo, hi + 1))


# ------------------------------------------------------------------ questions
def heldout_questions(env: Env, run_dir: str, n_per_cat: int, cats=CATS, heldout_name="heldout_verify.json"):
    """The model's held-out questions (the ones 2r / 4u / 4un / 4p ran on), the first n of each category in
    the order of the held-out list. Returns [(inst, sel)]."""
    tk = os.path.join(run_dir, "trainkb")
    held_path = os.path.join(tk, heldout_name)
    sel = {r["qid"]: r for r in read_jsonl(os.path.join(tk, "selection.jsonl")) if r.get("accepted")}
    if not os.path.exists(held_path):
        raise SystemExit(f"[baselines] no {held_path}: run scripts/verify4u.sh first (it writes the held-out list)")
    with open(held_path, encoding="utf-8") as f:
        qids = json.load(f)["qids"]
    out, count = [], {c: 0 for c in cats}
    for q in qids:
        s = sel.get(q)
        if s is None or s["cat"] not in count or (n_per_cat and count[s["cat"]] >= n_per_cat):
            continue
        if (s["cat"], "R+") not in env.ws.instances.get(q, {}):
            continue
        out.append((env.instance(q, s["cat"]), s))
        count[s["cat"]] += 1
    print(f"[baselines] held-out questions: {count}", flush=True)
    return out


def listed_questions(env: Env, path: str, n_per_cat: int, cats=CATS, only_qids: str | None = None):
    """Questions of a selection-like file (e.g. the unfiltered sample of run_trainkb.py --unfiltered).
    only_qids: a JSON list ({"qids": [...]} or [...]): exactly those questions, in its order (the run stops if the
    file or the data lacks one: another set of questions must never pass for the listed one)."""
    rows = list(read_jsonl(path))
    want = None
    if only_qids:
        with open(only_qids, encoding="utf-8") as f:
            obj = json.load(f)
        want = list(obj["qids"] if isinstance(obj, dict) else obj)
        order = {q: i for i, q in enumerate(want)}
        rows = sorted((s for s in rows if s["qid"] in order), key=lambda s: order[s["qid"]])
    out, count = [], {c: 0 for c in cats}
    for s in rows:
        if not s.get("accepted") or s["cat"] not in count or (n_per_cat and count[s["cat"]] >= n_per_cat):
            continue
        if (s["cat"], "R+") not in env.ws.instances.get(s["qid"], {}):
            continue
        out.append((env.instance(s["qid"], s["cat"]), s))
        count[s["cat"]] += 1
    print(f"[baselines] questions from {path}: {count}", flush=True)
    if want is not None and not n_per_cat and set(cats) >= set(CATS) and len(out) != len(want):
        raise SystemExit(f"[baselines] {only_qids} lists {len(want)} questions but {len(out)} of them are in {path} "
                         "and the data: not the same questions, nothing is run")
    return out


# ------------------------------------------------------------------ records
class Recorder:
    def __init__(self, out_dir: str, method: str, condition: str, env: Env, model: str):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, "episodes.jsonl")
        self.trace_path = os.path.join(out_dir, f"{method}.traces.jsonl")
        self.method, self.condition, self.env, self.model = method, condition, env, model
        self.lock = threading.Lock()
        rows = read_jsonl(self.path)
        self.done = {r["key"] for r in rows if r["condition"] == condition and not r.get("failed")}
        self.failed = {r["key"] for r in rows if r["condition"] == condition and r.get("failed")}

    def todo(self, questions, retry_failed: bool = False):
        return [(i, s) for i, s in questions
                if i.key not in self.done and (retry_failed or i.key not in self.failed)]

    def alias(self, pred: str, gold: str) -> float:
        if not pred:
            return 0.0
        for kb in (self.env.kb, self.env.ref_kb):
            if kb is not None and gold in kb.resolve(pred):
                return 1.0
        return 0.0

    def write(self, inst, sel, pred, usage: dict, seconds: float, trace: dict, error: str | None = None,
              extra: dict | None = None):
        pred = "" if pred is None else str(pred).strip()
        rec = {
            "key": inst.key, "qid": inst.qid, "variant": inst.variant, "cat": inst.variant, "rmode": inst.rmode,
            "condition": self.condition, "method": self.method, "model": self.model, "kb": "train-only",
            "question": inst.question, "gold": inst.answer, "prediction": pred,
            "em": exact_match(pred, inst.answer), "contains": contains_match(pred, inst.answer),
            "unknown": is_unknown(pred) or not pred, "alias": self.alias(pred, inst.answer),
            "n_llm_calls": usage.get("calls", 0), "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0), "llm_errors": usage.get("errors", 0),
            "seconds": round(seconds, 1), "failed": bool(error), "error": error,
            "t1": list(inst.t1), "t2": list(inst.t2),
        }
        if extra:
            rec.update(extra)
        with self.lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            with open(self.trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": inst.key, "condition": self.condition, "prediction": pred,
                                    "error": error, "trace": trace}, ensure_ascii=False, default=str) + "\n")
        return rec


def run_questions(items, fn, workers: int, deadline: float = 0.0, label: str = "baseline"):
    """fn(inst, sel) for every item, `workers` at a time; nothing is started after `deadline` (unix time)."""
    t0, n, skipped = time.time(), 0, 0
    with ThreadPoolExecutor(max(1, workers)) as pool:
        def guarded(it):
            if deadline and time.time() > deadline:
                return "skip"
            return fn(*it)
        futs = [pool.submit(guarded, it) for it in items]
        for f in as_completed(futs):
            n += 1
            if f.result() == "skip":
                skipped += 1
            if n % 25 == 0 or n == len(futs):
                print(f"[{label}] {n}/{len(futs)} ({time.time() - t0:.0f}s)", flush=True)
    if skipped:
        print(f"[{label}] {skipped} not started: the time budget ran out (the same command runs them later)",
              flush=True)
    return skipped


def short(x, n: int = 4000):
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + f"... [{len(s) - n} more chars]"


def same_text(a: str, b: str) -> bool:
    return norm(a) == norm(b)
