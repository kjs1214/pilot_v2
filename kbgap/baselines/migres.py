"""MIGRES (Wang et al., 2024: missing-information-guided retrieval), run with its own code in our environment.

Its code/pipeline.py is imported from the pinned clone and its own classes do the work (RetGBatched with
its prompts, Reranker, Bm25Searcher, verify_info). The settings are those of its code/migres.sh:
top_k 5, max_iter 5, --gpt_knowledge, --entail_judge, num_bm25 50 candidates per query, relevance 3.0.
What the adapter changes, from the outside:
  * search      its BM25 searcher asks pyserini's LuceneSearcher; a stand-in LuceneSearcher returns E5 over
                wiki-18 (the corpus MIGRES was released for, with the retriever of every other run), in the
                fields its searcher reads (raw JSON with title / contents, a score). Its own bge reranker
                then picks among the 50 candidates as released.
  * model       its OpenAI client goes to our server (llm_patch). MIGRES passes no temperature, so the
                OpenAI default applies (llm_patch).
  * NLI filter  --entail_judge loads T5-XXL (11B, 23 GB in bf16). It fits next to a 14B model on one A100,
                not next to a 32B one, so it is off for every model (MIGRES_NLI=off, the default): one setting
                across the four models. MIGRES_NLI=auto turns it on for the 14B-class models only, =on always;
                every record says whether it was on.
  * batches     MIGRES runs a whole dataset as one batch and writes nothing before the end. Here it runs
                chunks of questions (its own batching inside a chunk), so an interrupted job loses one chunk.
  * deepspeed   imported and never used: stubbed.
Two conditions:
  B:migres      as released (no KB; known information starts empty)
  B:migres+kb   the KB's two-hop neighbourhood of the topic entity is given as its first known information
                (what a KG-augmented RAG method retrieves), so that MIGRES sees the KB our agents see.
"""
from __future__ import annotations

import copy
import importlib.machinery
import importlib.util
import json
import os
import sys
import threading
import time
import types

from . import common, llm_patch

_SEARCH_ENV = None      # common.Env, set before MIGRES builds its searcher


class _Hit:
    __slots__ = ("raw", "score", "docid")

    def __init__(self, raw, score, docid):
        self.raw, self.score, self.docid = raw, score, docid


class LuceneSearcher:
    """Stand-in for pyserini.search.lucene.LuceneSearcher (only what MIGRES's Bm25Searcher calls)."""

    def __init__(self, index_dir=None, *a, **k):
        if _SEARCH_ENV is None:
            raise RuntimeError("kbgap search environment not set")
        self.env = _SEARCH_ENV

    @classmethod
    def from_prebuilt_index(cls, name, *a, **k):
        return cls(name)

    def set_bm25(self, k1=0.9, b=0.4):
        pass

    def search(self, query, k=10, *a, **kw):
        ids = self.env.top_ids(query, k)
        hits = []
        for rank, pid in enumerate(ids):
            d = self.env.search.docs[pid]
            raw = json.dumps({"id": str(pid), "title": d.get("title", ""), "contents": d.get("text", "")},
                             ensure_ascii=False)
            hits.append(_Hit(raw, float(len(ids) - rank), str(pid)))   # rank order; MIGRES reranks anyway
        return hits


def install_pyserini_shim():
    for name in ("pyserini", "pyserini.search", "pyserini.search.lucene"):
        mod = types.ModuleType(name)
        mod.__path__ = []
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
        mod._kbgap_stub = True
        sys.modules[name] = mod
    sys.modules["pyserini"].search = sys.modules["pyserini.search"]
    sys.modules["pyserini.search"].lucene = sys.modules["pyserini.search.lucene"]
    sys.modules["pyserini.search.lucene"].LuceneSearcher = LuceneSearcher


def kb_lines(env, inst, cap: int = 80) -> list[str]:
    """The KB's two-hop neighbourhood of the topic entity: its triples, then the triples of the entities
    they point to (train-only KB), as "s | r | o" lines."""
    kb = env.kb
    names = kb.resolve(inst.t1[0])
    lines, seen = [], set()

    def add(t):
        line = " | ".join(t)
        if line not in seen and len(lines) < cap:
            seen.add(line)
            lines.append(line)
    first = [t for n in names for t in kb.out.get(n, [])]
    for t in first:
        add(t)
    for t in first:
        for t2 in kb.out.get(t[2], []):
            add(t2)
    return lines


def nli_wanted(model: str) -> bool:
    mode = os.environ.get("MIGRES_NLI", "off").lower()
    if mode in ("on", "1", "true", "yes"):
        return True
    if mode in ("off", "0", "false", "no"):
        return False
    m = model.lower()
    return any(s in m for s in ("14b", "phi-4", "7b", "8b", "3b"))


def load_pipeline(root: str, argv: list[str]):
    code = os.path.join(root, "code")
    common.stub_module("deepspeed", force=True)
    common.stub_module("omegaconf", DictConfig=dict, OmegaConf=common._Unused)
    common.stub_module("nltk")
    install_pyserini_shim()
    if code not in sys.path:
        sys.path.insert(0, code)
    sys.argv = ["pipeline.py"] + argv
    spec = importlib.util.spec_from_file_location("migres_pipeline", os.path.join(code, "pipeline.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["migres_pipeline"] = mod
    spec.loader.exec_module(mod)          # parses sys.argv at import, as when run as a script
    return mod


def run(env, questions, rec_plain, rec_kb, root: str, model: str, workers: int, chunk: int, deadline: float,
        retry_failed: bool = False, conditions=("B:migres", "B:migres+kb")):
    global _SEARCH_ENV
    _SEARCH_ENV = env
    common.ensure_tiktoken()
    nli = nli_wanted(model)
    work = os.path.join(os.path.dirname(rec_plain.path), "migres_work")
    os.makedirs(work, exist_ok=True)
    argv = ["--data_path", os.path.join(work, "data.json"), "--save_path", os.path.join(work, "save.json"),
            "--index_dir", "kbgap-e5-wiki18", "--api_model", model,
            "--top_k", "5", "--k1", "0.9", "--bm25_b", "0.4", "--max_iter", "5", "--gpt_knowledge",
            "--search_type", "bm25", "--num_process", str(workers), "--num_return", "1", "--relevance", "3.0"]
    if nli:
        argv.append("--entail_judge")
    mod = load_pipeline(root, argv)
    margs = mod.args
    print(f"[migres] settings: top_k {margs.top_k}, max_iter {margs.max_iter}, candidates {margs.num_bm25}, "
          f"gpt_knowledge {margs.gpt_knowledge}, entail_judge {margs.entail_judge} (MIGRES_NLI="
          f"{os.environ.get('MIGRES_NLI', 'off')})", flush=True)

    # one reranker for the whole run (RetGBatched builds one per batch)
    rr = mod.Reranker(margs)
    mod.Reranker = lambda a: rr
    nli_component = None
    if margs.entail_judge:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        name = "google/t5_xxl_true_nli_mixture"
        t0 = time.time()
        m = AutoModelForSeq2SeqLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="auto")
        nli_component = [m, AutoTokenizer.from_pretrained(name, use_fast=False)]
        print(f"[migres] NLI model loaded in {time.time() - t0:.0f}s on {m.device}", flush=True)
    searcher = [mod.Bm25Searcher(margs.index_dir, margs)]

    key_of: dict[str, str] = {}
    orig_ask = mod.process_item_to_ask

    def ask(item, model_name, num_return):
        llm_patch.set_question(key_of.get(item.get("ori_question")))
        return orig_ask(item, model_name, num_return)
    mod.process_item_to_ask = ask

    def run_chunk(items, with_kb: bool, rec):
        data = [{"question": inst.question, "answer": inst.answer, "id": inst.key} for inst, _ in items]
        for inst, _ in items:
            key_of[inst.question] = inst.key
        t0 = time.time()
        it = mod.RetGBatched(data, margs, searcher=searcher, model_name=margs.api_model, wikiData=None,
                             nli_component=nli_component, world_size=1)
        given = {}
        if with_kb:
            for inst, _ in items:
                given[inst.key] = kb_lines(env, inst)
                it.known_info[inst.question].extend(given[inst.key])
            it.known_info_backup = copy.deepcopy(it.known_info)
        it._iteration()
        per_q = (time.time() - t0) / max(1, len(items))
        by_q = {d["question"]: d for d in it.data}
        for inst, sel in items:
            d = by_q.get(inst.question, {})
            res = d.get("final_res")
            pred, err = None, None
            if isinstance(res, dict):
                ans = res.get("answer")
                pred = ans.get("text") if isinstance(ans, dict) else ans
            if pred is None:
                err = "migres: no final answer" + (" (model call failed)" if d.get("fail") else "")
            if isinstance(pred, (list, tuple)):
                pred = pred[0] if pred else None
            if pred is not None and str(pred).strip().lower() in ("unanswerable", "none", "unknown"):
                pred = "unknown"
            trace = {"history": common.short(d.get("history"), 12000),
                     "known_information": d.get("known information"),
                     "queries": d.get("Missing info & query generated"), "final_res": res,
                     "kb_given": given.get(inst.key)}
            rec.write(inst, sel, pred, llm_patch.usage_of(inst.key), per_q, trace, error=err,
                      extra={"nli": bool(nli_component), "kb_given": len(given.get(inst.key) or [])})

    for cond, rec, with_kb in (("B:migres", rec_plain, False), ("B:migres+kb", rec_kb, True)):
        if cond not in conditions:
            continue
        todo = rec.todo(questions, retry_failed)
        print(f"[migres] {cond}: {len(todo)} questions to run ({len(rec.done)} done)", flush=True)
        # one question text per chunk (MIGRES keys everything by the question text)
        chunks, cur, seen = [], [], set()
        for it_ in todo:
            if len(cur) >= chunk or it_[0].question in seen:
                chunks.append(cur)
                cur, seen = [], set()
            cur.append(it_)
            seen.add(it_[0].question)
        if cur:
            chunks.append(cur)
        for n, ch in enumerate(chunks, 1):
            if deadline and time.time() > deadline:
                print(f"[migres] time budget reached: {len(chunks) - n + 1} chunks left for a later run", flush=True)
                break
            t0 = time.time()
            try:
                run_chunk(ch, with_kb, rec)
            except Exception as e:  # noqa: BLE001 - isolate the failing question(s)
                print(f"[migres] chunk failed ({type(e).__name__}: {e}); running its questions one by one",
                      flush=True)
                for one in ch:
                    try:
                        run_chunk([one], with_kb, rec)
                    except Exception as e1:  # noqa: BLE001
                        rec.write(one[0], one[1], None, llm_patch.usage_of(one[0].key), 0.0, {},
                                  error=f"{type(e1).__name__}: {e1}", extra={"nli": bool(nli_component)})
            print(f"[migres] {cond}: chunk {n}/{len(chunks)} ({len(ch)} questions, {time.time() - t0:.0f}s)",
                  flush=True)
