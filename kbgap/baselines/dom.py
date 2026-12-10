"""DoM (AAAI 2026: KG agent + Wikipedia agent + judge for incomplete KGs), run with its own code.

Its agents are imported from the pinned clone (planner, kg_retriever_gog, rag_retriever, judge, verifier,
controller, memory_gog) and run as its main_gog.py runs them, in Hybrid mode (KG and Wikipedia for every
sub-question, then its judge), with main_gog.py's argparse defaults: temperature 0.4 (exploration) / 0
(reasoning), max_length 512, kg_width 3, max_iterations 6, two Wikipedia pages per entity, three chunks of
500 gpt-3.5 tokens (overlap 30), its default model branch ("deepseek").

What the adapter changes, from the outside:
  * KG          its Freebase functions (tools/kg_search.py: one-hop triples, id -> name, name -> ids with
                types) answer from the train-only KB (kb_api.KBGraph); mid_crucial_triples is empty.
  * Wikipedia   its search_wikipedia_by_keyword asks the live Wikipedia API for the pages matching an entity
                name. Here: E5 over wiki-18 with the name, the first two distinct articles, each article's
                passages joined (wiki-18 keeps them together) - the corpus every other run searches.
  * ranking     its chunks are ranked by its own rank server (utils/rag_rank_server.py: bge-m3, then
                bge-reranker-v2-m3). The server's module is imported in this process and its functions are
                called as its /rank_texts endpoint calls them; the hard-coded model paths point to the hub
                models (fp16 when the GPU is short of memory next to a 32B model; CPU if there is none left).
  * model       its OpenAI clients go to our server (llm_patch), whatever model name its branches set.
  * logging     its tprint lines go to <out>/dom.log instead of the console.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import threading
import time

from . import common, llm_patch
from .kb_api import KBGraph

GRAPH: KBGraph | None = None
ENV = None
_RANK_LOCK = threading.Lock()
_LOG_LOCK = threading.Lock()
_LOG = None
ARGS = dict(retriever_mode="Hybri", llm_model="deepseek", max_length=512, temperature_exploration=0.4,
            temperature_reasoning=0.0, kg_width=3, max_iterations=6, rag_search_top_k=2, rag_chunk_top_k=3,
            rag_chunk_model="gpt-3.5-turbo", rag_chunk_size=500, rag_chunk_overlap=30)


def _tprint(*args, **kwargs):
    if _LOG is None:
        return
    with _LOG_LOCK:
        _LOG.write(time.strftime("%Y-%m-%d %H:%M:%S ") + f"[{llm_patch.current_question()}] "
                   + " ".join(str(a) for a in args) + "\n")
        _LOG.flush()


# ---- KG (tools/kg_search.py)
def _one_hop(entity_ids):
    return GRAPH.one_hop(entity_ids)


def _id_to_name(entity_id):
    return GRAPH.to_name(entity_id[3:] if entity_id.startswith("ns:") else entity_id)


def _types_by_id(entity):
    names = GRAPH.resolve_id(entity)
    return GRAPH.types(names[0]) if names else []


def _id_records(name):
    return GRAPH.id_records(name, n=3)


# ---- Wikipedia (tools/rag_search.py)
def search_pages(keyword, top_k=10, re_rank=False):
    docs = ENV.search.docs
    ids = ENV.top_ids(keyword, max(20, 10 * int(top_k)))
    picked, seen = [], set()
    for pid in ids:
        t = docs[pid]["title"]
        if t not in seen:
            seen.add(t)
            picked.append((t, pid))
        if len(picked) >= top_k:
            break
    out = []
    for t, pid in picked:
        texts = [docs[i]["text"] for i in ENV.page_ids(pid)]
        out.append({"title": t, "summary": texts[0] if texts else "", "full_url": f"wiki-18:{t}",
                    "text": "\n".join(texts)})
    return out


# ---- the rank server, in process
def load_ranker(root: str):
    import torch
    import transformers
    free = torch.cuda.mem_get_info()[0] / 2**30 if torch.cuda.is_available() else 0.0
    device = "cuda" if free >= 4.0 else "cpu"
    half = device == "cuda" and free < 8.0
    names = {"bge-m3": os.environ.get("KBGAP_DOM_EMB_MODEL", "BAAI/bge-m3"),             # overrides: smoke tests only
             "bge-reranker-v2-m3": os.environ.get("KBGAP_DOM_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")}

    def redirect(orig, is_model):
        def f(path, *a, **k):
            base = os.path.basename(str(path).rstrip("/"))
            path = names.get(base, path)
            if is_model and half:
                k.setdefault("torch_dtype", torch.float16)
            return orig(path, *a, **k)
        return f
    saved = {}
    for cls, is_model in ((transformers.AutoTokenizer, False), (transformers.AutoModel, True),
                          (transformers.AutoModelForSequenceClassification, True)):
        saved[cls] = cls.from_pretrained
        cls.from_pretrained = redirect(cls.from_pretrained, is_model)
    saved_avail = torch.cuda.is_available
    if device == "cpu":
        torch.cuda.is_available = lambda: False
    try:
        common.stub_module("fastapi", FastAPI=_FakeFastAPI)
        mod = importlib.import_module("utils.rag_rank_server")
    finally:
        for cls, fn in saved.items():
            cls.from_pretrained = fn
        torch.cuda.is_available = saved_avail
    print(f"[dom] rank models on {device}{' (fp16)' if half else ''}, {free:.1f} GiB GPU memory was free", flush=True)
    return mod


class _FakeFastAPI:
    def __init__(self, *a, **k):
        pass

    def post(self, *a, **k):
        return lambda fn: fn

    get = post


def setup(root: str, env, graph: KBGraph, log_path: str):
    global GRAPH, ENV, _LOG
    GRAPH, ENV = graph, env
    _LOG = open(log_path, "a", encoding="utf-8")
    common.ensure_tiktoken()

    class _SW:
        def __init__(self, *a, **k):
            pass

        def setReturnFormat(self, *a):
            pass

        def setQuery(self, *a):
            pass

        def query(self):
            raise RuntimeError("SPARQL is not available: the KB is served by kbgap.baselines.kb_api")
    common.stub_module("SPARQLWrapper", force=True, SPARQLWrapper=_SW, JSON="json")

    class _Wiki:
        def __init__(self, *a, **k):
            pass

        def page(self, *a, **k):
            raise RuntimeError("live Wikipedia is not used: pages come from wiki-18")
    common.stub_module("wikipediaapi", Wikipedia=_Wiki)
    if root not in sys.path:
        sys.path.insert(0, root)
    os.chdir(root)
    import utils.base_utils as bu
    bu.tprint = _tprint
    import tools.kg_search as kg
    kg.get_1hop_triples = _one_hop
    kg.convert_id_to_name = _id_to_name
    kg.get_types_by_entity_id = _types_by_id
    kg.retrieve_id2types_by_name = _id_records
    import tools.rag_search as rs
    rs.search_wikipedia_by_keyword = search_pages
    import tools.llm as tl
    tl.tprint = _tprint
    rrs = load_ranker(root)
    from agents import rag_retriever

    def rank_chunks_by_similarity(self, chunks, question):
        """What its /rank_texts endpoint does, called in process."""
        try:
            with _RANK_LOCK:
                index, _ = rrs.build_faiss_index(chunks)
                results = rrs.retrieve_and_rerank(question, chunks, index, top_k=self.chunk_top_k)
            return [chunks[chunks.index(doc)] for doc, _ in results]
        except Exception as e:  # noqa: BLE001 - its client falls back the same way
            _tprint(f"rank failed: {type(e).__name__}: {e}")
            return chunks[:self.chunk_top_k]
    rag_retriever.RAGRetrieverAgent.rank_chunks_by_similarity = rank_chunks_by_similarity
    mods = {}
    for name, attr in (("tools.memory_gog", "Memory"), ("agents.planner", "PlannerAgent"),
                       ("agents.kg_retriever_gog", "KGRetrieverAgent"), ("agents.rag_retriever", "RAGRetrieverAgent"),
                       ("agents.judge", "JudgeAgent"), ("agents.verifier", "VerifierAgent"),
                       ("agents.controller", "ControllerAgent")):
        m = importlib.import_module(name)
        if hasattr(m, "tprint"):
            m.tprint = _tprint
        mods[attr] = getattr(m, attr)
    return mods


def answer_one(mods, question: str, topic_id: str, topic_name: str):
    """The body of main_gog.py's loop for one question."""
    a = ARGS
    memory = mods["Memory"](a["retriever_mode"], a["llm_model"], a["max_length"], a["temperature_exploration"],
                            a["temperature_reasoning"], a["kg_width"], a["max_iterations"], a["rag_search_top_k"],
                            a["rag_chunk_top_k"], a["rag_chunk_model"], a["rag_chunk_size"], a["rag_chunk_overlap"],
                            question)
    entities = {topic_id: topic_name}
    for entity_id in entities:
        memory.update("id_to_name", {entity_id: entities[entity_id].lower()})
        memory.update("name_to_id", {entities[entity_id].lower(): entity_id})
        memory.append("entities", entities[entity_id])
    memory.extend("mid_crucial_triples", [])
    agents = {"planner": mods["PlannerAgent"](memory), "kg": mods["KGRetrieverAgent"](memory),
              "rag": mods["RAGRetrieverAgent"](memory), "judge": mods["JudgeAgent"](memory),
              "verifier": mods["VerifierAgent"](memory)}
    mods["ControllerAgent"](memory, agents).run(question)
    return {k: memory.get(k) for k in ("plan", "total_entities", "kg_results", "rag_results", "history", "errors",
                                        "final_answers")}


_STR_TO_LIST = None


def answer_list(text):
    """DoM's final answer is the text inside its braces, "['A', 'B']"; read it as its evaluate.py does
    (a bare answer is wrapped first, then str_to_list)."""
    if text is None or not str(text).strip():
        return []
    s = str(text).strip()
    if "[" not in s:
        s = '["' + s + '"]'
    return [x for x in _STR_TO_LIST(s) if x]


def run(env, questions, rec, root: str, model: str, workers: int, deadline: float, retry_failed: bool = False):
    global _STR_TO_LIST
    spec = importlib.util.spec_from_file_location("dom_evaluate", os.path.join(root, "evaluate.py"))
    ev = importlib.util.module_from_spec(spec)
    graph = KBGraph(env.kb)
    print(f"[dom] KB graph: {len(graph.names):,} entities with ids", flush=True)
    mods = setup(root, env, graph, os.path.join(os.path.dirname(rec.path), "dom.log"))
    spec.loader.exec_module(ev)            # its evaluate.py: how it reads its own answers
    _STR_TO_LIST = ev.str_to_list

    def one(inst, sel):
        t0 = time.time()
        topic = graph.topic_id(inst.t1[0])
        err, res = None, {}
        with llm_patch.question(inst.key):
            try:
                res = answer_one(mods, inst.question, topic, inst.t1[0])
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
        answers = answer_list(res.get("final_answers"))
        pred = answers[0] if answers else None          # questions here have one answer: its first
        if pred is None and err is None:
            err = "dom: no final answer"
        trace = {k: common.short(v, 6000) for k, v in res.items()}
        trace["answers"] = answers
        trace["topic"] = [topic, inst.t1[0], topic in graph.name_of]
        rec.write(inst, sel, pred, llm_patch.usage_of(inst.key), time.time() - t0, trace, error=err,
                  extra={"topic_in_kb": topic in graph.name_of, "n_steps": len(res.get("plan") or [])})

    todo = rec.todo(questions, retry_failed)
    print(f"[dom] {len(todo)} questions to run ({len(rec.done)} done)", flush=True)
    common.run_questions(todo, one, workers, deadline, label="dom")
