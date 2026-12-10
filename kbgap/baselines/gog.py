"""GoG (Xu et al., 2024: Generate-on-Graph, KG question answering over an incomplete KG), with its own code.

src/GoG.py and src/environment.py are imported from the pinned clone; their loop does the work: the
Thought / Action / Observation prompt with its examples (prompts_v2), Search[...] (one-hop subgraph, relations
filtered by the model, at most 5 triples per relation), Generate[...] (triples from the model's own
knowledge, given the known triples most like the thought), Finish[...], the roll-back and two-hop expansion
on Finish[unknown], and the answer without the KG at the end. Settings: its argparse defaults (temperature
0.7, max_length 256, n_related_triples 10, max_n_expand 3, sc_num 1, prompts_v2).

What the adapter changes, from the outside:
  * KG          its Freebase functions (kb_interface/freebase_func.py: one-hop triples, id -> name, types) and
                its name -> id service (bm25_name2ids) answer from the train-only KB (kb_api.KBGraph).
                The KB has no deleted triples to simulate: mid_crucial_triples is empty, the gaps are real.
  * topic       the question's first chain subject, as an id ("m.kb..."), as its datasets give it.
  * model       its OpenAI client goes to our server (llm_patch).
  * spaCy       en_core_web_lg is loaded once and shared (GoG loads it for every question).
  * threads     GoG runs questions in processes (spawn); here in threads, each question with its own
                environment, as its find_answer does.
GoG has no text search: what the KB lacks it generates from the model's knowledge (our condition G).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import threading
import time

from . import common, llm_patch
from .kb_api import KBGraph

GRAPH: KBGraph | None = None


def _one_hop(entity_ids):
    return GRAPH.one_hop(entity_ids)


def _two_hop(entity_id, one_hop_relations=None):
    triples, rels = GRAPH.one_hop(entity_id)
    out = list(triples)
    for t in triples:
        for x in (t[0], t[2]):
            if isinstance(x, str) and x.startswith("m.") and x != entity_id:
                more, _ = GRAPH.one_hop(x)
                out.extend(more)
    return out, sorted({t[1] for t in out})


def _id_to_name(entity_id):
    return GRAPH.to_name(entity_id[3:] if entity_id.startswith("ns:") else entity_id)


def _types(entity_id):
    names = GRAPH.resolve_id(entity_id)
    return GRAPH.types(names[0]) if names else []


def _name_to_id(label):
    found = GRAPH.lookup(label)
    return GRAPH.mid[found[0]] if found else None


def _id2types_by_name(name):
    return GRAPH.id_types(name, n=1)


class _LockedNLP:
    """One spaCy pipeline shared by all threads; calls are serialized."""

    def __init__(self, nlp):
        self.nlp, self.lock = nlp, threading.Lock()

    def __call__(self, text, *a, **k):
        with self.lock:
            return self.nlp(text, *a, **k)

    def __getattr__(self, k):
        return getattr(self.nlp, k)


def setup(root: str, graph: KBGraph):
    global GRAPH
    GRAPH = graph
    os.environ.setdefault("SPARQLPATH", "http://kbgap-kb.invalid/sparql")
    os.environ.setdefault("base_url", os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    os.environ.setdefault("opeani_api_keys", os.environ.get("OPENAI_API_KEY", "EMPTY"))
    common.fix_sklearn_logger()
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
    common.stub_module("FlagEmbedding", FlagReranker=common._Unused)
    st = common.stub_module("sentence_transformers", SentenceTransformer=common._Unused)
    if not hasattr(st, "util"):
        st.util = common.stub_module("sentence_transformers.util", force=True)
    common.stub_module("dotenv", load_dotenv=lambda *a, **k: None)
    common.stub_module("datasets", load_dataset=common._Unused)       # its utils import it; loading data is ours
    common.stub_module("bm25_name2ids", force=True, retrieve_id2types_by_name=_id2types_by_name)
    import spacy
    cache = {}
    orig_load = spacy.load
    lock = threading.Lock()

    def load(name, *a, **k):
        with lock:
            if name not in cache:
                cache[name] = _LockedNLP(orig_load(name, *a, **k))
            return cache[name]
    spacy.load = load

    src = os.path.join(root, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    os.chdir(root)                       # its prompts are read relative to the repository root
    from kb_interface import freebase_func as ff
    ff.get_1hop_triples = _one_hop
    ff.get_2hop_triples = _two_hop
    ff.convert_id_to_name = _id_to_name
    ff.get_types = _types
    ff.convert_name_to_id = _name_to_id
    import environment  # noqa: F401  (binds the patched functions)
    for name in ("get_1hop_triples", "get_2hop_triples", "get_types"):
        setattr(environment, name, getattr(ff, name))
    spec = importlib.util.spec_from_file_location("gog_main", os.path.join(src, "GoG.py"))
    gm = importlib.util.module_from_spec(spec)
    sys.modules["gog_main"] = gm
    spec.loader.exec_module(gm)
    return gm


def quiet_logs(log_path: str):
    """GoG logs every prompt at DEBUG to the console; keep warnings there and the rest in a file."""
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    logger.add(log_path, level="DEBUG", rotation="200 MB", enqueue=True)


def gog_args(model: str, out_file: str) -> argparse.Namespace:
    """GoG.py's argparse defaults (its __main__ block), with our model and output file."""
    a = argparse.Namespace(dataset="data/kbgap/heldout.json", max_length=256, temperature=0.7, width=3, depth=3,
                           remove_unnecessary_rel=True, LLM_type=model, opeani_api_keys=None, num_retain_entity=5,
                           prune_tools="llm", force=False, n_process=1, no_kg=False, output_dir="results",
                           max_n_expand=3, n_related_triples=10, wiki=False, wiki_num=3, prompt_dir="prompts_v2",
                           sc_num=1)
    a.output_file = out_file
    return a


def run(env, questions, rec, root: str, model: str, workers: int, deadline: float, retry_failed: bool = False):
    graph = KBGraph(env.kb)
    print(f"[gog] KB graph: {len(graph.names):,} entities with ids", flush=True)
    gm = setup(root, graph)
    quiet_logs(os.path.join(os.path.dirname(rec.path), "gog.log"))
    out_file = os.path.join(os.path.dirname(rec.path), "gog_raw.jsonl")
    args = gog_args(model, out_file)
    results = {}
    orig_write = gm.write_results

    def write_results(data, env_, prediction, args_):
        orig_write(data, env_, prediction, args_)
        results[data["index"]] = (prediction, env_.records, env_.llm_output)
    gm.write_results = write_results

    def one(inst, sel):
        t0 = time.time()
        topic = graph.topic_id(inst.t1[0])
        data = {"question": inst.question, "topic_entity": {topic: inst.t1[0]}, "mid_crucial_triples": [],
                "answer": [inst.answer], "index": inst.key}
        err = None
        with llm_patch.question(inst.key):
            try:
                gm.find_answer(0, [0], args, [data])
            except Exception as e:  # noqa: BLE001 - find_answer catches its own errors; this is ours
                err = f"{type(e).__name__}: {e}"
        pred_list, records, llm_out = results.pop(inst.key, (None, [], None))
        pred = None
        if pred_list:
            first = [p for p in pred_list if p and str(p).strip()]
            pred = str(first[0]).strip().strip('"').strip("'") if first else None
        if pred is None and err is None:
            err = "gog: no answer written"
        trace = {"predictions": pred_list, "records": common.short(records, 12000), "llm_output": llm_out,
                 "topic": [topic, inst.t1[0], topic in graph.name_of]}
        rec.write(inst, sel, pred, llm_patch.usage_of(inst.key), time.time() - t0, trace, error=err,
                  extra={"topic_in_kb": topic in graph.name_of, "n_steps": len(records or []),
                         # its fallback: the answer from the question alone (after a step failed to parse, or the
                         # expansions ran out), not from the KG
                         "no_kg_answer": bool(llm_out)})

    todo = rec.todo(questions, retry_failed)
    print(f"[gog] {len(todo)} questions to run ({len(rec.done)} done)", flush=True)
    common.run_questions(todo, one, workers, deadline, label="gog")
