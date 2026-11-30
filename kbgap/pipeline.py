"""Load prepared artifacts into memory."""
from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass

from .kb import KnowledgeBase
from .retriever import BM25Search
from .variants import Instance


def read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows, mode: str = "w"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


@dataclass
class Workspace:
    kb: KnowledgeBase
    search: object            # BM25Search or DenseSearch: .search(query, k, exclude) and .docs[i]
    questions: dict           # qid -> chain question dict
    instances: dict           # qid -> {(variant, rmode): Instance}


def load_search(data_dir: str):
    """corpus.json (written by scripts/prepare_wiki18.py) selects an external corpus:
         {"backend": "e5",   "corpus": ".../wiki-18.jsonl", "index": ".../e5_Flat.index", "model": "intfloat/e5-base-v2"}
         {"backend": "bm25", "corpus": ".../some.jsonl"}       (small corpora, tests)
       Without it, the project's own 2Wiki paragraphs (corpus.jsonl) are searched with BM25."""
    cfg_path = os.path.join(data_dir, "corpus.json")
    if not os.path.exists(cfg_path):
        docs = read_jsonl(os.path.join(data_dir, "corpus.jsonl"))
        return BM25Search(docs, index_dir=os.path.join(data_dir, "bm25"))
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    from .corpus import JsonlCorpus
    corpus = JsonlCorpus(cfg["corpus"])
    if cfg.get("backend") == "bm25":
        return BM25Search([corpus[i] for i in range(len(corpus))], index_dir=os.path.join(data_dir, "bm25_ext"))
    from .dense import DenseSearch, HashEncoder, RemoteDenseSearch
    url = os.environ.get("RETRIEVER_URL")
    if url:                                # index served by scripts/retriever_server.py (loaded once per job)
        return RemoteDenseSearch(corpus, url)
    return DenseSearch(corpus, index_path=cfg["index"], model=cfg.get("model", "intfloat/e5-base-v2"),
                       device=os.environ.get("RETRIEVER_DEVICE") or None,
                       encoder=HashEncoder() if cfg.get("encoder") == "hash" else None)


def load_workspace(data_dir: str) -> Workspace:
    with open(os.path.join(data_dir, "kb_triples.json"), encoding="utf-8") as f:
        triples = [tuple(t) for t in json.load(f)]
    with open(os.path.join(data_dir, "aliases.json"), encoding="utf-8") as f:
        aliases = json.load(f)
    kb = KnowledgeBase(triples, aliases)
    search = load_search(data_dir)
    questions = {q["qid"]: q for q in read_jsonl(os.path.join(data_dir, "chain_questions.jsonl"))}
    inst = defaultdict(dict)
    for row in read_jsonl(os.path.join(data_dir, "instances.jsonl")):
        i = Instance.from_dict(row)
        inst[i.qid][(i.variant, i.rmode)] = i
    return Workspace(kb, search, questions, dict(inst))
