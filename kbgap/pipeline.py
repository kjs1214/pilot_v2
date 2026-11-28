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
    search: BM25Search
    questions: dict           # qid -> chain question dict
    instances: dict           # qid -> {(variant, rmode): Instance}


def load_workspace(data_dir: str) -> Workspace:
    with open(os.path.join(data_dir, "kb_triples.json"), encoding="utf-8") as f:
        triples = [tuple(t) for t in json.load(f)]
    with open(os.path.join(data_dir, "aliases.json"), encoding="utf-8") as f:
        aliases = json.load(f)
    docs = read_jsonl(os.path.join(data_dir, "corpus.jsonl"))
    kb = KnowledgeBase(triples, aliases)
    search = BM25Search(docs, index_dir=os.path.join(data_dir, "bm25"))
    questions = {q["qid"]: q for q in read_jsonl(os.path.join(data_dir, "chain_questions.jsonl"))}
    inst = defaultdict(dict)
    for row in read_jsonl(os.path.join(data_dir, "instances.jsonl")):
        i = Instance.from_dict(row)
        inst[i.qid][(i.variant, i.rmode)] = i
    return Workspace(kb, search, questions, dict(inst))
