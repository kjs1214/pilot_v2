"""Load prepared artifacts into memory."""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass

from .kb import KnowledgeBase
from .retriever import BM25Search
from .variants import Instance


def read_jsonl(path: str) -> list[dict]:
    """Records of a JSONL file. A last line that a stopped job left cut off (not a whole record) is skipped with a
    warning, so that the same command can continue; a bad line anywhere else still raises."""
    if not os.path.exists(path):
        return []
    out, bad = [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            if bad is not None:
                raise bad
            try:
                out.append(json.loads(line))
            except ValueError as e:
                bad = e
    if bad is not None:
        print(f"[warn] {path}: its last line is cut off (a job was stopped while writing it); skipped",
              file=sys.stderr, flush=True)
    return out


def repair_tail(path: str) -> None:
    """Before appending: drop a last line without its newline (a record a stopped job did not finish writing), so
    that the next record does not end up on the same line."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        size = pos = f.tell()
        cut = 0
        while pos > 0:
            start = max(0, pos - (1 << 16))
            f.seek(start)
            i = f.read(pos - start).rfind(b"\n")
            if i >= 0:
                cut = start + i + 1
                break
            pos = start
        f.truncate(cut)
    print(f"[warn] {path}: dropped a last line cut off by a stopped job ({size - cut} bytes); it is run again",
          file=sys.stderr, flush=True)


def write_jsonl(path: str, rows, mode: str = "w"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if mode == "a":
        repair_tail(path)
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
