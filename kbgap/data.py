"""Load 2WikiMultiHopQA and build the KB triples, passage corpus and alias table.

KB      = union of the evidence triples of every dev question (all 4 types).
Corpus  = all dev context paragraphs, deduplicated by title.
Aliases = KB entity name <-> Wikipedia paragraph title (the question uses the title form,
          the KB uses the Wikidata label, e.g. 'Clara Novello' vs 'Clara Anastasia Novello').
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict

from .text import norm, strip_paren

HF_REPO = "voidful/2WikiMultihopQA"


def download_split(raw_dir: str, split: str = "dev") -> str:
    """Fetch dev.json (56 MB) or train.json (682 MB) of 2WikiMultiHopQA unless already there."""
    path = os.path.join(raw_dir, f"{split}.json")
    if os.path.exists(path):
        return path
    from huggingface_hub import hf_hub_download
    os.makedirs(raw_dir, exist_ok=True)
    return hf_hub_download(HF_REPO, f"{split}.json", repo_type="dataset", local_dir=raw_dir)


def download_dev(raw_dir: str) -> str:
    return download_split(raw_dir, "dev")


def stream_evidence_triples(path: str) -> set:
    """Evidence triples of a split without loading the whole file (train.json is 682 MB)."""
    import ijson
    triples = set()
    with open(path, "rb") as f:
        for ev in ijson.items(f, "item.evidences"):
            for e in ev:
                if len(e) == 3 and all(e):
                    triples.add(tuple(clean(x) for x in e))
    return triples


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def load_dev(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for d in data:
        out.append({
            "qid": d["_id"],
            "type": d["type"],
            "question": d["question"],
            "answer": clean(d["answer"]),
            "evidences": [tuple(clean(x) for x in e) for e in d["evidences"]],
            "sf_titles": list(dict.fromkeys(t for t, _ in d["supporting_facts"])),
            "context": [(t, " ".join(s.strip() for s in sents)) for t, sents in d["context"]],
        })
    return out


def build_corpus(data: list[dict]) -> list[dict]:
    """Deduplicate paragraphs by title (keep the longest text)."""
    by_title: dict[str, str] = {}
    for d in data:
        for title, text in d["context"]:
            text = clean(text)
            if len(text) > len(by_title.get(title, "")):
                by_title[title] = text
    return [{"id": i, "title": t, "text": by_title[t]} for i, t in enumerate(sorted(by_title))]


def build_kb_triples(data: list[dict], extra=()) -> list[tuple[str, str, str]]:
    """KB = evidence triples of the dev questions, plus (optionally) those of another split.
    The extra split only thickens the KB (more facts per entity, more entities); questions,
    passages and deletions always come from dev."""
    triples = {e for d in data for e in d["evidences"] if all(e)}
    triples |= {tuple(t) for t in extra}
    return sorted(triples)


def is_chain(d: dict) -> bool:
    ev = d["evidences"]
    return (d["type"] in ("compositional", "inference") and len(ev) == 2
            and ev[0][2] == ev[1][0] and len(d["sf_titles"]) == 2)


def build_aliases(data: list[dict], triples) -> dict[str, list[str]]:
    """norm(alias) -> list of KB entity names."""
    alias: dict[str, set[str]] = defaultdict(set)

    def add(a: str, name: str):
        for form in {norm(a), norm(strip_paren(a))}:
            if form:
                alias[form].add(name)

    names = {s for s, _, _ in triples} | {o for _, _, o in triples}
    for n in names:
        add(n, n)
    for d in data:
        ev, sf = d["evidences"], d["sf_titles"]
        if is_chain(d):
            # supporting-fact order follows the hops: sf[0] describes ev[0] subject, sf[1] the bridge.
            add(sf[0], ev[0][0])
            add(sf[1], ev[1][0])
            continue
        for s, _, _ in ev:
            for t in sf:
                if norm(strip_paren(t)) == norm(strip_paren(s)):
                    add(t, s)
    return {k: sorted(v) for k, v in alias.items()}
