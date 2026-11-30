"""Rebuild the deletion instances against an external corpus (the Search-R1 wiki-18 dump).

The KB and the questions stay the same (2WikiMultiHopQA chains); what changes is where the
deleted facts can be found again. For a sample of chain questions this script
  1. scans the corpus once for the names of the chain entities and values (Aho-Corasick),
  2. takes the passages that mention subject AND object of a fact as its candidate sources
     (R+ keeps the best candidates; whether one really states the fact is judged at selection),
  3. blocks all of them for R- (the fact cannot be found again),
and writes a data directory that run_pilot.py can use (corpus.json points at the corpus).

python scripts/prepare_wiki18.py --src data --out data_wiki18 \
       --corpus /root/wiki18/wiki-18.jsonl --index /root/wiki18/e5_Flat.index
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kbgap.corpus import JsonlCorpus, check_alignment, parse_line  # noqa: E402
from kbgap.kb import KnowledgeBase  # noqa: E402
from kbgap.pipeline import read_jsonl, write_jsonl  # noqa: E402
from kbgap.retriever import MentionIndex  # noqa: E402
from kbgap.text import norm, strip_paren  # noqa: E402
from kbgap.variants import VariantBuilder  # noqa: E402

_AUTO = None
_PATH = None


def _init(path, forms):
    global _AUTO, _PATH
    import ahocorasick
    _PATH = path
    _AUTO = ahocorasick.Automaton()
    for i, f in enumerate(forms):
        _AUTO.add_word(f, (i, len(f)))
    _AUTO.make_automaton()


def _scan(job):
    """Passages [first, last) -> {form id: [passage ids]} (whole-word matches on normalized text)."""
    first, last, start = job
    hits = defaultdict(list)
    with open(_PATH, "rb") as f:
        f.seek(start)
        for pid in range(first, last):
            d = parse_line(f.readline(), pid)
            text = norm(f"{d['title']}. {d['text']}")
            n = len(text)
            seen = set()
            for end, (fid, ln) in _AUTO.iter(text):
                if fid in seen:
                    continue
                b = end - ln
                if (b >= 0 and text[b].isalnum()) or (end + 1 < n and text[end + 1].isalnum()):
                    continue
                seen.add(fid)
                hits[fid].append(pid)
    return {k: np.asarray(v, dtype=np.int64) for k, v in hits.items()}


def scan_corpus(corpus: JsonlCorpus, forms: list[str], workers: int, chunk: int = 20000) -> dict:
    jobs = [(a, min(a + chunk, len(corpus)), int(corpus.offsets[a])) for a in range(0, len(corpus), chunk)]
    parts = defaultdict(list)
    t0 = time.time()
    if workers <= 1:
        _init(corpus.path, forms)
        results = map(_scan, jobs)
    else:
        pool = mp.Pool(workers, initializer=_init, initargs=(corpus.path, forms))
        results = pool.imap(_scan, jobs)
    for n, res in enumerate(results, 1):
        for fid, arr in res.items():
            parts[fid].append(arr)
        if n % 100 == 0 or n == len(jobs):
            print(f"[scan] {n}/{len(jobs)} chunks ({time.time() - t0:.0f}s)", flush=True)
    if workers > 1:
        pool.close()
    return {forms[fid]: np.concatenate(arrs) for fid, arrs in parts.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data", help="prepared 2Wiki data dir (KB, aliases, chain questions)")
    ap.add_argument("--out", default="data_wiki18")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--index", default=None, help="FAISS index for the corpus (backend e5)")
    ap.add_argument("--backend", choices=["e5", "bm25"], default="e5")
    ap.add_argument("--model", default="intfloat/e5-base-v2")
    ap.add_argument("--n-questions", type=int, default=1500, help="chain questions to prepare (random sample)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=min(48, os.cpu_count() or 1))
    ap.add_argument("--keep-sources", type=int, default=30, help="candidate source passages kept per R+ instance")
    ap.add_argument("--max-block", type=int, default=20000, help="skip R- if more passages would be blocked")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    with open(os.path.join(a.src, "kb_triples.json"), encoding="utf-8") as f:
        triples = [tuple(t) for t in json.load(f)]
    with open(os.path.join(a.src, "aliases.json"), encoding="utf-8") as f:
        aliases = json.load(f)
    kb = KnowledgeBase(triples, aliases)
    questions = read_jsonl(os.path.join(a.src, "chain_questions.jsonl"))
    qs = sorted(questions, key=lambda q: q["qid"])
    random.Random(a.seed).shuffle(qs)
    qs = qs[:a.n_questions]

    probe = VariantBuilder(kb, MentionIndex({}))
    forms = set()
    for q in qs:
        (x, _, d), (_, _, y) = q["evidences"]
        t0, t1 = q["sf_titles"]
        forms |= probe.forms(x, t0) | probe.forms(d, t1) | probe.forms(y, None)
    forms = sorted(forms)
    corpus = JsonlCorpus(a.corpus)
    bad = check_alignment(corpus, a.index)
    if bad:
        raise SystemExit(f"[prep] corpus and index do not line up: {bad}. "
                         f"Re-run scripts/get_wiki18.py (it repairs a tar-wrapped corpus).")
    print(f"[prep] {len(qs)} questions, {len(forms)} surface forms, {len(corpus):,} passages, "
          f"{a.workers} workers (ids line up with the index)", flush=True)
    postings = scan_corpus(corpus, forms, a.workers)
    print(f"[prep] forms found in the corpus: {len(postings)}/{len(forms)}", flush=True)

    builder = VariantBuilder(kb, MentionIndex(postings))
    rows, reasons = [], Counter()

    def rank(src, inst):
        """Likeliest sources first: the subject's own article, then the object's, then the rest."""
        s_forms = builder.forms(inst.gap_subject, inst.gap_title)
        o_forms = builder.forms(inst.gold_fill, None)

        def key(pid):
            t = norm(corpus[pid]["title"])
            t = {t, strip_paren(t)}
            return (0 if t & s_forms else 1 if t & o_forms else 2, pid)
        return sorted(src[:5000], key=key)

    for q in qs:
        for rmode in ("R+", "R-"):
            ok, why = builder.build(q, rmode)
            for v, r in why.items():
                reasons[f"{rmode}:{v}:{r}"] += 1
            for v, inst in ok.items():
                if rmode == "R-" and len(inst.block_docs) > a.max_block:
                    reasons[f"{rmode}:{v}:too_many_to_block"] += 1
                    continue
                if rmode == "R+":
                    inst.source_docs = rank(inst.source_docs, inst)[:a.keep_sources]
                else:
                    inst.source_docs = inst.source_docs[:a.keep_sources]
                reasons[f"{rmode}:{v}:ok"] += 1
                rows.append(inst.to_dict())
    write_jsonl(os.path.join(a.out, "instances.jsonl"), rows)
    for name in ("kb_triples.json", "aliases.json", "chain_questions.jsonl"):
        shutil.copyfile(os.path.join(a.src, name), os.path.join(a.out, name))
    cfg = {"backend": a.backend, "corpus": os.path.abspath(a.corpus), "model": a.model}
    if a.index:
        cfg["index"] = os.path.abspath(a.index)
    with open(os.path.join(a.out, "corpus.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    by_q = defaultdict(set)
    for r in rows:
        by_q[r["qid"]].add((r["variant"], r["rmode"]))
    full = {rm: sum({("A", rm), ("B", rm), ("C", rm)} <= s for s in by_q.values()) for rm in ("R+", "R-")}
    print("[prep] instances:", len(rows), "| questions with A, B and C:", full)
    print("[prep] reasons:", dict(sorted(reasons.items())))
    print(f"[prep] wrote {a.out}/ (corpus.json -> {cfg['backend']})")


if __name__ == "__main__":
    main()
