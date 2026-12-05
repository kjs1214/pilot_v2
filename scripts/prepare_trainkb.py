"""Build a data directory whose KB comes from the 2Wiki TRAIN split only.

The questions are dev chain questions, as everywhere else, but nothing of the dev split goes into the
KB: triples and name aliases are read from train.json alone, and no fact is deleted. Whether a chain
fact  X --r1--> D --r2--> Y  is in the KB is decided by what the train questions happened to cover:

  NP  both chain facts are in the KB                       (nothing missing; like 0s)
  NA  the first-hop fact is missing, the second is there   (like gap A: going back to the KB pays off)
  NB  the first-hop fact is there, the second is missing   (like gap B)
  NN  both are missing                                     (going back to the KB finds nothing)

A question is kept only if the KB cannot mislead about it (same checks as the deletion instances):
  * a fact that is in the KB is reachable under the name the question uses, and its slot has one value;
  * for a missing fact, the name does not lead to another entity, the slot has no other value, and the
    value does not appear under another relation;
  * for both chain facts, some corpus passage mentions subject and object (candidate sources; whether
    one really states the fact is judged at selection, as for R+).
The search corpus is the same as in --like (nothing is blocked).

python scripts/prepare_trainkb.py --like data_wiki18 --out data_wiki18_trainkb --train-json data/raw/train.json
Writes kb_triples.json, aliases.json (train only), chain_questions.jsonl, corpus.json (copied),
instances.jsonl (variant = NP / NA / NB / NN, rmode = R+, nothing deleted or blocked) and
trainkb.jsonl (per question: category, what the KB has for X and D, candidate sources of both facts).
"""
import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kbgap.corpus import JsonlCorpus, check_alignment  # noqa: E402
from kbgap.data import build_aliases, clean, download_split  # noqa: E402
from kbgap.kb import KnowledgeBase  # noqa: E402
from kbgap.pipeline import read_jsonl, write_jsonl  # noqa: E402
from kbgap.retriever import MentionIndex, PhraseIndex  # noqa: E402
from kbgap.text import norm, strip_paren  # noqa: E402
from kbgap.variants import Instance, VariantBuilder, probe_question, probe_questions  # noqa: E402

CATS = {(True, True): "NP", (False, True): "NA", (True, False): "NB", (False, False): "NN"}


def stream_train(path: str) -> list[dict]:
    """What the KB needs from each train question (evidence triples, paragraph titles, type), read
    without loading the 682 MB file. Contexts, questions and answers are not kept."""
    import ijson
    out = []
    with open(path, "rb") as f:
        for d in ijson.items(f, "item"):
            ev = [tuple(clean(x) for x in e) for e in (d.get("evidences") or [])
                  if len(e) == 3 and all(isinstance(x, str) for x in e)]
            out.append({"type": d.get("type"), "evidences": ev,
                        "sf_titles": list(dict.fromkeys(t for t, _ in d.get("supporting_facts") or []))})
    return out


def train_kb(recs: list[dict]):
    """(triples, aliases) exactly as kbgap.data builds them for dev, but from the train questions."""
    triples = sorted({e for r in recs for e in r["evidences"] if all(e)})
    return triples, build_aliases(recs, triples)


def status(kb: KnowledgeBase, names: list[str]) -> str:
    """What a lookup of the entity shows when its chain fact is missing."""
    if not names:
        return "absent"                      # "No entity named ..." (the KB has never heard of it)
    return "other_facts" if any(kb.out.get(n) for n in names) else "no_subject"


def classify(kb: KnowledgeBase, triples: set, q: dict):
    """(category, reject reason or None, what the KB has for X, what it has for D)."""
    (x, r1, d), (_, r2, y) = [tuple(e) for e in q["evidences"]]
    title0, title1 = q["sf_titles"]
    h1, h2 = (x, r1, d) in triples, (d, r2, y) in triples
    cat = CATS[(h1, h2)]
    names_x = list(dict.fromkeys(kb.resolve(title0) + kb.resolve(x)))
    names_d = list(dict.fromkeys(kb.resolve(title1) + kb.resolve(d)))
    x_status = "present" if h1 else status(kb, names_x)
    d_status = "present" if h2 else status(kb, names_d)
    reason = None
    if h1:
        if kb.resolve(title0) != [x]:
            reason = "x_name"                # the question's name for X does not lead to X alone
        elif kb.objects(x, r1) != {d}:
            reason = "ambiguous_slot1"
    else:
        if any(n != x for n in names_x):
            reason = "x_other_entity"        # the name leads to some other entity's triples
        elif any(kb.objects(n, r1) for n in names_x):
            reason = "other_value1"          # the KB gives another value for the missing slot
        elif any(t[2] in (d, y) for n in names_x for t in kb.out.get(n, [])):
            reason = "leak1"                 # the bridge (or the answer) is there under another relation
    if reason is None:
        if h2:
            if kb.resolve(title1) != [d]:
                reason = "d_name"
            elif kb.objects(d, r2) != {y}:
                reason = "ambiguous_slot2"
        else:
            if any(n != d for n in names_d):
                reason = "d_other_entity"
            elif any(kb.objects(n, r2) for n in names_d):
                reason = "other_value2"
            elif any(t[2] == y for n in names_d for t in kb.out.get(n, [])):
                reason = "leak2"
    return cat, reason, x_status, d_status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--like", default="data_wiki18",
                    help="prepared data dir whose questions (chain_questions.jsonl) and corpus (corpus.json) are used")
    ap.add_argument("--out", default="data_wiki18_trainkb")
    ap.add_argument("--train-json", default=None, help="2Wiki train.json (downloaded to --raw-dir if missing)")
    ap.add_argument("--raw-dir", default=os.path.join("data", "raw"))
    ap.add_argument("--workers", type=int, default=min(48, os.cpu_count() or 1))
    ap.add_argument("--keep-sources", type=int, default=30, help="candidate source passages kept per fact")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)

    path = a.train_json if a.train_json and os.path.exists(a.train_json) else download_split(a.raw_dir, "train")
    recs = stream_train(path)
    triples, aliases = train_kb(recs)
    kb = KnowledgeBase(triples, aliases)
    tset = set(triples)
    print(f"[prep] train split: {len(recs):,} questions -> {len(triples):,} triples, {len(aliases):,} names, "
          f"{len(kb.relations)} relations ({time.time() - t0:.0f}s)", flush=True)

    questions = sorted(read_jsonl(os.path.join(a.like, "chain_questions.jsonl")), key=lambda q: q["qid"])
    reasons, kept = Counter(), []
    for q in questions:
        cat, reason, xs, ds = classify(kb, tset, q)
        reasons[f"{cat}:{reason or 'kb_ok'}"] += 1
        if reason is None:
            kept.append((q, cat, xs, ds))
    print(f"[prep] {len(questions)} dev chain questions; in the train-only KB: "
          + ", ".join(f"{c} {sum(v for k, v in reasons.items() if k.startswith(c + ':'))}" for c in CATS.values())
          + f"; usable (the KB cannot mislead): {len(kept)}", flush=True)

    with open(os.path.join(a.like, "corpus.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    corpus = JsonlCorpus(cfg["corpus"])
    probe = VariantBuilder(kb, MentionIndex({}))
    forms = set()
    for q, _, _, _ in kept:
        (x, _, d), (_, _, y) = q["evidences"]
        forms |= probe.forms(x, q["sf_titles"][0]) | probe.forms(d, q["sf_titles"][1]) | probe.forms(y, None)
    forms = sorted(forms)
    if cfg.get("backend") == "bm25":            # small corpora (tests): index the texts directly
        phrases = PhraseIndex([corpus[i] for i in range(len(corpus))])
    else:
        bad = check_alignment(corpus, cfg.get("index"))
        if bad:
            raise SystemExit(f"[prep] corpus and index do not line up: {bad}")
        import prepare_wiki18 as PW
        print(f"[prep] scanning {len(corpus):,} passages for {len(forms)} surface forms, {a.workers} workers", flush=True)
        phrases = MentionIndex(PW.scan_corpus(corpus, forms, a.workers))
    builder = VariantBuilder(kb, phrases)

    def ranked(src, s_forms, o_forms):
        """Likeliest sources first: the subject's own article, then the object's, then the rest."""
        def key(pid):
            t = norm(corpus[pid]["title"])
            t = {t, strip_paren(t)}
            return (0 if t & s_forms else 1 if t & o_forms else 2, pid)
        return sorted(sorted(src)[:5000], key=key)[:a.keep_sources]

    rows, side = [], []
    for q, cat, xs, ds in kept:
        (x, r1, d), (_, r2, y) = [tuple(e) for e in q["evidences"]]
        title0, title1 = q["sf_titles"]
        fx, fd, fy = builder.forms(x, title0), builder.forms(d, title1), builder.forms(y, None)
        src1, src2 = builder.phrases.both(fx, fd), builder.phrases.both(fd, fy)
        if not src1 or not src2:
            reasons[f"{cat}:no_source_passage{'1' if not src1 else '2'}"] += 1
            continue
        reasons[f"{cat}:ok"] += 1
        src1, src2 = ranked(src1, fx, fd), ranked(src2, fd, fy)
        hop = 2 if cat == "NB" else 1           # the fact the instance is "about": the first missing one
        s, title, r, o = (d, title1, r2, y) if hop == 2 else (x, title0, r1, d)
        rows.append(Instance(
            key=f"{q['qid']}|{cat}|R+", qid=q["qid"], qtype=q["type"], question=q["question"],
            answer=q["answer"], variant=cat, rmode="R+", t1=(x, r1, d), t2=(d, r2, y),
            title0=title0, title1=title1, gap_subject=s, gap_title=title, gap_relation=r, gold_fill=o,
            deleted=[], removed_relations=[], source_docs=src2 if hop == 2 else src1, block_docs=[],
            probe=probe_question(title, r), fact_hop=hop, probes=probe_questions(title, r),
            subj_freq=builder.freq(fd if hop == 2 else fx), fill_freq=builder.freq(fy if hop == 2 else fd),
        ).to_dict())
        side.append({"qid": q["qid"], "cat": cat, "x_status": xs, "d_status": ds, "src1": src1, "src2": src2})

    with open(os.path.join(a.out, "kb_triples.json"), "w", encoding="utf-8") as f:
        json.dump(triples, f, ensure_ascii=False)
    with open(os.path.join(a.out, "aliases.json"), "w", encoding="utf-8") as f:
        json.dump(aliases, f, ensure_ascii=False)
    shutil.copyfile(os.path.join(a.like, "chain_questions.jsonl"), os.path.join(a.out, "chain_questions.jsonl"))
    with open(os.path.join(a.out, "corpus.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    # the two files a job checks for are written last, so a half-written directory is never taken as ready
    write_jsonl(os.path.join(a.out, "instances.jsonl"), rows)
    write_jsonl(os.path.join(a.out, "trainkb.jsonl"), side)
    ok = Counter(s["cat"] for s in side)
    stats = {"train_questions": len(recs), "triples": len(triples), "relations": len(kb.relations),
             "dev_chain_questions": len(questions), "prepared": dict(ok), "reasons": dict(sorted(reasons.items())),
             "x_status": dict(Counter(f"{s['cat']}:{s['x_status']}" for s in side if s["cat"] in ("NA", "NN"))),
             "d_status": dict(Counter(f"{s['cat']}:{s['d_status']}" for s in side if s["cat"] in ("NB", "NN")))}
    with open(os.path.join(a.out, "trainkb_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)
    print("[prep] prepared questions:", dict(ok))
    print("[prep] reasons:", stats["reasons"])
    print("[prep] X in the KB when the first-hop fact is missing:", stats["x_status"])
    print(f"[prep] wrote {a.out}/ in {time.time() - t0:.0f}s (KB from the train split only)")


if __name__ == "__main__":
    main()
