"""The chain questions that scripts/prepare_trainkb.py left out, as a data directory of their own (DESIGN 13.20).

prepare_trainkb.py keeps a dev chain question only if (1) the train-only KB cannot mislead about it (the names lead
to one entity, the slots have one value, nothing leaks through another relation) and (2) for both chain facts some
corpus passage mentions subject and object. Every result so far is on questions that passed both. This script takes
the KB, the questions and the corpus of an existing train-only data directory (--tk), repeats the two checks with the
same code, and writes the questions that did NOT pass as instances (categories as before: NP / NA / NB / NN by which
chain facts the KB has), so that the same conditions can be run on them: does a result hold on what was left out?

python scripts/prepare_rejected.py --tk data_wiki18_trainkb --out data_wiki18_trainkb_rej
Writes kb_triples.json, aliases.json, chain_questions.jsonl, corpus.json (copies of --tk's), instances.jsonl,
trainkb.jsonl (per question: cat, x_status, d_status, src1, src2 and why it was left out: reject, kb_reason,
has_source) and rejected_stats.json (every chain question by category: kept, left out by reason).

A check before anything is written: the questions that pass both checks here must be the questions of
--tk/trainkb.jsonl, in the same categories. A few differences (--tolerance, 1% of the kept questions) are set aside
and counted ("unexplained"); more than that means the KB, the corpus or the code differ from what built --tk, and
the script stops with exit 3 (nothing is written, so no run starts on a wrong question set).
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
from kbgap.kb import KnowledgeBase  # noqa: E402
from kbgap.pipeline import read_jsonl, write_jsonl  # noqa: E402
from kbgap.retriever import MentionIndex, PhraseIndex  # noqa: E402
from kbgap.text import norm, strip_paren  # noqa: E402
from kbgap.variants import Instance, VariantBuilder, probe_question, probe_questions  # noqa: E402
from prepare_trainkb import classify  # noqa: E402

CAT_ORDER = ("NP", "NA", "NB", "NN")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tk", default="data_wiki18_trainkb", help="the train-only data dir (prepare_trainkb.py)")
    ap.add_argument("--out", default="data_wiki18_trainkb_rej")
    ap.add_argument("--workers", type=int, default=min(48, os.cpu_count() or 1))
    ap.add_argument("--keep-sources", type=int, default=30, help="candidate source passages kept per fact")
    ap.add_argument("--tolerance", type=float, default=0.01,
                    help="share of the kept questions that may differ from --tk before the script stops")
    a = ap.parse_args()
    t0 = time.time()
    done = [os.path.join(a.out, n) for n in ("instances.jsonl", "trainkb.jsonl", "rejected_stats.json")]
    if all(os.path.exists(p) and os.path.getsize(p) > 0 for p in done):
        print(f"[rej] {a.out} is ready (delete it to build it again)", flush=True)
        return 0

    with open(os.path.join(a.tk, "kb_triples.json"), encoding="utf-8") as f:
        triples = [tuple(t) for t in json.load(f)]
    with open(os.path.join(a.tk, "aliases.json"), encoding="utf-8") as f:
        aliases = json.load(f)
    kb = KnowledgeBase(triples, aliases)
    tset = set(triples)
    kept_side = {r["qid"]: r for r in read_jsonl(os.path.join(a.tk, "trainkb.jsonl"))}
    questions = sorted(read_jsonl(os.path.join(a.tk, "chain_questions.jsonl")), key=lambda q: q["qid"])
    print(f"[rej] {a.tk}: {len(triples):,} triples, {len(questions)} dev chain questions, {len(kept_side)} of them "
          f"prepared", flush=True)

    rows = []                                   # (q, cat, kb reason or None, x status, d status)
    for q in questions:
        cat, reason, xs, ds = classify(kb, tset, q)
        rows.append((q, cat, reason, xs, ds))

    with open(os.path.join(a.tk, "corpus.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    corpus = JsonlCorpus(cfg["corpus"])
    probe = VariantBuilder(kb, MentionIndex({}))
    forms = set()
    for q, _, _, _, _ in rows:
        (x, _, d), (_, _, y) = q["evidences"]
        forms |= probe.forms(x, q["sf_titles"][0]) | probe.forms(d, q["sf_titles"][1]) | probe.forms(y, None)
    forms = sorted(forms)
    if cfg.get("backend") == "bm25":            # small corpora (tests): index the texts directly
        phrases = PhraseIndex([corpus[i] for i in range(len(corpus))])
    else:
        bad = check_alignment(corpus, cfg.get("index"))
        if bad:
            raise SystemExit(f"[rej] corpus and index do not line up: {bad}")
        import prepare_wiki18 as PW
        print(f"[rej] scanning {len(corpus):,} passages for {len(forms)} surface forms, {a.workers} workers", flush=True)
        phrases = MentionIndex(PW.scan_corpus(corpus, forms, a.workers))
    builder = VariantBuilder(kb, phrases)

    def ranked(src, s_forms, o_forms):
        """Likeliest sources first: the subject's own article, then the object's, then the rest (as prepare_trainkb)."""
        def key(pid):
            t = norm(corpus[pid]["title"])
            t = {t, strip_paren(t)}
            return (0 if t & s_forms else 1 if t & o_forms else 2, pid)
        return sorted(sorted(src)[:5000], key=key)[:a.keep_sources]

    insts, side, counts = [], [], Counter()
    mine_ok, cat_of, diff_cat = set(), {}, []
    pending = []
    for q, cat, reason, xs, ds in rows:
        (x, r1, d), (_, r2, y) = [tuple(e) for e in q["evidences"]]
        title0, title1 = q["sf_titles"]
        fx, fd, fy = builder.forms(x, title0), builder.forms(d, title1), builder.forms(y, None)
        src1, src2 = builder.phrases.both(fx, fd), builder.phrases.both(fd, fy)
        cat_of[q["qid"]] = cat
        if reason is None and src1 and src2:
            mine_ok.add(q["qid"])
            if q["qid"] in kept_side and kept_side[q["qid"]]["cat"] != cat:
                diff_cat.append(q["qid"])
            continue
        pending.append((q, cat, reason, xs, ds, (x, r1, d), (d, r2, y), title0, title1, fx, fd, fy, src1, src2))

    kept = set(kept_side)
    only_tk, only_here = sorted(kept - mine_ok), sorted(mine_ok - kept)
    n_diff = len(only_tk) + len(only_here) + len(diff_cat)
    print(f"[rej] check against {a.tk}: {len(mine_ok & kept)} questions pass here and there; {len(only_tk)} only "
          f"there, {len(only_here)} only here, {len(diff_cat)} in another category", flush=True)
    limit = max(5, int(a.tolerance * max(len(kept), 1)))
    if n_diff > limit:
        print(f"[rej] STOP: {n_diff} differences (more than {limit}). The KB, the corpus or the code differ from what "
              f"built {a.tk}; nothing was written. Examples: only there {only_tk[:3]}, only here {only_here[:3]}, "
              f"category {diff_cat[:3]}", flush=True)
        return 3
    unexplained = set(only_tk) | set(only_here) | set(diff_cat)

    for q, cat, reason, xs, ds, t1, t2, title0, title1, fx, fd, fy, src1, src2 in pending:
        if q["qid"] in kept:                    # prepared there, left out here: set aside (counted as unexplained)
            continue
        no_src = [h for h, s in ((1, src1), (2, src2)) if not s]
        reject = reason or f"no_source_passage{no_src[0]}"
        group = "kb" if reason else "no_source"
        counts[(cat, reject)] += 1
        counts[(cat, "group:" + group + ("" if not reason else (":text" if not no_src else ":no_text")))] += 1
        s1, s2 = ranked(src1, fx, fd), ranked(src2, fd, fy)
        hop = 2 if cat == "NB" else 1           # the fact the instance is "about", as in prepare_trainkb.py
        x, r1, d = t1
        _, r2, y = t2
        s, title, r, o = (d, title1, r2, y) if hop == 2 else (x, title0, r1, d)
        insts.append(Instance(
            key=f"{q['qid']}|{cat}|R+", qid=q["qid"], qtype=q["type"], question=q["question"],
            answer=q["answer"], variant=cat, rmode="R+", t1=t1, t2=t2,
            title0=title0, title1=title1, gap_subject=s, gap_title=title, gap_relation=r, gold_fill=o,
            deleted=[], removed_relations=[], source_docs=s2 if hop == 2 else s1, block_docs=[],
            probe=probe_question(title, r), fact_hop=hop, probes=probe_questions(title, r),
            subj_freq=builder.freq(fd if hop == 2 else fx), fill_freq=builder.freq(fy if hop == 2 else fd),
        ).to_dict())
        side.append({"qid": q["qid"], "cat": cat, "x_status": xs, "d_status": ds, "src1": s1, "src2": s2,
                     "reject": reject, "kb_reason": reason, "group": group, "no_source_hops": no_src,
                     "has_source": not no_src})

    by_cat = {}
    for cat in CAT_ORDER:
        total = sum(1 for _, c, _, _, _ in rows if c == cat)
        n_kept = sum(1 for qid in kept if cat_of.get(qid) == cat and qid not in unexplained)
        n_unex = sum(1 for qid in unexplained if cat_of.get(qid) == cat)
        rej = {k[1]: v for k, v in sorted(counts.items()) if k[0] == cat and not k[1].startswith("group:")}
        grp = {k[1][6:]: v for k, v in sorted(counts.items()) if k[0] == cat and k[1].startswith("group:")}
        by_cat[cat] = {"all": total, "kept": n_kept, "left_out": sum(rej.values()), "unexplained": n_unex,
                       "reasons": rej, "groups": grp}
    stats = {"tk": os.path.abspath(a.tk), "dev_chain_questions": len(questions), "kept": len(kept - unexplained),
             "left_out": len(insts), "unexplained": len(unexplained), "by_cat": by_cat,
             "check": {"both": len(mine_ok & kept), "only_tk": len(only_tk), "only_here": len(only_here),
                       "other_category": len(diff_cat)}}

    os.makedirs(a.out, exist_ok=True)
    for name in ("kb_triples.json", "aliases.json", "chain_questions.jsonl", "corpus.json"):
        shutil.copyfile(os.path.join(a.tk, name), os.path.join(a.out, name))
    # the files a job checks for are written last, so a half-written directory is never taken as ready
    write_jsonl(os.path.join(a.out, "instances.jsonl"), insts)
    write_jsonl(os.path.join(a.out, "trainkb.jsonl"), side)
    with open(os.path.join(a.out, "rejected_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)
    for cat in CAT_ORDER:
        b = by_cat[cat]
        print(f"[rej] {cat}: {b['all']} chain questions, {b['kept']} prepared, {b['left_out']} left out "
              f"({100 * b['left_out'] / max(b['all'], 1):.0f}%): " + ", ".join(f"{k} {v}" for k, v in b["reasons"].items()),
              flush=True)
    print(f"[rej] wrote {a.out}/: {len(insts)} left-out questions as instances ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
