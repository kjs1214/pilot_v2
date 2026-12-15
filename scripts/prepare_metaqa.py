"""Build MetaQA 2-hop data directories for the agent (DESIGN 13.14): a second dataset with another KB, another
corpus and random gaps, in the format scripts/run_trainkb.py reads (the same files prepare_trainkb.py writes).

Inputs (scripts/metaqa.sh downloads them, pinned and checksummed):
  --kb       MetaQA kb.txt (subject|relation|object, 134,741 lines)
  --test     2-hop/vanilla/qa_test.txt ("question with [topic]<TAB>answer|answer|...")
  --dev      2-hop/vanilla/qa_dev.txt  (the gate questions)
  --wiki     WikiMovies knowledge_source/wiki.txt (the movie articles PullNet used as its corpus)

KB.  The agent's KB drops every MetaQA triple independently with probability --drop (0.5, seed --seed), as PullNet
did; the reference KB (scoring only) keeps all. Relation names are MetaQA's with spaces for underscores; the three
person relations also get a person -> movie triple (directed, wrote, starred in), derived from the kept triples, so a
dropped fact is gone in both directions.

Questions (each split). Kept when, in order:
  1 the gold answer is one entity;
  2 the words of the question (the [topic] left out) name one or two of the six relations a movie article can state
    (no words of tags, ratings or votes);
  3 exactly one path through the full KB uses every named relation, has one value in each of its two slots and
    reaches the answer (X -r1-> D -r2-> Y; MetaQA's question-type files are not in the copy we pin, so the words
    choose the relations and the KB the direction and order), and it passes through a movie (one of its two steps
    goes person -> movie; two such steps mean a person and a movie share a name);
  4 the person on the person -> movie step is named only in articles of movies the full KB links to that person
    (else a passage search can find another of their movies and an answer outside the gold one);
  5 the KB checks of prepare_trainkb.py (classify): names lead to one entity, a slot the KB has holds one value, and
    a missing fact does not leak through another entity or relation;
  6 for both chain facts some corpus passage names the subject and the object (candidate sources).
Category (NP / NA / NB / NN) = which of the two chain facts survived the drop, as for 2Wiki.

Corpus.  Each article split at sentence ends into passages of about 100 words (the size of wiki-18's), one JSONL
line each in the Search-R1 format ({"id": i, "contents": "\"Title\"\\nText"}). Searched with BM25 (DESIGN 13.14: in
a check before any run, kb_fill's queries found a source passage of the person -> movie fact in the top 3 for 95% of
the questions with BM25 and 45% with E5, which misses rare person names; movie -> value facts: 94% and 100%). An E5
index can be used instead (--encoder e5, built by scripts/build_e5_index.py; hash: a test index).

python scripts/prepare_metaqa.py --kb raw/kb.txt --test raw/qa_test.txt --dev raw/qa_dev.txt --wiki raw/wiki.txt \
    --out data_metaqa --corpus-out metaqa/wikimovies.jsonl
Writes data_metaqa/ (test) and data_metaqa_dev/ (dev), each with kb_triples.json, aliases.json, ref/ (the full KB),
chain_questions.jsonl, corpus.json, instances.jsonl, trainkb.jsonl and metaqa_stats.json (counts, filter reasons and
the category shares that weight the report).
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kbgap.kb import KnowledgeBase  # noqa: E402
from kbgap.pipeline import write_jsonl  # noqa: E402
from kbgap.retriever import PhraseIndex  # noqa: E402
from kbgap.text import norm, strip_paren  # noqa: E402
from kbgap.variants import Instance, VariantBuilder, probe_question, probe_questions  # noqa: E402
from prepare_trainkb import CATS, classify  # noqa: E402

NAME = {"directed_by": "directed by", "written_by": "written by", "starred_actors": "starred actors",
        "release_year": "release year", "in_language": "in language", "has_genre": "has genre",
        "has_tags": "has tags", "has_imdb_votes": "has imdb votes", "has_imdb_rating": "has imdb rating"}
INVERSE = {"directed_by": "directed", "written_by": "wrote", "starred_actors": "starred in"}
PERSON = tuple(INVERSE)
# the words that name a relation (the question's [topic] is removed first)
WORDS = {
    "directed_by": r"direct",
    "written_by": r"writ|wrote|screenplay|script",
    "starred_actors": r"star|actor|actress|\bact|appear|cast",
    "release_year": r"releas|\byears?\b|\bwhen\b|\bdates?\b",
    "has_genre": r"genre|\btypes?\b|\bkinds?\b|\bsorts?\b",
    "in_language": r"language",
}
NO_TEXT = r"\btags?\b|describ|\babout\b|rating|rated|votes|popular|famous"
WORDS_PER_PASSAGE = 100


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_kb(path):
    triples, bad = set(), 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) != 3 or not all(p.strip() for p in parts) or parts[1] not in NAME:
                bad += 1
                continue
            triples.add(tuple(p.strip() for p in parts))
    return sorted(triples), bad


def named(raw):
    """MetaQA triples -> the KB's triples: MetaQA's relation names, plus person -> movie for the person relations."""
    out = [(s, NAME[r], o) for s, r, o in raw]
    out += [(o, INVERSE[r], s) for s, r, o in raw if r in INVERSE]
    return sorted(set(out))


def aliases_of(triples):
    """Every name of the KB under its normalized form and without a trailing parenthesis (the KB's own names only)."""
    al = defaultdict(list)
    for name in sorted({t[0] for t in triples} | {t[2] for t in triples}):
        for key in (norm(name), norm(strip_paren(name))):
            if key and name not in al[key]:
                al[key].append(name)
    return dict(al)


def read_articles(path):
    """[(title, [sentence, ...])] from wiki.txt: numbered lines, an empty line between articles, line 1 the title."""
    arts, cur = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if cur:
                    arts.append((cur[0], cur[1:]))
                cur = []
                continue
            cur.append(line.split(" ", 1)[1].strip() if " " in line else "")
    if cur:
        arts.append((cur[0], cur[1:]))
    return [(t, [s for s in ss if s]) for t, ss in arts if t]


def passages_of(arts):
    """[(title, text)]: each article cut at sentence ends into pieces of about WORDS_PER_PASSAGE words."""
    out = []
    for title, sents in arts:
        cur, n = [], 0
        for s in sents:
            w = len(s.split())
            if cur and n + w > WORDS_PER_PASSAGE:
                out.append((title, " ".join(cur)))
                cur, n = [], 0
            cur.append(s)
            n += w
        if cur:
            out.append((title, " ".join(cur)))
    return out


def read_questions(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            q, _, a = line.partition("\t")
            m = re.search(r"\[(.+?)\]", q)
            out.append((i, q.strip(), m.group(1).strip() if m else None, [x.strip() for x in a.split("|") if x.strip()]))
    return out


class Graph:
    """The full MetaQA KB with both directions, in MetaQA's own relation names ("r" and "r^-1")."""

    def __init__(self, raw):
        self.adj = defaultdict(lambda: defaultdict(set))
        self.movies_of = defaultdict(set)          # person -> movies the KB links to them (any person relation)
        for s, r, o in raw:
            self.adj[s][r].add(o)
            self.adj[o][r + "^-1"].add(s)
            if r in PERSON:
                self.movies_of[o].add(s)

    def path(self, t, answer, rels):
        """The single-valued paths t -r1-> d -r2-> answer that use every relation in rels (one or two)."""
        hits = []
        for r1 in rels:
            for r2 in rels:
                if len(rels) == 2 and r1 == r2:
                    continue
                for d1 in ("", "^-1"):
                    for d2 in ("", "^-1"):
                        mids = self.adj[t].get(r1 + d1, set())
                        if len(mids) != 1:
                            continue
                        d = next(iter(mids))
                        if self.adj[d].get(r2 + d2, set()) == {answer}:
                            hits.append((r1 + d1, d, r2 + d2))
        return sorted(set(hits))


def chain_fact(s, r, o):
    """(KB triple of the chain, the MetaQA triple whose survival decides whether the KB has it)."""
    if r.endswith("^-1"):
        base = r[:-3]
        return (s, INVERSE[base], o), (o, base, s)
    return (s, NAME[r], o), (s, r, o)


def prepare_split(name, questions, graph, kb_set, kb, kept_raw, builder, phrases, passages, art_base, keep_sources):
    reasons, rows, side, chain_rows, paths = Counter(), [], [], [], Counter()
    for line_no, q, t, answers in questions:
        qid = f"mq2-{name}-{line_no:05d}"
        if not t or t not in graph.adj:
            reasons["topic_not_in_kb"] += 1
            continue
        if len(answers) != 1:
            reasons["several_answers"] += 1
            continue
        rest = re.sub(r"\[.+?\]", " ", q).lower()
        if re.search(NO_TEXT, rest):
            reasons["tags_or_imdb_words"] += 1
            continue
        rels = [r for r, pat in WORDS.items() if re.search(pat, rest)]
        if not 1 <= len(rels) <= 2:
            reasons[f"relation_words_{len(rels)}"] += 1
            continue
        hits = graph.path(t, answers[0], rels)
        if len(hits) != 1:
            reasons["no_single_valued_path" if not hits else "several_paths"] += 1
            continue
        r1, d, r2 = hits[0]
        if r1.endswith("^-1") == r2.endswith("^-1"):
            reasons["path_not_through_a_movie"] += 1     # every MetaQA fact starts at a movie: a homonym joined two
            continue
        y = answers[0]
        t1, raw1 = chain_fact(t, r1, d)
        t2, raw2 = chain_fact(d, r2, y)
        person = t if r1.endswith("^-1") else d if r2.endswith("^-1") else None
        if person is not None:
            allowed = {norm(strip_paren(m)) for m in graph.movies_of.get(person, ())}
            seen = {art_base[i] for i in phrases.containing_any(builder.forms(person, None))}
            if not seen <= allowed:
                reasons["person_in_other_articles"] += 1
                continue
        cat, reason, xs, ds = classify(kb, kb_set, {"evidences": [t1, t2], "sf_titles": [t, d]})
        if reason is not None:
            reasons[f"{cat}:{reason}"] += 1
            continue
        fx, fd, fy = builder.forms(t, t), builder.forms(d, d), builder.forms(y, None)
        src1, src2 = phrases.both(fx, fd), phrases.both(fd, fy)
        if not src1 or not src2:
            reasons[f"{cat}:no_source_passage{'1' if not src1 else '2'}"] += 1
            continue

        def ranked(src, s_forms, o_forms):
            def key(pid):
                ti = norm(passages[pid][0])
                ti = {ti, strip_paren(ti)}
                return (0 if ti & s_forms else 1 if ti & o_forms else 2, pid)
            return sorted(sorted(src)[:5000], key=key)[:keep_sources]

        src1, src2 = ranked(src1, fx, fd), ranked(src2, fd, fy)
        assert (raw1 in kept_raw, raw2 in kept_raw) == ((t1 in kb_set), (t2 in kb_set))
        reasons[f"{cat}:ok"] += 1
        ptype = f"{r1}>{r2}"
        paths[ptype] += 1
        hop = 2 if cat == "NB" else 1
        s, title, r, o = (d, d, t2[1], y) if hop == 2 else (t, t, t1[1], d)
        rows.append(Instance(
            key=f"{qid}|{cat}|R+", qid=qid, qtype=ptype, question=q, answer=y, variant=cat, rmode="R+",
            t1=t1, t2=t2, title0=t, title1=d, gap_subject=s, gap_title=title, gap_relation=r, gold_fill=o,
            deleted=[], removed_relations=[], source_docs=src2 if hop == 2 else src1, block_docs=[],
            probe=probe_question(title, r), fact_hop=hop, probes=probe_questions(title, r),
            subj_freq=builder.freq(fd if hop == 2 else fx), fill_freq=builder.freq(fy if hop == 2 else fd),
        ).to_dict())
        side.append({"qid": qid, "cat": cat, "x_status": xs, "d_status": ds, "src1": src1, "src2": src2,
                     "path": ptype})
        chain_rows.append({"qid": qid, "question": q, "answer": y, "type": ptype, "split": name,
                           "evidences": [list(t1), list(t2)], "sf_titles": [t, d]})
    return rows, side, chain_rows, reasons, paths


def write_dir(out, rows, side, chain_rows, kb_triples, kb_aliases, ref_triples, ref_aliases, cfg, stats):
    os.makedirs(os.path.join(out, "ref"), exist_ok=True)
    for path, obj in ((os.path.join(out, "kb_triples.json"), kb_triples), (os.path.join(out, "aliases.json"), kb_aliases),
                      (os.path.join(out, "ref", "kb_triples.json"), ref_triples),
                      (os.path.join(out, "ref", "aliases.json"), ref_aliases)):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
    with open(os.path.join(out, "corpus.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    write_jsonl(os.path.join(out, "chain_questions.jsonl"), chain_rows)
    with open(os.path.join(out, "metaqa_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)
    # the two files a job checks for are written last, so a half-written directory is never taken as ready
    write_jsonl(os.path.join(out, "instances.jsonl"), rows)
    write_jsonl(os.path.join(out, "trainkb.jsonl"), side)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--wiki", required=True)
    ap.add_argument("--out", default="data_metaqa", help="test data dir; the dev one is <out>_dev")
    ap.add_argument("--corpus-out", required=True, help="passage JSONL (written here)")
    ap.add_argument("--index", default="", help="e5 / hash: where the index of --corpus-out is (built separately)")
    ap.add_argument("--encoder", default="bm25", choices=("bm25", "e5", "hash"),
                    help="the search over the passages: bm25 (DESIGN 13.14; built in memory by each run), e5 (a FAISS "
                         "index, scripts/build_e5_index.py), hash (a test index, scripts/make_hash_index.py)")
    ap.add_argument("--model", default="intfloat/e5-base-v2")
    ap.add_argument("--drop", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-sources", type=int, default=30)
    a = ap.parse_args()
    t0 = time.time()

    raw, bad = read_kb(a.kb)
    rng = random.Random(a.seed)
    kept_raw = {t for t in raw if rng.random() >= a.drop}
    ref_triples, kb_triples = named(raw), named(sorted(kept_raw))
    ref_aliases, kb_aliases = aliases_of(ref_triples), aliases_of(kb_triples)
    kb, ref_kb = KnowledgeBase(kb_triples, kb_aliases), KnowledgeBase(ref_triples, ref_aliases)
    kb_set = set(kb_triples)
    graph = Graph(raw)
    print(f"[metaqa] KB: {len(raw):,} MetaQA triples ({bad} lines skipped); the agent keeps {len(kept_raw):,} "
          f"(drop {a.drop}, seed {a.seed}); with person -> movie triples: agent {len(kb_triples):,}, "
          f"full {len(ref_triples):,}", flush=True)

    arts = read_articles(a.wiki)
    passages = passages_of(arts)
    os.makedirs(os.path.dirname(os.path.abspath(a.corpus_out)), exist_ok=True)
    tmp = a.corpus_out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for i, (title, text) in enumerate(passages):
            f.write(json.dumps({"id": i, "contents": f'"{title}"\n{text}'}, ensure_ascii=False) + "\n")
    os.replace(tmp, a.corpus_out)
    print(f"[metaqa] corpus: {len(arts):,} articles -> {len(passages):,} passages -> {a.corpus_out}", flush=True)
    phrases = PhraseIndex([{"title": ti, "text": tx} for ti, tx in passages])
    art_base = [norm(strip_paren(ti)) for ti, _ in passages]
    builder = VariantBuilder(ref_kb, phrases)
    if a.encoder == "bm25":
        cfg = {"backend": "bm25", "corpus": os.path.abspath(a.corpus_out)}
    else:
        if not a.index:
            raise SystemExit("--index is needed with --encoder e5 / hash")
        cfg = {"backend": "e5", "corpus": os.path.abspath(a.corpus_out), "index": os.path.abspath(a.index),
               "model": a.model}
        if a.encoder == "hash":
            cfg["encoder"] = "hash"
    inputs = {k: {"path": os.path.abspath(p), "sha256": sha256(p)}
              for k, p in (("kb", a.kb), ("test", a.test), ("dev", a.dev), ("wiki", a.wiki))}

    for name, path, out in (("test", a.test, a.out), ("dev", a.dev, a.out.rstrip("/") + "_dev")):
        qs = read_questions(path)
        rows, side, chain_rows, reasons, paths = prepare_split(
            name, qs, graph, kb_set, kb, kept_raw, builder, phrases, passages, art_base, a.keep_sources)
        cats = Counter(s["cat"] for s in side)
        n = sum(cats.values())
        weights = {c: round(100 * cats.get(c, 0) / n, 1) if n else 0.0 for c in CATS.values()}
        stats = {"split": name, "questions": len(qs), "prepared": dict(cats), "weights": weights,
                 "reasons": dict(sorted(reasons.items())), "paths": dict(paths.most_common()),
                 "kb": {"metaqa_triples": len(raw), "kept": len(kept_raw), "drop": a.drop, "seed": a.seed,
                        "agent_triples": len(kb_triples), "full_triples": len(ref_triples)},
                 "corpus": {"articles": len(arts), "passages": len(passages)}, "inputs": inputs}
        write_dir(out, rows, side, chain_rows, kb_triples, kb_aliases, ref_triples, ref_aliases, cfg, stats)
        print(f"[metaqa] {name}: {len(qs):,} questions -> {n:,} prepared {dict(sorted(cats.items()))}; "
              f"weights {weights}", flush=True)
        print(f"[metaqa] {name} reasons: {dict(sorted(reasons.items()))}", flush=True)
        print(f"[metaqa] wrote {out}/", flush=True)
    print(f"[metaqa] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
