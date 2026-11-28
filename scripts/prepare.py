"""Build every artifact that does not need an LLM.

python scripts/prepare.py --data-dir data
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kbgap.data import (build_aliases, build_corpus, build_kb_triples, download_split,  # noqa: E402
                        is_chain, load_dev, stream_evidence_triples)
from kbgap.kb import KnowledgeBase  # noqa: E402
from kbgap.pipeline import write_jsonl  # noqa: E402
from kbgap.retriever import BM25Search, PhraseIndex  # noqa: E402
from kbgap.variants import VariantBuilder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--dev-json", default=None, help="local 2Wiki dev.json (otherwise downloaded)")
    ap.add_argument("--kb-extra", choices=["train", "none"], default="train",
                    help="thicken the KB with the evidence triples of the train split (682 MB download). "
                         "Questions, passages and deletions always come from dev.")
    ap.add_argument("--train-json", default=None, help="local 2Wiki train.json (otherwise downloaded)")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.data_dir, exist_ok=True)
    raw = os.path.join(args.data_dir, "raw")

    path = args.dev_json or download_split(raw, "dev")
    data = load_dev(path)
    corpus = build_corpus(data)
    extra = set()
    if args.kb_extra == "train":
        extra = stream_evidence_triples(args.train_json or download_split(raw, "train"))
    n_dev_triples = len(build_kb_triples(data))
    triples = build_kb_triples(data, extra)
    aliases = build_aliases(data, triples)
    chains = [d for d in data if is_chain(d)]

    write_jsonl(os.path.join(args.data_dir, "corpus.jsonl"), corpus)
    with open(os.path.join(args.data_dir, "kb_triples.json"), "w", encoding="utf-8") as f:
        json.dump(triples, f, ensure_ascii=False)
    with open(os.path.join(args.data_dir, "aliases.json"), "w", encoding="utf-8") as f:
        json.dump(aliases, f, ensure_ascii=False)
    write_jsonl(os.path.join(args.data_dir, "chain_questions.jsonl"),
                [{k: v for k, v in d.items() if k != "context"} for d in chains])
    print(f"questions={len(data)} chain={len(chains)} passages={len(corpus)} "
          f"triples={len(triples)} (dev only: {n_dev_triples}) "
          f"relations={len({r for _, r, _ in triples})}")

    BM25Search(corpus, index_dir=os.path.join(args.data_dir, "bm25"))
    kb = KnowledgeBase(triples, aliases)
    builder = VariantBuilder(kb, PhraseIndex(corpus))

    rows, reasons, all_three = [], Counter(), Counter()
    for q in chains:
        for rmode in ("R+", "R-"):
            ok, why = builder.build(q, rmode)
            for v, r in why.items():
                reasons[f"{rmode}:{v}:{r}"] += 1
            for v, inst in ok.items():
                reasons[f"{rmode}:{v}:ok"] += 1
                rows.append(inst.to_dict())
            if set(ok) == {"A", "B", "C"}:
                all_three[rmode] += 1
    write_jsonl(os.path.join(args.data_dir, "instances.jsonl"), rows)
    n_subj = len({s for s, _, _ in triples})
    stats = {"kb": {"extra": args.kb_extra, "triples": len(triples), "dev_triples": n_dev_triples,
                    "subjects": n_subj, "triples_per_subject": round(len(triples) / max(1, n_subj), 2)},
             "reasons": dict(sorted(reasons.items())), "questions_with_ABC": dict(all_three)}
    with open(os.path.join(args.data_dir, "variant_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
