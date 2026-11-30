"""Test utility: build a FAISS flat index for a corpus with the model-free hashing encoder, so the
dense retrieval path (index, server, client) can be exercised without E5. Not for experiments.

python scripts/make_hash_index.py --corpus some.jsonl --out some.index
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kbgap.corpus import JsonlCorpus  # noqa: E402
from kbgap.dense import HashEncoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import faiss
    corpus, enc = JsonlCorpus(a.corpus), HashEncoder()
    index = faiss.IndexFlatIP(enc.DIM)
    for i in range(0, len(corpus), 2000):
        docs = [corpus[j] for j in range(i, min(i + 2000, len(corpus)))]
        index.add(enc.encode([f"{d['title']} {d['text']}" for d in docs]))
    faiss.write_index(index, a.out)
    print(f"[test-index] {index.ntotal} vectors -> {a.out}")


if __name__ == "__main__":
    main()
