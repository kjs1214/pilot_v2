"""Sanity and speed check of the search environment of a data directory, before any model runs.

python scripts/check_retriever.py data_wiki18 [--topk 3] [--n 64]
Prints example results, the time per query (one at a time, and 32 at once - the agent searches
from many threads), and how often a source passage of a deleted fact is in the top k for the
plain query "<subject> <relation>".
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kbgap.pipeline import load_workspace  # noqa: E402
from kbgap.text import strip_paren  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    t0 = time.time()
    ws = load_workspace(a.data_dir)
    print(f"[retriever] {type(ws.search).__name__} over {len(ws.search.docs):,} passages, "
          f"loaded in {time.time() - t0:.0f}s", flush=True)
    insts = [d[("A", "R+")] for _, d in sorted(ws.instances.items()) if ("A", "R+") in d][:a.n]
    queries = [f"{strip_paren(i.gap_title)} {i.gap_relation}" for i in insts]
    for i in insts[:3]:
        q = f"{strip_paren(i.gap_title)} {i.gap_relation}"
        hits = ws.search.search(q, k=a.topk)
        print(f"[retriever] query: {q!r}  (missing value: {i.gold_fill})")
        for h in hits:
            print(f"    [P{h['id']}] {h['title']}: {h['text'][:110]}")
    t0 = time.time()
    for q in queries[:8]:
        ws.search.search(q, k=a.topk)
    one = (time.time() - t0) / max(1, len(queries[:8]))
    t0 = time.time()
    with ThreadPoolExecutor(32) as pool:
        res = list(pool.map(lambda q: ws.search.search(q, k=a.topk), queries))
    many = (time.time() - t0) / max(1, len(queries))
    hit = sum(bool({h["id"] for h in r} & set(i.source_docs)) for r, i in zip(res, insts))
    print(f"[retriever] {1000 * one:.0f} ms per query one at a time; {1000 * many:.0f} ms per query with 32 at once")
    if hasattr(ws.search, "stats"):
        print(f"[retriever] {ws.search.stats()}")
    print(f"[retriever] a candidate source passage is in the top {a.topk} for {hit}/{len(insts)} plain queries")
    if many > 1.0:
        print("[retriever] WARNING: more than 1 s per query under load - the run will be slow")


if __name__ == "__main__":
    main()
