"""Build a FAISS flat inner-product index for a JSONL passage corpus with E5, the way Search-R1's wiki-18 index was
built (FlashRAG): each passage encoded as "passage: " + its contents ("\\"Title\\"\\nText"), mean pooling over the
tokens, L2-normalized. Queries are encoded by kbgap/dense.py as "query: ..." with the same pooling, so the scores
are the cosine similarities Search-R1 uses. Row i of the index is line i of the corpus.

python scripts/build_e5_index.py --corpus metaqa/wikimovies.jsonl --out metaqa/e5_Flat.index
The index is written to <out>.tmp and renamed at the end, so a half-built index is never picked up.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kbgap.corpus import JsonlCorpus  # noqa: E402


def contents(raw: bytes) -> str:
    d = json.loads(raw.decode("utf-8", errors="replace"))
    if "contents" in d:
        return d["contents"]
    return f"\"{d.get('title', '')}\"\n{d.get('text', '')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="intfloat/e5-base-v2")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--device", default=None, help="default: cuda if available")
    a = ap.parse_args()
    import faiss
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    t0 = time.time()
    corpus = JsonlCorpus(a.corpus)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model).eval().to(device)
    if device == "cuda":
        model.half()
    index = None
    n = len(corpus)
    with torch.no_grad():
        for i in range(0, n, a.batch):
            texts = [f"passage: {contents(corpus.raw(j))}" for j in range(i, min(i + a.batch, n))]
            x = tok(texts, max_length=a.max_length, padding=True, truncation=True, return_tensors="pt").to(device)
            h = model(**x).last_hidden_state
            m = x["attention_mask"][..., None].bool()
            e = h.masked_fill(~m, 0.0).sum(1) / x["attention_mask"].sum(1)[..., None]
            e = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy().astype(np.float32, order="C")
            if index is None:
                index = faiss.IndexFlatIP(e.shape[1])
            index.add(e)
            if (i // a.batch) % 20 == 0:
                print(f"[index] {min(i + a.batch, n):,}/{n:,} passages ({time.time() - t0:.0f}s)", flush=True)
    tmp = a.out + ".tmp"
    faiss.write_index(index, tmp)
    os.replace(tmp, a.out)
    print(f"[index] {index.ntotal:,} vectors ({a.model}, {device}) -> {a.out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
