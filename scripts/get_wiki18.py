"""Download the Search-R1 retrieval environment: the 2018 Wikipedia dump (wiki-18, DPR passages)
and its E5 flat index. Same files as Search-R1's scripts/download.py. Safe to re-run.

python scripts/get_wiki18.py --dir /root/wiki18      -> wiki-18.jsonl (~14 GB), e5_Flat.index (~65 GB)
"""
import argparse
import gzip
import os
import shutil
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--no-index", action="store_true", help="corpus only (BM25 tests)")
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    from huggingface_hub import hf_hub_download

    corpus = os.path.join(a.dir, "wiki-18.jsonl")
    if not os.path.exists(corpus):
        t0 = time.time()
        gz = hf_hub_download(repo_id="PeterJinGo/wiki-18-corpus", filename="wiki-18.jsonl.gz",
                             repo_type="dataset", local_dir=a.dir)
        print(f"[wiki18] corpus downloaded in {time.time() - t0:.0f}s; unpacking ...", flush=True)
        with gzip.open(gz, "rb") as f, open(corpus + ".part", "wb") as g:
            shutil.copyfileobj(f, g, length=1 << 24)
        os.replace(corpus + ".part", corpus)
        os.remove(gz)
    print(f"[wiki18] corpus: {corpus} ({os.path.getsize(corpus) / 1e9:.1f} GB)", flush=True)

    index = os.path.join(a.dir, "e5_Flat.index")
    if not a.no_index and not os.path.exists(index):
        t0 = time.time()
        # one part at a time (download, append, delete) so the peak disk use stays near 100 GB
        with open(index + ".part", "wb") as g:
            for name in ("part_aa", "part_ab"):
                part = hf_hub_download(repo_id="PeterJinGo/wiki-18-e5-index", filename=name, repo_type="dataset",
                                       local_dir=a.dir)
                print(f"[wiki18] {name} downloaded ({time.time() - t0:.0f}s); appending ...", flush=True)
                with open(part, "rb") as f:
                    shutil.copyfileobj(f, g, length=1 << 24)
                os.remove(part)
        os.replace(index + ".part", index)
    if not a.no_index:
        print(f"[wiki18] index: {index} ({os.path.getsize(index) / 1e9:.1f} GB)", flush=True)


if __name__ == "__main__":
    main()
