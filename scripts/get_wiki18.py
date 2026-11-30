"""Download the Search-R1 retrieval environment: the 2018 Wikipedia dump (wiki-18, DPR passages)
and its E5 flat index. Same files as Search-R1's scripts/download.py. Safe to re-run.

python scripts/get_wiki18.py --dir /root/wiki18      -> wiki-18.jsonl (~14 GB), e5_Flat.index (~65 GB)

Note: the published "wiki-18.jsonl.gz" is a gzipped TAR archive (one member, wiki_dump.jsonl).
Decompressing it with plain gzip leaves a 512-byte tar header in front of the first passage and
zero padding after the last one (21,015,325 "lines" for 21,015,324 passages). This script
extracts the member properly, and repairs a file that was unpacked the plain-gzip way.
"""
import argparse
import gzip
import os
import shutil
import tarfile
import time

BLOCK = 512


def is_tar_block(head: bytes) -> bool:
    return len(head) >= 263 and head[257:262] == b"ustar"


def unpack(gz: str, out: str):
    """gz -> out. Handles both a gzipped JSONL file and a gzipped tar holding one JSONL file."""
    with gzip.open(gz, "rb") as f:
        head = f.read(BLOCK)
    tmp = out + ".part"
    if is_tar_block(head):
        with tarfile.open(gz, "r|gz") as tar:
            for m in tar:
                if m.isfile() and m.name.endswith(".jsonl"):
                    src = tar.extractfile(m)
                    with open(tmp, "wb") as g:
                        shutil.copyfileobj(src, g, length=1 << 24)
                    print(f"[wiki18] extracted {m.name} ({m.size / 1e9:.1f} GB) from the tar archive", flush=True)
                    break
            else:
                raise SystemExit(f"[wiki18] no .jsonl member in {gz}")
    else:
        with gzip.open(gz, "rb") as f, open(tmp, "wb") as g:
            shutil.copyfileobj(f, g, length=1 << 24)
    os.replace(tmp, out)


def repair(path: str) -> bool:
    """A corpus unpacked with plain gzip still carries the tar header and padding: copy out the
    member's bytes. Returns True if the file was repaired."""
    with open(path, "rb") as f:
        head = f.read(BLOCK)
    if not is_tar_block(head):
        return False
    info = tarfile.TarInfo.frombuf(head, encoding="utf-8", errors="surrogateescape")
    total = os.path.getsize(path)
    if BLOCK + info.size > total:
        raise SystemExit(f"[wiki18] {path} looks like a truncated tar stream; delete it and re-run")
    print(f"[wiki18] {path} still has a tar header ({info.name}); keeping its {info.size:,} bytes of passages",
          flush=True)
    t0 = time.time()
    tmp = path + ".fixed"
    with open(path, "rb") as f, open(tmp, "wb") as g:
        f.seek(BLOCK)
        left = info.size
        while left:
            chunk = f.read(min(1 << 24, left))
            if not chunk:
                raise SystemExit("[wiki18] unexpected end of file while repairing")
            g.write(chunk)
            left -= len(chunk)
    os.replace(tmp, path)
    for stale in (path + ".offsets.npy",):
        if os.path.exists(stale):
            os.remove(stale)
    print(f"[wiki18] repaired in {time.time() - t0:.0f}s", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--no-index", action="store_true", help="corpus only (BM25 tests)")
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)

    corpus = os.path.join(a.dir, "wiki-18.jsonl")
    if not os.path.exists(corpus):
        from huggingface_hub import hf_hub_download
        t0 = time.time()
        gz = hf_hub_download(repo_id="PeterJinGo/wiki-18-corpus", filename="wiki-18.jsonl.gz",
                             repo_type="dataset", local_dir=a.dir)
        print(f"[wiki18] corpus downloaded in {time.time() - t0:.0f}s; unpacking ...", flush=True)
        unpack(gz, corpus)
        os.remove(gz)
    repair(corpus)
    print(f"[wiki18] corpus: {corpus} ({os.path.getsize(corpus) / 1e9:.1f} GB)", flush=True)

    index = os.path.join(a.dir, "e5_Flat.index")
    if not a.no_index and not os.path.exists(index):
        from huggingface_hub import hf_hub_download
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
