"""Random access to a large JSONL passage corpus without loading it into memory.

Two line formats are understood:
  {"id": ..., "contents": "\\"Title\\"\\nText"}      Search-R1 / FlashRAG (wiki-18)
  {"id": ..., "title": "...", "text": "..."}          this project's own corpus
A passage's id is its line number, which is also its row in the FAISS index.
"""
from __future__ import annotations

import json
import mmap
import os

import numpy as np


def parse_line(raw: bytes | str, idx: int) -> dict:
    if isinstance(raw, (bytes, bytearray)):
        raw = bytes(raw).decode("utf-8", errors="replace")
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:              # keep the line (ids must stay aligned with the index)
        return {"id": idx, "title": "", "text": raw.strip()[:4000]}
    if "contents" in d:
        head, _, body = d["contents"].partition("\n")
        head = head.strip()
        if len(head) >= 2 and head[0] == '"' and head[-1] == '"':      # the title line is wrapped in quotes
            head = head[1:-1]
        return {"id": idx, "title": head, "text": body.strip()}
    return {"id": idx, "title": d.get("title", ""), "text": d.get("text", "")}


def build_offsets(path: str) -> np.ndarray:
    offs = [0]
    with open(path, "rb") as f:
        pos = 0
        for line in f:
            pos += len(line)
            offs.append(pos)
    offs = np.asarray(offs, dtype=np.int64)
    with open(path, "rb") as f:                       # blank lines at the end are not passages
        while len(offs) > 1:
            f.seek(int(offs[-2]))
            if f.read(int(offs[-1] - offs[-2])).strip():
                break
            offs = offs[:-1]
    return offs


class JsonlCorpus:
    def __init__(self, path: str):
        self.path = path
        off = path + ".offsets.npy"
        if os.path.exists(off) and os.path.getmtime(off) >= os.path.getmtime(path):
            self.offsets = np.load(off)
        else:
            self.offsets = build_offsets(path)
            try:
                np.save(off, self.offsets)
            except OSError:
                pass
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def raw(self, i: int) -> bytes:
        return self._mm[int(self.offsets[i]):int(self.offsets[i + 1])]

    def __getitem__(self, i: int) -> dict:
        i = int(i)
        if i < 0 or i >= len(self):
            raise IndexError(i)
        return parse_line(self.raw(i), i)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


def index_size(path: str):
    """Number of vectors of a FAISS flat index, read from its header (no 65 GB load)."""
    import struct
    with open(path, "rb") as f:
        head = f.read(16)
    if len(head) == 16 and head[:2] == b"Ix":
        return struct.unpack("<q", head[8:16])[0]
    return None


def check_alignment(corpus: "JsonlCorpus", index_path: str | None = None) -> str:
    """Passage i must be row i of the index: same count, and ids that follow the line numbers."""
    n = len(corpus)

    def load(i):
        try:
            d = json.loads(corpus.raw(i).decode("utf-8", "replace"))
            return d if isinstance(d, dict) else None
        except json.JSONDecodeError:
            return None
    first, last = load(0), load(n - 1)
    problems = []
    if first is None or str(first.get("id", 0)) != "0":
        problems.append("the first line is not passage 0" + (" (it does not parse as JSON)" if first is None
                                                             else f" (id {first.get('id')!r})"))
    if last is None or str(last.get("id", n - 1)) != str(n - 1):
        problems.append(f"the last line is not passage {n - 1}" + (" (it does not parse as JSON)" if last is None
                                                                   else f" (id {last.get('id')!r})"))
    if index_path:
        k = index_size(index_path)
        if k is not None and k != n:
            problems.append(f"index has {k:,} vectors, corpus has {n:,} lines")
    return "; ".join(problems)