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
    d = json.loads(raw)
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
