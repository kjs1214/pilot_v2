"""Passage search (BM25) and an exact-phrase index used to locate source passages."""
from __future__ import annotations

import os
import re
import threading
from collections import defaultdict

import bm25s

from .text import norm

_TOKEN = re.compile(r"\w+")


def doc_string(doc: dict) -> str:
    return f"{doc['title']}. {doc['text']}"


class BM25Search:
    def __init__(self, docs: list[dict], index_dir: str | None = None):
        self.docs = docs
        self._lock = threading.Lock()
        if index_dir and os.path.exists(os.path.join(index_dir, "params.index.json")):
            self.bm25 = bm25s.BM25.load(index_dir)
        else:
            tokens = bm25s.tokenize([doc_string(d) for d in docs], stopwords="en", show_progress=False)
            self.bm25 = bm25s.BM25()
            self.bm25.index(tokens, show_progress=False)
            if index_dir:
                os.makedirs(index_dir, exist_ok=True)
                self.bm25.save(index_dir)

    def search(self, query: str, k: int = 5, exclude=frozenset()) -> list[dict]:
        if not query or not query.strip():
            return []
        q = bm25s.tokenize([query], stopwords="en", show_progress=False)
        n = min(len(self.docs), k + len(exclude) + 5)
        with self._lock:
            ids, scores = self.bm25.retrieve(q, k=n, show_progress=False)
        out = []
        for i, s in zip(ids[0], scores[0]):
            if s <= 0 or int(i) in exclude:
                continue
            out.append(self.docs[int(i)])
            if len(out) == k:
                break
        return out


class PhraseIndex:
    """Find passages that contain given phrases (exact, after normalization)."""

    def __init__(self, docs: list[dict]):
        self.texts = [norm(doc_string(d)) for d in docs]
        self.post: dict[str, set[int]] = defaultdict(set)
        for i, t in enumerate(self.texts):
            for tok in set(_TOKEN.findall(t)):
                self.post[tok].add(i)

    def containing(self, phrase: str) -> set[int]:
        toks = _TOKEN.findall(phrase)
        if not toks:
            return set()
        sets = sorted((self.post.get(t, set()) for t in toks), key=len)
        cand = set(sets[0])
        for s in sets[1:]:
            cand &= s
            if not cand:
                return set()
        return {i for i in cand if phrase in self.texts[i]}

    def containing_any(self, phrases) -> set[int]:
        out: set[int] = set()
        for p in phrases:
            out |= self.containing(p)
        return out

    def both(self, subj_forms, obj_forms) -> set[int]:
        """Passages that mention the subject AND the object."""
        objs = self.containing_any(obj_forms)
        if not objs:
            return set()
        return {i for i in objs if any(s in self.texts[i] for s in subj_forms)}


class MentionIndex:
    """Which passages of a large corpus mention which surface forms.

    Built by one scan of the corpus for the forms that are needed (scripts/prepare_wiki18.py),
    so it offers the same questions as PhraseIndex without holding the corpus in memory.
    postings: {normalized form: sorted numpy array of passage ids}"""

    def __init__(self, postings: dict):
        self.post = postings
        self._cache: dict = {}

    def _union(self, forms):
        import numpy as np
        key = frozenset(forms)
        if key not in self._cache:          # the same entity is asked about for several gap types
            arrs = [self.post[f] for f in key if f in self.post and len(self.post[f])]
            self._cache[key] = (np.unique(np.concatenate(arrs)) if arrs else np.empty(0, dtype=np.int64))
        return self._cache[key]

    def count_any(self, forms) -> int:
        return int(len(self._union(forms)))

    def containing_any(self, forms) -> set[int]:
        return set(int(i) for i in self._union(forms))

    def both(self, subj_forms, obj_forms) -> set[int]:
        import numpy as np
        a, b = self._union(subj_forms), self._union(obj_forms)
        if not len(a) or not len(b):
            return set()
        return set(int(i) for i in np.intersect1d(a, b, assume_unique=True))
