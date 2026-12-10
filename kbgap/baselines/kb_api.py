"""A Freebase-style view of our KB, for the KG methods (GoG, DoM) whose code expects Freebase.

Their code asks a SPARQL server for the one-hop triples of an entity id (both directions), turns ids into
names, and asks a name index for the ids (and types) of a name. Here the same questions are answered
from the train-only KB (kbgap/kb.py), so the methods see exactly the KB that conditions 2r / 4u see.

  ids       every entity gets an id of the Freebase form "m.kb<n>": the methods test `id.startswith("m.")`
            to tell an entity id from a name or a value. Subjects and the objects of entity relations are
            entities; dates (date of birth, date of death, publication date, inception) are values, as in
            Freebase, and stay plain strings.
  one hop   outgoing and incoming triples, as Freebase's `?mid ?p ?o UNION ?s ?p ?mid`.
  names     an id becomes its KB name.
  name->ids the KB's own name resolution (aliases from the train split), then its similar-name
            suggestions - the role of the methods' BM25 name index.
  types     Freebase types do not exist here. A coarse kind (person, work, place, ...) read off the
            entity's relations, plus the relations it has ("has director"): what a type list tells the
            model when it picks one of several entities with the same name.
  topic     the question's topic entity (the first chain subject, as the methods' datasets give it). If
            the train-only KB does not know it, it still gets an id, with no triples (an empty node).
"""
from __future__ import annotations

import re
import threading
from collections import defaultdict

from ..kb import KnowledgeBase
from ..text import norm, strip_paren

VALUE_RELATIONS = {"date of birth", "date of death", "publication date", "inception"}

PERSON = {"date of birth", "date of death", "father", "mother", "spouse", "child", "sibling", "place of birth",
          "place of death", "place of burial", "country of citizenship", "occupation", "educated at",
          "cause of death", "award received", "employer", "doctoral advisor", "student of", "place of detention"}
WORK = {"director", "performer", "composer", "producer", "publication date", "country of origin", "publisher",
        "creator", "presenter", "editor"}
ORG = {"founded by", "inception", "has part", "manufacturer"}
# kind of an entity known only as an object, by the relation that points at it
OBJECT_KIND = {
    "place of birth": "place", "place of death": "place", "place of burial": "place", "country": "place",
    "country of origin": "place", "country of citizenship": "country", "place of detention": "place",
    "director": "person", "performer": "person", "composer": "person", "producer": "person",
    "father": "person", "mother": "person", "spouse": "person", "child": "person", "sibling": "person",
    "creator": "person", "presenter": "person", "editor": "person", "founded by": "person",
    "doctoral advisor": "person", "student of": "person",
    "educated at": "organization", "employer": "organization", "publisher": "organization",
    "manufacturer": "organization", "award received": "award", "cause of death": "cause of death",
    "occupation": "occupation", "has part": "work",
}
_ID = re.compile(r"^m\.kb[qx]?\d+$")


def is_value(relation: str, obj: str) -> bool:
    return relation in VALUE_RELATIONS


class KBGraph:
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        names = set(kb.out)
        self.inc: dict[str, list[tuple]] = defaultdict(list)
        for t in kb.triples:
            if not is_value(t[1], t[2]):
                names.add(t[2])
                self.inc[t[2]].append(t)
        self.names = sorted(names)
        self.mid = {n: f"m.kb{i}" for i, n in enumerate(self.names)}
        self.name_of = {m: n for n, m in self.mid.items()}
        self.by_norm: dict[str, list[str]] = defaultdict(list)
        for n in self.names:
            for k in {norm(n), norm(strip_paren(n))}:
                if k:
                    self.by_norm[k].append(n)
        self._lock = threading.Lock()
        self._extra: dict[str, str] = {}          # topic names the KB does not know -> their empty-node id

    # ---- ids and names
    def is_id(self, x: str) -> bool:
        return bool(x) and (x in self.name_of or x in self._extra.values() or bool(_ID.match(x)))

    def to_name(self, mid: str) -> str:
        if mid in self.name_of:
            return self.name_of[mid]
        for n, m in self._extra.items():
            if m == mid:
                return n
        return mid

    def lookup(self, name: str) -> list[str]:
        """KB entity names for a name: exact, the KB's aliases, then the same normalized form."""
        if not name:
            return []
        if name in self.mid:
            return [name]
        out = [n for n in self.kb.resolve(name) if n in self.mid]
        if not out:
            out = list(self.by_norm.get(norm(name), [])) or list(self.by_norm.get(norm(strip_paren(name)), []))
        return list(dict.fromkeys(out))

    def candidates(self, name: str, n: int = 3) -> list[str]:
        """lookup(), else the KB's similar-name suggestions (the methods' BM25 name index does this)."""
        out = self.lookup(name)
        if len(out) < n:
            for s in self.kb.suggest(name, n=n):
                for m in self.lookup(s):
                    if m not in out:
                        out.append(m)
        return out[:max(n, len(self.lookup(name)))]

    def topic_id(self, name: str) -> str:
        """Id of the question's topic entity; an empty node if the KB does not know the name."""
        found = self.lookup(name)
        if found:
            return self.mid[found[0]]
        with self._lock:
            if name not in self._extra:
                self._extra[name] = f"m.kbx{len(self._extra)}"
            return self._extra[name]

    def resolve_id(self, x: str) -> list[str]:
        """KB names behind an id, or behind a name that a model wrote where an id was expected."""
        x = (x or "").strip()
        if x.startswith("ns:"):
            x = x[3:]
        if x in self.name_of:
            return [self.name_of[x]]
        if x in self._extra.values():
            return []
        return self.lookup(x)

    # ---- graph
    def one_hop(self, ids) -> tuple[list[list[str]], list[str]]:
        """Freebase's one-hop query: ([head, relation, tail] for both directions, relations)."""
        if isinstance(ids, str):
            ids = [ids]
        triples, seen = [], set()
        for x in ids:
            for name in self.resolve_id(x):
                for s, r, o in self.kb.out.get(name, []):
                    t = (self.mid[s], r, o if is_value(r, o) else self.mid.get(o, o))
                    if t not in seen:
                        seen.add(t)
                        triples.append(list(t))
                for s, r, o in self.inc.get(name, []):
                    t = (self.mid.get(s, s), r, self.mid[o])
                    if t not in seen:
                        seen.add(t)
                        triples.append(list(t))
        return triples, sorted({t[1] for t in triples})

    def kind(self, name: str) -> str:
        rels = {r for _, r, _ in self.kb.out.get(name, [])}
        if rels & PERSON:
            return "person"
        if rels & WORK:
            return "work"
        if rels & ORG:
            return "organization"
        inc = [r for _, r, _ in self.inc.get(name, [])]
        if inc:
            top = max(set(inc), key=inc.count)
            return OBJECT_KIND.get(top, "entity")
        return "entity"

    def types(self, name: str) -> list[str]:
        out = [self.kind(name)]
        out += [f"has {r}" for r in sorted({r for _, r, _ in self.kb.out.get(name, [])})]
        return out

    def id_types(self, name: str, n: int = 1) -> dict[str, list[str]]:
        """GoG's name index: {id: types} for the entities of the name (the best similar name if none)."""
        names = self.lookup(name) or self.candidates(name, n=n)[:n]
        out = {self.mid[m]: self.types(m) for m in names}
        return dict(sorted(out.items(), key=lambda kv: len(kv[1]), reverse=True))

    def id_records(self, name: str, n: int = 3) -> list[dict]:
        """DoM's name index: [{id, name, types}] for up to n names."""
        return [{"id": self.mid[m], "name": m, "types": self.types(m)} for m in self.candidates(name, n=n)]
