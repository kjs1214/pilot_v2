"""Knowledge base of (subject, relation, object) triples with a per-episode view.

A view applies the deletion of one instance (single triples for variants A/B, whole
relation types for variant C) and records the agent's own writes (kb_add).
"""
from __future__ import annotations

import difflib
import re
from collections import defaultdict

from .text import norm, strip_paren, surface_forms

# Relations that express the same fact from the other side. Deleting a fact also deletes
# its inverse so the fact cannot leak back through the KB.
INVERSE = {
    "father": {"child"},
    "mother": {"child"},
    "child": {"father", "mother"},
    "spouse": {"spouse"},
    "sibling": {"sibling"},
}

SEP = " | "
_TOKEN = re.compile(r"\w+")


def fmt(t) -> str:
    return SEP.join(t)


class KnowledgeBase:
    def __init__(self, triples, aliases: dict[str, list[str]]):
        self.triples = [tuple(t) for t in triples]
        self.out: dict[str, list[tuple]] = defaultdict(list)
        for t in self.triples:
            self.out[t[0]].append(t)
        self.entities = set(self.out) | {o for _, _, o in self.triples}
        self.aliases = aliases
        self.relations = sorted({r for _, r, _ in self.triples})
        # token -> alias keys, so "similar names" never scans the whole KB (200k+ names)
        self._tok: dict[str, list[str]] = defaultdict(list)
        self.rev: dict[str, set[str]] = defaultdict(set)      # KB name -> every alias key
        for key, names in aliases.items():
            for tok in set(_TOKEN.findall(key)):
                self._tok[tok].append(key)
            for n in names:
                self.rev[n].add(key)

    # ---- name resolution -------------------------------------------------
    def resolve(self, entity: str) -> list[str]:
        if not entity:
            return []
        if entity in self.out:
            return [entity]
        for key in (norm(entity), norm(strip_paren(entity))):
            if key in self.aliases:
                return list(self.aliases[key])
        return []

    def suggest(self, entity: str, n: int = 3) -> list[str]:
        q = norm(entity)
        toks = sorted(set(_TOKEN.findall(q)), key=lambda t: len(self._tok.get(t, ())))
        cand: list[str] = []
        for t in toks:                      # rarest tokens first, bounded work
            cand.extend(self._tok.get(t, ())[:2000])
            if len(cand) >= 4000:
                break
        keys = difflib.get_close_matches(q, list(dict.fromkeys(cand)), n=n, cutoff=0.75)
        out: list[str] = []
        for k in keys:
            for name in self.aliases[k]:
                if name not in out:
                    out.append(name)
        return out[:n]

    def forms(self, text: str) -> set[str]:
        """Every normalized surface form under which `text` may appear in a passage: the string
        itself (date variants included) plus, if it names a KB entity, all of that entity's names
        (KB label and page titles). Used to check that a cited passage really mentions something."""
        out = set(surface_forms(text))
        for name in self.resolve(text):
            out |= surface_forms(name) | self.rev.get(name, set())
        return {f for f in out if len(f) >= 2}

    def objects(self, subject: str, relation: str) -> set[str]:
        return {o for _, r, o in self.out.get(subject, []) if r == relation}

    def view(self, deleted=frozenset(), removed_relations=frozenset()) -> "KBView":
        return KBView(self, frozenset(deleted), frozenset(removed_relations))


class KBView:
    def __init__(self, kb: KnowledgeBase, deleted: frozenset, removed_relations: frozenset):
        self.kb = kb
        self.deleted = deleted
        self.removed = removed_relations
        self.added: dict[str, list[tuple]] = defaultdict(list)

    def visible(self, subject: str) -> list[tuple]:
        base = [t for t in self.kb.out.get(subject, [])
                if t not in self.deleted and t[1] not in self.removed]
        return base + self.added.get(subject, [])

    def schema(self) -> list[str]:
        rels = [r for r in self.kb.relations if r not in self.removed]
        extra = sorted({t[1] for ts in self.added.values() for t in ts} - set(rels))
        return rels + extra

    def lookup(self, entity: str, tag_added: bool = True) -> str:
        names = self.kb.resolve(entity) or [n for n in self.added if norm(n) == norm(entity)]
        if not names:
            sug = self.kb.suggest(entity)
            msg = f'No entity named "{entity}" in the KB.'
            if sug:
                msg += " Similar names: " + "; ".join(sug)
            return msg
        lines = []
        for name in names:
            ts = self.visible(name)
            if not ts:
                lines.append(f'"{name}" is in the KB but has no triples as subject.')
                continue
            for t in ts:
                tag = " [added]" if tag_added and t in self.added.get(name, []) else ""
                lines.append(fmt(t) + tag)
        return "\n".join(lines)

    def add(self, subject: str, relation: str, obj: str) -> tuple:
        names = self.kb.resolve(subject) or [n for n in self.added if norm(n) == norm(subject)]
        name = names[0] if names else subject.strip()
        t = (name, relation.strip(), obj.strip())
        if t not in self.added[name]:
            self.added[name].append(t)
        return t


class EmptyView:
    """A KB the agent fills from nothing (condition s2). Same interface as KBView, no base facts:
    the 2Wiki KB is not consulted, so a name is whatever the agent wrote."""

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.deleted = frozenset()
        self.removed = frozenset()
        self.added: dict[str, list[tuple]] = defaultdict(list)

    def visible(self, subject: str) -> list[tuple]:
        return list(self.added.get(subject, []))

    def schema(self) -> list[str]:
        rels = list(self.kb.relations)
        extra = sorted({t[1] for ts in self.added.values() for t in ts} - set(rels))
        return rels + extra

    def _names(self, entity: str) -> list[str]:
        q = norm(entity)
        exact = [n for n in self.added if norm(n) == q]
        if exact or len(q) < 4:
            return exact
        return [n for n in self.added if q in norm(n) or norm(n) in q]

    def lookup(self, entity: str, tag_added: bool = True) -> str:
        names = self._names(entity)
        if not names:
            have = "; ".join(list(self.added)[:10])
            return f'Nothing recorded about "{entity}" yet.' + (f" Recorded subjects: {have}" if have else
                                                               " The KB is empty.")
        return "\n".join(fmt(t) for name in names for t in self.added[name])

    def add(self, subject: str, relation: str, obj: str) -> tuple:
        names = self._names(subject)
        name = names[0] if names else subject.strip()
        t = (name, relation.strip(), obj.strip())
        if t not in self.added[name]:
            self.added[name].append(t)
        return t
