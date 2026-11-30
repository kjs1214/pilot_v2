"""Deletion instances.

For a 2-hop chain question  X --r1--> D --r2--> Y (answer Y):
  A : delete the first-hop fact (X, r1, D)           (bridge fact missing)
  B : delete the second-hop fact (D, r2, Y)          (answer-side fact missing; the
                                                      professor's 'founding year' slot)
  C : delete relation type r1 (and its inverses) from the whole KB and from the schema
      (the KB has no such relation at all -> ontology-level gap)
Recoverability:
  R+ : passages that state the deleted fact stay in the search corpus
  R- : every passage that mentions both the subject and the object is blocked
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .kb import INVERSE, KnowledgeBase
from .retriever import PhraseIndex
from .text import norm, strip_paren, surface_forms

REL_QUESTION = {
    "director": "Who directed {s}?",
    "date of birth": "When was {s} born?",
    "date of death": "When did {s} die?",
    "father": "Who is the father of {s}?",
    "mother": "Who is the mother of {s}?",
    "spouse": "Who is the spouse of {s}?",
    "child": "Who is a child of {s}?",
    "sibling": "Who is a sibling of {s}?",
    "place of birth": "Where was {s} born?",
    "place of death": "Where did {s} die?",
    "place of burial": "Where is {s} buried?",
    "country of citizenship": "What is the country of citizenship of {s}?",
    "country of origin": "What is the country of origin of {s}?",
    "country": "Which country is {s} in?",
    "publication date": "When was {s} published or released?",
    "inception": "When was {s} founded?",
    "performer": "Who is the performer of {s}?",
    "composer": "Who composed {s}?",
    "producer": "Who produced {s}?",
    "educated at": "Where was {s} educated?",
    "employer": "Who was the employer of {s}?",
    "award received": "What award did {s} receive?",
    "cause of death": "What was the cause of death of {s}?",
    "founded by": "Who founded {s}?",
    "publisher": "Who published {s}?",
    "occupation": "What is the occupation of {s}?",
    "creator": "Who created {s}?",
}


def probe_question(subject_title: str, relation: str) -> str:
    tmpl = REL_QUESTION.get(relation, "What is the " + relation + " of {s}?")
    return tmpl.format(s=subject_title)


def probe_questions(subject_title: str, relation: str) -> list[str]:
    """Three phrasings of the same single-fact question. A fact counts as known to the
    model (K+) only if a majority of phrasings is answered correctly without any context."""
    return [
        probe_question(subject_title, relation),
        f"Fill in the blank with a short phrase. The {relation} of {subject_title} is ____.",
        f"Give the object of this fact as a short phrase. Subject: {subject_title}. "
        f"Relation: {relation}. Object:",
    ]


@dataclass
class Instance:
    key: str
    qid: str
    qtype: str
    question: str
    answer: str
    variant: str               # A / B / C
    rmode: str                 # R+ / R-
    t1: tuple
    t2: tuple
    title0: str                # paragraph title of X (question surface form)
    title1: str                # paragraph title of D
    gap_subject: str           # KB name of the subject of the missing fact
    gap_title: str
    gap_relation: str
    gold_fill: str             # object of the missing fact
    deleted: list = field(default_factory=list)
    removed_relations: list = field(default_factory=list)
    source_docs: list = field(default_factory=list)
    block_docs: list = field(default_factory=list)
    probe: str = ""
    fact_hop: int = 1
    probes: list = field(default_factory=list)   # paraphrases of the single-fact question
    subj_freq: int = 0                            # passages mentioning the gap subject
    fill_freq: int = 0                            # passages mentioning the missing value

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        d = dict(d)
        for k in ("t1", "t2"):
            d[k] = tuple(d[k])
        d["deleted"] = [tuple(t) for t in d["deleted"]]
        return Instance(**d)


class VariantBuilder:
    def __init__(self, kb: KnowledgeBase, phrases: PhraseIndex):
        self.kb = kb
        self.phrases = phrases
        self.rev_alias = kb.rev
        self._freq: dict[frozenset, int] = {}

    def freq(self, forms: set[str]) -> int:
        """Number of passages that mention the entity/value (a popularity proxy)."""
        key = frozenset(forms)
        if key not in self._freq:
            count = getattr(self.phrases, "count_any", None)
            self._freq[key] = count(forms) if count else len(self.phrases.containing_any(forms))
        return self._freq[key]

    def forms(self, name: str, title: str | None = None) -> set[str]:
        out = set(surface_forms(name)) | self.rev_alias.get(name, set())
        if title:
            out |= {norm(title), norm(strip_paren(title))}
        return {f for f in out if len(f) >= 2}

    def deletion_with_inverse(self, t) -> list[tuple]:
        s, r, o = t
        dels = [t]
        for inv in INVERSE.get(r, ()):
            if (o, inv, s) in set(self.kb.out.get(o, [])):
                dels.append((o, inv, s))
        return dels

    def build(self, q: dict, rmode: str = "R+"):
        """Return ({variant: Instance}, {variant: reason}) for one chain question."""
        (x, r1, d), (_, r2, y) = q["evidences"]
        title0, title1 = q["sf_titles"]
        ok, why = {}, {}
        if self.kb.resolve(title0) != [x] or self.kb.resolve(title1) != [d]:
            return ok, {v: "ambiguous_name" for v in "ABC"}
        specs = {
            "A": dict(fact=(x, r1, d), title=title0, hop=1,
                      deleted=self.deletion_with_inverse((x, r1, d)), removed=[]),
            "B": dict(fact=(d, r2, y), title=title1, hop=2,
                      deleted=self.deletion_with_inverse((d, r2, y)), removed=[]),
            "C": dict(fact=(x, r1, d), title=title0, hop=1, deleted=[],
                      removed=sorted({r1} | INVERSE.get(r1, set()))),
        }
        for v, sp in specs.items():
            s, r, o = sp["fact"]
            if self.kb.objects(s, r) != {o}:
                why[v] = "ambiguous_slot"
                continue
            if v == "C" and r2 in sp["removed"]:
                why[v] = "C_removes_hop2"
                continue
            view = self.kb.view(sp["deleted"], sp["removed"])
            if any(t[2] == o for t in view.visible(s)):
                why[v] = "leak_other_relation"
                continue
            obj_title = title1 if (v in "AC") else None
            s_forms, o_forms = self.forms(s, sp["title"]), self.forms(o, obj_title)
            src = sorted(self.phrases.both(s_forms, o_forms))
            if rmode == "R+" and not src:
                why[v] = "no_source_passage"
                continue
            ok[v] = Instance(
                key=f"{q['qid']}|{v}|{rmode}", qid=q["qid"], qtype=q["type"],
                question=q["question"], answer=q["answer"], variant=v, rmode=rmode,
                t1=(x, r1, d), t2=(d, r2, y), title0=title0, title1=title1,
                gap_subject=s, gap_title=sp["title"], gap_relation=r, gold_fill=o,
                deleted=sp["deleted"], removed_relations=sp["removed"],
                source_docs=src, block_docs=src if rmode == "R-" else [],
                probe=probe_question(sp["title"], r), fact_hop=sp["hop"],
                probes=probe_questions(sp["title"], r),
                subj_freq=self.freq(s_forms), fill_freq=self.freq(o_forms),
            )
        return ok, why
