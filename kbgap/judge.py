"""Does a passage actually STATE a fact? (not merely mention both names)

Used in two places, with the same prompt:
  * verified kb_add: a write is accepted only if the cited passage states the triple;
  * selection: an R+ instance is kept only if some source passage states the deleted fact,
    so "recoverable" means the fact is written in the text, not that two names co-occur.
The judge is the served model itself (no extra model); its verdicts are logged.
"""
from __future__ import annotations

import re

JUDGE_SYSTEM = "You check whether a passage states a fact. Reply with one word: yes or no."
_THINK = re.compile(r"<think>.*?</think>", re.S)


def judge_messages(text: str, s: str, r: str, o: str) -> list[dict]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": (
            f"Passage:\n{text}\n\nFact: {s} | {r} | {o}\n\n"
            f"Does the passage itself state this fact, i.e. that the {r} of {s} is {o}? "
            "The two names appearing in the same passage is not enough: the passage must say it "
            "(a clear paraphrase counts). Reply yes or no.")},
    ]


def parse_judge(out: str) -> bool:
    t = _THINK.sub("", out or "").strip().lower()
    m = re.search(r"\b(yes|no)\b", t)
    return bool(m and m.group(1) == "yes")


def entails(llm, text: str, s: str, r: str, o: str, meta=None) -> bool:
    meta = dict(meta or {}, condition="judge", triple=(s, r, o))
    return parse_judge(llm.chat(judge_messages(text, s, r, o), meta=meta))


REL_SYSTEM = "You compare relation names in a knowledge base. Reply with one word: yes or no."


def same_relation(llm, s: str, r_gold: str, r_said: str, o: str, meta=None) -> bool:
    """Is r_said another name for r_gold (e.g. "directed by" for "director") in this fact?
    Used only when a write has the right subject and value but a relation name the synonym table
    does not know - typically in gap type C, where the relation is not in the KB schema."""
    msgs = [{"role": "system", "content": REL_SYSTEM},
            {"role": "user", "content": (
                f"Fact: {s} | ? | {o}\nRelation A: \"{r_gold}\"\nRelation B: \"{r_said}\"\n"
                "Do A and B name the same relation between these two entities? Reply yes or no.")}]
    return parse_judge(llm.chat(msgs, meta=dict(meta or {}, condition="judge")))


def supports(llm, passage: str, note: str, meta=None) -> bool:
    """Does the passage state the fact written in a free-text note? Same judge and the same
    strictness as for triples, so notes (s1) and KB writes (s2) are checked alike."""
    msgs = [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": (
                f"Passage:\n{passage}\n\nStatement: {note}\n\n"
                "Does the passage state this? Reply yes or no.")}]
    return parse_judge(llm.chat(msgs, meta=dict(meta or {}, condition="judge")))


ANSWER_SYSTEM = "You grade short answers to factual questions. Reply with one word: yes or no."


def answer_messages(question: str, gold: str, pred: str) -> list[dict]:
    return [{"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": (
                f"Question: {question}\nReference answer: {gold}\nSubmitted answer: {pred}\n\n"
                "Does the submitted answer give the same answer as the reference? Count it as the same when it "
                "names the same person, place, organisation, work or date in another form (a fuller or shorter "
                "name, another spelling, a full date for a year, a country for its adjective). Count it as "
                "different when it names something else, adds a second candidate, or is not an answer. "
                "Reply yes or no.")}]


def same_answer(llm, question: str, gold: str, pred: str) -> bool:
    return parse_judge(llm.chat(answer_messages(question, gold, pred), meta={"condition": "judge"}))
