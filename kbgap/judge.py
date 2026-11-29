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
