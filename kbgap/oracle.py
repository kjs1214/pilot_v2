"""A scripted 'LLM' that follows the gold chain. Used only to smoke-test the pipeline:
if the oracle cannot solve an instance, the data/tool plumbing is broken, not the model.
"""
from __future__ import annotations

import json
import re
import zlib

from .agent import ACTION_RE, parse_action
from .prompts import FILL_ASK
from .text import norm, strip_paren, surface_forms

P_BLOCK = re.compile(r"\[P(\d+)\] (.*?)(?=\n\n\[P\d+\] |\Z)", re.S)
FACT_RE = re.compile(r"^Fact wanted: (.*) \| (.*) \| \?$", re.M)


def act(tool: str, **args) -> str:
    return "<action>" + json.dumps({"tool": tool, "args": args}, ensure_ascii=False) + "</action>"


def knows(inst) -> bool:
    """Deterministic stand-in for 'the model already knows this fact' (about half of them),
    so that the K+/K- split of the analysis is exercised in smoke tests."""
    return zlib.crc32(f"{inst.qid}|{inst.fact_hop}".encode()) % 2 == 0


def fill_value(inst, s: str, r: str):
    """The gold value of the chain fact named by (subject, relation); None for any other fact."""
    x, r1, d = inst.t1
    _, r2, y = inst.t2
    key = norm(strip_paren(s or ""))
    for names, rel, value in (((x, inst.title0), r1, d), ((d, inst.title1), r2, y)):
        if rel == r and any(key == norm(strip_paren(n)) for n in names if n):
            return value
    return None


def fill_reply(prompt: str, value) -> str:
    """Step 4 of kb_fill by the gold policy (prompt: the user message of prompts.fill_messages): a passage
    that has the gold value - one that also names the subject if there is one - or none."""
    m = FACT_RE.search(prompt)
    if not (value and m):
        return "<found>none</found>"
    vf = [f for f in surface_forms(value) if len(f) >= 3]
    sf = [f for f in surface_forms(m.group(1)) if len(f) >= 3]

    def found(pid):
        return "<found>" + json.dumps({"passage_id": f"P{pid}", "value": value}, ensure_ascii=False) + "</found>"
    body = prompt.split("Passages:\n", 1)[-1].rsplit("\n\n" + FILL_ASK, 1)[0]
    first = None
    for pid, text in P_BLOCK.findall(body):
        t = norm(text)
        if any(f in t for f in vf):
            if any(f in t for f in sf):
                return found(pid)
            first = pid if first is None else first
    return found(first) if first is not None else "<found>none</found>"


class OracleLLM:
    def chat(self, messages, meta=None) -> str:
        if meta and meta.get("condition") == "judge":
            return "yes"              # the gold policy only writes / checks true, stated facts
        if meta and meta.get("condition") == "fill":
            return fill_reply(messages[-1]["content"], fill_value(meta["inst"], *meta["fact"]))
        if not meta or messages[0]["role"] != "system":
            if meta and meta.get("condition") == "probe" and knows(meta["inst"]):
                return meta["inst"].gold_fill
            return "unknown"          # closed-book questions: the oracle 'knows nothing'
        inst = meta["inst"]
        sys = messages[0]["content"]
        if sys.startswith("Answer the question using ONLY"):
            return self.answer_from_kb(messages, inst)
        stage1 = "Your job is not to answer the question" in sys      # two-phase: augment only
        give_up = act("finish") if stage1 else "<answer>unknown</answer>"
        can_search = "- search:" in sys
        fill, find = "- kb_fill:" in sys, "- find:" in sys          # conditions 4 / 4u and 4p
        chain = "- kb_chain:" in sys                                  # conditions 5s, 5sn
        add = "verified" if "cited passage" in sys else ("generated" if "own knowledge" in sys else None)
        gap_rule = "<missing>" in sys
        acts = []
        for m in messages:
            if m["role"] == "assistant":
                a = ACTION_RE.search(m["content"])
                if a:
                    name, args = parse_action(a.group(1))
                    acts.append((name, args))
        obs = "\n".join(m["content"] for m in messages
                        if m["role"] == "user" and m["content"].startswith("Observation:"))
        if messages[-1]["content"].startswith("Tool budget exhausted"):
            return "<answer>unknown</answer>"

        x, r1, d = inst.t1
        _, r2, y = inst.t2
        if sys.startswith("You answer questions by searching"):
            return self.open_policy(inst, sys, acts, obs)
        looked = [a.get("entity") for n, a in acts if n == "kb_lookup"]
        searches = [a.get("query") for n, a in acts if n == "search"]
        adds = [a for n, a in acts if n == "kb_add"]

        def passage_with(value: str):
            forms = [f for f in surface_forms(value) if len(f) >= 3]
            for pid, body in P_BLOCK.findall(obs):
                if any(f in norm(body) for f in forms):
                    return int(pid)
            return None

        def solve_hop(subj_title, rel, value):
            """Return an action string, or None if the value is already known."""
            if f"| {rel} | {value}" in obs:
                return None
            miss = f"<missing>{subj_title} | {rel} | ?</missing>" if gap_rule else ""
            if add == "generated":
                if not any(a.get("relation") == rel for a in adds):
                    return miss + act("kb_add", subject=subj_title, relation=rel, object=value)
                return None
            if fill:      # name the gap once; the run searches, checks and writes
                asked = any(n == "kb_fill" and a.get("subject") == subj_title and a.get("relation") == rel
                            for n, a in acts)
                return give_up if asked else act("kb_fill", subject=subj_title, relation=rel)
            if find:      # name the gap; ask again for further passages until one has the value
                if passage_with(value) is not None:
                    return None
                n = sum(1 for nm, a in acts if nm == "find" and a.get("subject") == subj_title
                        and a.get("relation") == rel)
                return act("find", subject=subj_title, relation=rel) if n < 3 else give_up
            if not can_search:
                return give_up
            pid = passage_with(value)
            if pid is None:
                n = sum(1 for q in searches if q and q.startswith(strip_paren(subj_title)))
                if n >= 2:
                    return give_up
                q = f"{strip_paren(subj_title)} {rel}" if n == 0 else f"{strip_paren(subj_title)} {rel} {subj_title}"
                return (miss if not searches else "") + act("search", query=q)
            if add == "verified" and not any(a.get("relation") == rel for a in adds):
                return act("kb_add", subject=subj_title, relation=rel, object=value,
                           passage_id=f"P{pid}")
            return None

        if chain:     # the gold chain as slots, once; then the bound value of the last variable
            if not any(n == "kb_chain" for n, _ in acts):
                return act("kb_chain", slots=[[inst.title0, r1, "?a"], ["?a", r2, "?b"]])
            m = re.search(r"\?b = (.+?)   \(", obs)
            return f"<answer>{m.group(1)}</answer>" if m else give_up
        if not looked:
            return act("kb_lookup", entity=inst.title0)
        step = solve_hop(inst.title0, r1, d)
        if step:
            return step
        if inst.title1 not in looked:
            return act("kb_lookup", entity=inst.title1)
        step = solve_hop(inst.title1, r2, y)
        if step:
            return step
        return act("finish") if stage1 else f"<answer>{y}</answer>"

    @staticmethod
    def open_policy(inst, sys, acts, obs) -> str:
        """s0 / s1 / s2: no KB to start from. Search for each hop; with notes or a KB, record the
        fact (citing the passage) before moving on; answer when both hops were found."""
        _, r1, d = inst.t1
        _, r2, y = inst.t2
        notes, kbw = "- note_add:" in sys, "- kb_add:" in sys
        searches = [a.get("query") for n, a in acts if n == "search"]
        n_notes = sum(1 for n, _ in acts if n == "note_add")
        kb_adds = [a for n, a in acts if n == "kb_add"]

        def passage_with(value: str, subject: str):
            """A shown passage with the value - one that also names the subject if there is one
            (a write is only accepted when the cited passage mentions both)."""
            vf = [f for f in surface_forms(value) if len(f) >= 3]
            sf = [f for f in surface_forms(subject) if len(f) >= 3]
            first = None
            for pid, body in P_BLOCK.findall(obs):
                b = norm(body)
                if any(f in b for f in vf):
                    if any(f in b for f in sf):
                        return int(pid)
                    first = int(pid) if first is None else first
            return first

        for k, (title, rel, value) in enumerate(((inst.title0, r1, d), (inst.title1, r2, y))):
            pid = passage_with(value, title)
            if pid is None:
                n = sum(1 for q in searches if q and q.startswith(strip_paren(title)))
                if n >= 2:
                    return "<answer>unknown</answer>"
                q = f"{strip_paren(title)} {rel}" if n == 0 else f"{strip_paren(title)} {rel} {title}"
                return act("search", query=q)
            if notes and n_notes <= k:
                return act("note_add", text=f"The {rel} of {title} is {value}.", passage_id=f"P{pid}")
            if kbw and not any(a.get("relation") == rel and a.get("subject") == title for a in kb_adds):
                return act("kb_add", subject=title, relation=rel, object=value, passage_id=f"P{pid}")
        return f"<answer>{y}</answer>"

    @staticmethod
    def answer_from_kb(messages, inst) -> str:
        """Stage 2 of the two-phase design: follow the chain through KB lookups only and read the
        values off the observations (so a missing or wrong KB fact shows up as unknown / wrong)."""
        _, r1, _ = inst.t1
        _, r2, _ = inst.t2
        obs = [m["content"] for m in messages if m["role"] == "user" and m["content"].startswith("Observation:")]
        if messages[-1]["content"].startswith("Tool budget exhausted"):
            return "<answer>unknown</answer>"

        def value(text, rel):
            for line in text.splitlines():
                parts = [p.strip() for p in line.split(" | ")]
                if len(parts) == 3 and parts[1] == rel:
                    return parts[2]
            return None
        if not obs:
            return act("kb_lookup", entity=inst.title0)
        d = value(obs[0], r1)
        if d is None:
            return "<answer>unknown</answer>"
        if len(obs) < 2:
            return act("kb_lookup", entity=d)
        y = value(obs[1], r2)
        return f"<answer>{y or 'unknown'}</answer>"
