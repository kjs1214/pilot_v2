"""A scripted 'LLM' that follows the gold chain. Used only to smoke-test the pipeline:
if the oracle cannot solve an instance, the data/tool plumbing is broken, not the model.
"""
from __future__ import annotations

import json
import re
import zlib

from .agent import ACTION_RE, parse_action
from .text import norm, strip_paren, surface_forms

P_BLOCK = re.compile(r"\[P(\d+)\] (.*?)(?=\n\n\[P\d+\] |\Z)", re.S)


def act(tool: str, **args) -> str:
    return "<action>" + json.dumps({"tool": tool, "args": args}, ensure_ascii=False) + "</action>"


def knows(inst) -> bool:
    """Deterministic stand-in for 'the model already knows this fact' (about half of them),
    so that the K+/K- split of the analysis is exercised in smoke tests."""
    return zlib.crc32(f"{inst.qid}|{inst.fact_hop}".encode()) % 2 == 0


class OracleLLM:
    def chat(self, messages, meta=None) -> str:
        if meta and meta.get("condition") == "judge":
            return "yes"              # the gold policy only writes / checks true, stated facts
        if not meta or messages[0]["role"] != "system":
            if meta and meta.get("condition") == "probe" and knows(meta["inst"]):
                return meta["inst"].gold_fill
            return "unknown"          # closed-book questions: the oracle 'knows nothing'
        inst = meta["inst"]
        sys = messages[0]["content"]
        can_search = "- search:" in sys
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
            if not can_search:
                return "<answer>unknown</answer>"
            pid = passage_with(value)
            if pid is None:
                n = sum(1 for q in searches if q and q.startswith(strip_paren(subj_title)))
                if n >= 2:
                    return "<answer>unknown</answer>"
                q = f"{strip_paren(subj_title)} {rel}" if n == 0 else f"{strip_paren(subj_title)} {rel} {subj_title}"
                return (miss if not searches else "") + act("search", query=q)
            if add == "verified" and not any(a.get("relation") == rel for a in adds):
                return act("kb_add", subject=subj_title, relation=rel, object=value,
                           passage_id=f"P{pid}")
            return None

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
        return f"<answer>{y}</answer>"
