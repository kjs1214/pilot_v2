"""Conditions of the ladder and their system prompts.

Each rung changes exactly one thing relative to the previous one:
  0  : full KB (filter / upper bound)          KB lookup only
  1  : as-is (incomplete KB)                   KB lookup only
  2  : + search                                + passage search
  2p : + name the gap first                    + "<missing> before the first search"
  3  : + write back (verified)                 + kb_add with a cited passage
  3h : + oracle hint                           + "the KB is missing (s | r | ?)"
  G  : generation fill (GoG-style, side branch) KB lookup + kb_add from own knowledge, no search
"""
from __future__ import annotations

CONDITIONS = {
    "0":  dict(search=False, add=None,        gap=False, hint=False, full_kb=True),
    "1":  dict(search=False, add=None,        gap=False, hint=False, full_kb=False),
    "2":  dict(search=True,  add=None,        gap=False, hint=False, full_kb=False),
    "2p": dict(search=True,  add=None,        gap=True,  hint=False, full_kb=False),
    "3":  dict(search=True,  add="verified",  gap=True,  hint=False, full_kb=False),
    "3h": dict(search=True,  add="verified",  gap=True,  hint=True,  full_kb=False),
    "G":  dict(search=False, add="generated", gap=True,  hint=False, full_kb=False),
}

LADDER = ["1", "2", "2p", "3", "3h"]

TOOL_DOCS = {
    "kb_lookup": 'kb_lookup: list every triple whose subject is the entity. '
                 'args: {"entity": "<name>"}',
    "search": 'search: keyword (BM25) search over Wikipedia passages; returns the top 5 '
              'passages with ids like P123. args: {"query": "<text>"}',
    "kb_add_verified": 'kb_add: add a triple to the KB. It is accepted only if the cited passage '
                       'mentions both the subject and the object. '
                       'args: {"subject": "...", "relation": "...", "object": "...", "passage_id": "P123"}',
    "kb_add_generated": 'kb_add: add a triple to the KB from your own knowledge. '
                        'args: {"subject": "...", "relation": "...", "object": "..."}',
}

RULES = {
    "0": "Use the KB to answer.",
    "1": "Use the KB to answer.",
    "2": "The KB may be incomplete. If it lacks something you need, use search.",
    "2p": ("The KB may be incomplete. If it lacks something you need, use search. "
           "Before your first search, state the missing KB fact in the same message as "
           "<missing>subject | relation | ?</missing>."),
    "3": ("The KB may be incomplete. If it lacks something you need, use search. "
          "Before your first search, state the missing KB fact in the same message as "
          "<missing>subject | relation | ?</missing>. When a passage gives you the missing "
          "fact, add it with kb_add (cite the passage id), then continue from the KB."),
    "G": ("The KB may be incomplete. If it lacks something you need, state the missing KB "
          "fact as <missing>subject | relation | ?</missing>, fill it from your own knowledge "
          "with kb_add, then continue from the KB."),
}
RULES["3h"] = RULES["3"]

FORMAT = (
    "Each turn, think briefly, then end your message with exactly one of:\n"
    '<action>{"tool": "<tool name>", "args": {...}}</action>\n'
    "<answer>short answer</answer>\n"
    "Triples are written as subject | relation | object. "
    "The answer must be a short phrase (a name, a date or a place). "
    'If you cannot find it, answer "unknown".'
)


def tools_for(condition: str) -> list[str]:
    c = CONDITIONS[condition]
    names = ["kb_lookup"]
    if c["search"]:
        names.append("search")
    if c["add"] == "verified":
        names.append("kb_add_verified")
    elif c["add"] == "generated":
        names.append("kb_add_generated")
    return names


def hint_text(inst) -> str:
    if inst.variant == "C":
        return (f'Hint: the KB has no "{inst.gap_relation}" relation; '
                f"facts of that kind are missing.")
    return f"Hint: the KB is missing the fact {inst.gap_subject} | {inst.gap_relation} | ?"


def system_prompt(condition: str, schema: list[str], inst=None) -> str:
    tool_lines = "\n".join("- " + TOOL_DOCS[t] for t in tools_for(condition))
    parts = [
        "You answer questions with a knowledge base (KB) of (subject, relation, object) triples.",
        "KB relations: " + ", ".join(schema),
        "Tools:\n" + tool_lines,
        RULES[condition],
    ]
    if CONDITIONS[condition]["hint"] and inst is not None:
        parts.append(hint_text(inst))
    parts.append(FORMAT)
    return "\n\n".join(parts)


CLOSED_BOOK = ("Answer the question with a short phrase only (a name, a date or a place). "
               "If unsure, give your best guess.\n\nQuestion: {q}\nAnswer:")
