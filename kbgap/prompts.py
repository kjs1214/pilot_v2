"""Conditions of the ladder and their system prompts.

Each rung changes exactly one thing relative to the previous one:
  0  : full KB (filter / upper bound)          KB lookup only
  1  : as-is (incomplete KB)                   KB lookup only
  2  : + search                                + passage search and read
  2p : + name the gap                          + "<missing> with every search for a KB gap"
  3  : + write back (verified)                 + kb_add with a cited passage
  3h : + oracle hint                           + "the KB is missing (s | r | ?)"
  G  : generation fill (GoG-style, side branch) KB lookup + kb_add from own knowledge, no search
"""
from __future__ import annotations

# Bump whenever a prompt or tool description changes; recorded with every episode.
PROMPT_VERSION = "v3.2"   # v3.1: 3h hint text; v3.2: adds conditions 2a, 2b, 2r, 0s (others unchanged)

CONDITIONS = {
    "0":  dict(search=False, add=None,        gap=False, hint=False, full_kb=True),
    "1":  dict(search=False, add=None,        gap=False, hint=False, full_kb=False),
    "2":  dict(search=True,  add=None,        gap=False, hint=False, full_kb=False),
    "2p": dict(search=True,  add=None,        gap=True,  hint=False, full_kb=False),
    "3":  dict(search=True,  add="verified",  gap=True,  hint=False, full_kb=False),
    "3h": dict(search=True,  add="verified",  gap=True,  hint=True,  full_kb=False),
    "G":  dict(search=False, add="generated", gap=True,  hint=False, full_kb=False),
    # --- robustness / control conditions around condition 2 (search, no write) -------------------
    "2a": dict(search=True,  add=None,        gap=False, hint=False, full_kb=False),   # same rule, other words
    "2b": dict(search=True,  add=None,        gap=False, hint=False, full_kb=False),   # + "the KB is reliable"
    "2r": dict(search=True,  add=None,        gap=False, hint=False, full_kb=False),   # + explicit "go back to the KB"
    "0s": dict(search=True,  add=None,        gap=False, hint=False, full_kb=True),    # nothing missing, search available
}

LADDER = ["1", "2", "2p", "3", "3h"]

TOOL_DOCS = {
    "kb_lookup": 'kb_lookup: list every triple whose subject is the entity. '
                 'args: {"entity": "<name>"}',
    "search": 'search: keyword (BM25) search over Wikipedia passages; returns the top 5 '
              'passages with ids like P123 (long passages are cut). args: {"query": "<text>"}',
    "read": 'read: the full text of a passage from your search results. args: {"passage_id": "P123"}',
    "kb_add_verified": 'kb_add: add a triple to the KB. It is accepted only if the cited passage '
                       'mentions both the subject and the object. '
                       'args: {"subject": "...", "relation": "...", "object": "...", "passage_id": "P123"}',
    "kb_add_generated": 'kb_add: add a triple to the KB from your own knowledge. '
                        'args: {"subject": "...", "relation": "...", "object": "..."}',
}

_SEARCH = ("The KB may be incomplete. Look up the KB first. If it lacks a fact you need, search the "
           "passages. If a search does not give you what you need, try different words or read a "
           "passage in full; answer \"unknown\" only after you have tried.")
_GAP = (" Whenever you search because the KB lacks a fact, state that missing fact in the same "
        "message as <missing>subject | relation | ?</missing>.")
_WRITE = (" When a passage gives you a missing fact, add it to the KB with kb_add (cite the passage "
          "id), then continue from the KB. Answer only from facts that are in the KB: a fact you found "
          "in a passage must be added with kb_add before you use it, including the final one.")

RULES = {
    "0": "Use the KB to answer.",
    "1": "Use the KB to answer.",
    "2": _SEARCH,
    "2p": _SEARCH + _GAP,
    "3": _SEARCH + _GAP + _WRITE,
    "G": ("The KB may be incomplete. Look up the KB first. If it lacks a fact you need, state it as "
          "<missing>subject | relation | ?</missing> in the same message as a kb_add that fills it "
          "from your own knowledge, then continue from the KB. Answer only from facts that are in the "
          "KB: a fact from your own knowledge must be added with kb_add before you use it."),
}
RULES["3h"] = RULES["3"]
# How much instruction does it take to bring the agent back to the KB after a miss?
#   2 / 2a : none (2a is a paraphrase of 2, to see whether the behaviour depends on wording)
#   2b     : a cue that the KB can be trusted, no procedure
#   2r     : the procedure spelled out
#   0s     : no gap at all (baseline use of the KB when search is available)
RULES["2a"] = ("The KB can have holes. Start with the KB. When a fact you need is not in it, look for "
               "that fact in the passages (search them, or read one in full). Try other queries before "
               "you answer \"unknown\".")
RULES["2b"] = _SEARCH + " The facts that are in the KB are reliable; passages are only for what the KB lacks."
RULES["2r"] = _SEARCH + (" After a passage gives you a missing fact, go back to the KB: look up the entity "
                         "you just found and continue from the KB.")
RULES["0s"] = _SEARCH

FORMAT = (
    "Each turn, think briefly, then end your message with exactly one of these, "
    "including the closing tag:\n"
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
        names += ["search", "read"]
    if c["add"] == "verified":
        names.append("kb_add_verified")
    elif c["add"] == "generated":
        names.append("kb_add_generated")
    return names


def hint_text(inst) -> str:
    # The hint locates the gap and nothing else: it says that only this fact is missing, so the
    # agent has no reason to distrust the rest of the KB (with the v3 wording, agents stopped
    # looking up facts that were in the KB).
    if inst.variant == "C":
        return (f'Hint: the KB has no "{inst.gap_relation}" relation, so the one "{inst.gap_relation}" '
                f"fact you need ({inst.gap_subject} | {inst.gap_relation} | ?) is missing. "
                "Every other fact you need is in the KB.")
    return (f"Hint: exactly one fact you need is missing from the KB: "
            f"{inst.gap_subject} | {inst.gap_relation} | ?. Every other fact you need is in the KB.")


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
