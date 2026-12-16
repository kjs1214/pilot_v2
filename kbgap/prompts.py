"""Conditions of the ladder and their system prompts.

Each rung changes exactly one thing relative to the previous one:
  0  : full KB (filter / upper bound)          KB lookup only
  1  : as-is (incomplete KB)                   KB lookup only
  2  : + search                                + passage search and read
  2p : + name the gap                          + "<missing> with every search for a KB gap"
  3  : + write back (verified)                 + kb_add with a cited passage
  3h : + oracle hint                           + "the KB is missing (s | r | ?)"
  G  : generation fill (GoG-style, side branch) KB lookup + kb_add from own knowledge, no search
  4  : fill as a procedure (after the ladder)  KB lookup + kb_fill: the agent names the missing fact, the run
                                               searches, reads, checks and writes it, and hands back a KB line
"""
from __future__ import annotations

# Bump whenever a prompt or tool description changes; recorded with every episode.
PROMPT_VERSION = "v5.17"   # v3.1: 3h hint; v3.2: 2a 2b 2r 0s; v4: two-phase k*; v5: s0 s1 s2, search doc follows the retriever; v5.1: adds s0v; v5.2: adds 0f 2f 2k; v5.3: adds 0h; v5.4: adds 0p; v5.5: adds 2s 2r2 2k2 2n 0n; v5.6: adds 0e 0o 2o 2xt 2kt 2rt; v5.7: adds 2ka 2ra (others unchanged); 5.8: no prompt changes (scripts/inside.sh); 5.9: no prompt changes (stage 6 of scripts/inside.sh); 5.9.1: no prompt changes (whole conversations batched again); v5.10: adds 4 4u 4p and the fill prompt (scripts/fill.sh); v5.11: adds 4un (others unchanged; scripts/verify4u.sh); v5.12: adds 4ug 4uv 4ugv, the oracle ladder of 4u (others unchanged; scripts/baselines.sh); v5.13: adds 4ung (4un + the gold names; others unchanged); v5.14: adds 5s 5sn, the question as a chain of KB slots with variables (others unchanged; DESIGN 13.11); v5.15: adds 5c 5cn, the chain with kb_chain as the only tool (others unchanged; DESIGN 13.13); this version: adds 2d sa 5cg 5ck 5cv, what in 5c makes the difference (others unchanged, 5c included; DESIGN 13.15)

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

# Why does the agent not go back to the KB once a passage has given it the bridge entity?
#   0f : nothing missing; the conversation starts with a search whose results name the bridge, so the
#        bridge comes from a passage although the KB never failed. The KB has not been looked up yet,
#        so "look up the KB first" is still open: an agent may go to the KB just to follow that rule.
#   0h : nothing missing; the conversation starts with the KB lookup of the first-hop subject (a hit:
#        the bridge is in its triples), then the same search. Same first moves as 2f; only the KB
#        observation differs (hit vs miss), and no instruction is left open.
#   2f : first-hop gap; the conversation starts with the KB lookup that shows the gap, then the same
#        search. 2f is condition 2 with its first steps fixed.
#   2k : condition 2 + "the other facts you need are still in the KB": what the KB covers, no procedure
#   0p : nothing missing; the conversation starts with the KB lookup of the first-hop subject (a hit) and
#        nothing else. 0s with its first move fixed, and 0h without the search: it separates "the first
#        moves were not the model's own" from "a passage search came in between".
# The prefilled calls are ordinary tool calls in the transcript (same observations, counted in the
# budget); only the first moves are not the model's choice. R+ only.
CONDITIONS.update({
    "0f": dict(search=True, add=None, gap=False, hint=False, full_kb=True,  prefill=("search",)),
    "0h": dict(search=True, add=None, gap=False, hint=False, full_kb=True,  prefill=("lookup", "search")),
    "2f": dict(search=True, add=None, gap=False, hint=False, full_kb=False, prefill=("lookup", "search")),
    "2k": dict(search=True, add=None, gap=False, hint=False, full_kb=False),
    "0p": dict(search=True, add=None, gap=False, hint=False, full_kb=True,  prefill=("lookup",)),
})
RULES["0f"] = _SEARCH
RULES["0h"] = _SEARCH
RULES["2f"] = _SEARCH
RULES["0p"] = _SEARCH
RULES["2k"] = _SEARCH + (" If a fact you need is missing from the KB, the other facts you need are still "
                         "in the KB.")

# Is "go back to the KB" (2r) about the KB, or about taking one more step?  Is the gap effect tied to the
# wording of the base rule, which sends the agent one way (KB first, then passages)?
#   2s  : condition 2 + the same kind of sentence as 2r with the passages as the target: a next step is
#         named, but it is not the KB. 2r - 2s is what going to the KB adds over "keep going".
#   2r2 : 2r in other words        2k2 : 2k in other words      (wording controls for the two sentences)
#   2n  : first-hop gap, a rule that names no order and no direction between the two sources
#   0n  : nothing missing, the same neutral rule (what the agent does when it is free to start anywhere;
#         episodes that start with a search are a detour without a gap and without prefilled moves)
CONDITIONS.update({
    "2s":  dict(search=True, add=None, gap=False, hint=False, full_kb=False),
    "2r2": dict(search=True, add=None, gap=False, hint=False, full_kb=False),
    "2k2": dict(search=True, add=None, gap=False, hint=False, full_kb=False),
    "2n":  dict(search=True, add=None, gap=False, hint=False, full_kb=False),
    "0n":  dict(search=True, add=None, gap=False, hint=False, full_kb=True),
})
RULES["2s"] = _SEARCH + (" After a passage gives you a missing fact, stay with the passages: search for the "
                         "entity you just found and continue from the passages.")
RULES["2r2"] = _SEARCH + (" Once a passage has filled in a fact the KB lacked, return to the KB with the entity "
                          "that passage named and take the next step there.")
RULES["2k2"] = _SEARCH + (" A missing fact does not mean the rest is missing: the KB still holds the other "
                          "facts you need.")
_NEUTRAL = ("You can use the KB and the passages. The KB may be incomplete; when one source lacks a fact you "
            "need, use the other. If a search does not give you what you need, try different words or read a "
            "passage in full; answer \"unknown\" only after you have tried.")
RULES["2n"] = _NEUTRAL
RULES["0n"] = _NEUTRAL

# What in the passage detour keeps the agent from the KB?  (scripts/detour.sh; first-hop subject X, bridge D)
# Prefilled two-move states, each one change away from an earlier condition:
#   0e : nothing missing; the KB lookup of X (a hit), then a search for the same fact whose results do
#        not mention D. 0h with a search that shows nothing: the bridge is known from the KB alone.
#   0o : nothing missing; the two moves of 0h in the other order: the search that shows D, then the KB hit.
#   2o : first-hop gap; the two moves of 2f in the other order: the search that shows D, then the KB
#        lookup that shows the gap.
#   the tool used last   : the KB in 0p 0o 2o          a search in 0h 0e 2f 0f
#   the bridge came from : the KB only in 0p 0e        a passage only in 2f 2o 0f        both in 0h 0o
# Notes at the moment (first-hop gap, the agent's own moves, the rule of condition 2): one sentence is
# appended once, as "Note: ...", to the first search or read result that shows the bridge.
#   2xt : "A passage above gives you a missing fact."   (the moment alone: no information, no next step)
#   2kt : the sentence of 2k (what the KB covers)        2rt : the sentence of 2r (the next step)
# 2k and 2r carry the same sentences in the rules, so 2kt - 2k and 2rt - 2r are "where the sentence is"
# and 2kt - 2xt, 2rt - 2xt are "what the sentence says". Up to the note the conversation is that of
# condition 2.
COVER_SENTENCE = "If a fact you need is missing from the KB, the other facts you need are still in the KB."
BACK_SENTENCE = ("After a passage gives you a missing fact, go back to the KB: look up the entity you just "
                 "found and continue from the KB.")
FOUND_SENTENCE = "A passage above gives you a missing fact."
NOTES = {"found": FOUND_SENTENCE, "cover": COVER_SENTENCE, "back": BACK_SENTENCE}
assert RULES["2k"] == _SEARCH + " " + COVER_SENTENCE and RULES["2r"] == _SEARCH + " " + BACK_SENTENCE
CONDITIONS.update({
    "0e":  dict(search=True, add=None, gap=False, hint=False, full_kb=True,  prefill=("lookup", "search_nobridge")),
    "0o":  dict(search=True, add=None, gap=False, hint=False, full_kb=True,  prefill=("search", "lookup")),
    "2o":  dict(search=True, add=None, gap=False, hint=False, full_kb=False, prefill=("search", "lookup")),
    "2xt": dict(search=True, add=None, gap=False, hint=False, full_kb=False, note="found"),
    "2kt": dict(search=True, add=None, gap=False, hint=False, full_kb=False, note="cover"),
    "2rt": dict(search=True, add=None, gap=False, hint=False, full_kb=False, note="back"),
})
for _c in ("0e", "0o", "2o", "2xt", "2kt", "2rt"):
    RULES[_c] = _SEARCH

# The same sentences without knowing the moment (scripts/remind.sh): the sentence is appended, as
# "Note: ...", to EVERY search and read result, whatever it shows. Nothing about the question is used,
# so a system can do this as it is.
#   2ka : the sentence of 2k        2ra : the sentence of 2r
# 2ra - 2rt is "every result" against "the one result that shows the bridge" (2rt has to know which one);
# 2ra - 2r is the same sentence on the search results against in the rules.
CONDITIONS.update({
    "2ka": dict(search=True, add=None, gap=False, hint=False, full_kb=False, note="cover", note_when="always"),
    "2ra": dict(search=True, add=None, gap=False, hint=False, full_kb=False, note="back", note_when="always"),
})
for _c in ("2ka", "2ra"):
    RULES[_c] = _SEARCH

# "Search while filling in what is missing" as a procedure that the run carries out (scripts/fill.sh).
#   1  the agent names a missing fact by its subject and its relation (kb_fill); the run does the rest:
#   2  if the KB has the fact after all, it is handed back and nothing is searched;
#   3  up to FILL_TRIES searches for that one fact, the query changing each time (kbgap/agent.py: the plain
#      "subject relation", the fact as a question, the subject alone), passages seen for this fact left out;
#   4  the model reads the passages of a search and picks the passage and the value, or says none states it;
#   5  the pick is checked as verified kb_add checks a write (both names in the passage, the judge says the
#      passage states the triple) and added to the KB;
#   6  the agent gets a KB line back ("Added: s | r | o (source P123)") or "Not found", never a passage.
# What the agent decides: which fact is missing, what to do when it is not found, when to answer. What the
# run fixes: the order search -> read -> check -> write -> back to the KB.
#   4  : kb_lookup + kb_fill
#   4u : 4 without the check of step 5 (the model's pick is added as it is); same prompts as 4
#   4un: 4u without the last sentence of its rules ("Answer only from facts that are in the KB."), which 2r and
#        4p do not have either (scripts/verify4u.sh). 4u - 4un is what that sentence adds; 4un - 4p is the
#        procedure against the passages with no rule between them but the ones the tools themselves need.
#   4p : steps 1-3 only: the same searches, the passages handed back as they are (tool "find", plus read),
#        with the sentence of 2r in the rules. 4 - 4p is "a KB line" against "passages" at equal searches;
#        4p - 2r is the searches built from the named gap against the agent's own queries.
# Each search inside kb_fill counts as one tool call, so the budget is in the same unit as everywhere else.
CONDITIONS.update({
    "4":  dict(search=False, add="fill", gap=False, hint=False, full_kb=False, fill="kb", verify=True),
    "4u": dict(search=False, add="fill", gap=False, hint=False, full_kb=False, fill="kb", verify=False),
    "4un": dict(search=False, add="fill", gap=False, hint=False, full_kb=False, fill="kb", verify=False),
    "4p": dict(search=True,  add=None,   gap=False, hint=False, full_kb=False, fill="passages"),
})
TOOL_DOCS["kb_fill"] = ('kb_fill: look for one missing fact in Wikipedia passages and add it to the KB. Give the '
                        'subject and the relation of the fact (a relation from the list when one fits), not its '
                        'object: the object is read from a passage, and the fact is added only if the passage '
                        'states it. Returns the added triple, or "Not found". '
                        'args: {"subject": "<name>", "relation": "<relation>"}')


def _find_doc(topk: int) -> str:
    return ("find: search Wikipedia passages for one missing fact. Give the subject and the relation of the fact "
            f"(a relation from the list when one fits); returns the top {topk} passages with ids like P123 (long "
            "passages are cut). Calling it again for the same fact returns further passages. "
            'args: {"subject": "<name>", "relation": "<relation>"}')


TOOL_DOCS["find"] = _find_doc(5)
_FILL = ("The KB may be incomplete. Look up the KB first. If it lacks a fact you need, or does not know the entity "
         "at all, call kb_fill with the subject and the relation of that fact, then continue from the KB. If kb_fill "
         "does not find the fact, try another name for the subject or for the relation; answer \"unknown\" only "
         "after you have tried. Answer only from facts that are in the KB.")
RULES["4"] = _FILL
RULES["4u"] = _FILL
_KB_ONLY = " Answer only from facts that are in the KB."
assert _FILL.endswith(_KB_ONLY)
RULES["4un"] = _FILL[:-len(_KB_ONLY)]
RULES["4p"] = ("The KB may be incomplete. Look up the KB first. If it lacks a fact you need, or does not know the "
               "entity at all, call find with the subject and the relation of that fact. If the passages do not give "
               "you what you need, call find again, read a passage in full, or try another name for the subject; "
               "answer \"unknown\" only after you have tried. " + BACK_SENTENCE)

# The oracle ladder of 4u (scripts/baselines.sh): how far 4u is from what it reaches when one of its two
# jobs is done for it. Same tools, rules and budget as 4u.
#   4ug : + the names of the missing chain facts, in the system prompt. A missing second-hop fact is named
#         without its subject, which is the bridge ("(the mother of X) | place of burial | ?"), so the hint
#         locates the gaps and gives away no value.
#   4uv : + a kb_fill that names a missing chain fact (subject and relation match) adds its gold value, with
#         one of the passages judged at selection to state it as the source; no search is made.
#   4ugv: both. 4ug - 4u is what naming costs; 4uv - 4u what searching and reading cost; 4ugv is the ceiling.
CONDITIONS.update({
    "4ug": dict(search=False, add="fill", gap=False, hint=False, full_kb=False, fill="kb", verify=False,
                oracle_name=True),
    "4uv": dict(search=False, add="fill", gap=False, hint=False, full_kb=False, fill="kb", verify=False,
                oracle_value=True),
    "4ugv": dict(search=False, add="fill", gap=False, hint=False, full_kb=False, fill="kb", verify=False,
                 oracle_name=True, oracle_value=True),
})
for _c in ("4ug", "4uv", "4ugv"):
    RULES[_c] = _FILL
# 4ung: 4un + the names of 4ug: the gold names on the base without "Answer only from facts that are in the KB."
#       scripts/baselines.sh runs it on the unfiltered questions, where 4u fell below 2r: 4ung - 4ug says how much
#       of that the sentence was, and a naming method would be built on whichever base does better there.
CONDITIONS["4ung"] = dict(CONDITIONS["4un"], oracle_name=True)
RULES["4ung"] = RULES["4un"]

# The question as a chain of KB slots with variables (DESIGN 13.11). The agent writes the chain once, e.g.
#   [["<entity in the question>", "director", "?a"], ["?a", "country of citizenship", "?b"]]
# and the run resolves the slots in order: from the KB when it has the fact, else by the kb_fill procedure of
# 4un on exactly that slot; a variable is bound only to a value the KB or a passage gave. A chain starts from an
# entity named in the question; a name the agent typed for a variable is refused (kbgap/agent.py, kb_chain).
# Why: in 4u/4un most missing facts were never named because the agent put a guessed entity where the missing
# value goes (a guessed director, a namesake) and asked about the next hop (DESIGN 13.10). A blank slot names
# the missing fact by itself, and a variable leaves no place for the guess.
#   5s : base 4un (no KB-only sentence); if a slot stays unbound after retries, the agent may answer from its own
#        knowledge (on natural questions a guess is sometimes right, and 2r gets those)
#   5sn: the same without that way out: a slot that stays unbound -> answer "unknown"
CONDITIONS.update({
    "5s":  dict(search=False, add="fill", gap=False, hint=False, full_kb=False, fill="chain", verify=False),
    "5sn": dict(search=False, add="fill", gap=False, hint=False, full_kb=False, fill="chain", verify=False),
})
TOOL_DOCS["kb_chain"] = ('kb_chain: resolve the question as a chain of KB slots. Each slot is [subject, relation, '
                         '?variable]: the subject is an entity named in the question or a variable bound by an earlier '
                         'slot, the relation is one from the list when one fits. Each slot is answered from the KB, or '
                         'looked up in Wikipedia passages and added to the KB when the KB lacks it, and its variable is '
                         'bound to the value found. Returns the bound values, or the slot that could not be filled. '
                         'args: {"slots": [["<entity in the question>", "<relation>", "?a"], ["?a", "<relation>", "?b"]]}')
_CHAIN = ("The KB may be incomplete. Write the question as a chain of KB slots and call kb_chain: start from an "
          "entity named in the question and put a variable (?a, ?b, ...) wherever you do not have the entity or "
          "value yet. Never put a name you have not seen in the KB or in a kb_chain result in place of a variable. "
          "For a question about two entities, write one chain for each. Answer from the bound values. If a slot "
          "stays unbound, try another relation or another name for the entity from the question.")
RULES["5s"] = _CHAIN + " If it still stays unbound, you may answer from your own knowledge."
RULES["5sn"] = _CHAIN + ' If it still stays unbound, answer "unknown".'

# 5c, 5cn (DESIGN 13.13): 5s / 5sn with kb_chain as the only tool. In 5s, phi-4 and Qwen3-14B often looked the
# question's entity up first, got 'No entity named ... in the KB' and then never called kb_chain (DESIGN 13.12).
# Here there is no lookup to stop at: kb_chain checks the KB for every slot itself, and the rule says so.
# The subject check takes names from the question (words in its parentheses included, e.g. "Carlene Carter" in
# "One Love (Carlene Carter Song)") and from bound variables; names out of a lookup result ("Similar names: ...")
# cannot arise, since there is no lookup. The sentence "Never put a name you have not seen ..." is left out: the
# check enforces it, and it may have read as "do not start from an entity the KB lacks". kb_fill is unchanged.
CONDITIONS.update({
    "5c":  dict(CONDITIONS["5s"], lookup=False, chain_paren=True),
    "5cn": dict(CONDITIONS["5sn"], lookup=False, chain_paren=True),
})
_CHAIN_C = ("The KB may be incomplete. Write the question as a chain of KB slots and call kb_chain: start from an "
            "entity named in the question and put a variable (?a, ?b, ...) wherever you do not have the entity or "
            "value yet. kb_chain looks every slot up in the KB itself and searches the passages only when the KB "
            "lacks it, so call it even if you think the KB does not have the entity. For a question about two "
            "entities, write one chain for each. Answer from the bound values. If a slot stays unbound, try another "
            "relation or another name for the entity from the question.")
RULES["5c"] = _CHAIN_C + " If it still stays unbound, you may answer from your own knowledge."
RULES["5cn"] = _CHAIN_C + ' If it still stays unbound, answer "unknown".'
MISSING_HOPS = {"NP": (), "NA": (1,), "NB": (2,), "NN": (1, 2)}


def missing_chain_facts(inst) -> list[tuple]:
    """[(hop, (s, r, o))] of the chain facts the agent's KB lacks: by category on the train-only KB, the
    instance's own gap for the deletion variants."""
    hops = MISSING_HOPS.get(inst.variant)
    if hops is None:
        return [(inst.fact_hop, (inst.gap_subject, inst.gap_relation, inst.gold_fill))]
    return [(h, tuple(inst.t1) if h == 1 else tuple(inst.t2)) for h in hops]


def oracle_name_text(inst) -> str:
    x, r1, _ = inst.t1
    facts = [f"{s if h == 1 else f'(the {r1} of {x})'} | {r} | ?" for h, (s, r, _o) in missing_chain_facts(inst)]
    if not facts:
        return "Hint: every fact you need is in the KB."
    if len(facts) == 1:
        return (f"Hint: exactly one fact you need is missing from the KB: {facts[0]}. "
                "Every other fact you need is in the KB.")
    return (f"Hint: these facts you need are missing from the KB: {' and '.join(facts)}. "
            "Every other fact you need is in the KB.")


# Step 4 of kb_fill: one call of the served model per search. It sees the wanted fact and the passages of that
# search (not the question, not the conversation), so a fill does not depend on the question it was made for.
# The wording asks for the passage, not for a verdict: reading proposes, step 5 checks. (Asked as "does a
# passage state this fact ... do not guess", a small model of the same family said "none" to most passages that
# plainly gave the fact; asked this way it found them and still said "none" when no passage had it.)
FILL_SYSTEM = "You read passages to find one fact. Use only what the passages say."
FILL_ASK = "Which passage gives the"          # the line after the passages starts with this (kbgap/oracle.py)


# 5cx (DESIGN 13.17): the question to the reader does not put the relation name into an English phrase
# ("the director of X" is a phrase, "the directed of X" is not): it points at the ? of the fact wanted.
FILL_ASK_GENERIC = FILL_ASK + " value that stands for ? in the fact wanted? It may be said in other words.\n"


def fill_messages(s: str, r: str, passages, generic: bool = False) -> list[dict]:
    """passages: [(passage id, text)]. generic (5cx): the ask names no relation, see FILL_ASK_GENERIC."""
    body = "\n\n".join(f"[P{pid}] {text}" for pid, text in passages)
    ask = FILL_ASK_GENERIC if generic else f"{FILL_ASK} {r} of {s}? It may be said in other words.\n"
    return [
        {"role": "system", "content": FILL_SYSTEM},
        {"role": "user", "content": (
            f"Fact wanted: {s} | {r} | ?\n\nPassages:\n{body}\n\n"
            f"{ask}"
            "If a passage gives it, quote the words that say it, then end your reply with\n"
            '<found>{"passage_id": "P123", "value": "..."}</found>\n'
            "where passage_id is the id of that passage and value is the answer as a short phrase copied from it "
            "(a name, a date or a place).\n"
            "If no passage gives it, end your reply with\n"
            "<found>none</found>")},
    ]


FORMAT = (
    "Each turn, think briefly, then end your message with exactly one of these, "
    "including the closing tag:\n"
    '<action>{"tool": "<tool name>", "args": {...}}</action>\n'
    "<answer>short answer</answer>\n"
    "Triples are written as subject | relation | object. "
    "The answer must be a short phrase (a name, a date or a place). "
    'If you cannot find it, answer "unknown".'
)


_BM25_SEARCH_DOC = TOOL_DOCS["search"]


def configure(topk: int = 5, dense: bool = False):
    """Make the search tool description match the retriever in use. The default (BM25, top 5)
    is the wording of the earlier runs on the 2Wiki paragraphs; with the Search-R1 environment
    (E5 over wiki-18) the description names neither BM25 nor a fixed 5."""
    if not dense and topk == 5:
        TOOL_DOCS["search"] = _BM25_SEARCH_DOC
    else:
        TOOL_DOCS["search"] = (f"search: search Wikipedia passages; returns the top {topk} passages with ids "
                               'like P123 (long passages are cut). args: {"query": "<text>"}')
    TOOL_DOCS["find"] = _find_doc(topk)


def tools_for(condition: str) -> list[str]:
    c = CONDITIONS[condition]
    if c.get("two_phase"):
        return aug_tools(condition)
    if c.get("fill") == "kb":
        return ["kb_lookup", "kb_fill"]
    if c.get("fill") == "chain":
        return ["kb_lookup", "kb_chain"] if c.get("lookup", True) else ["kb_chain"]     # 5c, 5cn: no lookup
    if c.get("fill") == "passages":
        return ["kb_lookup", "find", "read"]
    if c.get("kb") == "none":
        return ["search", "read"] + (["note_add", "note_view"] if c.get("notes") else [])
    if c.get("kb") == "empty":
        return ["kb_lookup", "search", "read", "kb_add_verified"]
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
    if CONDITIONS[condition].get("kb") in ("none", "empty"):
        return open_prompt(condition, schema)
    tool_lines = "\n".join("- " + tool_doc(condition, t) for t in tools_for(condition))
    parts = [
        "You answer questions with a knowledge base (KB) of (subject, relation, object) triples.",
        "KB relations: " + ", ".join(schema),
        "Tools:\n" + tool_lines,
        RULES[condition],
    ]
    if CONDITIONS[condition]["hint"] and inst is not None:
        parts.append(hint_text(inst))
    if CONDITIONS[condition].get("oracle_name") and inst is not None:
        parts.append(oracle_name_text(inst))
    parts.append(FORMAT)
    return "\n\n".join(parts)


CLOSED_BOOK = ("Answer the question with a short phrase only (a name, a date or a place). "
               "If unsure, give your best guess.\n\nQuestion: {q}\nAnswer:")


# ===================================================================== two-phase design (v4)
# Stage 1 - augment: the agent may look up the KB, search and read passages and add triples, but it
# cannot answer. Stage 2 - answer: a fresh conversation that has the KB only (kb_lookup), so the
# answer can come only from what is in the KB after stage 1.
#   kN  no augmentation (lower bound)         kO  the deleted fact is inserted (upper bound)
#   kV  search + verified kb_add              kP  kV + state the hypothesis before each search
#   kH  kP + the gap location is given        kG  kb_add from own knowledge, no search
CONDITIONS.update({
    "kN": dict(two_phase=True, augment=None,     search=False, add=None,        gap=False, hint=False, full_kb=False),
    "kO": dict(two_phase=True, augment="oracle", search=False, add=None,        gap=False, hint=False, full_kb=False),
    "kV": dict(two_phase=True, augment="agent",  search=True,  add="verified",  gap=False, hint=False, full_kb=False),
    "kP": dict(two_phase=True, augment="agent",  search=True,  add="verified",  gap=True,  hint=False, full_kb=False),
    "kH": dict(two_phase=True, augment="agent",  search=True,  add="verified",  gap=True,  hint=True,  full_kb=False),
    "kG": dict(two_phase=True, augment="agent",  search=False, add="generated", gap=False, hint=False, full_kb=False),
})
TWO_PHASE = ["kN", "kO", "kV", "kP", "kH", "kG"]

TOOL_DOCS_V4 = {
    "kb_add_verified": ('kb_add: add a triple to the KB. It is accepted only if the cited passage states the fact. '
                        'args: {"subject": "...", "relation": "...", "object": "...", "passage_id": "P123"}'),
    "kb_add_generated": ('kb_add: add a triple to the KB from your own knowledge. '
                         'args: {"subject": "...", "relation": "...", "object": "..."}'),
    "finish": "finish: end this stage. args: {}",
}

AUG_INTRO = ("You maintain a knowledge base (KB) of (subject, relation, object) triples. Another assistant will "
             "answer the question below using ONLY this KB: it will not see any passage or this conversation. "
             "Your job is not to answer the question but to make sure the KB contains every fact needed to "
             "answer it.")
_NEW_REL = (" If no relation in the KB relation list fits a missing fact, add it under a new relation name: "
            "short, in the same style as the list.")
_FINISH = " When the KB contains everything needed to answer, or you cannot find what is missing, call finish."
AUG_RULES = {
    "search": ("Look up the KB first. Facts already in the KB do not need to be added again. If a fact needed "
               "to answer is missing, find it in the passages (search them, or read a passage in full) and add "
               "it with kb_add, citing the passage." + _NEW_REL + _FINISH),
    "generated": ("Look up the KB first. Facts already in the KB do not need to be added again. If a fact "
                  "needed to answer is missing, add it with kb_add from your own knowledge." + _NEW_REL + _FINISH),
}
AUG_GAP = " Before each search, state the fact you are looking for as <missing>subject | relation | ?</missing>."
AUG_FORMAT = ("Each turn, think briefly, then end your message with exactly one action, including the closing tag:\n"
              '<action>{"tool": "<tool name>", "args": {...}}</action>\n'
              "Triples are written as subject | relation | object. Do not answer the question yourself.")

ANSWER_INTRO = ("Answer the question using ONLY a knowledge base (KB) of (subject, relation, object) triples. "
                "Look entities up with kb_lookup and follow the triples. If the KB does not contain what is "
                'needed, answer "unknown".')
ANSWER_FORMAT = ("Each turn, think briefly, then end your message with exactly one of these, including the "
                 "closing tag:\n"
                 '<action>{"tool": "kb_lookup", "args": {"entity": "<name>"}}</action>\n'
                 "<answer>short answer</answer>\n"
                 "Triples are written as subject | relation | object. "
                 "The answer must be a short phrase (a name, a date or a place).")


def aug_tools(condition: str) -> list[str]:
    c = CONDITIONS[condition]
    if c.get("augment") != "agent":
        return ["kb_lookup"]
    names = ["kb_lookup"]
    if c["search"]:
        names += ["search", "read"]
    names.append("kb_add_verified" if c["add"] == "verified" else "kb_add_generated")
    names.append("finish")
    return names


def augment_prompt(condition: str, schema: list[str], inst=None) -> str:
    c = CONDITIONS[condition]
    tool_lines = "\n".join("- " + TOOL_DOCS_V4.get(t, TOOL_DOCS.get(t, "")) for t in aug_tools(condition))
    rules = AUG_RULES["search" if c["search"] else "generated"] + (AUG_GAP if c["gap"] else "")
    parts = [AUG_INTRO, "KB relations: " + ", ".join(schema), "Tools:\n" + tool_lines, rules]
    if c["hint"] and inst is not None:
        parts.append(hint_text(inst))
    parts.append(AUG_FORMAT)
    return "\n\n".join(parts)


def answer_prompt(schema: list[str]) -> str:
    return "\n\n".join([ANSWER_INTRO, "KB relations: " + ", ".join(schema),
                         "Tools:\n- " + TOOL_DOCS["kb_lookup"], ANSWER_FORMAT])


# ===================================================================== no pre-existing KB (v5)
# RQ1: does writing down what was found help, and does the form of the record matter?
#   s0  search only                      s1  search + free-text notes (verified against the passage)
#   s2  search + a KB the agent fills from nothing (verified triples)
# RQ2 uses s0 as the baseline for conditions that start from an incomplete KB (2, 3, ...).
CONDITIONS.update({
    "s0": dict(kb="none",  search=True, add=None,       notes=False, gap=False, hint=False, full_kb=False),
    "s1": dict(kb="none",  search=True, add=None,       notes=True,  gap=False, hint=False, full_kb=False),
    "s2": dict(kb="empty", search=True, add="verified", notes=False, gap=False, hint=False, full_kb=False),
})
# s0v: the s1/s2 instruction without the record - "find each fact you will use in a passage before you
# answer" - so that s1/s2 - s0v is the effect of writing things down, not of being told to check each fact
CONDITIONS["s0v"] = dict(kb="none", search=True, add=None, notes=False, gap=False, hint=False, full_kb=False)
OPEN = ["s0", "s0v", "s1", "s2"]

TOOL_DOCS["note_add"] = ('note_add: write down one fact as a short sentence. It is accepted only if the cited '
                         'passage states it. args: {"text": "...", "passage_id": "P123"}')
TOOL_DOCS["note_view"] = "note_view: show the notes you have written. args: {}"

_OPEN_SEARCH = ("Search for the facts you need; read a passage in full when its text is cut. If a search does "
                "not give you what you need, try different words; answer \"unknown\" only after you have tried.")
OPEN_INTRO = {
    "s0": "You answer questions by searching a corpus of Wikipedia passages.",
    "s0v": "You answer questions by searching a corpus of Wikipedia passages.",
    "s1": ("You answer questions by searching a corpus of Wikipedia passages and writing down what you "
           "find as notes."),
    "s2": ("You answer questions by searching a corpus of Wikipedia passages and recording what you find in "
           "a knowledge base (KB) of (subject, relation, object) triples. The KB is empty at the start."),
}
OPEN_RULES = {
    "s0": _OPEN_SEARCH,
    "s0v": _OPEN_SEARCH + (" Before you answer, find each fact you will use in a passage, and check that the "
                           "passage states it."),
    "s1": _OPEN_SEARCH + (" Write down each fact you will use with note_add before you answer, citing the "
                          "passage that states it."),
    "s2": _OPEN_SEARCH + (" Add each fact you will use to the KB with kb_add before you answer, citing the "
                          "passage that states it. Use a relation name from the list when one fits."),
}
OPEN_FORMAT = (
    "Each turn, think briefly, then end your message with exactly one of these, "
    "including the closing tag:\n"
    '<action>{"tool": "<tool name>", "args": {...}}</action>\n'
    "<answer>short answer</answer>\n"
    "The answer must be a short phrase (a name, a date or a place). "
    'If you cannot find it, answer "unknown".'
)


def open_prompt(condition: str, schema: list[str]) -> str:
    docs = dict(TOOL_DOCS, kb_add_verified=TOOL_DOCS_V4["kb_add_verified"])
    tool_lines = "\n".join("- " + docs[t] for t in tools_for(condition))
    parts = [OPEN_INTRO[condition]]
    if condition == "s2":
        parts.append("Relation names: " + ", ".join(schema))
    parts += ["Tools:\n" + tool_lines, OPEN_RULES[condition]]
    fmt = OPEN_FORMAT
    if condition == "s2":
        fmt = fmt.replace("The answer must", "Triples are written as subject | relation | object. The answer must")
    parts.append(fmt)
    return "\n\n".join(parts)


# ===================================================================== what in 5c makes the difference (v5.16)
# DESIGN 13.15, run on the questions 13.13 used (2Wiki) and on MetaQA (13.14). Each condition changes one thing.
#   2d : 2r, and in the first message, before its tool call, the question is written as numbered sub-questions, one
#        fact each, in <plan>...</plan>; tools, rules and budget as 2r otherwise. An agent that acts or answers
#        without a plan is told once to write it (PLAN_NUDGE; not a tool call, not a format error), so that 2d is
#        not 2r under another name; the record says whether it was told (plan_nudged) and how many items the plan
#        had (plan_items, 0: none before the first tool call). 5c - 2d is what the KB slots, the run's filling
#        and the subject check add to writing the steps down first (decomposition before acting: Self-Ask, DoM).
#   sa : Self-Ask (Press et al., 2023) in this harness: no KB, search and read as in s0; follow-up questions, each
#        looked up with search and answered from the passages ("Intermediate answer"), then the answer. Same budget.
#   5cg: 5c without the subject check: kb_chain takes any name as a slot's subject, a guessed one too. The prompt is
#        5c's. A plan written up front with variables and nothing checking what stands in a slot is how ReWOO
#        (Xu et al., 2023) and LLMCompiler (Kim et al., ICML 2024) plan. 5c - 5cg is what refusing a guess adds.
#   5ck: 5c without the KB: kb_chain looks every slot up in the passages (step 2 of kb_fill, "the KB has it after
#        all", is skipped). The sentence of the rules and of the tool description that say the KB is checked first
#        are replaced; nothing else changes. 5c - 5ck is what the KB's answers add.
#   5cv: 5c with step 5 of kb_fill on (both names in the cited passage, the judge says it states the triple), as in
#        condition 4. The prompt is 5c's. A fill is admitted only when a passage is judged to state it, as
#        TGComplete (Kang et al., 2026) admits completed edges. 5cv - 5c is what checking every fill adds.
CONDITIONS.update({
    "2d": dict(CONDITIONS["2r"], plan=True),
    "sa": dict(kb="none", search=True, add=None, notes=False, gap=False, hint=False, full_kb=False),
    "5cg": dict(CONDITIONS["5c"], chain_free=True),
    "5ck": dict(CONDITIONS["5c"], fill_nokb=True),
    "5cv": dict(CONDITIONS["5c"], verify=True),
})
# DESIGN 13.17 (v5.17): 5c with nothing written for one dataset's relations. The agent's prompt and tool are 5c's.
#   5cx: (1) a relation the agent writes is matched to the KB's by its name only (no paraphrase table, REL_SYNONYMS);
#        (2) the searches of a fill are "subject relation" and the subject alone (no question sentence per relation,
#        REL_QUESTION, and no "What is the <relation> of <subject>?"); (3) the reader is asked for the ? of the fact
#        wanted (FILL_ASK_GENERIC), not for "the <relation> of <subject>". What the method takes from a KB is then
#        its triples and the list of its relation names. 5cx - 5c is what the dataset-specific parts add.
CONDITIONS["5cx"] = dict(CONDITIONS["5c"], generic=True)
GENERIC = ["5cx"]
DECOMPOSE = (" In your first message, before its tool call, break the question into sub-questions that each ask for "
             "one fact and write them in order as a numbered list inside <plan>...</plan>, for example <plan>1. Which "
             "company makes Product X? 2. In which city is #1 based?</plan> (#1 stands for the answer to "
             "sub-question 1). Then answer the sub-questions in order with the tools, and answer the question from "
             "their answers.")
# 2d: said once when the agent acts or answers before it has written a plan (kbgap/agent.py, run); not a format error
PLAN_NUDGE = ("Write the sub-questions as a numbered list inside <plan>...</plan> first, then your tool call, in the "
              "same message.")
RULES["2d"] = RULES["2r"] + DECOMPOSE
_CHAIN_KB_SENTENCE = ("kb_chain looks every slot up in the KB itself and searches the passages only when the KB "
                      "lacks it, so call it even if you think the KB does not have the entity.")
_CHAIN_TEXT_SENTENCE = "kb_chain looks every slot up in Wikipedia passages, so call it for every slot you need."
assert RULES["5c"].count(_CHAIN_KB_SENTENCE) == 1
RULES["5cg"] = RULES["5c"]
RULES["5ck"] = RULES["5c"].replace(_CHAIN_KB_SENTENCE, _CHAIN_TEXT_SENTENCE)
RULES["5cv"] = RULES["5c"]
RULES["5cx"] = RULES["5c"]
_CHAIN_DOC_KB = ("Each slot is answered from the KB, or looked up in Wikipedia passages and added to the KB when "
                 "the KB lacks it, and its variable is bound to the value found.")
assert TOOL_DOCS["kb_chain"].count(_CHAIN_DOC_KB) == 1
CHAIN_DOC_TEXT = TOOL_DOCS["kb_chain"].replace(
    _CHAIN_DOC_KB, "Each slot is looked up in Wikipedia passages and added to the KB, and its variable is bound "
                   "to the value found.")
OPEN_INTRO["sa"] = "You answer questions by searching a corpus of Wikipedia passages."
OPEN_RULES["sa"] = ("Answer by asking yourself follow-up questions. Write each follow-up question on its own line, "
                    "starting with \"Follow up:\", and look it up with search, using the follow-up question as the "
                    "query. When the passages answer it, write a line starting with \"Intermediate answer:\" and ask "
                    "the next follow-up question; a follow-up question may use the earlier intermediate answers. If a "
                    "search does not answer a follow-up question, try different words or read a passage in full. When "
                    "the intermediate answers are enough, write a line starting with \"So the final answer is:\" and "
                    "give the answer; answer \"unknown\" only after you have tried.")
assert "<" not in OPEN_RULES["sa"]          # nothing in the rules that could be taken for a tag
DEFENCE = ["2d", "sa", "5cg", "5ck", "5cv"]


def tool_doc(condition: str, tool: str) -> str:
    """The description of a tool in the system prompt: TOOL_DOCS, except kb_chain under 5ck (no KB step)."""
    if tool == "kb_chain" and CONDITIONS[condition].get("fill_nokb"):
        return CHAIN_DOC_TEXT
    return TOOL_DOCS[tool]
