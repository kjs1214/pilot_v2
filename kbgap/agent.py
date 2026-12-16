"""One agent episode = one (instance, condition) pair.

Protocol (model-agnostic, no native tool calling needed):
  ... free text ... <missing>s | r | ?</missing> <action>{"tool": ..., "args": {...}}</action>
  ... free text ... <answer>...</answer>
Conditions 4 / 4u add a tool that is a procedure of the run (kb_fill): see Episode.kb_fill.
"""
from __future__ import annotations

import ast
import json
import re
from collections import Counter

from .errors import ContextOverflow
from .kb import EmptyView, KnowledgeBase, fmt
from .judge import entails, judge_messages, same_relation, supports
from .prompts import (CONDITIONS, NOTES, PLAN_NUDGE, PROMPT_VERSION, answer_prompt, augment_prompt, fill_messages,
                      missing_chain_facts, system_prompt, tools_for)
from .retriever import BM25Search, doc_string
from .text import (contains_match, exact_match, f1_score, is_unknown, norm,
                   strip_paren)
from .variants import probe_question

ACTION_RE = re.compile(r"<action>(.*?)</action>", re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)
MISSING_RE = re.compile(r"<missing>(.*?)</missing>", re.S)
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
PID_RE = re.compile(r"(\d+)")
FOUND_RE = re.compile(r"<found>(.*?)</found>", re.S)

MAX_FORMAT_ERRORS = 2
PASSAGE_CHARS = 700      # search results show this much of each passage
READ_CHARS = 4000        # `read` shows this much (covers >99% of passages)
FILL_TRIES = 3           # searches per named fact (kb_fill, find); the query changes with each one


# ---------------------------------------------------------------- parsing
def json_object_at(s: str, start: int):
    """The balanced {...} that starts at s[start] (string-aware), or None."""
    if start < 0 or start >= len(s) or s[start] != "{":
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


def _missing_statements(body: str) -> list[str]:
    """<missing>...</missing>, also when the closing tag is left out (then up to the next tag or line end)."""
    out = []
    for m in re.finditer(r"<missing>", body):
        rest = body[m.end():]
        close = rest.find("</missing>")
        cut = [i for i in (close, rest.find("<"), rest.find("\n")) if i >= 0]
        stmt = rest[:min(cut)] if cut else rest
        if stmt.strip():
            out.append(stmt.strip())
    return out


def parse_turn(text: str):
    """Return (kind, payload, missing_statements, lenient).

    kind in {action, answer, none}. lenient=True when a tag was opened but not closed and the
    payload was recovered anyway (models often drop the closing </action>); counted, not penalized.
    """
    body = THINK_RE.sub("", text or "")
    missing = _missing_statements(body)
    a, b = ACTION_RE.search(body), ANSWER_RE.search(body)
    if a and (not b or a.start() < b.start()):
        return "action", a.group(1).strip(), missing, False
    if b:
        return "answer", b.group(1).strip(), missing, False
    ia, ib = body.find("<action>"), body.find("<answer>")
    if ia >= 0 and (ib < 0 or ia < ib):
        obj = json_object_at(body, body.find("{", ia))
        if obj:
            return "action", obj, missing, True
        rest = body[ia + len("<action>"):].strip()
        if rest:
            return "action", rest.splitlines()[0].strip(), missing, True
    if ib >= 0:
        rest = body[ib + len("<answer>"):].strip()
        if rest:
            return "answer", rest.splitlines()[0].strip(), missing, True
    return "none", None, missing, False


def parse_action(raw: str):
    obj = None
    for candidate in (raw, json_object_at(raw, raw.find("{"))):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
        except Exception:
            try:
                obj = ast.literal_eval(candidate)
            except Exception:
                obj = None
        if isinstance(obj, dict):
            break
    if isinstance(obj, dict):
        name = obj.get("tool") or obj.get("name")
        args = obj.get("args") or obj.get("arguments") or {}
        if isinstance(args, str):
            args = {"_": args}
        return name, args
    m = re.match(r"^\s*(\w+)\s*\((.*)\)\s*$", raw, re.S)
    if m:
        return m.group(1), {"_": m.group(2).strip().strip("\"'")}
    return None, {}


def parse_missing(stmt: str):
    parts = [p.strip() for p in stmt.strip().strip("()").split("|")]
    if len(parts) >= 3:
        return parts[0], parts[1]
    parts = [p.strip() for p in stmt.strip().strip("()").rsplit(",", 2)]
    if len(parts) == 3:
        return parts[0], parts[1]
    return None, None


def first_arg(args: dict, *keys):
    for k in keys:
        if args.get(k):
            return str(args[k])
    vals = [v for v in args.values() if isinstance(v, str) and v]
    return vals[0] if vals else ""


_NONE_WORDS = {"none", "no", "n/a", "not stated", "not found", "unknown", "no passage", "null"}


_PLAN = re.compile(r"<plan>(.*?)</plan>", re.S | re.I)
_PLAN_ITEM = re.compile(r"(?:^|\s)\d+[.)]\s")
_FOLLOW_UP = re.compile(r"^\s*follow[ -]?up\s*:", re.I | re.M)


def plan_items(messages) -> int:
    """2d (DESIGN 13.15): numbered items of the <plan> the agent wrote before its first tool call ran (the message
    of that call included); 0 when it acted without one. Every condition gets the count (0 where nothing asks for
    a plan)."""
    for m in messages:
        text = m.get("content") or ""
        if m.get("role") == "user" and text.startswith("Observation:"):
            return 0                               # a tool call ran before any plan
        if m.get("role") == "assistant":
            hit = _PLAN.search(THINK_RE.sub("", text))
            if hit:
                return len(_PLAN_ITEM.findall(" " + hit.group(1))) or 1
    return 0


def followups(messages) -> int:
    """sa (DESIGN 13.15): lines "Follow up: ..." over the agent's messages."""
    return sum(len(_FOLLOW_UP.findall(m.get("content") or "")) for m in messages if m.get("role") == "assistant")


def parse_found(text: str):
    """What the model picked in step 4 of kb_fill (reading the passages of one search):
    (passage id or None, value or None, tagged).

    Asked for: <found>{"passage_id": "P123", "value": "..."}</found> or <found>none</found>.
    (None, None, _) means "no passage states it". tagged=False: the reply has no <found> tag (a bare JSON
    object with a value is still taken; anything else is none). Also read: "P123 | value" and "P123: value"
    inside the tag. A pick whose passage id cannot be read keeps its value; the caller then looks for the
    passage that has the value."""
    body = THINK_RE.sub("", text or "")
    found = FOUND_RE.findall(body)
    tagged = True
    if found:
        raw = found[-1]
    else:
        i = body.rfind("<found>")
        tagged = i >= 0
        raw = body[i + len("<found>"):] if tagged else body       # the closing tag was left out, or no tag at all
    raw = raw.strip().strip("`").strip()
    pid, value = None, None
    obj = None
    cand = json_object_at(raw, raw.find("{"))
    if cand:
        try:
            obj = json.loads(cand)
        except Exception:
            try:
                obj = ast.literal_eval(cand)
            except Exception:
                obj = None
    if isinstance(obj, dict):
        value = next((obj[k] for k in ("value", "object", "answer") if obj.get(k) not in (None, "")), None)
        ref = next((obj[k] for k in ("passage_id", "passage", "id", "pid") if obj.get(k) not in (None, "")), None)
        m = PID_RE.search(str(ref)) if ref is not None else None
        if m is None:                      # the id written in front of the object: P123 {"value": "..."}
            m = re.search(r"\b[Pp](\d+)\b", raw[:raw.find("{")])
        pid = int(m.group(1)) if m else None
        value = "" if value is None else str(value)
    elif not tagged:
        return None, None, False
    else:
        if not found:                      # no closing tag and no JSON: that line only
            raw = raw.splitlines()[0] if raw else ""
        parts = [p.strip() for p in raw.split("|")]
        value = raw
        if len(parts) >= 2:                # "P123 | value"; a whole triple after the id keeps its last part
            m = re.fullmatch(r"\[?[Pp]?\s*(\d+)\]?", parts[0])
            pid = int(m.group(1)) if m else None
            value = parts[-1]
        else:
            m = re.match(r"^\[?[Pp](\d+)\]?\s*[:,\-]?\s*(.*)$", raw, re.S)
            if m:
                pid, value = int(m.group(1)), m.group(2)
    value = value.strip().strip("\"'").strip()
    if not value or norm(value).strip(" .") in _NONE_WORDS:
        return None, None, tagged
    return pid, value, tagged


# ---------------------------------------------------------------- matching
# Scoring of "which gap did the agent name" and "what did it write" must not confuse
# neighbouring relations (place of birth vs date of birth) or neighbouring entities
# (Henry II vs Henry III), so matching is exact up to formatting plus an explicit
# paraphrase table - no fuzzy string similarity.
REL_SYNONYMS = {
    "director": {"directed by", "film director", "directors"},
    "date of birth": {"birth date", "birthdate", "born", "born on", "birthday", "dob", "year of birth"},
    "date of death": {"death date", "died", "died on", "year of death"},
    "place of birth": {"birthplace", "birth place", "born in"},
    "place of death": {"death place", "deathplace", "died in"},
    "place of burial": {"burial place", "buried in", "buried at"},
    "spouse": {"wife", "husband", "married to", "partner"},
    "child": {"children", "son", "daughter"},
    "sibling": {"siblings", "brother", "sister"},
    "country of citizenship": {"nationality", "citizenship", "citizen of"},
    "publication date": {"release date", "date of release", "date of publication", "released", "published",
                         "release year"},
    "inception": {"founded", "founding date", "date founded", "established", "founding year",
                  "date of establishment", "year founded"},
    "founded by": {"founder", "founders"},
    "composer": {"composed by", "music by"},
    "performer": {"performed by", "singer", "artist"},
    "producer": {"produced by"},
    "publisher": {"published by"},
    "creator": {"created by"},
    "educated at": {"education", "alma mater", "studied at", "graduated from", "graduated", "school"},
    "employer": {"employed by", "works for", "worked for"},
    "award received": {"award", "awards", "prize"},
    "occupation": {"profession", "job"},
}
_PUNCT_RE = re.compile(r"[^\w\s]")


def _key(s: str) -> str:
    """Formatting-insensitive key: case, punctuation, spacing, trailing '(film)'."""
    return " ".join(_PUNCT_RE.sub(" ", norm(strip_paren(s or ""))).split())


def _contains_words(longer: list[str], shorter: list[str]) -> bool:
    n = len(shorter)
    return n > 0 and any(longer[i:i + n] == shorter for i in range(len(longer) - n + 1))


def name_match(kb: KnowledgeBase, said: str, *gold_names) -> bool:
    """Same entity: KB alias resolution, the same key, or one name contained word-for-word in the other."""
    if not said:
        return False
    golds = [g for g in gold_names if g]
    if any(g in kb.resolve(said) for g in golds):
        return True
    a = _key(said)
    keys = {_key(g) for g in golds}
    if a in keys:
        return True
    aw = a.split()
    return any(k and (_contains_words(aw, k.split()) or _contains_words(k.split(), aw)) for k in keys)


def subject_match(kb: KnowledgeBase, said: str, inst) -> bool:
    if not said:
        return False
    if inst.gap_subject in kb.resolve(said):
        return True
    a = _key(said)
    golds = {_key(inst.gap_subject), _key(inst.gap_title)}
    if a in golds:
        return True
    # "Emperor Claudius" names "Claudius": one name contained word-for-word in the other
    aw = a.split()
    return any(g and (_contains_words(aw, g.split()) or _contains_words(g.split(), aw)) for g in golds)


def relation_match(said: str, gold: str) -> bool:
    a, b = _key(said), _key(gold)
    if not a:
        return False
    if a == b or a in {_key(x) for x in REL_SYNONYMS.get(norm(gold), ())}:
        return True
    return f" {b} " in f" {a} "          # e.g. "director of the film" names the relation "director"


def value_match(kb: KnowledgeBase, said: str, gold: str) -> bool:
    if not said:
        return False
    if exact_match(said, gold) or contains_match(said, gold):
        return True
    return gold in kb.resolve(said)      # same entity under its other name (page title vs KB label)


# ---------------------------------------------------------------- retrievability covariate
def naive_rank(search: BM25Search, inst, blocked=frozenset(), k: int = 50):
    """Rank (1-based) of the first passage stating the deleted fact for the plain query
    "<subject> <relation>", or None if it is not in the top k (or blocked, R-).
    A property of the instance, not of the agent: it lets the analysis separate "this gap type is
    hard" from "this gap type's source passages are hard to find with BM25"."""
    cache_key = (inst.key, tuple(sorted(inst.source_docs)))
    if cache_key in _NAIVE:
        return _NAIVE[cache_key]
    src = set(inst.source_docs) - set(blocked)
    out = None
    if src:
        q = f"{strip_paren(inst.gap_title)} {inst.gap_relation}"
        for rank, d in enumerate(search.search(q, k=k, exclude=blocked), start=1):
            if d["id"] in src:
                out = rank
                break
    _NAIVE[cache_key] = out
    return out


_NAIVE: dict = {}


# ---------------------------------------------------------------- episode
class Episode:
    def __init__(self, llm, kb: KnowledgeBase, search: BM25Search, inst, condition: str,
                 max_tool_calls: int = 15, meta=None, topk: int = 5, free_writes: bool = False,
                 max_writes: int = 12, aux_source=(), bridge_names=()):
        self.llm, self.kb, self.search_engine = llm, kb, search
        self.inst, self.cond = inst, condition
        c = CONDITIONS[condition]
        self.kb_mode = c.get("kb") or ("full" if c["full_kb"] else "partial")
        if self.kb_mode == "none":
            self.view = None                 # no KB at all (s0, s1)
        elif self.kb_mode == "empty":
            self.view = EmptyView(kb)        # a KB the agent fills from nothing (s2)
        elif c["full_kb"]:
            self.view = kb.view()
        else:
            self.view = kb.view(inst.deleted, inst.removed_relations)
        self.topk = topk
        self.free_writes, self.max_writes, self.n_free_writes = free_writes, max_writes, 0
        self.notes: list[dict] = []
        # passages stating the chain fact that is NOT this instance's gap (the other hop), if known:
        # lets conditions without a KB report whether both facts were in front of the agent
        self.aux_source = set(aux_source)
        self.saw_aux = False
        self.blocked = set(inst.block_docs)
        self.source = set(inst.source_docs)
        self.tools = set(tools_for(condition))
        self.max_tool_calls = max_tool_calls
        self.meta = meta
        self.calls = Counter()
        self.writes: list[dict] = []
        self.saw_source = False          # a passage stating the deleted fact was shown WITH the value visible
        self.shown: set[int] = set()     # passages the agent has seen in search results (read is limited to these)
        self.queries: set[str] = set()
        self.reads: set[int] = set()
        self.repeats = 0                 # identical search or read issued again
        self.judge_calls = 0             # entailment checks for verified writes (not agent tool calls)
        self.n_prefill = 0               # tool calls written into the transcript before the first turn
        # fill as a procedure (4, 4u: kb_fill; 4p: find). Every search made for a named fact is a tool call.
        self.verify = bool(c.get("verify", True))
        self.oracle_value = bool(c.get("oracle_value"))   # 4uv, 4ugv: a fill named right gets the gold value
        self.fills: list[dict] = []      # one record per kb_fill / find call
        self.bindings: dict = {}         # 5s, 5sn: variable of kb_chain -> value bound from the KB or a passage
        self.chain_log: list[dict] = []  # 5s, 5sn: one record per slot that kb_chain resolved or refused
        self.grounded_seen: list[str] = []   # 5s, 5sn: kb_lookup results for entities of the question / bound values
        # 5c, 5cn: a name the question gives only in parentheses also counts as named in the question
        self.chain_paren = bool(c.get("chain_paren"))
        # 5cg: kb_chain takes any subject (no check); 5ck: kb_fill never answers from the KB (DESIGN 13.15)
        self.chain_free = bool(c.get("chain_free"))
        self.fill_nokb = bool(c.get("fill_nokb"))
        self.generic = bool(c.get("generic"))       # 5cx: nothing written for one dataset's relations
        self.fill_state: dict = {}       # (subject, relation) -> searches used and passages retrieved so far
        self.n_fill_search = 0           # searches made by kb_fill / find
        self.n_fill_llm = 0              # model calls of step 4 (reading the passages of one search)
        self.n_fill_passages = 0         # passages handed to step 4 (kb_fill) or to the agent (find)
        self.budget_left = max_tool_calls    # tool calls still free after the current one (set by run)
        self.extra_calls = 0             # tool calls the current call used beyond itself (set by kb_fill)
        self.n_turns = 0                 # model calls of the agent loop itself
        self.chars_in = 0                # prompt characters over the agent's turns, step 4 of kb_fill and the triple checks
        # a sentence appended to search / read results: once, to the first result that shows the bridge
        # (2xt, 2kt, 2rt), or to every result (2ka, 2ra: note_when "always")
        self.note = c.get("note")
        self.note_when = c.get("note_when", "moment") if self.note else None
        self.note_at = None              # index of the first tool call whose result carried the note
        self.note_n = 0                  # results that carried it
        self.bridge_key = re.sub(r"\s*\(.*?\)\s*$", "", norm(inst.gold_fill)).strip()
        # names under which the bridge counts as shown: its KB name, and any other name the run gives
        # (the train-only-KB runs add the Wikipedia page title, as their report matches it)
        keys = [self.bridge_key] + [re.sub(r"\s*\(.*?\)\s*$", "", norm(n)).strip() for n in bridge_names if n]
        self.bridge_keys = [k for i, k in enumerate(keys) if k and k not in keys[:i]]
        self.naive_rank = naive_rank(search, inst, self.blocked)
        self.fill_forms = [f for f in kb.forms(inst.gold_fill) if len(f) >= 3]
        other = inst.t2[2] if inst.fact_hop == 1 else inst.t1[2]      # value of the other chain fact
        self.aux_forms = [f for f in kb.forms(other) if len(f) >= 3]

    def _count(self, messages) -> None:
        """Size of one prompt (a cost that, unlike tool calls, also covers the model calls inside kb_fill)."""
        self.chars_in += sum(len(m["content"]) for m in messages)

    # -- tools
    def run_tool(self, name: str, args: dict) -> str:
        if name == "kb_lookup" and "kb_lookup" in self.tools:
            ent = first_arg(args, "entity", "name", "subject", "_")
            out = self.view.lookup(ent)
            if "kb_chain" in self.tools and (self._named_in_question(ent) or self._plain(ent) in
                                             {self._plain(v) for v in self.bindings.values()}):
                self.grounded_seen.append(out)    # names in it may start a slot (not those of a guessed entity)
            return out
        if name == "note_add" and "note_add" in self.tools:
            return self.note_add(args)
        if name == "note_view" and "note_view" in self.tools:
            ok = [n for n in self.notes if n["accepted"]]
            return "\n".join(f"- {n['text']} (P{n['passage_id']})" for n in ok) or "No notes yet."
        if name == "search" and "search" in self.tools:
            query = first_arg(args, "query", "q", "_")
            if norm(query) in self.queries:
                self.repeats += 1
                return ("You already ran this exact search; its results are above. "
                        "Try different words, or read a passage in full.")
            self.queries.add(norm(query))
            hits = self.search_engine.search(query, k=self.topk, exclude=self.blocked)
            if not hits:
                return "No passages found."
            return self._show_hits(hits)
        if name == "read" and "read" in self.tools:
            m = PID_RE.search(first_arg(args, "passage_id", "passage", "id", "_"))
            pid = int(m.group(1)) if m else None
            if pid is None or pid not in self.shown:
                return "Error: read takes the id of a passage from your search results, e.g. P123."
            if pid in self.reads:
                self.repeats += 1
                return f"You already read P{pid}; its full text is above."
            self.reads.add(pid)
            text = doc_string(self.search_engine.docs[pid])[:READ_CHARS]
            self._note_source(pid, text)
            return f"[P{pid}] {text}"
        if name == "kb_add" and ({"kb_add_verified", "kb_add_generated"} & self.tools):
            return self.kb_add(args)
        if name == "kb_fill" and "kb_fill" in self.tools:
            return self.kb_fill(args)
        if name == "kb_chain" and "kb_chain" in self.tools:
            return self.kb_chain(args)
        if name == "find" and "find" in self.tools:
            return self.find(args)
        return f'Error: tool "{name}" is not available.'

    def _note_source(self, pid: int, shown_text: str):
        if pid in self.source and not self.saw_source:
            t = norm(shown_text)
            self.saw_source = any(f in t for f in self.fill_forms)
        if pid in self.aux_source and not self.saw_aux:
            t = norm(shown_text)
            self.saw_aux = any(f in t for f in self.aux_forms)

    def _show_hits(self, hits) -> str:
        blocks = []
        for h in hits:
            text = doc_string(h)
            shown = text[:PASSAGE_CHARS]
            if len(text) > PASSAGE_CHARS:
                shown += f" ... [cut; read P{h['id']} for the rest]"
            self.shown.add(h["id"])
            self._note_source(h["id"], shown)
            blocks.append(f"[P{h['id']}] {shown}")
        return "\n\n".join(blocks)

    # -- prefilled first moves (conditions 0f, 0h, 2f, 0p, 0e, 0o, 2o)
    def _prefill_search_nobridge(self, query: str) -> str:
        """The top-k for the query among passages that do not mention the bridge anywhere (not even past
        the cut), so the agent searches but no passage gives it the bridge (condition 0e)."""
        self.queries.add(norm(query))
        hits = self.search_engine.search(query, k=self.topk + 40, exclude=self.blocked | self.source)
        forms = set(self.fill_forms) | ({self.bridge_key} if self.bridge_key else set())
        hits = [h for h in hits if not any(f in norm(doc_string(h)) for f in forms)][:self.topk]
        return self._show_hits(hits) if hits else "No passages found."

    def _prefill_search(self, query: str) -> str:
        """The real top-k for the query; if none of them is a passage judged to state the first-hop
        fact, the first such passage takes the last slot, so the bridge comes from a passage."""
        self.queries.add(norm(query))
        hits = list(self.search_engine.search(query, k=self.topk, exclude=self.blocked))
        src = [pid for pid in self.inst.source_docs if pid not in self.blocked]
        if src and not any(h["id"] in self.source for h in hits):
            doc = dict(self.search_engine.docs[src[0]])
            doc["id"] = src[0]
            hits = hits[:max(self.topk - 1, 0)] + [doc]
        return self._show_hits(hits) if hits else "No passages found."

    def _prefill(self, messages: list) -> int:
        """Write the condition's first tool calls and their observations into the transcript, as if
        the agent had made them, in the order the condition gives: a KB lookup of the first-hop subject
        (0h, 2f, 0p, 0e, 0o, 2o), a search for the first-hop fact that shows the bridge (0f, 0h, 2f, 0o,
        2o) or one that does not (0e). If the bridge is cut off in the search results, the passage that
        states it is read in full. Returns the number of tool calls (they count against the budget)."""
        inst = self.inst
        subject = strip_paren(inst.gap_title or inst.gap_subject)
        out = 0
        for step in CONDITIONS[self.cond].get("prefill") or ():
            if step == "lookup":
                args = {"entity": inst.gap_subject}
                self._write_prefilled(messages, f"I will look up {subject} in the KB.", "kb_lookup", args,
                                      self.run_tool("kb_lookup", args))
                out += 1
            elif step == "search":
                args = {"query": f"{subject} {inst.gap_relation}"}
                obs = self._prefill_search(args["query"])
                self._write_prefilled(messages, f"I will search the passages for the {inst.gap_relation} of "
                                      f"{subject}.", "search", args, obs)
                out += 1
                shown_src = [pid for pid in inst.source_docs if pid in self.shown]
                if shown_src and not any(f in norm(obs) for f in self.fill_forms):
                    # the bridge is in a shown passage but past the cut: read that passage in full
                    args = {"passage_id": f"P{shown_src[0]}"}
                    self._write_prefilled(messages, "I will read this passage in full.", "read", args,
                                          self.run_tool("read", args))
                    out += 1
            elif step == "search_nobridge":
                args = {"query": f"{subject} {inst.gap_relation}"}
                self._write_prefilled(messages, f"I will search the passages for the {inst.gap_relation} of "
                                      f"{subject}.", "search", args, self._prefill_search_nobridge(args["query"]))
                out += 1
            else:
                raise ValueError(f"unknown prefilled step {step!r}")
        self.n_prefill = out
        return out

    def _with_note(self, name: str, obs: str, index: int) -> str:
        """The condition's sentence, appended to a search or read result. 2xt / 2kt / 2rt: once, to the
        first result that shows the bridge (the name itself, as the reports match it). 2ka / 2ra: to every
        result, whatever it shows. index: position of this tool call among all tool calls of the episode."""
        if not self.note or name not in ("search", "read"):
            return obs
        if self.note_when != "always":
            if self.note_at is not None:
                return obs
            text = norm(obs)
            if not any(k in text for k in self.bridge_keys):
                return obs
        if self.note_at is None:
            self.note_at = index
        self.note_n += 1
        return obs + "\n\nNote: " + NOTES[self.note]

    def _write_prefilled(self, messages, thought, name, args, obs):
        action = json.dumps({"tool": name, "args": args}, ensure_ascii=False)
        messages.append({"role": "assistant", "content": f"{thought}\n<action>{action}</action>"})
        messages.append({"role": "user", "content": "Observation:\n" + obs})
        self.calls[name] += 1

    def note_add(self, args: dict) -> str:
        text = first_arg(args, "text", "note", "fact", "_").strip()
        m = PID_RE.search(str(args.get("passage_id") or args.get("passage") or args.get("doc_id") or ""))
        pid = int(m.group(1)) if m else None
        rec = dict(text=text, passage_id=pid, accepted=False)
        self.notes.append(rec)
        if not text:
            rec["message"] = "malformed"
            return "Rejected: the note text is empty."
        if pid is None or pid >= len(self.search_engine.docs) or pid in self.blocked or pid not in self.shown:
            rec["message"] = "no_passage"
            return "Rejected: cite a valid passage id (e.g. P123) from your search results."
        self.judge_calls += 1
        stated = supports(self.llm, doc_string(self.search_engine.docs[pid])[:READ_CHARS], text,
                          meta={"inst": self.inst})
        rec["stated"] = stated
        if not stated:
            rec["message"] = "not_stated"
            return f"Rejected: passage P{pid} does not state this."
        rec.update(accepted=True, message="ok")
        return f"Noted: {text} (source P{pid})"

    def kb_add(self, args: dict) -> str:
        s = first_arg(args, "subject")
        r = first_arg(args, "relation")
        o = first_arg(args, "object", "value")
        rec = dict(subject=s, relation=r, object=o, passage_id=None, accepted=False)
        if not (s and r and o):
            rec["message"] = "malformed"
            self.writes.append(rec)
            return "Rejected: subject, relation and object are all required."
        if "kb_add_verified" in self.tools:
            m = PID_RE.search(str(args.get("passage_id") or args.get("passage") or args.get("doc_id") or ""))
            pid = int(m.group(1)) if m else None
            rec["passage_id"] = pid
            if pid is None or pid >= len(self.search_engine.docs) or pid in self.blocked or pid not in self.shown:
                rec["message"] = "no_passage"
                self.writes.append(rec)
                return "Rejected: cite a valid passage id (e.g. P123) from your search results."
            # the passage may use the page title while the agent copied the KB label (or the
            # other way round), so both sides are matched under every known name of the entity
            text = norm(doc_string(self.search_engine.docs[pid]))
            ok_s = any(f in text for f in self.kb.forms(s))
            ok_o = any(f in text for f in self.kb.forms(o))
            if not (ok_s and ok_o):
                rec["message"] = "not_in_passage"
                self.writes.append(rec)
                return f"Rejected: passage P{pid} does not mention both the subject and the object."
            # both names appearing is not enough ("king of Dahomey" is not a place of death):
            # the passage has to state the triple
            self.judge_calls += 1
            self._count(judge_messages(doc_string(self.search_engine.docs[pid])[:READ_CHARS], s, r, o))
            stated = entails(self.llm, doc_string(self.search_engine.docs[pid])[:READ_CHARS], s, r, o,
                             meta={"inst": self.inst})
            rec["stated"] = stated
            if not stated:
                rec["message"] = "not_stated"
                self.writes.append(rec)
                return f"Rejected: passage P{pid} mentions both names but does not state that {s} | {r} | {o}."
        t = self.view.add(s, r, o)
        rec.update(accepted=True, message="ok")
        self.writes.append(rec)
        src = f" (source P{rec['passage_id']})" if rec["passage_id"] is not None else ""
        return f"Added: {fmt(t)}{src}"

    # -- fill as a procedure (conditions 4, 4u: kb_fill; 4p: find)
    @staticmethod
    def _fact_args(args: dict):
        s = str(args.get("subject") or args.get("entity") or args.get("name") or "").strip()
        r = str(args.get("relation") or args.get("property") or args.get("predicate") or "").strip()
        return s, r

    def _schema_relation(self, r: str) -> str:
        """The KB's own name for the relation when the agent used another one for it (the same key, or a
        paraphrase the synonym table knows), so that a filled fact sits with the KB's facts."""
        a = _key(r)
        schema = self.view.schema()
        for g in schema:
            if _key(g) == a:
                return g
        if self.generic:                       # 5cx: the name only, no paraphrase table
            return r
        for g in schema:
            if a in {_key(x) for x in REL_SYNONYMS.get(norm(g), ())}:
                return g
        return r

    def _kb_has(self, s: str, r: str) -> list[tuple]:
        names = self.kb.resolve(s) or [n for n in self.view.added if norm(n) == norm(s)]
        return [t for n in names for t in self.view.visible(n) if _key(t[1]) == _key(r)]

    @staticmethod
    def _fill_queries(s: str, r: str, generic: bool = False) -> list[str]:
        """The searches for one named fact, in order: the plain "subject relation" (the query of
        naive_rank), the fact as a question, the subject alone. Built from the name of the gap only."""
        out: list[str] = []
        for q in ((f"{s} {r}", s) if generic else (f"{s} {r}", probe_question(s, r), s)):   # 5cx: no question sentence
            if q and norm(q) not in {norm(x) for x in out}:
                out.append(q)
        return out[:FILL_TRIES]

    def _fill_search(self, st: dict, queries: list[str]):
        """The next search for this fact: (query, hits). Passages already retrieved for it are left out."""
        q = queries[st["tries"]]
        st["tries"] += 1
        self.n_fill_search += 1
        hits = list(self.search_engine.search(q, k=self.topk, exclude=self.blocked | st["seen"]))
        st["seen"] |= {h["id"] for h in hits}
        return q, hits

    def _fill_start(self, args: dict, tool: str):
        """Shared first steps of kb_fill and find: (record, reply or None, subject, relation, state, queries)."""
        s, said = self._fact_args(args)
        rec = dict(tool=tool, subject=s, relation=said, relation_said=said, tries=[], result=None,
                   object=None, passage_id=None)
        self.fills.append(rec)
        if not (s and said):
            rec["result"] = "malformed"
            return rec, (f"Error: {tool} takes the subject and the relation of the missing fact: "
                         '{"subject": "...", "relation": "..."}.'), s, said, None, None
        r = rec["relation"] = self._schema_relation(said)
        have = None if self.fill_nokb else self._kb_has(s, r)     # 5ck: no KB step
        if have:                               # step 2: the KB has it after all, nothing is searched
            rec.update(result="exists", object=have[0][2])
            return rec, "Already in the KB:\n" + "\n".join(fmt(t) for t in have), s, r, None, None
        st = self.fill_state.setdefault((norm(s), _key(r)), {"tries": 0, "seen": set()})
        return rec, None, s, r, st, self._fill_queries(s, r, self.generic)

    def kb_fill(self, args: dict) -> str:
        """Find one named fact in the passages and add it to the KB (see kbgap/prompts.py, conditions 4 / 4u).
        The agent sees a KB line or "Not found", never a passage."""
        rec, reply, s, r, st, queries = self._fill_start(args, "kb_fill")
        if reply is not None:
            return reply
        if self.oracle_value:
            given = self._oracle_value(s, r)
            if given is not None:
                return self._oracle_add(rec, s, r, *given)
        if st["tries"] >= len(queries):
            rec["result"] = "repeat"
            self.repeats += 1
            return (f"Not found: {s} | {r} | ? was searched for before and no passage states it. "
                    "Try another name for the subject or for the relation, or answer.")
        allowed = 1 + max(self.budget_left, 0)     # the call itself is one tool call; each further search one more
        n = 0
        while st["tries"] < len(queries) and n < allowed:
            q, hits = self._fill_search(st, queries)                       # step 3
            n += 1
            self.extra_calls = n - 1
            t = dict(query=q, pids=[h["id"] for h in hits], verdict="no_passages")
            rec["tries"].append(t)
            if not hits:
                continue
            passages = []
            for h in hits:
                text = doc_string(h)[:READ_CHARS]
                self.shown.add(h["id"])
                self._note_source(h["id"], text)
                passages.append((h["id"], text))
            self.n_fill_passages += len(passages)
            self.n_fill_llm += 1
            msgs = fill_messages(s, r, passages, self.generic)
            self._count(msgs)
            try:                                                           # step 4
                out = self.llm.chat(msgs, meta=dict(self.meta or {}, condition="fill", fact=(s, r)))
            except ContextOverflow:
                t["verdict"] = "context"
                continue
            pid, value, tagged = parse_found(out)
            t.update(reply=(out or "")[-400:], tagged=tagged)
            if value is None:
                t["verdict"] = "none"
                continue
            if pid not in t["pids"]:
                # no id, or not one of these passages: the first of them that has the value
                forms = [f for f in self.kb.forms(value) if len(f) >= 2]
                pid = next((p for p, text in passages if any(f in norm(text) for f in forms)), None)
                t["pid_recovered"] = pid is not None
            w = dict(subject=s, relation=r, object=value, passage_id=pid, accepted=False, via="kb_fill")
            self.writes.append(w)
            t.update(value=value, passage_id=pid)
            if pid is None:
                w["message"] = t["verdict"] = "no_passage"
                continue
            if self.verify:                                                # step 5: as verified kb_add
                text = norm(doc_string(self.search_engine.docs[pid]))
                if not (any(f in text for f in self.kb.forms(s)) and any(f in text for f in self.kb.forms(value))):
                    w["message"] = t["verdict"] = "not_in_passage"
                    continue
                self.judge_calls += 1
                self._count(judge_messages(doc_string(self.search_engine.docs[pid])[:READ_CHARS], s, r, value))
                w["stated"] = entails(self.llm, doc_string(self.search_engine.docs[pid])[:READ_CHARS], s, r, value,
                                      meta={"inst": self.inst})
                if not w["stated"]:
                    w["message"] = t["verdict"] = "not_stated"
                    continue
            triple = self.view.add(s, r, value)
            w.update(accepted=True, message="ok")
            t["verdict"] = "added"
            rec.update(result="added", object=value, passage_id=pid)
            return f"Added: {fmt(triple)} (source P{pid})"                 # step 6
        rec["result"] = "not_found" if st["tries"] >= len(queries) else "budget"
        return f"Not found: the passages searched do not state {s} | {r} | ?."

    # -- 5s, 5sn: the question as a chain of KB slots with variables (DESIGN 13.11); 5c, 5cn (DESIGN 13.13)
    @staticmethod
    def _plain(x, keep_paren: bool = False) -> str:
        """Lower case, letters and digits only: for "is this name in the question". Text in parentheses is
        dropped, or kept as words with keep_paren (5c, 5cn)."""
        x = str(x or "") if keep_paren else re.sub(r"\(.*?\)", " ", str(x or ""))
        x = x.lower()
        return " ".join(re.sub(r"[^0-9a-z\u00c0-\uffff]+", " ", x).split())

    def _named_in_question(self, name: str) -> bool:
        """The subject a chain starts from: written as in the question, or a KB name of it that is. 5c, 5cn also
        read the words in the question's parentheses ("Carlene Carter" in "One Love (Carlene Carter Song)")."""
        q = f" {self._plain(self.inst.question)} "
        names = [name] + list(self.kb.resolve(name) or [])
        if any(self._plain(n) and f" {self._plain(n)} " in q for n in names):
            return True
        if not self.chain_paren:
            return False
        qk = f" {self._plain(self.inst.question, keep_paren=True)} "
        return any(self._plain(n, keep_paren=True) and f" {self._plain(n, keep_paren=True)} " in qk for n in names)

    @staticmethod
    def _slots(args) -> list | None:
        """[(subject, relation, variable)] from {"slots": [[s, r, ?v], ...]} (or dicts with those keys)."""
        raw = args.get("slots") if isinstance(args, dict) else args
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                try:
                    raw = ast.literal_eval(raw)
                except (ValueError, SyntaxError):
                    return None
        if not isinstance(raw, (list, tuple)) or not raw:
            return None
        out = []
        for x in raw:
            if isinstance(x, dict):
                x = (x.get("subject"), x.get("relation"), x.get("object") or x.get("variable"))
            if not isinstance(x, (list, tuple)) or len(x) != 3 or not all(isinstance(v, str) and v.strip() for v in x):
                return None
            out.append(tuple(v.strip() for v in x))
        return out

    def kb_chain(self, args: dict) -> str:
        """Resolve the slots in order. A subject is a variable bound before (in this call or an earlier one), a
        value bound before, an entity named in the question, or a name in the KB entry of one of those (kb_lookup);
        anything else is refused, which is the point: a guessed entity cannot stand where the missing value goes
        (looking the guess up first does not make it count). Each slot goes through kb_fill (KB first, then
        the passages), so its searches count as tool calls exactly as in 4un; the variable is bound to the value
        kb_fill read. Slots after an unbound variable that need it are not run.
        5c, 5cn have no kb_lookup, so no name comes from a KB entry: a subject is a bound variable or value, or a
        name in the question (words in its parentheses included)."""
        slots = self._slots(args)
        if not slots:
            return ('Error: kb_chain takes {"slots": [["<entity in the question>", "<relation>", "?a"], '
                    '["?a", "<relation>", "?b"]]}: each slot a subject, a relation and a variable.')
        budget0 = self.budget_left            # tool calls still free after this one
        used = 0                              # searches the slots made (the call itself pays for the first)
        lines = []
        bound_values = {self._plain(v) for v in self.bindings.values()}
        seen = f" {self._plain(' '.join(self.grounded_seen))} " if "kb_lookup" in self.tools else "  "
        for i, (subj, rel, var) in enumerate(slots, start=1):
            log = dict(slot=i, subject=subj, relation=rel, variable=var, value=None, status=None)
            self.chain_log.append(log)
            if not var.startswith("?"):
                log["status"] = "refused_object"
                lines.append(f"Slot {i} refused: the third element must be a variable like ?a, not a value.")
                break
            if subj.startswith("?"):
                if subj not in self.bindings:
                    log["status"] = "unbound_subject"
                    lines.append(f"Slot {i} not run: {subj} is not bound.")
                    break
                name = self.bindings[subj]
            elif (self._plain(subj) in bound_values or self._named_in_question(subj)
                  or (self._plain(subj) and f" {self._plain(subj)} " in seen)):
                name = subj
            elif self.chain_free:              # 5cg: the subject 5c would refuse is taken as written
                name = subj
                log["free_subject"] = True
            else:
                log["status"] = "refused_subject"
                if "kb_lookup" in self.tools:
                    lines.append(f'Slot {i} refused: "{subj}" is not named in the question, not a bound value and not '
                                 "in the KB entries of the question's entities. Start from an entity in the question and "
                                 "use a variable for every other entity.")
                else:
                    lines.append(f'Slot {i} refused: "{subj}" is not named in the question and not a bound value. '
                                 "Start from an entity in the question and use a variable for every other entity.")
                break
            log["subject_name"] = name
            if used >= 1 + max(budget0, 0):
                log["status"] = "budget"
                lines.append(f"Slot {i} not run: the tool budget is used up.")
                break
            self.budget_left = budget0 - used
            self.extra_calls = 0
            reply = self.kb_fill({"subject": name, "relation": rel})
            rec = self.fills[-1]
            rec["via_chain"] = True
            used += len(rec.get("tries") or [])
            if rec.get("result") in ("added", "exists") and rec.get("object"):
                value = rec["object"]
                self.bindings[var] = value
                bound_values.add(self._plain(value))
                log.update(value=value, status=rec["result"])
                src = "from the KB" if rec["result"] == "exists" else f"added from P{rec.get('passage_id')}"
                lines.append(f"{var} = {value}   ({name} | {rec.get('relation') or rel} | {value}, {src})")
            else:
                log["status"] = rec.get("result") or "not_found"
                lines.append(f"{var}: not found ({name} | {rel} | ?). " + reply.split("\n")[0])
                break
        self.budget_left = budget0 - used
        self.extra_calls = max(used - 1, 0)
        return "\n".join(lines)

    def _oracle_value(self, s: str, r: str):
        """4uv / 4ugv: (gold value, source passage) when (s, r) names a chain fact the agent's KB lacks."""
        inst = self.inst
        names = {1: (inst.t1[0], inst.title0), 2: (inst.t2[0], inst.title1)}
        for h, (_s, rel, o) in missing_chain_facts(inst):
            if name_match(self.kb, s, *names[h]) and relation_match(r, rel):
                src = self.source if h == inst.fact_hop else self.aux_source
                return o, (min(src) if src else None)
        return None

    def _oracle_add(self, rec: dict, s: str, r: str, value: str, pid):
        """The fill as if search and reading had found the fact: no search, the gold value added."""
        self.extra_calls = 0
        triple = self.view.add(s, r, value)
        self.writes.append(dict(subject=s, relation=r, object=value, passage_id=pid, accepted=True,
                                via="oracle", message="ok"))
        rec.update(result="added", object=value, passage_id=pid, oracle=True)
        return f"Added: {fmt(triple)}" + (f" (source P{pid})" if pid is not None else "")

    def find(self, args: dict) -> str:
        """Condition 4p: the searches of kb_fill, one per call, the passages handed back as they are."""
        rec, reply, s, r, st, queries = self._fill_start(args, "find")
        if reply is not None:
            return reply
        if st["tries"] >= len(queries):
            rec["result"] = "repeat"
            self.repeats += 1
            return ("No further passages for this fact. Read a passage in full, try another name for the "
                    "subject, or answer.")
        q, hits = self._fill_search(st, queries)
        rec["tries"].append(dict(query=q, pids=[h["id"] for h in hits], verdict="shown" if hits else "no_passages"))
        rec["result"] = "shown" if hits else "no_passages"
        self.n_fill_passages += len(hits)
        return self._show_hits(hits) if hits else "No passages found."

    # -- loop
    def run(self, save_messages: bool = False) -> dict:
        inst = self.inst
        messages = [
            {"role": "system", "content": system_prompt(self.cond, self.view.schema() if self.view else [], inst)},
            {"role": "user", "content": f"Question: {inst.question}"},
        ]
        missing_stmts: list[str] = []
        gap_events: list[tuple] = []      # (statements in this turn, tool called in this turn)
        fmt_errors, consecutive_fmt, lenient = 0, 0, 0
        prediction, finish = "unknown", "budget"
        n_tool = self._prefill(messages)          # 0 unless the condition fixes the first moves (0f, 0h, 2f, 0p, ...)
        n_act = n_tool                            # tool calls in the transcript so far (free writes included)
        need_plan, plan_seen = bool(CONDITIONS[self.cond].get("plan")), False        # 2d (DESIGN 13.15)
        self.plan_nudged = False
        while True:
            try:
                out = self.llm.chat(messages, meta=self.meta)
            except ContextOverflow:
                finish = "context"
                break
            self.n_turns += 1
            self._count(messages)
            messages.append({"role": "assistant", "content": out})
            kind, payload, miss, was_lenient = parse_turn(out)
            missing_stmts += miss
            lenient += int(was_lenient)
            if need_plan and not plan_seen:           # 2d: no tool call and no answer before the plan (told once)
                if _PLAN.search(THINK_RE.sub("", out or "")):
                    plan_seen = True
                elif kind != "none" and not self.plan_nudged and n_act == 0:
                    self.plan_nudged = True
                    messages.append({"role": "user", "content": PLAN_NUDGE})
                    continue
            if kind == "answer":
                prediction, finish = payload, "answer"
                break
            if kind == "none":
                fmt_errors += 1
                consecutive_fmt += 1
                if consecutive_fmt > MAX_FORMAT_ERRORS:
                    finish = "format"
                    break
                messages.append({"role": "user", "content":
                                 "Format error: end your message with exactly one "
                                 "<action>{...}</action> or <answer>...</answer>."})
                continue
            consecutive_fmt = 0
            name, args = parse_action(payload)
            name = (name or "").strip()
            if name in ("kb_fill", "find") and not miss:
                # the call names the missing fact itself: scored like a <missing> statement
                s_, r_ = self._fact_args(args)
                if s_ and r_:
                    miss = [f"{s_} | {r_} | ?"]
                    missing_stmts += miss
            # with free_writes, recording (kb_add / note_add) does not use up the search budget,
            # so conditions that write are not cut short compared with search-only ones
            free = self.free_writes and name in ("kb_add", "note_add") and self.n_free_writes < self.max_writes
            if not free and n_tool >= self.max_tool_calls:
                messages.append({"role": "user", "content":
                                 "Tool budget exhausted. Reply with <answer>...</answer> only."})
                try:
                    final = self.llm.chat(messages, meta=self.meta)
                except ContextOverflow:
                    finish = "context"
                    break
                self.n_turns += 1
                self._count(messages)
                messages.append({"role": "assistant", "content": final})
                k2, p2, m2, l2 = parse_turn(final)
                missing_stmts += m2
                lenient += int(l2)
                prediction = p2 if k2 == "answer" else "unknown"
                finish = "budget"
                break
            gap_events.append((miss, name))
            if free:
                self.n_free_writes += 1
            else:
                n_tool += 1
            self.calls[name or "invalid"] += 1
            self.budget_left = self.max_tool_calls - n_tool
            obs = self.run_tool(name, args) if name else "Error: could not parse the action JSON."
            n_tool += self.extra_calls            # searches inside kb_fill beyond its first (0 for every other tool)
            self.extra_calls = 0
            obs = self._with_note(name, obs, n_act)
            n_act += 1
            messages.append({"role": "user", "content": "Observation:\n" + obs})
        self.plan_items, self.followups = plan_items(messages), followups(messages)
        return self.record(prediction, finish, n_tool, fmt_errors, missing_stmts,
                           messages if save_messages else None, gap_events, lenient)

    # -- scoring
    def gap_statement(self, gap_events):
        """The <missing> statement the agent acted on: the one stated with (or last before) its first
        search - or its first kb_add in condition G. Statements made before looking at the KB are
        guesses from the question and are superseded by later ones."""
        c = CONDITIONS[self.cond]
        trigger = ("kb_add" if c["add"] == "generated"
                   else {"kb": "kb_fill", "passages": "find", "chain": "kb_chain"}.get(c.get("fill"), "search"))
        last = None
        for stmts, tool in gap_events:
            if stmts:
                last = stmts[-1]
            if tool == trigger:
                return last
        return last

    def matches_gap(self, stmt) -> bool:
        s_, r_ = parse_missing(stmt) if stmt else (None, None)
        return bool(s_ and subject_match(self.kb, s_, self.inst) and r_ and relation_match(r_, self.inst.gap_relation))

    def record(self, pred, finish, n_tool, fmt_errors, missing_stmts, messages, gap_events=(), lenient=0):
        inst = self.inst
        acted_on = self.gap_statement(gap_events) or (missing_stmts[-1] if missing_stmts else None)
        detect = self.matches_gap(acted_on)
        x, r1, d = inst.t1
        _, r2, y = inst.t2
        chain = (((x, inst.title0), r1, d), ((d, inst.title1), r2, y))
        for w in self.writes:
            w["on_gap"] = bool(subject_match(self.kb, w["subject"], inst)
                               and relation_match(w["relation"], inst.gap_relation))
            w["correct"] = bool(w["on_gap"] and value_match(self.kb, w["object"], inst.gold_fill))
            # one of the two facts of the gold chain (e.g. re-writing the hop that is still in the KB,
            # which the "add it before you use it" rule asks for). A write that is neither is a fact
            # in the wrong slot - e.g. a neighbour's date of death.
            w["on_chain"] = bool(w["correct"]) or any(
                name_match(self.kb, w["subject"], *names) and relation_match(w["relation"], r)
                and value_match(self.kb, w["object"], o)
                for names, r, o in chain)
        acc = [w for w in self.writes if w["accepted"]]
        for f in self.fills:          # which chain fact a kb_fill / find call was about, and how it went
            hop = next((k for k, (names, r, o) in enumerate(chain, start=1)
                        if name_match(self.kb, f["subject"], *names) and relation_match(f["relation"], r)), None)
            f["hop"] = hop
            src = (self.source if hop == inst.fact_hop else self.aux_source) if hop else set()
            pids = {p for t in f["tries"] for p in t["pids"]}
            # a passage judged (at selection) to state that fact was among those retrieved for it
            f["src_retrieved"] = bool(pids & src) if hop and src else None
            f["correct"] = (bool(value_match(self.kb, f["object"], chain[hop - 1][2]))
                            if hop and f["object"] is not None else None)

        def wrote(names, r, o):       # one of the chain facts is in the agent's KB
            return any(name_match(self.kb, w["subject"], *names) and relation_match(w["relation"], r)
                       and value_match(self.kb, w["object"], o) for w in acc)

        def noted(value):             # the value appears in an accepted free-text note
            forms = self.kb.forms(value)
            return any(any(f in norm(n["text"]) for f in forms) for n in self.notes if n["accepted"])
        store = {
            "kb_mode": self.kb_mode,
            "store": ("notes" if "note_add" in self.tools
                      else "kb" if any(t.startswith("kb_add") or t in ("kb_fill", "kb_chain") for t in self.tools)
                      else "none"),
            "wrote_hop1": wrote(*chain[0]), "wrote_hop2": wrote(*chain[1]),
            "noted_bridge": noted(d), "noted_answer": noted(y),
            "notes": self.notes, "n_notes_accepted": sum(n["accepted"] for n in self.notes),
            "saw_other_source": self.saw_aux, "free_writes": self.n_free_writes,
        }
        return {
            **store,
            "key": inst.key, "qid": inst.qid, "variant": inst.variant, "rmode": inst.rmode,
            "condition": self.cond, "qtype": inst.qtype,
            "question": inst.question, "gold": inst.answer, "prediction": pred,
            "em": exact_match(pred, inst.answer), "f1": f1_score(pred, inst.answer),
            "contains": contains_match(pred, inst.answer), "unknown": is_unknown(pred),
            # same entity under its other name (page title vs KB label) also counts as correct
            "alias": float(bool(pred) and inst.answer in self.kb.resolve(pred)),
            "finish": finish, "n_tool_calls": n_tool, "calls": dict(self.calls), "prefill_calls": self.n_prefill,
            "note": self.note, "note_when": self.note_when, "note_at": self.note_at, "note_n": self.note_n,
            "format_errors": fmt_errors,
            "gap": [inst.gap_subject, inst.gap_relation], "gold_fill": inst.gold_fill,
            "fact_hop": inst.fact_hop, "subj_freq": inst.subj_freq, "fill_freq": inst.fill_freq,
            "missing_statements": missing_stmts, "gap_stated": bool(missing_stmts),
            "gap_statement": acted_on, "gap_detected": detect,
            "gap_detected_any": any(self.matches_gap(x) for x in missing_stmts),
            "lenient_parses": lenient, "prompt_version": PROMPT_VERSION,
            "repeats": self.repeats, "naive_rank": self.naive_rank, "judge_calls": self.judge_calls,
            "writes": self.writes,
            "n_writes_accepted": len(acc),
            "write_correct": any(w["correct"] for w in acc),
            "write_wrong": any(w["on_gap"] and not w["correct"] for w in acc),
            "saw_source": self.saw_source,
            "n_turns": self.n_turns or None, "fills": self.fills, "fill_searches": self.n_fill_search,
            "fill_llm_calls": self.n_fill_llm, "fill_passages": self.n_fill_passages,
            "chain": self.chain_log, "bindings": self.bindings,
            "plan_items": getattr(self, "plan_items", None), "followups": getattr(self, "followups", None),
            "plan_nudged": getattr(self, "plan_nudged", None),
            "chars_in": self.chars_in or None,
            "messages": messages,
        }


class TwoPhaseEpisode(Episode):
    """Stage 1 augments the KB (no answering); stage 2 answers in a fresh conversation that has
    the KB only. The answer can therefore come only from what the KB holds after stage 1."""

    def __init__(self, *args, answer_budget: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.answer_budget = answer_budget
        self.spec = CONDITIONS[self.cond]
        self.answer_calls = Counter()

    # ---------------------------------------------------------------- stage 1
    def augment(self, save: bool) -> dict:
        inst = self.inst
        msgs = [{"role": "system", "content": augment_prompt(self.cond, self.view.schema(), inst)},
                {"role": "user", "content": f"Question: {inst.question}"}]
        missing, gap_events = [], []
        fmt_errors = consecutive = lenient = n_tool = 0
        end = "budget"
        while True:
            try:
                out = self.llm.chat(msgs, meta=self.meta)
            except ContextOverflow:
                end = "context"
                break
            msgs.append({"role": "assistant", "content": out})
            kind, payload, miss, was_lenient = parse_turn(out)
            missing += miss
            lenient += int(was_lenient)
            if kind == "answer":          # not allowed here: ends the stage, the answer is discarded
                end = "answered"
                break
            if kind == "none":
                fmt_errors += 1
                consecutive += 1
                if consecutive > MAX_FORMAT_ERRORS:
                    end = "format"
                    break
                msgs.append({"role": "user", "content":
                             "Format error: end your message with exactly one <action>{...}</action>."})
                continue
            consecutive = 0
            name, args = parse_action(payload)
            name = (name or "").strip()
            gap_events.append((miss, name))
            if name == "finish":
                self.calls["finish"] += 1
                end = "finish"
                break
            if n_tool >= self.max_tool_calls:
                end = "budget"
                break
            n_tool += 1
            self.calls[name or "invalid"] += 1
            obs = self.run_tool(name, args) if name else "Error: could not parse the action JSON."
            msgs.append({"role": "user", "content": "Observation:\n" + obs})
        return dict(end=end, n_tool=n_tool, fmt_errors=fmt_errors, lenient=lenient, missing=missing,
                    gap_events=gap_events, messages=msgs if save else None)

    # ---------------------------------------------------------------- stage 2
    def answer(self, save: bool) -> dict:
        inst = self.inst
        msgs = [{"role": "system", "content": answer_prompt(self.view.schema())},
                {"role": "user", "content": f"Question: {inst.question}"}]
        meta = dict(self.meta or {}, phase="answer")
        fmt_errors = consecutive = lenient = n = 0
        pred, end = "unknown", "budget"
        while True:
            try:
                out = self.llm.chat(msgs, meta=meta)
            except ContextOverflow:
                end = "context"
                break
            msgs.append({"role": "assistant", "content": out})
            kind, payload, _, was_lenient = parse_turn(out)
            lenient += int(was_lenient)
            if kind == "answer":
                pred, end = payload, "answer"
                break
            if kind == "none":
                fmt_errors += 1
                consecutive += 1
                if consecutive > MAX_FORMAT_ERRORS:
                    end = "format"
                    break
                msgs.append({"role": "user", "content":
                             "Format error: end your message with exactly one "
                             "<action>{...}</action> or <answer>...</answer>."})
                continue
            consecutive = 0
            if n >= self.answer_budget:
                msgs.append({"role": "user", "content": "Tool budget exhausted. Reply with <answer>...</answer> only."})
                try:
                    final = self.llm.chat(msgs, meta=meta)
                except ContextOverflow:
                    end = "context"
                    break
                msgs.append({"role": "assistant", "content": final})
                k2, p2, _, _ = parse_turn(final)
                pred, end = (p2 if k2 == "answer" else "unknown"), "budget"
                break
            name, args = parse_action(payload)
            name = (name or "").strip()
            n += 1
            self.answer_calls[name or "invalid"] += 1
            if name == "kb_lookup":
                obs = self.view.lookup(first_arg(args, "entity", "name", "subject", "_"), tag_added=False)
            else:
                obs = f'Error: tool "{name}" is not available here. Use kb_lookup.'
            msgs.append({"role": "user", "content": "Observation:\n" + obs})
        return dict(pred=pred, end=end, n=n, fmt_errors=fmt_errors, lenient=lenient,
                    messages=msgs if save else None)

    # ---------------------------------------------------------------- both
    def run(self, save_messages: bool = False) -> dict:
        inst = self.inst
        a = None
        if self.spec["augment"] == "agent":
            a = self.augment(save_messages)
        elif self.spec["augment"] == "oracle":
            t = self.view.add(inst.gap_subject, inst.gap_relation, inst.gold_fill)
            self.writes.append(dict(subject=t[0], relation=t[1], object=t[2], passage_id=None,
                                    accepted=True, message="oracle"))
        b = self.answer(save_messages)
        rec = self.record(b["pred"], b["end"], (a["n_tool"] if a else 0) + b["n"],
                          (a["fmt_errors"] if a else 0) + b["fmt_errors"],
                          a["missing"] if a else [], None, a["gap_events"] if a else (),
                          (a["lenient"] if a else 0) + b["lenient"])
        # a write with the right subject and value under a relation name the synonym table does not
        # know (gap type C: the relation is not in the schema) - ask whether it is the same relation
        n_rel_judged = 0
        for w in self.writes:
            if not w.get("accepted") or w.get("correct"):
                continue
            if subject_match(self.kb, w["subject"], inst) and value_match(self.kb, w["object"], inst.gold_fill):
                n_rel_judged += 1
                if same_relation(self.llm, inst.gap_subject, inst.gap_relation, w["relation"], inst.gold_fill,
                                 meta={"inst": inst}):
                    w.update(on_gap=True, correct=True, on_chain=True, relation_by_judge=True)
        acc = [w for w in self.writes if w["accepted"]]
        x, r1, d = inst.t1
        _, r2, y = inst.t2
        shortcut = [w for w in acc if name_match(self.kb, w["subject"], x, inst.title0)
                    and value_match(self.kb, w["object"], y) and not value_match(self.kb, w["object"], d)]
        schema = set(self.kb.relations) - set(self.view.removed)
        rec.update({
            "two_phase": True,
            "write_correct": any(w["correct"] for w in acc),
            "write_wrong": any(w["on_gap"] and not w["correct"] for w in acc),
            "kb_complete": any(w["correct"] for w in acc),
            "aug_end": a["end"] if a else None,
            "aug_calls": a["n_tool"] if a else 0,
            "ans_calls": b["n"], "ans_end": b["end"], "ans_calls_detail": dict(self.answer_calls),
            "rel_judged": n_rel_judged,
            "shortcut_writes": len(shortcut),
            "new_relation_writes": sum(w["relation"] not in schema for w in acc),
            "messages": a["messages"] if (a and save_messages) else None,
            "answer_messages": b["messages"],
        })
        return rec


def closed_book(llm, question: str, meta=None) -> str:
    from .prompts import CLOSED_BOOK
    out = llm.chat([{"role": "user", "content": CLOSED_BOOK.format(q=question)}], meta=meta)
    out = THINK_RE.sub("", out or "")
    m = ANSWER_RE.search(out)
    ans = m.group(1) if m else out
    return ans.strip().splitlines()[0].strip() if ans.strip() else ""
