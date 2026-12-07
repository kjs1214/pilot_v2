"""One agent episode = one (instance, condition) pair.

Protocol (model-agnostic, no native tool calling needed):
  ... free text ... <missing>s | r | ?</missing> <action>{"tool": ..., "args": {...}}</action>
  ... free text ... <answer>...</answer>
"""
from __future__ import annotations

import ast
import json
import re
from collections import Counter

from .errors import ContextOverflow
from .kb import EmptyView, KnowledgeBase, fmt
from .judge import entails, same_relation, supports
from .prompts import CONDITIONS, NOTES, PROMPT_VERSION, answer_prompt, augment_prompt, system_prompt, tools_for
from .retriever import BM25Search, doc_string
from .text import (contains_match, exact_match, f1_score, is_unknown, norm,
                   strip_paren)

ACTION_RE = re.compile(r"<action>(.*?)</action>", re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)
MISSING_RE = re.compile(r"<missing>(.*?)</missing>", re.S)
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
PID_RE = re.compile(r"(\d+)")

MAX_FORMAT_ERRORS = 2
PASSAGE_CHARS = 700      # search results show this much of each passage
READ_CHARS = 4000        # `read` shows this much (covers >99% of passages)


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

    # -- tools
    def run_tool(self, name: str, args: dict) -> str:
        if name == "kb_lookup" and "kb_lookup" in self.tools:
            return self.view.lookup(first_arg(args, "entity", "name", "subject", "_"))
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
        while True:
            try:
                out = self.llm.chat(messages, meta=self.meta)
            except ContextOverflow:
                finish = "context"
                break
            messages.append({"role": "assistant", "content": out})
            kind, payload, miss, was_lenient = parse_turn(out)
            missing_stmts += miss
            lenient += int(was_lenient)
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
            obs = self.run_tool(name, args) if name else "Error: could not parse the action JSON."
            obs = self._with_note(name, obs, n_act)
            n_act += 1
            messages.append({"role": "user", "content": "Observation:\n" + obs})
        return self.record(prediction, finish, n_tool, fmt_errors, missing_stmts,
                           messages if save_messages else None, gap_events, lenient)

    # -- scoring
    def gap_statement(self, gap_events):
        """The <missing> statement the agent acted on: the one stated with (or last before) its first
        search - or its first kb_add in condition G. Statements made before looking at the KB are
        guesses from the question and are superseded by later ones."""
        trigger = "kb_add" if CONDITIONS[self.cond]["add"] == "generated" else "search"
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

        def wrote(names, r, o):       # one of the chain facts is in the agent's KB
            return any(name_match(self.kb, w["subject"], *names) and relation_match(w["relation"], r)
                       and value_match(self.kb, w["object"], o) for w in acc)

        def noted(value):             # the value appears in an accepted free-text note
            forms = self.kb.forms(value)
            return any(any(f in norm(n["text"]) for f in forms) for n in self.notes if n["accepted"])
        store = {
            "kb_mode": self.kb_mode,
            "store": ("notes" if "note_add" in self.tools
                      else "kb" if any(t.startswith("kb_add") for t in self.tools) else "none"),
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
