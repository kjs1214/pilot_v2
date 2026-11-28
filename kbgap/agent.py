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
from .kb import KnowledgeBase, fmt
from .prompts import CONDITIONS, system_prompt, tools_for
from .retriever import BM25Search, doc_string
from .text import (contains_match, exact_match, f1_score, is_unknown, norm,
                   strip_paren)

ACTION_RE = re.compile(r"<action>(.*?)</action>", re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)
MISSING_RE = re.compile(r"<missing>(.*?)</missing>", re.S)
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
PID_RE = re.compile(r"(\d+)")

MAX_FORMAT_ERRORS = 2
PASSAGE_CHARS = 700


# ---------------------------------------------------------------- parsing
def parse_turn(text: str):
    """Return (kind, payload, missing_statements). kind in {action, answer, none}."""
    body = THINK_RE.sub("", text or "")
    missing = [m.strip() for m in MISSING_RE.findall(body)]
    a, b = ACTION_RE.search(body), ANSWER_RE.search(body)
    if a and (not b or a.start() < b.start()):
        return "action", a.group(1).strip(), missing
    if b:
        return "answer", b.group(1).strip(), missing
    return "none", None, missing


def parse_action(raw: str):
    obj = None
    try:
        obj = json.loads(raw)
    except Exception:
        try:
            obj = ast.literal_eval(raw)
        except Exception:
            obj = None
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
    "educated at": {"education", "alma mater", "studied at"},
    "employer": {"employed by", "works for", "worked for"},
    "award received": {"award", "awards", "prize"},
    "occupation": {"profession", "job"},
}
_PUNCT_RE = re.compile(r"[^\w\s]")


def _key(s: str) -> str:
    """Formatting-insensitive key: case, punctuation, spacing, trailing '(film)'."""
    return " ".join(_PUNCT_RE.sub(" ", norm(strip_paren(s or ""))).split())


def subject_match(kb: KnowledgeBase, said: str, inst) -> bool:
    if not said:
        return False
    if inst.gap_subject in kb.resolve(said):
        return True
    return _key(said) in {_key(inst.gap_subject), _key(inst.gap_title)}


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


# ---------------------------------------------------------------- episode
class Episode:
    def __init__(self, llm, kb: KnowledgeBase, search: BM25Search, inst, condition: str,
                 max_tool_calls: int = 10, meta=None):
        self.llm, self.kb, self.search_engine = llm, kb, search
        self.inst, self.cond = inst, condition
        c = CONDITIONS[condition]
        if c["full_kb"]:
            self.view = kb.view()
        else:
            self.view = kb.view(inst.deleted, inst.removed_relations)
        self.blocked = set(inst.block_docs)
        self.source = set(inst.source_docs)
        self.tools = set(tools_for(condition))
        self.max_tool_calls = max_tool_calls
        self.meta = meta
        self.calls = Counter()
        self.writes: list[dict] = []
        self.saw_source = False

    # -- tools
    def run_tool(self, name: str, args: dict) -> str:
        if name == "kb_lookup":
            return self.view.lookup(first_arg(args, "entity", "name", "subject", "_"))
        if name == "search" and "search" in self.tools:
            hits = self.search_engine.search(first_arg(args, "query", "q", "_"), k=5,
                                             exclude=self.blocked)
            if not hits:
                return "No passages found."
            self.saw_source |= any(h["id"] in self.source for h in hits)
            return "\n\n".join(f"[P{h['id']}] {doc_string(h)[:PASSAGE_CHARS]}" for h in hits)
        if name == "kb_add" and ({"kb_add_verified", "kb_add_generated"} & self.tools):
            return self.kb_add(args)
        return f'Error: tool "{name}" is not available.'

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
            if pid is None or pid >= len(self.search_engine.docs) or pid in self.blocked:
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
        t = self.view.add(s, r, o)
        rec.update(accepted=True, message="ok")
        self.writes.append(rec)
        src = f" (source P{rec['passage_id']})" if rec["passage_id"] is not None else ""
        return f"Added: {fmt(t)}{src}"

    # -- loop
    def run(self, save_messages: bool = False) -> dict:
        inst = self.inst
        messages = [
            {"role": "system", "content": system_prompt(self.cond, self.view.schema(), inst)},
            {"role": "user", "content": f"Question: {inst.question}"},
        ]
        missing_stmts: list[str] = []
        fmt_errors, consecutive_fmt = 0, 0
        prediction, finish = "unknown", "budget"
        n_tool = 0
        while True:
            try:
                out = self.llm.chat(messages, meta=self.meta)
            except ContextOverflow:
                finish = "context"
                break
            messages.append({"role": "assistant", "content": out})
            kind, payload, miss = parse_turn(out)
            missing_stmts += miss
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
            if n_tool >= self.max_tool_calls:
                messages.append({"role": "user", "content":
                                 "Tool budget exhausted. Reply with <answer>...</answer> only."})
                try:
                    final = self.llm.chat(messages, meta=self.meta)
                except ContextOverflow:
                    finish = "context"
                    break
                messages.append({"role": "assistant", "content": final})
                k2, p2, m2 = parse_turn(final)
                missing_stmts += m2
                prediction = p2 if k2 == "answer" else "unknown"
                finish = "budget"
                break
            name, args = parse_action(payload)
            name = (name or "").strip()
            n_tool += 1
            self.calls[name or "invalid"] += 1
            obs = self.run_tool(name, args) if name else "Error: could not parse the action JSON."
            messages.append({"role": "user", "content": "Observation:\n" + obs})
        return self.record(prediction, finish, n_tool, fmt_errors, missing_stmts,
                           messages if save_messages else None)

    # -- scoring
    def record(self, pred, finish, n_tool, fmt_errors, missing_stmts, messages):
        inst = self.inst
        gap_s, gap_r = (parse_missing(missing_stmts[0]) if missing_stmts else (None, None))
        detect = bool(gap_s and subject_match(self.kb, gap_s, inst)
                      and gap_r and relation_match(gap_r, inst.gap_relation))
        for w in self.writes:
            w["on_gap"] = bool(subject_match(self.kb, w["subject"], inst)
                               and relation_match(w["relation"], inst.gap_relation))
            w["correct"] = bool(w["on_gap"] and value_match(self.kb, w["object"], inst.gold_fill))
        acc = [w for w in self.writes if w["accepted"]]
        return {
            "key": inst.key, "qid": inst.qid, "variant": inst.variant, "rmode": inst.rmode,
            "condition": self.cond, "qtype": inst.qtype,
            "question": inst.question, "gold": inst.answer, "prediction": pred,
            "em": exact_match(pred, inst.answer), "f1": f1_score(pred, inst.answer),
            "contains": contains_match(pred, inst.answer), "unknown": is_unknown(pred),
            # same entity under its other name (page title vs KB label) also counts as correct
            "alias": float(bool(pred) and inst.answer in self.kb.resolve(pred)),
            "finish": finish, "n_tool_calls": n_tool, "calls": dict(self.calls),
            "format_errors": fmt_errors,
            "gap": [inst.gap_subject, inst.gap_relation], "gold_fill": inst.gold_fill,
            "fact_hop": inst.fact_hop, "subj_freq": inst.subj_freq, "fill_freq": inst.fill_freq,
            "missing_statements": missing_stmts, "gap_stated": bool(missing_stmts),
            "gap_detected": detect,
            "writes": self.writes,
            "n_writes_accepted": len(acc),
            "write_correct": any(w["correct"] for w in acc),
            "write_wrong": any(w["on_gap"] and not w["correct"] for w in acc),
            "saw_source": self.saw_source,
            "messages": messages,
        }


def closed_book(llm, question: str, meta=None) -> str:
    from .prompts import CLOSED_BOOK
    out = llm.chat([{"role": "user", "content": CLOSED_BOOK.format(q=question)}], meta=meta)
    out = THINK_RE.sub("", out or "")
    m = ANSWER_RE.search(out)
    ans = m.group(1) if m else out
    return ans.strip().splitlines()[0].strip() if ans.strip() else ""
