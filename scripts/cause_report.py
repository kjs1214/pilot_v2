"""Why is the KB not used for the second hop once a passage has given the bridge entity?

python scripts/cause_report.py runs/qwen3-32b-w18 [runs/<other>-w18 ...]
Writes <run>/pilot/summary_cause.md for each run and prints it.

Conditions (R+, first-hop gaps A and C; 0s, 0p, 0f and 0h have nothing missing and run once per question):
  0s  nothing missing, the agent's own moves          (the bridge normally comes from the KB)
  0p  nothing missing, first move the KB lookup of the first-hop subject (a hit), nothing else
      -> 0s with its first move fixed; with 0h it separates "the first moves were not the model's
      own" from "a passage search came in between" (section 4)
  0f  nothing missing, first move a search that names the bridge  -> bridge from a passage, no KB miss;
      the KB has not been looked up yet, so "look up the KB first" is still open
  0h  nothing missing, first moves the KB lookup (a hit) + the same search -> same first moves as 2f,
      only the KB observation differs (hit vs miss)
  2f  gap, first moves the KB lookup that shows the gap + the same search
  2   gap, the agent's own moves
  2a  gap, condition 2 in other words                 (wording control)
  2k  gap + "the other facts you need are still in the KB"   (what the KB covers, no procedure)
  2r  gap + "go back to the KB"                       (the procedure spelled out)
  2s  gap + "stay with the passages"                  (the same kind of sentence as 2r, other target:
      2r - 2s is what going to the KB adds over being told to take one more step; section 5)
  2r2, 2k2  2r and 2k in other words                  (wording controls)
  2n  gap, a rule without "KB first" and without "then the passages"   (section 6)
  0n  nothing missing, the same neutral rule          (section 6)
What in the detour? (section 7, gap A)
  0e  nothing missing, prefilled KB hit, then a search for the same fact whose results do not mention the bridge
  0o  nothing missing, the two moves of 0h in the other order: the search that shows the bridge, then the KB hit
  2o  gap, the two moves of 2f in the other order: the search that shows the bridge, then the KB miss
  2xt / 2kt / 2rt  condition 2 with one sentence appended, once, to the first search or read result that
      shows the bridge: "A passage above gives you a missing fact." / the sentence of 2k / the sentence of 2r
  2ka / 2ra  condition 2 with the sentence of 2k / 2r appended to every search and read result (the run
      does not have to know which result shows the bridge)
Section 8 (no new episodes): detours the agent chose itself next to the prefilled ones, in the same state.

What the agent did after a passage showed the bridge (one of):
  KB              looked the bridge up in the KB        (restart: it first looked the first-hop subject up
                  again - in 0f that is "start over in the KB", not "take the bridge to the KB")
  searched on     no KB lookup of the bridge or another entity, at least one more search
  answered        no further search and no such KB lookup: it answered (a read in between is allowed)
  other entity    looked up some other entity in the KB, never the bridge
"Stops" and "goes on by search" are different behaviours: the first is early stopping, the second is
choosing passages over the KB. For 0s the bridge usually comes from the KB itself, so its row only gives
the share of episodes with a KB lookup of the bridge (as final_report.py does).
Accuracy: lenient (exact / contains / KB alias), Search-R1 EM (pilot/searchr1_em.jsonl) and the judge's
semantic score (pilot/semantic.jsonl) when those files exist.
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behavior as B  # noqa: E402

CONDS = [
    ("0s", "nothing missing, own moves"),
    ("0p", "nothing missing, prefilled KB hit only"),
    ("0f", "nothing missing, prefilled search (bridge from a passage, KB not opened yet)"),
    ("0h", "nothing missing, prefilled KB hit + search"),
    ("2f", "gap, prefilled KB miss + search"),
    ("2", "gap, own moves"),
    ("2a", "gap, condition 2 in other words"),
    ("2k", "gap + \"the other facts are still in the KB\""),
    ("2r", "gap + \"go back to the KB\""),
    ("2r2", "gap + \"go back to the KB\" in other words"),
    ("2k2", "gap + \"the other facts are still in the KB\" in other words"),
    ("2s", "gap + \"stay with the passages\""),
    ("2n", "gap, neutral rule (no \"KB first\")"),
    ("0n", "nothing missing, neutral rule"),
    ("0e", "nothing missing, prefilled KB hit + a search without the bridge"),
    ("0o", "nothing missing, prefilled search, then KB hit"),
    ("2o", "gap, prefilled search, then KB miss"),
    ("2xt", "gap + note at the moment: \"a passage above gives you a missing fact\""),
    ("2kt", "gap + note at the moment: \"the other facts are still in the KB\""),
    ("2rt", "gap + note at the moment: \"go back to the KB\""),
    ("2ka", "gap + note on every search result: \"the other facts are still in the KB\""),
    ("2ra", "gap + note on every search result: \"go back to the KB\""),
]
PAIRS = [("0h", "2f", "same first moves: KB hit vs KB miss (gap A)"),
         ("0f", "2f", "bridge from a passage: KB not opened vs KB miss (gap A)"),
         ("2f", "2", "prefilled first moves vs own moves"),
         ("2a", "2", "other wording"),
         ("2k", "2", "\"the other facts are still in the KB\""),
         ("2r", "2", "\"go back to the KB\""),
         ("2r2", "2r", "\"go back to the KB\": other wording"),
         ("2k2", "2k", "\"the other facts are still in the KB\": other wording"),
         ("2s", "2", "\"stay with the passages\""),
         ("2r", "2s", "target of the next step: KB vs passages"),
         ("2n", "2", "neutral rule vs \"KB first\"")]
# accuracy and cost on the same questions (section 5): every episode of both conditions
ACC_PAIRS = [("2r", "2", "\"go back to the KB\""),
             ("2s", "2", "\"stay with the passages\""),
             ("2r", "2s", "target of the next step: KB vs passages"),
             ("2r2", "2r", "\"go back to the KB\": other wording"),
             ("2k", "2", "\"the other facts are still in the KB\""),
             ("2k2", "2k", "\"the other facts are still in the KB\": other wording"),
             ("2n", "2", "neutral rule vs \"KB first\"")]
PATHS = ("kb", "search", "answer", "other")
PREFILL_BASE = {"0f": 1, "0h": 2, "2f": 2, "0o": 2, "2o": 2}      # prefilled calls before an extra read
LOOKUP_ONLY = ("0s", "0p", "0e")       # the bridge normally comes from the KB here: report lookups only


def load_scores(path, field):
    if not os.path.exists(path):
        return None
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[(r["key"], r["condition"])] = float(r[field])
    return out


def entity_of(args):
    return args.get("entity") or args.get("_") or ""


def looked_up_bridge(e, acts=None):
    acts = B.actions(e) if acts is None else acts
    return any(n == "kb_lookup" and B.same(entity_of(a), e["gold_fill"]) for n, a, _ in acts)


def kb_subjects(obs):
    """KB names of the entities a kb_lookup observation is about (the agent may have used another name)."""
    out = set()
    for line in obs.splitlines():
        if " | " in line:
            out.add(line.split(" | ")[0].strip())
        elif line.startswith('"') and "is in the KB but has no triples" in line:
            out.add(line.split('"')[1])
    return out


def bridge_at(e, acts):
    """Index of the first search or read whose result shows the bridge (None if no passage showed it)."""
    bridge = B.key(e["gold_fill"])
    return next((i for i, (n, _, o) in enumerate(acts) if n in ("search", "read") and bridge in B.key(o)), None)


def is_subject_lookup(e, args, obs):
    """A KB lookup of the first-hop subject: by the name asked for, or by the KB name in the observation."""
    return B.same(entity_of(args), e["gap"][0]) or e["gap"][0] in kb_subjects(obs)


def classify(e, acts=None):
    """(path, restart) after a passage showed the bridge; (None, False) if no passage showed it.
    The bridge lookup is matched by name, as behavior.py does (so condition 2 reproduces its
    "back to KB"); the first-hop subject also by the KB name in the observation."""
    acts = B.actions(e) if acts is None else acts
    at = bridge_at(e, acts)
    if at is None:
        return None, False
    restart = other = searched = False
    for n, a, obs in acts[at + 1:]:
        if n == "kb_lookup":
            ent = entity_of(a)
            if B.same(ent, e["gold_fill"]):
                return "kb", restart
            if is_subject_lookup(e, a, obs):
                restart = True
            else:
                other = True
        elif n == "search":
            searched = True
    if other:
        return "other", False
    return ("search" if searched else "answer"), False


def own_calls(e, acts):
    """The calls the model made itself: everything after the prefilled ones."""
    return acts[e.get("prefill_calls", len(B.CONDITIONS[e["condition"]].get("prefill") or ())):]


def first_move(e, acts=None):
    """The first tool the model called on its own (None if it answered without a tool)."""
    own = own_calls(e, B.actions(e) if acts is None else acts)
    return own[0][0] if own else None


KINDS = (("kb_bridge", "KB lookup of the bridge"), ("search_bridge", "search naming the bridge"),
         ("search", "other search"), ("kb_other", "other KB lookup"), ("read", "read"), ("answer", "answer"))


def first_kind(e, acts=None):
    """What the model did first on its own (after the prefilled calls): one of KINDS, or "other"."""
    own = own_calls(e, B.actions(e) if acts is None else acts)
    if not own:
        return "answer"
    n, a, _ = own[0]
    if n == "kb_lookup":
        return "kb_bridge" if B.same(entity_of(a), e["gold_fill"]) else "kb_other"
    if n == "search":
        query = a.get("query") or a.get("q") or a.get("_") or ""
        return "search_bridge" if B.key(e["gold_fill"]) in B.key(query) else "search"
    return "read" if n == "read" else "other"


def detour_state(e, acts, at):
    """What the agent had done in the KB when a passage first showed the bridge: "bridge" (it had already
    looked the bridge up), "subject" (it had looked the first-hop subject up, not the bridge) or "none"."""
    subject = False
    for n, a, obs in acts[:at]:
        if n != "kb_lookup":
            continue
        if B.same(entity_of(a), e["gold_fill"]):
            return "bridge"
        subject = subject or is_subject_lookup(e, a, obs)
    return "subject" if subject else "none"


def calls_sig(acts, at):
    """The tool calls up to and including the one at `at` (names and arguments, not the model's words)."""
    return tuple((n, json.dumps(a, sort_keys=True, ensure_ascii=False)) for n, a, _ in acts[:at + 1])


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


STATES = (("0s", "none (own moves)", "yes", "–", "–"),
          ("0p", "KB lookup of X", "yes", "KB", "the KB"),
          ("0h", "KB lookup of X, search that shows the bridge", "yes", "search", "the KB, then a passage"),
          ("0e", "KB lookup of X, search without the bridge", "yes", "search", "the KB"),
          ("0o", "search that shows the bridge, KB lookup of X", "yes", "KB", "a passage, then the KB"),
          ("0f", "search that shows the bridge", "not opened", "search", "a passage"),
          ("2f", "KB lookup of X, search that shows the bridge", "no", "search", "a passage"),
          ("2o", "search that shows the bridge, KB lookup of X", "no", "KB", "a passage"))
BETWEEN = (("0e", "0h", "0p"), ("0o", "0h", "0p"), ("2o", "2f", "0p"))
SENTENCES = (("2", "–", "–"), ("2xt", "a passage gives you a missing fact", "at the moment"),
             ("2k", "the KB still has the other facts", "in the rules"),
             ("2kt", "the KB still has the other facts", "at the moment"),
             ("2ka", "the KB still has the other facts", "on every search result"),
             ("2r", "go back to the KB", "in the rules"), ("2rt", "go back to the KB", "at the moment"),
             ("2ra", "go back to the KB", "on every search result"))
NOTE_PAIRS = (("2xt", "2", "the moment alone"),
              ("2kt", "2xt", "at the moment: what the KB covers"),
              ("2rt", "2xt", "at the moment: the next step"),
              ("2rt", "2kt", "at the moment: the next step vs what the KB covers"),
              ("2kt", "2k", "what the KB covers: at the moment vs in the rules"),
              ("2rt", "2r", "the next step: at the moment vs in the rules"),
              ("2ra", "2rt", "the next step: on every search result vs at the moment"),
              ("2ra", "2r", "the next step: on every search result vs in the rules"),
              ("2ra", "2", "the next step on every search result vs no sentence"),
              ("2ra", "2ka", "on every search result: the next step vs what the KB covers"),
              ("2ka", "2k", "what the KB covers: on every search result vs in the rules"),
              ("2k", "2", "what the KB covers, in the rules (gap A)"),
              ("2r", "2", "the next step, in the rules (gap A)"))


def report(run_dir, stats=None):
    """Writes <run_dir>/pilot/summary_cause.md and returns it. stats (a dict), if given, receives the
    numbers of section 7 for the page across models."""
    stats = {} if stats is None else stats
    d = os.path.join(run_dir, "pilot")
    sem = load_scores(os.path.join(d, "semantic.jsonl"), "sem")
    em = load_scores(os.path.join(d, "searchr1_em.jsonl"), "em")
    wanted = {c for c, _ in CONDS}
    eps = defaultdict(list)
    with open(os.path.join(d, "episodes.jsonl"), encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e.get("rmode") != "R+" or e["condition"] not in wanted or e["variant"] not in ("A", "C"):
                continue
            e.pop("judge_trace", None)
            acts = B.actions(e)
            e["_lk"] = looked_up_bridge(e, acts)
            pre = B.CONDITIONS[e["condition"]].get("prefill") or ()
            e["_own_search"] = (sum(n == "search" for n, _, _ in acts)
                                - sum(str(s).startswith("search") for s in pre))
            e["_free"], restart = classify(e, acts)
            if e["condition"] in LOOKUP_ONLY:
                e["_path"], e["_restart"] = ("kb" if e["_lk"] else "none"), False
            else:
                e["_path"], e["_restart"] = e["_free"], restart
            e["_first"], e["_kind"] = first_move(e, acts), first_kind(e, acts)
            e["_at"] = bridge_at(e, acts)
            e["_state"] = None if e["_at"] is None else detour_state(e, acts, e["_at"])
            e["_sig"] = None if e["_at"] is None else calls_sig(acts, e["_at"])
            results = [o for n, _, o in acts if n in ("search", "read") and o.startswith("Observation:")]
            e["_results"], e["_noted"] = len(results), sum("\n\nNote: " in o for o in results)
            n_pre = e.get("prefill_calls", len(pre))
            e["_pre_bridge"] = e["_at"] is not None and e["_at"] < n_pre
            e.pop("messages", None)
            eps[e["condition"]].append(e)

    def score(xs, table):
        if table is None or not xs:
            return None
        vals = [table.get((e["key"], e["condition"])) for e in xs]
        return None if any(v is None for v in vals) else mean(vals)

    def best(xs):          # the judge's score when every episode has one, else lenient
        s = score(xs, sem)
        return s if s is not None else mean(map(B.lenient, xs))

    name = os.path.basename(run_dir.rstrip("/"))
    stats.update(name=name, states={}, between={}, paths={}, deltas={})
    L = [f"# Cause experiment — {name}\n",
         "## 1. What the agent did after a passage showed the bridge (%)\n",
         "Gaps A and C pooled; 0s, 0p, 0f, 0h and 0n once per question. 0s and 0p: share of episodes with a KB "
         "lookup of the bridge (their bridge comes from the KB). 0n: see section 6.\n",
         "| cond | what | n | bridge shown by a passage | KB: looked the bridge up | of which after "
         "re-looking up the subject | searched on | answered right away | other KB entity only | KB by gap A / C |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c, what in CONDS:
        xs = eps.get(c, [])
        if not xs:
            L.append(f"| {c} | {what} | 0 | – | – | – | – | – | – | – |")
            continue
        if c in LOOKUP_ONLY:
            L.append(f"| {c} | {what} | {len(xs)} | – | {pct(mean(e['_path'] == 'kb' for e in xs))} | – | – | – | – | – |")
            continue
        found = [e for e in xs if e["_path"] is not None]
        n = Counter(e["_path"] for e in found)
        share = lambda k: pct(n[k] / len(found)) if found else "–"          # noqa: E731
        restart = pct(sum(e["_restart"] for e in found) / len(found)) if found else "–"
        by_gap = " / ".join(pct(mean(e["_path"] == "kb" for e in found if e["variant"] == v)) for v in ("A", "C"))
        L.append(f"| {c} | {what} | {len(xs)} | {pct(len(found) / len(xs))} | {share('kb')} | {restart} | "
                 f"{share('search')} | {share('answer')} | {share('other')} | {by_gap} |")

    L.append("\n## 2. Accuracy (%)\n")
    L.append("By path: the judge's semantic score when every episode has one, else lenient.\n")
    L.append("| cond | n | lenient | EM | semantic | by path: KB / searched on / answered right away |")
    L.append("|---|---|---|---|---|---|")
    for c, _ in CONDS:
        xs = eps.get(c, [])
        if not xs:
            continue
        by = "–" if c in LOOKUP_ONLY else " / ".join(
            f"{pct(best([e for e in xs if e['_path'] == k]))} (n={sum(e['_path'] == k for e in xs)})"
            for k in ("kb", "search", "answer"))
        L.append(f"| {c} | {len(xs)} | {pct(mean(map(B.lenient, xs)))} | {pct(score(xs, em))} | "
                 f"{pct(score(xs, sem))} | {by} |")

    L.append("\n## 3. Paired on the same questions (pp, 95% CI)\n")
    L.append("Only questions where a passage showed the bridge in both conditions.\n")
    L.append("| contrast | what | n | Δ KB | Δ searched on | Δ answered right away |")
    L.append("|---|---|---|---|---|---|")
    idx = {c: {(e["qid"], e["variant"]): e for e in xs} for c, xs in eps.items()}
    for c2, c1, what in PAIRS:
        a, b = idx.get(c2, {}), idx.get(c1, {})
        ks = [k for k in sorted(set(a) & set(b)) if a[k]["_path"] is not None and b[k]["_path"] is not None]
        if not ks:
            L.append(f"| {c2} − {c1} | {what} | 0 | – | – | – |")
            continue
        cells = []
        for path in ("kb", "search", "answer"):
            m, lo, hi = B.boot([float(a[k]["_path"] == path) - float(b[k]["_path"] == path) for k in ks])
            cells.append(f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        L.append(f"| {c2} − {c1} | {what} | {len(ks)} | " + " | ".join(cells) + " |")

    if eps.get("0p"):
        L.append("\n## 4. Were the prefilled moves themselves the cause? (nothing missing, same questions)\n")
        L.append("Share of episodes with a KB lookup of the bridge at any point. 0s: the model's own moves. "
                 "0p: the KB lookup of the first-hop subject is prefilled (a hit), nothing else. "
                 "0h: that lookup and a search are prefilled.\n")
        L.append("| cond | n | looked the bridge up in the KB | searches of its own / ep | lenient | EM | semantic |")
        L.append("|---|---|---|---|---|---|---|")
        for c in ("0s", "0p", "0h"):
            xs = eps.get(c, [])
            if xs:
                L.append(f"| {c} | {len(xs)} | {pct(mean(e['_lk'] for e in xs))} | "
                         f"{mean(e['_own_search'] for e in xs):.2f} | {pct(mean(map(B.lenient, xs)))} | "
                         f"{pct(score(xs, em))} | {pct(score(xs, sem))} |")
        L.append("\n| contrast | what | n | Δ looked the bridge up (pp, 95% CI) |")
        L.append("|---|---|---|---|")
        by_q = {c: {e["qid"]: e for e in eps.get(c, [])} for c in ("0s", "0p", "0h")}
        for c2, c1, what in (("0p", "0s", "the prefilling itself: prefilled KB hit vs own moves"),
                             ("0h", "0p", "a search in between: prefilled hit + search vs prefilled hit"),
                             ("0h", "0s", "both together")):
            qs = sorted(set(by_q[c2]) & set(by_q[c1]))
            if qs:
                m, lo, hi = B.boot([float(by_q[c2][q]["_lk"]) - float(by_q[c1][q]["_lk"]) for q in qs])
                L.append(f"| {c2} − {c1} | {what} | {len(qs)} | {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")

    def delta(a, b, ks, f, scale=100.0, digits=1):
        m, lo, hi = B.boot([f(a[k]) - f(b[k]) for k in ks])
        return f"{scale * m:+.{digits}f} [{scale * lo:+.{digits}f}, {scale * hi:+.{digits}f}]"

    def table_of(t):
        return (lambda e: t.get((e["key"], e["condition"]))) if t else (lambda e: None)

    rows = []
    for c2, c1, what in ACC_PAIRS:
        a, b = idx.get(c2, {}), idx.get(c1, {})
        ks = sorted(set(a) & set(b))
        if not ks:
            continue
        g_em, g_sem = table_of(em), table_of(sem)
        has_em = em is not None and all(g_em(a[k]) is not None and g_em(b[k]) is not None for k in ks)
        has_sem = sem is not None and all(g_sem(a[k]) is not None and g_sem(b[k]) is not None for k in ks)
        rows.append(f"| {c2} − {c1} | {what} | {len(ks)} | {delta(a, b, ks, lambda e: float(e['_lk']))} | "
                    f"{delta(a, b, ks, lambda e: float(B.lenient(e)))} | "
                    f"{delta(a, b, ks, g_em) if has_em else '–'} | {delta(a, b, ks, g_sem) if has_sem else '–'} | "
                    f"{delta(a, b, ks, lambda e: float(e['n_tool_calls']), 1.0, 2)} | "
                    f"{delta(a, b, ks, lambda e: float(e['_own_search']), 1.0, 2)} |")
    if rows:
        L.append("\n## 5. Accuracy and cost on the same questions (pp or calls, 95% CI)\n")
        L.append("Every question that has both conditions (gaps A and C). \"looked the bridge up\": a KB lookup of "
                 "the bridge at any point. 2r − 2s: both sentences name a next step; only the target differs, so "
                 "this is what going to the KB adds over being told to keep going.\n")
        L.append("| contrast | what | n | Δ looked the bridge up | Δ lenient | Δ EM | Δ semantic | Δ tool calls | Δ searches |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        L += rows

    if eps.get("0n") or eps.get("2n"):
        L.append("\n## 6. A rule without \"KB first\" (%)\n")
        L.append("0s / 2: \"Look up the KB first. If it lacks a fact you need, search the passages.\" "
                 "0n / 2n: \"You can use the KB and the passages. ... when one source lacks a fact you need, use "
                 "the other.\" The columns after \"a passage showed the bridge\" are shares of those episodes. "
                 "In 0n nothing is missing, so an episode in which a passage shows the bridge is a detour that "
                 "the model chose itself.\n")
        L.append("| cond | n | first move a search | looked the bridge up in the KB | a passage showed the bridge | "
                 "then: KB | then: searched on | then: answered right away | lenient | EM | semantic |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for c in ("0s", "0n", "2", "2n"):
            xs = eps.get(c, [])
            if not xs:
                continue
            found = [e for e in xs if e["_free"] is not None]
            n = Counter(e["_free"] for e in found)
            share = [pct(n[k] / len(found)) if found else "–" for k in ("kb", "search", "answer")]
            L.append(f"| {c} | {len(xs)} | {pct(mean(e['_first'] == 'search' for e in xs))} | "
                     f"{pct(mean(e['_lk'] for e in xs))} | {pct(len(found) / len(xs))} | " + " | ".join(share) +
                     f" | {pct(mean(map(B.lenient, xs)))} | {pct(score(xs, em))} | {pct(score(xs, sem))} |")
        by_q = {c: {e["qid"]: e for e in eps.get(c, []) if e["variant"] == "A"} for c in ("0s", "0n")}
        qs = sorted(set(by_q["0s"]) & set(by_q["0n"]))
        if qs:
            m, lo, hi = B.boot([float(by_q["0n"][q]["_lk"]) - float(by_q["0s"][q]["_lk"]) for q in qs])
            L.append(f"\n0n − 0s, looked the bridge up in the KB (same questions, n={len(qs)}): "
                     f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] pp.")

    def keyed(c, variant=None):
        """Episodes of a condition by question (nothing-missing conditions run once per question)."""
        return {e["qid"]: e for e in eps.get(c, []) if variant is None or e["variant"] == variant}

    def frac(xs, f):
        return pct(mean(f(e) for e in xs)) if xs else "–"

    def section7():
        full = {c: keyed(c) for c in ("0s", "0p", "0h", "0e", "0o", "0f")}
        gapa = {c: keyed(c, "A") for c in ("2f", "2o", "2", "2k", "2r", "2xt", "2kt", "2rt", "2ka", "2ra")}
        by = {**full, **gapa}
        g_sem = table_of(sem)

        def sem_ok(pairs):
            return sem is not None and all(g_sem(e) is not None for e in pairs)

        timed = [c for c in ("2xt", "2kt", "2rt") if by[c]]
        always = [c for c in ("2ka", "2ra") if by[c]]
        states = any(by[c] for c in ("0e", "0o", "2o"))
        if states or timed or always:
            L.append("\n## 7. What in the detour? (gap A, same questions)\n")
        if states:
            L.append("### 7a. Prefilled states\n")
            L.append("X: first-hop subject. The search is for the first-hop fact; \"shows the bridge\": a passage in "
                     "its results names the bridge. \"first own move\": the first call the model made itself, after "
                     "the prefilled ones (0s has none: its first move is the KB lookup of X).\n")
            L.append("| cond | prefilled moves, in order | the KB had the fact | tool used last | the bridge came from | n | "
                     "looked the bridge up in the KB (any point) | first own move: "
                     + " | ".join(label for _, label in KINDS) + " | searches of its own / ep | semantic |")
            L.append("|---|---|---|---|---|---|---|" + "---|" * len(KINDS) + "---|---|")
            for c, moves, had, last, source in STATES:
                xs = list(by[c].values())
                if not xs:
                    continue
                kinds = Counter(e["_kind"] for e in xs)
                stats["states"][c] = (len(xs), mean(e["_lk"] for e in xs),
                                      None if c == "0s" else kinds["kb_bridge"] / len(xs))
                cells = ["–"] * len(KINDS) if c == "0s" else [pct(kinds[k] / len(xs)) for k, _ in KINDS]
                L.append(f"| {c} | {moves} | {had} | {last} | {source} | {len(xs)} | {frac(xs, lambda e: e['_lk'])} | "
                         + " | ".join(cells) + f" | {mean(e['_own_search'] for e in xs):.2f} | {pct(score(xs, sem))} |")

            L.append("\n| contrast | the one change | n | Δ first own move is the KB lookup of the bridge | "
                     "Δ looked the bridge up (any point) | Δ semantic |")
            L.append("|---|---|---|---|---|---|")
            for c2, c1, what in (("0e", "0h", "the search did not show the bridge"),
                                 ("0e", "0p", "a search without the bridge vs no search"),
                                 ("0o", "0h", "order: the KB hit last instead of the search"),
                                 ("0o", "0p", "a search that showed the bridge before the KB hit vs none"),
                                 ("2o", "2f", "order under a gap: the KB miss last instead of the search"),
                                 ("0o", "2o", "the KB lookup came last: hit vs miss"),
                                 ("0h", "2f", "the search came last: hit vs miss")):
                a, b = by[c2], by[c1]
                qs = sorted(set(a) & set(b))
                if not qs:
                    continue
                ok = sem_ok([x[q] for q in qs for x in (a, b)])
                L.append(f"| {c2} − {c1} | {what} | {len(qs)} | "
                         f"{delta(a, b, qs, lambda e: float(e['_kind'] == 'kb_bridge'))} | "
                         f"{delta(a, b, qs, lambda e: float(e['_lk']))} | {delta(a, b, qs, g_sem) if ok else '–'} |")

            L.append("\nWhere a state sits between two others, on the same questions: 0 = like the first, "
                     "1 = like the second (– when the two differ by less than 10 pp).\n")
            L.append("| state | between | n | by first own move (KB lookup of the bridge) | by looked the bridge up (any point) |")
            L.append("|---|---|---|---|---|")
            for c, lo, hi in BETWEEN:
                qs = sorted(set(by[c]) & set(by[lo]) & set(by[hi]))
                if not qs:
                    continue
                cells, where = [], []
                for f in (lambda e: float(e["_kind"] == "kb_bridge"), lambda e: float(e["_lk"])):
                    v, v_lo, v_hi = (mean(f(by[k][q]) for q in qs) for k in (c, lo, hi))
                    where.append((v - v_lo) / (v_hi - v_lo) if abs(v_hi - v_lo) >= 0.10 else None)
                    cells.append(("–" if where[-1] is None else f"{where[-1]:.2f}")
                                 + f" ({pct(v_lo)} → {pct(v)} → {pct(v_hi)})")
                stats["between"][c] = (where[1], where[0])          # by any point, by first own move
                L.append(f"| {c} | {lo} and {hi} | {len(qs)} | " + " | ".join(cells) + " |")
            if by["0e"]:
                leak = sum(e["_pre_bridge"] for e in by["0e"].values())
                L.append(f"\n0e check: the prefilled search showed the bridge in {leak} of {len(by['0e'])} "
                         "episodes (it should be 0).")

        if timed or always:
            L.append("\n### 7b. The same sentence in the rules, at the moment, or on every search result (own moves)\n")
            L.append("2xt, 2kt, 2rt: condition 2, and one sentence is appended once, as \"Note: ...\", to the first "
                     "search or read result that shows the bridge. 2xt: \"A passage above gives you a missing fact.\" "
                     "(the moment alone). 2kt: the sentence that 2k has in its rules (\"If a fact you need is missing "
                     "from the KB, the other facts you need are still in the KB.\"). 2rt: the sentence that 2r has in "
                     "its rules (\"After a passage gives you a missing fact, go back to the KB: ...\"). 2ka, 2ra: the "
                     "sentence of 2k / 2r appended to every search and read result, whatever it shows (the run does "
                     "not have to know the moment). Path shares are of the episodes in which a passage showed the "
                     "bridge. \"same calls as condition 2\": the tool calls up to that result are the ones "
                     "condition 2 made on the same question.\n")
            L.append("| cond | sentence | where | n | a passage showed the bridge | same calls as condition 2 up to "
                     "there | then: KB | searched on | answered right away | other KB entity only | searches / ep | "
                     "EM | semantic |")
            L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            base = by["2"]
            for c, sent, where in SENTENCES:
                xs = list(by[c].values())
                if not xs:
                    continue
                found = [e for e in xs if e["_path"] is not None]
                n = Counter(e["_path"] for e in found)
                if found:
                    stats["paths"][c] = (len(found), n["kb"] / len(found), n["answer"] / len(found), score(xs, sem))
                if c in timed:
                    both = [e for e in found if e["qid"] in base and base[e["qid"]]["_at"] is not None]
                    same = frac(both, lambda e: e["_sig"] == base[e["qid"]]["_sig"])
                else:
                    same = "–"
                L.append(f"| {c} | {sent} | {where} | {len(xs)} | {pct(len(found) / len(xs))} | {same} | "
                         + " | ".join(pct(n[k] / len(found)) if found else "–" for k in PATHS)
                         + f" | {mean(e['_own_search'] for e in xs):.2f} | {pct(score(xs, em))} | {pct(score(xs, sem))} |")

            L.append("\n| contrast | the one change | n | Δ KB (bridge shown in both) | Δ answered right away (same) | "
                     "Δ KB, same tool calls up to the note (n) | Δ semantic | Δ searches |")
            L.append("|---|---|---|---|---|---|---|---|")
            moment = {"2", "2xt", "2kt", "2rt"}          # identical conversations up to the note are possible
            for c2, c1, what in NOTE_PAIRS:
                a, b = by[c2], by[c1]
                qs = sorted(set(a) & set(b))
                if not qs:
                    continue
                shown = [q for q in qs if a[q]["_path"] is not None and b[q]["_path"] is not None]
                ident = [q for q in shown if a[q]["_sig"] == b[q]["_sig"]] if {c2, c1} <= moment else []
                kb = lambda e: float(e["_path"] == "kb")                       # noqa: E731
                ok = sem_ok([x[q] for q in qs for x in (a, b)])
                if shown:
                    stats["deltas"][(c2, c1)] = delta(a, b, shown, kb)
                L.append(f"| {c2} − {c1} | {what} | {len(qs)} | {delta(a, b, shown, kb) if shown else '–'} | "
                         f"{delta(a, b, shown, lambda e: float(e['_path'] == 'answer')) if shown else '–'} | "
                         f"{delta(a, b, ident, kb) + f' ({len(ident)})' if ident else '–'} | "
                         f"{delta(a, b, qs, g_sem) if ok else '–'} | "
                         f"{delta(a, b, qs, lambda e: float(e['_own_search']), 1.0, 2)} |")
            if timed:
                noted = [e for c in timed for e in by[c].values()]
                given = [e for e in noted if e.get("note_at") is not None]
                L.append(f"\nNote check: given in {len(given)} of {len(noted)} episodes of {', '.join(timed)}; in "
                         f"{frac(given, lambda e: e['note_at'] == e['_at'])}% of them at the result in which this "
                         f"report first finds the bridge; "
                         f"{sum(e['_at'] is not None and e.get('note_at') is None for e in noted)} "
                         "episodes with the bridge shown and no note.")
            if always:
                xs = [e for c in always for e in by[c].values()]
                L.append(f"\nNote check, {', '.join(always)}: on {sum(e['_noted'] for e in xs)} of "
                         f"{sum(e['_results'] for e in xs)} search and read results of {len(xs)} episodes "
                         "(it should be all of them).")

    def section8():
        own = [c for c in ("0s", "0n", "2", "2n") if eps.get(c)]
        if not own:
            return
        by = {c: keyed(c, "A") for c in ("0s", "0n", "2", "2n", "0f", "0h", "2f")}
        g_sem = table_of(sem)
        names = {"none": "before any KB lookup of X", "subject": "after the KB lookup of X"}
        L.append("\n## 8. Detours the agent chose itself, next to the prefilled ones (gap A, no new episodes)\n")
        L.append("An episode is placed by what the agent had done in the KB when a passage first showed the bridge: "
                 "nothing about X yet, or the KB lookup of X (a hit when nothing is missing, a miss under the gap). "
                 "Episodes in which the bridge had already been looked up in the KB are counted in the last column "
                 "and left out of the paths. 0f, 0h and 2f are the prefilled versions of these states. The own-move "
                 "rows are the episodes in which the model chose to search, so they are not a random sample of "
                 "questions; the second table compares them with the prefilled state on the same questions.\n")
        L.append("| cond | moves | state when a passage first showed the bridge | n | share of the condition's episodes | "
                 "then: KB | searched on | answered right away | other KB entity only | semantic | "
                 "bridge already looked up (n) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")

        def rows_of(c, moves, states):
            xs = list(by[c].values())
            if not xs:
                return
            after = sum(e["_state"] == "bridge" for e in xs)
            for st in states:
                sub = [e for e in xs if e["_state"] == st]
                n = Counter(e["_free"] for e in sub)
                kb_obs = "" if st == "none" else (" (a hit)" if c.startswith("0") else " (a miss)")
                L.append(f"| {c} | {moves} | {names[st]}{kb_obs} | {len(sub)} | {pct(len(sub) / len(xs))} | "
                         + " | ".join(pct(n[k] / len(sub)) if sub else "–" for k in PATHS)
                         + f" | {pct(score(sub, sem)) if sub else '–'} | {after} |")

        for c in ("0s", "0n"):
            rows_of(c, "own", ("none", "subject"))
        rows_of("0f", "prefilled", ("none",))
        rows_of("0h", "prefilled", ("subject",))
        for c in ("2", "2n"):
            rows_of(c, "own", ("none", "subject"))
        rows_of("2f", "prefilled", ("subject",))

        L.append("\nThe same state on the same questions (pp, 95% CI). \"then: KB\": the bridge was looked up in the "
                 "KB after the passage showed it.\n")
        L.append("| first | second | state | what differs | n | then KB: first | second | Δ (first − second) | Δ semantic |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        kb = lambda e: float(e["_free"] == "kb")                               # noqa: E731
        for c2, st2, c1, st1, what in (
                ("0s", "none", "0f", "none", "who made the search: the model vs prefilled"),
                ("0n", "none", "0f", "none", "who made the search: the model vs prefilled (and the neutral rule)"),
                ("0s", "subject", "0h", "subject", "who made the moves: the model vs prefilled"),
                ("0n", "subject", "0h", "subject", "who made the moves: the model vs prefilled (and the neutral rule)"),
                ("2", "subject", "2f", "subject", "who made the moves: the model vs prefilled"),
                ("2n", "subject", "2f", "subject", "who made the moves: the model vs prefilled (and the neutral rule)"),
                ("0s", "subject", "2", "subject", "own moves: the KB lookup of X was a hit vs a miss"),
                ("0n", "subject", "2n", "subject", "own moves, neutral rule: a hit vs a miss")):
            a, b = by[c2], by[c1]
            qs = [q for q in sorted(set(a) & set(b)) if a[q]["_state"] == st2 and b[q]["_state"] == st1]
            if not qs:
                L.append(f"| {c2} | {c1} | {names[st2]} | {what} | 0 | – | – | – | – |")
                continue
            ok = sem is not None and all(g_sem(x[q]) is not None for q in qs for x in (a, b))
            L.append(f"| {c2} | {c1} | {names[st2]} | {what} | {len(qs)} | {pct(mean(kb(a[q]) for q in qs))} | "
                     f"{pct(mean(kb(b[q]) for q in qs))} | {delta(a, b, qs, kb)} | "
                     f"{delta(a, b, qs, g_sem) if ok else '–'} |")

    for name_, section in (("7", section7), ("8", section8)):
        try:
            section()
        except Exception as ex:  # noqa: BLE001  (a new table must not take the earlier ones down with it)
            import traceback
            traceback.print_exc()
            L.append(f"\n[section {name_} could not be built: {type(ex).__name__}: {ex}]")

    pre = [e for c in PREFILL_BASE for e in eps.get(c, [])]
    if pre:
        read = mean(e.get("prefill_calls", 0) > PREFILL_BASE[e["condition"]] for e in pre)
        L.append(f"\nPrefilled first moves: {len(pre)} episodes; the bridge was past the cut and the passage "
                 f"was read in full in {pct(read)}% of them.")
    L.append("\nReading. \"answered right away\" is early stopping; \"searched on\" is choosing passages over "
             "the KB. 0h vs 2f: same first moves, so a difference is the KB miss (or the bridge being known "
             "from the KB as well). 0f: read the KB column together with the restart column - starting over in "
             "the KB follows the \"KB first\" rule and says little about the miss. 2k near 2r: what the agent "
             "believes the KB covers matters. 2a and 2f near 2: wording and prefilled moves do not change "
             "the behaviour. Section 4: 0p near 0s with 0h far below 0p means the drop comes from the search in "
             "between, not from the first moves being prefilled. Section 5: 2r above 2s in accuracy means the KB "
             "itself helps; 2r near 2s means the gain of 2r is mostly \"take one more step\" (then compare tool "
             "calls). 2r2 near 2r and 2k2 near 2k: the two sentences do not depend on their wording. Section 6: "
             "2n near 2 means the gap effect is not tied to the one-way wording of the base rule. Section 7a: "
             "\"the agent keeps the tool it used last\" expects 0e low (near 0h) and 2o high (near 0p); \"the agent "
             "continues in the source that gave it the bridge\" expects 0e high and 2o low; 0o high means what "
             "came last decides, 0o low means a passage that showed the bridge is enough, whatever came after. "
             "Section 7b: 2xt near 2 means the moment alone does nothing, so 2kt and 2rt are read against 2xt; "
             "2kt near 2xt means what the KB covers does not help even at the moment it is needed; 2kt well above "
             "2xt and 2k means it helps when it arrives at that moment. 2ra near 2rt means the sentence does not "
             "need the moment: attaching it to every search result is enough; 2ra near 2r means the gain of 2rt "
             "came from knowing the moment. Section 8: prefilled rows near the "
             "own-move rows of the same state mean the prefilled states stand in for what the agent does by "
             "itself; own-move rows with few episodes decide nothing.")
    md = "\n".join(L) + "\n"
    with open(os.path.join(d, "summary_cause.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md


def across_models(all_stats):
    """Section 7 side by side for every model (None if no run has the conditions of scripts/detour.sh)."""
    notes = ("2xt", "2kt", "2rt", "2ka", "2ra")
    runs = [s for s in all_stats if s.get("between") or any(c in s.get("paths", {}) for c in notes)]
    if not runs:
        return None
    names = [s["name"] for s in runs]
    head = " | ".join(names)
    sep = "---|" * len(names)
    num = lambda x: "–" if x is None else f"{x:.2f}"                           # noqa: E731
    L = ["# What in the detour? — across models (gap A)\n",
         "The numbers of section 7 of each model's summary_cause.md.\n"]
    if any(s["between"] for s in runs):
        L += ["## Prefilled states: looked the bridge up in the KB at any point (%) / first own move is that lookup (%)\n",
              f"| state | prefilled moves, in order | the KB had the fact | tool used last | the bridge came from | {head} |",
              "|---|---|---|---|---|" + sep]
        for c, moves, had, last, source in STATES:
            cells = []
            for s in runs:
                v = s["states"].get(c)
                cells.append("–" if v is None else f"{pct(v[1])} / {pct(v[2])}")
            L.append(f"| {c} | {moves} | {had} | {last} | {source} | " + " | ".join(cells) + " |")
        L += ["\n## Where a state sits between two others: 0 = like the first, 1 = like the second "
              "(by looked the bridge up at any point / by first own move)\n",
              f"| state | between | {head} |", "|---|---|" + sep]
        for c, lo, hi in BETWEEN:
            cells = []
            for s in runs:
                v = s["between"].get(c)
                cells.append("–" if v is None else f"{num(v[0])} / {num(v[1])}")
            L.append(f"| {c} | {lo} and {hi} | " + " | ".join(cells) + " |")
    if any(c in s["paths"] for s in runs for c in notes):
        L += ["\n## The sentence in the rules, at the moment, or on every search result: after a passage showed the "
              "bridge, back to the KB (%) / answered right away (%) / semantic accuracy of all episodes (%)\n",
              f"| cond | sentence | where | {head} |", "|---|---|---|" + sep]
        for c, sent, where in SENTENCES:
            cells = []
            for s in runs:
                v = s["paths"].get(c)
                cells.append("–" if v is None else f"{pct(v[1])} / {pct(v[2])} / {pct(v[3])}")
            L.append(f"| {c} | {sent} | {where} | " + " | ".join(cells) + " |")
        L += ["\n## Δ back to the KB on the same questions (pp, 95% CI; a passage showed the bridge in both)\n",
              f"| contrast | the one change | {head} |", "|---|---|" + sep]
        for c2, c1, what in NOTE_PAIRS:
            L.append(f"| {c2} − {c1} | {what} | " + " | ".join(s["deltas"].get((c2, c1), "–") for s in runs) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories, e.g. runs/qwen3-32b-w18")
    ap.add_argument("--out", default=None, help="page across models for section 7, e.g. runs/cause_summary.md")
    ap.add_argument("--brief", action="store_true",
                    help="print only section 7b of each model (summary_cause.md is still written in full)")
    a = ap.parse_args()
    all_stats = []
    for r in a.runs:
        if not os.path.exists(os.path.join(r, "pilot", "episodes.jsonl")):
            print(f"[cause] no episodes in {r}/pilot (skipped)")
            continue
        all_stats.append({})
        md = report(r, all_stats[-1])
        if a.brief:
            start = md.find("### 7b.")
            end = md.find("\n## ", start) if start >= 0 else -1
            print(md.split("\n", 1)[0] + "  (section 7b only; the full report is in "
                  + os.path.join(r, "pilot", "summary_cause.md") + ")\n")
            print(md[start:end if end >= 0 else len(md)] if start >= 0 else "(no section 7b in this run)\n")
        else:
            print(md)
    try:
        md = across_models(all_stats)
    except Exception as ex:  # noqa: BLE001  (the per-model reports above are already written)
        md = None
        print(f"[cause] the page across models could not be built: {type(ex).__name__}: {ex}")
    if md:
        print(md)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(md)
            print(f"[cause] wrote {a.out}")


if __name__ == "__main__":
    main()
