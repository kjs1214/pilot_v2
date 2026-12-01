"""RQ1 and RQ2 from one run directory.

RQ1  Does writing down what was found help, and does the form matter?
       s0 search only | s1 + free-text notes | s2 + a KB the agent fills from nothing
RQ2  How does the agent search when it starts from an incomplete KB?
       conditions that start from the KB with a gap (2, 3, ...) next to s0 (no KB), for
       recoverable (R+) and unrecoverable (R-) gaps.

python scripts/behavior.py runs/<tag>/pilot [--repeat-dir runs/<tag>/repeat]
Writes <run_dir>/summary_rq.md and prints it. Accuracy is lenient / strict (see analyze_kb.py).

Behaviour measures (per episode, from the saved transcript):
  searches / reads          calls to search and read
  repeats                   an identical search or read issued again
  kept going                tool calls made after the gold answer was already visible in an observation
  asked beyond              a later search or KB lookup that is about the gold answer itself
                            (one hop too far)
  unknown / wrong answer    answered "unknown" / answered something else that is wrong
  budget                    stopped by the tool budget instead of answering
  back to KB                (first-hop gaps, KB conditions) looked the bridge entity up in the KB
                            after it appeared in a passage
"kept going" and "asked beyond" look for the answer string, so a short, common answer (a country,
a year) can appear before the agent could know it is the answer: read them as upper bounds.
"""
import argparse
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kbgap.agent import parse_action, parse_turn  # noqa: E402
from kbgap.pipeline import read_jsonl  # noqa: E402
from kbgap.prompts import CONDITIONS, OPEN  # noqa: E402
from kbgap.text import norm, surface_forms  # noqa: E402

WRITE_TOOLS = ("kb_add", "note_add")


def lenient(e):
    return float(e["em"] > 0 or e["contains"] > 0 or e.get("alias", 0) > 0)


def strict(e):
    return float(e["em"] > 0 or e.get("alias", 0) > 0)


SEM: dict = {}          # (key, condition) -> bool, from scripts/rescore.py (semantic.jsonl), if it was run


def semantic(e):
    v = SEM.get((e["key"], e["condition"]))
    return None if v is None else float(v)


def has_sem(xs) -> bool:
    return bool(SEM) and bool(xs) and all(semantic(e) is not None for e in xs)


def acc_cell(xs) -> str:
    """lenient / strict, plus the judge's semantic score when every episode has one."""
    cell = f"{pct(mean(map(lenient, xs)))} / {pct(mean(map(strict, xs)))}"
    return cell + (f" / {pct(mean(map(semantic, xs)))}" if has_sem(xs) else "")


def pct(x):
    return f"{100 * x:.1f}" if x is not None else "–"


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def boot(d, b=4000, seed=0):
    rnd = random.Random(seed)
    n = len(d)
    m = sum(d) / n
    ms = sorted(sum(d[rnd.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return m, ms[int(0.025 * b)], ms[int(0.975 * b)]


def key(x):
    return re.sub(r"\s*\(.*?\)\s*$", "", norm(str(x or ""))).strip()


def same(a, b):
    a, b = key(a), key(b)
    return bool(a and b and (a == b or (len(b) > 3 and b in a) or (len(a) > 3 and a in b)))


def actions(e):
    out, msgs = [], e.get("messages") or []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        kind, payload, _, _ = parse_turn(m["content"])
        if kind != "action":
            continue
        name, args = parse_action(payload)
        obs = msgs[i + 1]["content"] if i + 1 < len(msgs) and msgs[i + 1]["role"] == "user" else ""
        out.append((name or "", args or {}, obs))
    return out


def measure(e) -> dict:
    acts = actions(e)
    forms = [f for f in surface_forms(e["gold"]) if len(f) >= 3]
    bridge = key(e["gold_fill"]) if e.get("fact_hop") == 1 else None
    seen_at = None           # index of the first observation that shows the gold answer
    bridge_at = None
    for i, (name, args, obs) in enumerate(acts):
        t = norm(obs)
        if seen_at is None and name in ("search", "read", "kb_lookup") and any(f in t for f in forms):
            seen_at = i
        if bridge and bridge_at is None and name in ("search", "read") and bridge in key(obs):
            bridge_at = i
    later = acts[seen_at + 1:] if seen_at is not None else []
    kept = [a for a in later if a[0] not in WRITE_TOOLS]

    def about_answer(a):
        q = a[1].get("query") or a[1].get("entity") or a[1].get("_") or ""
        return a[0] in ("search", "kb_lookup") and any(f in norm(q) for f in forms)
    back = None
    if bridge_at is not None and CONDITIONS[e["condition"]].get("kb") not in ("none",):
        back = any(a[0] == "kb_lookup" and same(a[1].get("entity") or a[1].get("_") or "", e["gold_fill"])
                   for a in acts[bridge_at + 1:])
    return {
        "searches": sum(a[0] == "search" for a in acts),
        "reads": sum(a[0] == "read" for a in acts),
        "lookups": sum(a[0] == "kb_lookup" for a in acts),
        "repeats": e.get("repeats", 0),
        "answer_seen": seen_at is not None,
        "kept_going": len(kept) if seen_at is not None else None,
        "asked_beyond": any(about_answer(a) for a in later) if seen_at is not None else None,
        "back_to_kb": back,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--repeat-dir", default=None)
    a = ap.parse_args()
    eps = [e for e in read_jsonl(os.path.join(a.run_dir, "episodes.jsonl")) if not e.get("two_phase")]
    if not eps:
        raise SystemExit("no episodes")
    if not any(e.get("messages") for e in eps):
        raise SystemExit("episodes were saved without transcripts (--save-messages)")
    for e in eps:
        e["_m"] = measure(e)
    model = Counter(e.get("model", "?") for e in eps).most_common(1)[0][0]
    retr = Counter(f"{e.get('retriever', '?')}, top {e.get('topk', '?')}" for e in eps).most_common(1)[0][0]
    sem_path = os.path.join(a.run_dir, "semantic.jsonl")
    SEM.clear()
    if os.path.exists(sem_path):
        SEM.update({(r["key"], r["condition"]): bool(r["sem"]) for r in read_jsonl(sem_path)})
    L = [f"# RQ summary — {os.path.basename(os.path.normpath(a.run_dir))} ({model}; {retr})\n",
         "Accuracy cells: lenient / strict" + (" / semantic (one judge model for all runs)." if SEM else
                                               " (no semantic scores yet: scripts/rescore.py).") + "\n"]

    # ================================================================== RQ1
    open_eps = defaultdict(dict)                    # condition -> qid -> episode (R+, one per question)
    for e in eps:
        if e["condition"] in OPEN and e["rmode"] == "R+":
            open_eps[e["condition"]][e["qid"]] = e
    if open_eps:
        L.append("## RQ1. Does writing down what was found help?\n")
        L.append("No KB at the start. Same questions in every row.\n")
        L.append("| condition | n | accuracy | unknown | tool calls | searches | writes accepted / ep | "
                 "writes refused (%) | both chain facts recorded | budget |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        names = {"s0": "s0 search only", "s0v": "s0v + check each fact (no record)", "s1": "s1 + notes",
                 "s2": "s2 + KB from nothing"}
        for c in OPEN:
            xs = list(open_eps.get(c, {}).values())
            if not xs:
                continue
            if c == "s1":
                tried = sum(len(e["notes"]) for e in xs)
                ok = sum(e["n_notes_accepted"] for e in xs)
                both = mean(e["noted_bridge"] and e["noted_answer"] for e in xs)
            elif c == "s2":
                tried = sum(len(e["writes"]) for e in xs)
                ok = sum(e["n_writes_accepted"] for e in xs)
                both = mean(e["wrote_hop1"] and e["wrote_hop2"] for e in xs)
            else:
                tried = ok = 0
                both = None
            L.append(f"| {names[c]} | {len(xs)} | {acc_cell(xs)} | "
                     f"{pct(mean(e['unknown'] for e in xs))} | {mean(e['n_tool_calls'] for e in xs):.2f} | "
                     f"{mean(e['_m']['searches'] for e in xs):.2f} | "
                     f"{(ok / len(xs)):.2f} | {pct((tried - ok) / tried) if tried else 'n/a'} | "
                     f"{pct(both) if both is not None else 'n/a'} | {pct(mean(e['finish'] == 'budget' for e in xs))} |")
        L.append("\n| contrast (paired) | n | Δ accuracy lenient (pp, 95% CI) | Δ accuracy strict (pp, 95% CI) | "
                 "Δ accuracy semantic (pp, 95% CI) |")
        L.append("|---|---|---|---|---|")
        for c1, c2, label in (("s0", "s0v", "told to check each fact vs search only"),
                              ("s0", "s1", "notes vs search only"), ("s0", "s2", "KB vs search only"),
                              ("s0v", "s1", "notes vs told to check (the record itself)"),
                              ("s0v", "s2", "KB vs told to check (the record itself)"),
                              ("s1", "s2", "KB vs notes (form of the record)")):
            qs = sorted(set(open_eps.get(c1, {})) & set(open_eps.get(c2, {})))
            if not qs:
                continue
            cells = []
            both = [open_eps[c1][q] for q in qs] + [open_eps[c2][q] for q in qs]
            for f in (lenient, strict, semantic):
                if f is semantic and not has_sem(both):
                    cells.append("–")
                    continue
                m, lo, hi = boot([f(open_eps[c2][q]) - f(open_eps[c1][q]) for q in qs])
                cells.append(f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
            L.append(f"| {c2} − {c1}: {label} | {len(qs)} | {cells[0]} | {cells[1]} | {cells[2]} |")
        s2 = list(open_eps.get("s2", {}).values())
        if s2:
            full = [e for e in s2 if e["wrote_hop1"] and e["wrote_hop2"]]
            part = [e for e in s2 if not (e["wrote_hop1"] and e["wrote_hop2"])]
            slot = mean(any(w["accepted"] and not w.get("on_chain") for w in e["writes"]) for e in s2)
            L.append(f"\ns2: accuracy when both chain facts were recorded {pct(mean(map(lenient, full)))} "
                     f"(n={len(full)}), otherwise {pct(mean(map(lenient, part)))} (n={len(part)}); "
                     f"episodes with an accepted write that is not a chain fact: {pct(slot)}.")

    # ================================================================== RQ2
    by = defaultdict(list)
    for e in eps:
        by[(e["rmode"], e["variant"], e["condition"])].append(e)
    rmodes = [r for r in ("R+", "R-") if any(k[0] == r for k in by)]
    conds = [c for c in list(CONDITIONS) if any(k[2] == c for k in by)]
    kb_conds = [c for c in conds if c not in OPEN]
    if kb_conds:
        L.append("\n## RQ2. Search behaviour when the KB is incomplete\n")
        L.append("Gap A: first-hop fact missing; B: answer-side fact missing; C: the first-hop relation is not in "
                 "the KB at all. s0 has no KB (under R+ it is the same episode for every gap type). "
                 "R-: the passages stating the missing fact are removed, so \"unknown\" is the right answer.\n")
        L.append("| R | gap | cond | n | accuracy | unknown | wrong answer | budget | searches | reads | "
                 "repeats / ep | kept going after the answer was visible (calls) | asked beyond the answer | "
                 "back to KB after the bridge |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        s0_plus = {e["qid"]: e for e in eps if e["condition"] == "s0" and e["rmode"] == "R+"}
        plus_open = {c: {e["qid"]: e for e in eps if e["condition"] == c and e["rmode"] == "R+"}
                     for c in ("s0", "s0v")}
        for rm in rmodes:
            for v in "ABC":
                for c in [c for c in conds if c in ("s0", "s0v") or c not in OPEN]:
                    xs = by[(rm, v, c)]
                    if not xs and c in ("s0", "s0v") and rm == "R+":
                        qids = {e["qid"] for cc in kb_conds for e in by[(rm, v, cc)]}
                        xs = [plus_open[c][q] for q in qids if q in plus_open[c]]
                    if not xs and c in ("s0", "s0v") and rm == "R-" and v == "C":
                        xs = by[(rm, "A", c)]          # C blocks the same passages as A
                    if not xs:
                        continue
                    seen = [e for e in xs if e["_m"]["answer_seen"]]
                    back = [e["_m"]["back_to_kb"] for e in xs if e["_m"]["back_to_kb"] is not None]
                    L.append(
                        f"| {rm} | {v} | {c} | {len(xs)} | {acc_cell(xs)} | "
                        f"{pct(mean(e['unknown'] for e in xs))} | "
                        f"{pct(mean((not lenient(e)) and not e['unknown'] for e in xs))} | "
                        f"{pct(mean(e['finish'] == 'budget' for e in xs))} | "
                        f"{mean(e['_m']['searches'] for e in xs):.2f} | {mean(e['_m']['reads'] for e in xs):.2f} | "
                        f"{mean(e['_m']['repeats'] for e in xs):.2f} | "
                        f"{(mean(e['_m']['kept_going'] for e in seen) or 0):.2f} | "
                        f"{pct(mean(e['_m']['asked_beyond'] for e in seen))} | "
                        f"{pct(mean(back)) if back and v in 'AC' else 'n/a'} |")

        L.append("\n### KB conditions against no KB (paired by question; pp or calls, 95% CI)\n")
        L.append("| R | gap | contrast | n | Δ accuracy | Δ unknown | Δ wrong answer | Δ searches | Δ accuracy (semantic) |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for rm in rmodes:
            for v in "ABC":
                base = ({e["qid"]: e for e in by[(rm, "A" if v == "C" else v, "s0")]} if rm == "R-" else s0_plus)
                for c in kb_conds:
                    cur = {e["qid"]: e for e in by[(rm, v, c)]}
                    qs = sorted(set(cur) & set(base))
                    if not qs:
                        continue
                    cells = []
                    for f, scale in ((lenient, 100), (lambda e: float(e["unknown"]), 100),
                                     (lambda e: float((not lenient(e)) and not e["unknown"]), 100),
                                     (lambda e: float(e["_m"]["searches"]), 1)):
                        m, lo, hi = boot([f(cur[q]) - f(base[q]) for q in qs])
                        cells.append(f"{scale * m:+.1f} [{scale * lo:+.1f}, {scale * hi:+.1f}]" if scale == 100
                                     else f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
                    pair = [cur[q] for q in qs] + [base[q] for q in qs]
                    if has_sem(pair):
                        m, lo, hi = boot([semantic(cur[q]) - semantic(base[q]) for q in qs])
                        cells.append(f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
                    else:
                        cells.append("–")
                    L.append(f"| {rm} | {v} | {c} − s0 | {len(qs)} | " + " | ".join(cells) + " |")

    # ================================================================== noise floor
    if a.repeat_dir and os.path.exists(os.path.join(a.repeat_dir, "episodes.jsonl")):
        rep = {(e["key"], e["condition"]): e for e in read_jsonl(os.path.join(a.repeat_dir, "episodes.jsonl"))}
        basee = {(e["key"], e["condition"]): e for e in eps}
        rows = []
        for c in conds:
            ks = [k for k in rep if k in basee and k[1] == c]
            if ks:
                rows.append(f"| {c} | {len(ks)} | {pct(mean(lenient(rep[k]) != lenient(basee[k]) for k in ks))} | "
                            f"{pct(mean(rep[k]['unknown'] != basee[k]['unknown'] for k in ks))} |")
        if rows:
            L.append("\n## Noise floor — the same instances run twice\n")
            L.append("| cond | n both | correct/wrong differs (%) | unknown differs (%) |")
            L.append("|---|---|---|---|")
            L += rows

    md = "\n".join(L) + "\n"
    with open(os.path.join(a.run_dir, "summary_rq.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
