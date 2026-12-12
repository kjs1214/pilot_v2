"""How the slot chain (5s, 5sn, 5c, 5cn) was used, from the records the runs already wrote (no model calls, CPU only).

Per model and condition, on the gap questions (NA, NB, NN):
  right            judged correct (semantic judge if run, else exact match / alias)
  unknown          answered "unknown"
  chain used       episodes with at least one kb_chain call; calls per episode
  all malformed    kb_chain was called but no slot was ever read (every call failed to parse)
  slots            what happened to each slot kb_chain saw: bound from the KB · bound from a passage · not found
                   · subject refused · object not a variable · subject variable unbound · budget
  any refused      episodes with at least one refused slot
  finish           how the episodes ended
--examples N prints N wrongly answered gap episodes per model and condition: the slots, what happened to them,
the answer, and the start of the agent's first replies (to see whether it wrote the chain at all).

usage: python scripts/chain_stats.py RUNS_DIR [--sub trainkb_unfiltered] [--conds 5s,5sn] [--examples 3] [--out FILE]
  e.g. python scripts/chain_stats.py runs --sub trainkb_heldout --conds 5c,5cn   (DESIGN 13.13)
"""
import argparse, glob, json, os
from collections import Counter

GAPS = ("NA", "NB", "NN")
STATUS = (("exists", "KB"), ("added", "passage"), ("not_found", "not found"), ("refused_subject", "subject refused"),
          ("refused_object", "object not ?var"), ("unbound_subject", "?var unbound"), ("budget", "budget"))


def jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def pct(a, b):
    return f"{100 * a / b:.0f}" if b else "—"


def episodes(d, sub, conds):
    base = os.path.join(d, sub)
    sem = {(r["key"], r["condition"]): r["sem"] for r in jsonl(os.path.join(base, "semantic.jsonl"))}
    hv = os.path.join(base, "heldout_verify.json")
    keep = set(json.load(open(hv))["qids"]) if (sub == "trainkb" and os.path.exists(hv)) else None
    seen, out = set(), []
    for e in jsonl(os.path.join(base, "episodes.jsonl")):
        if e.get("condition") not in conds or e.get("variant") not in GAPS or e.get("rmode", "R+") != "R+":
            continue
        if keep is not None and e["qid"] not in keep:
            continue
        k = (e["key"], e["condition"])
        if k in seen:
            continue
        seen.add(k)
        e["right"] = bool(sem[k]) if k in sem else bool(e.get("em")) or bool(e.get("alias"))
        out.append(e)
    return out


def first_replies(e, n=2, chars=300):
    msgs = [m for m in (e.get("messages") or e.get("answer_messages") or []) if m.get("role") == "assistant"]
    out = []
    for m in msgs[:n]:
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
        c = (c or "").replace("\n", " ⏎ ")
        out.append(c[:chars] + ("…" if len(c) > chars else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--sub", default="trainkb_unfiltered")
    ap.add_argument("--conds", default="5s,5sn")
    ap.add_argument("--examples", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    conds = a.conds.split(",")
    L = [f"# How the slot chain was used ({a.sub}, gap questions)", "",
         "| model | cond | n | right | unknown | chain used | kb_chain calls / ep | all malformed | slots: "
         + " · ".join(x for _, x in STATUS) + " | any refused | finish |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    ex = []
    for d in sorted(glob.glob(os.path.join(a.runs, "*-w18"))):
        eps = episodes(d, a.sub, conds)
        tag = os.path.basename(d)
        for c in conds:
            es = [e for e in eps if e["condition"] == c]
            if not es:
                continue
            n = len(es)
            calls = [int((e.get("calls") or {}).get("kb_chain", 0)) for e in es]
            used = sum(x > 0 for x in calls)
            malformed = sum(x > 0 and not e.get("chain") for x, e in zip(calls, es))
            st = Counter(s.get("status") for e in es for s in (e.get("chain") or []))
            ns = sum(st.values())
            refused = sum(any(str(s.get("status", "")).startswith("refused") for s in (e.get("chain") or [])) for e in es)
            fin = Counter(e.get("finish") for e in es)
            L.append(f"| {tag} | {c} | {n} | {pct(sum(e['right'] for e in es), n)} | "
                     f"{pct(sum(bool(e.get('unknown')) for e in es), n)} | {pct(used, n)} | "
                     f"{sum(calls) / n:.2f} | {pct(malformed, n)} | "
                     + " · ".join(pct(st[k], ns) for k, _ in STATUS)
                     + f" | {pct(refused, n)} | " + ", ".join(f"{k} {pct(v, n)}" for k, v in fin.most_common(3)) + " |")
            if a.examples:
                wrong = [e for e in es if not e["right"]][:a.examples]
                for e in wrong:
                    ex += [f"### {tag} · {c} · {e['variant']} · {e['qid']}",
                           f"- Q: {e.get('question')}", f"- gold: {e.get('gold')} · answer: {e.get('prediction')!r} "
                           f"· finish: {e.get('finish')} · calls: {e.get('calls')}"]
                    for s in (e.get("chain") or []):
                        ex.append(f"  - slot {s.get('slot')}: [{s.get('subject')} | {s.get('relation')} | "
                                  f"{s.get('variable')}] → {s.get('status')}" + (f" = {s.get('value')}" if s.get("value") else ""))
                    if not e.get("chain"):
                        ex.append("  - (no slot was read)")
                    for i, r in enumerate(first_replies(e), 1):
                        ex.append(f"  - reply {i}: {r}")
                    ex.append("")
    L += ["", "Slots: % of all slots kb_chain saw. Malformed: kb_chain called, no slot ever parsed. "
              "Finish: the three most common ways the episodes ended."]
    if ex:
        L += ["", "## Wrongly answered examples", ""] + ex
    text = "\n".join(L)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
