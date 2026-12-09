"""Fill as a procedure (conditions 4, 4u, 4p) next to the earlier conditions, on the train-only KB.

python scripts/fill_report.py runs/qwen3-32b-w18 [runs/<other>-w18 ...] [--method 4] [--baseline 2r]
    [--conds 1,2,2r,2ra,3,G,4p,4u,4] [--trainkb-data-dir data_wiki18_trainkb] [--out runs/fill_summary.md]
Reads <run>/trainkb/episodes.jsonl and semantic.jsonl (scripts/run_trainkb.py, scripts/rescore.py), writes
<run>/trainkb/summary_fill.md and prints it.

Same questions: every number is on the questions that have an episode under EVERY condition of --conds that
ran in all four categories (the earlier conditions ran on 300 questions per category, scripts/fill.sh runs
the first 100 of them). Whole KB: the four categories weighted by how often they occur among the prepared
dev questions (trainkb_stats.json), as in trainkb_report.py.

Accuracy: the judge's semantic score when every compared episode has one, else lenient for all of them.
Costs per question:
  tool calls     KB lookups + searches + reads + calls that were refused. Every search made inside kb_fill
                 is one tool call (a kb_fill that searches three times counts three). kb_add is free, as before.
  searches       search, find and the searches inside kb_fill
  model calls    the agent's turns + the reading step of kb_fill (one per search) + the triple checks
  prompt kchars  characters of all prompts of those model calls, in thousands (roughly 4 characters a token)

The criterion was fixed before the first run (main model, whole KB, same questions; scripts/fill.sh):
  GO       method - baseline: accuracy >= +5.0 pp AND tool calls <= +1.00 per question
  STOP     accuracy < +3.0 pp
  DISCUSS  anything else
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import behavior as B  # noqa: E402
import cause_report as CR  # noqa: E402
import trainkb_report as T  # noqa: E402
from kbgap.searchr1_em import em_check  # noqa: E402

ALL_CATS = T.ALL_CATS
GO_ACC, STOP_ACC, GO_CALLS = 5.0, 3.0, 1.0          # pp, pp, tool calls per question
DEFAULT_CONDS = "1,2,2r,2ra,3,G,4p,4u,4"
LABEL = {
    "1": "KB only", "2": "+ search", "2r": "+ \"go back to the KB\" in the rules",
    "2ra": "+ that sentence on every search result", "2s": "+ \"stay with the passages\"",
    "3": "+ write back by rule (checked kb_add)", "G": "fill from the model's memory, no search",
    "4p": "named fact -> passages (find)", "4u": "named fact -> KB line, unchecked",
    "4": "named fact -> KB line, checked (kb_fill)",
}
MISSING = {"NA": (1,), "NB": (2,), "NN": (1, 2)}     # chain facts the train-only KB lacks, by category
pct, mean = CR.pct, CR.mean


def prompt_chars(msgs) -> int:
    """Characters of every prompt the agent's own turns were given (the transcript grows turn by turn)."""
    total = seen = 0
    for m in msgs:
        if m["role"] == "assistant":
            total += seen
        seen += len(m["content"])
    return total


def load(run_dir, conds, S, by_gold):
    d = os.path.join(run_dir, "trainkb")
    sem = CR.load_scores(os.path.join(d, "semantic.jsonl"), "sem") or {}
    want, eps = set(conds), []
    with open(os.path.join(d, "episodes.jsonl"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            if e["condition"] not in want or "cat" not in e:
                continue
            msgs = e.get("messages") or []
            acts = B.actions(e)
            e["_turns"] = e.get("n_turns") or sum(m["role"] == "assistant" for m in msgs)
            e["_llm"] = e["_turns"] + (e.get("fill_llm_calls") or 0) + (e.get("judge_calls") or 0)
            e["_chars"] = (e.get("chars_in") or prompt_chars(msgs)) / 1000.0
            e["_searches"] = sum(n == "search" for n, _, _ in acts) + (e.get("fill_searches") or 0)
            golds, _, _ = S.gold_for(e, by_gold)
            pred = S.answer_of(e)
            e["_em"] = float(em_check(pred, golds)) if pred is not None else 0.0
            e["_sem"] = sem.get((e["key"], e["condition"]))
            # what the agent did right after kb_fill added a fact: (which chain fact, next move)
            fills = [x for x in (e.get("fills") or []) if x.get("tool") == "kb_fill"]
            done = [(i, a) for i, (n, a, o) in enumerate(acts) if n == "kb_fill" and o.startswith("Observation:")]
            after = []
            for x, (i, _) in zip(fills, done):
                if x["result"] != "added":
                    continue
                nxt = acts[i + 1] if i + 1 < len(acts) and acts[i + 1][2].startswith("Observation:") else None
                if nxt is None:
                    kind = "answer"
                elif nxt[0] == "kb_lookup" and B.same(CR.entity_of(nxt[1]), x["object"]):
                    kind = "lookup"
                elif nxt[0] == "kb_fill" and B.same(str(nxt[1].get("subject") or ""), x["object"]):
                    kind = "fill"
                else:
                    kind = "other"
                after.append((x.get("hop"), kind))
            e["_after"] = after
            e.pop("messages", None)
            eps.append(e)
    return eps


def boot_whole(d, weights, b=2000):
    """(mean, lo, hi) of the weighted mean of per-question values d[cat], resampled within each category."""
    rnd = random.Random(0)
    m = sum(weights[c] * mean(d[c]) for c in ALL_CATS)
    ms = sorted(sum(weights[c] * mean(rnd.choice(d[c]) for _ in d[c]) for c in ALL_CATS) for _ in range(b))
    return m, ms[int(0.025 * b)], ms[int(0.975 * b)]


def ci_cell(t, scale=100.0, digits=1):
    return "–" if t is None else f"{scale * t[0]:+.{digits}f} [{scale * t[1]:+.{digits}f}, {scale * t[2]:+.{digits}f}]"


def verdict(d_acc, d_calls):
    """The pre-set rule. d_acc in pp, d_calls in tool calls per question (method - baseline, whole KB)."""
    if d_acc >= GO_ACC and d_calls <= GO_CALLS:
        return "GO"
    if d_acc < STOP_ACC:
        return "STOP"
    return "DISCUSS"


def report(run_dir, conds, method, baseline, S, by_gold, weights):
    name = os.path.basename(run_dir.rstrip("/"))
    eps = load(run_dir, conds, S, by_gold)
    by = defaultdict(dict)                      # (cat, cond) -> {qid: episode}
    for e in eps:
        by[(e["cat"], e["condition"])][e["qid"]] = e
    model = Counter(e.get("model", "?") for e in eps).most_common(1)[0][0] if eps else "?"
    L = [f"# Fill as a procedure — {name} ({model})\n"]
    ran = [c for c in conds if all(by.get((cat, c)) for cat in ALL_CATS)]
    partial = [c for c in conds if c not in ran and any(by.get((cat, c)) for cat in ALL_CATS)]
    out = {"name": name, "verdict": None}
    if method not in ran or baseline not in ran:
        L.append(f"No comparison: condition {method if method not in ran else baseline} has no episodes in every "
                 f"category (conditions with episodes in all four: {', '.join(ran) or 'none'}).")
        return "\n".join(L) + "\n", out
    common = {cat: sorted(set.intersection(*[set(by[(cat, c)]) for c in ran])) for cat in ALL_CATS}
    if any(not common[cat] for cat in ALL_CATS):
        L.append("No comparison: the conditions share no question in " +
                 ", ".join(cat for cat in ALL_CATS if not common[cat]) + ".")
        return "\n".join(L) + "\n", out
    w = weights or {c: 1 / len(ALL_CATS) for c in ALL_CATS}
    rows = {c: {cat: [by[(cat, c)][q] for q in common[cat]] for cat in ALL_CATS} for c in ran}
    every = [e for c in ran for cat in ALL_CATS for e in rows[c][cat]]
    use_sem = all(e["_sem"] is not None for e in every)
    acc = (lambda e: e["_sem"]) if use_sem else B.lenient                   # noqa: E731
    n_sem = sum(e["_sem"] is not None for e in every)

    def whole(c, f):
        return sum(w[cat] * mean(f(e) for e in rows[c][cat]) for cat in ALL_CATS)

    def delta(c2, c1, f):
        return boot_whole({cat: [f(a) - f(b) for a, b in zip(rows[c2][cat], rows[c1][cat])] for cat in ALL_CATS}, w)

    L.append("Train-only KB (no dev fact in it, nothing deleted). Same questions in every row: "
             + ", ".join(f"{cat} {len(common[cat])}" for cat in ALL_CATS) + " (the questions that have an episode "
             "under every condition listed). Whole KB: the categories weighted "
             + (", ".join(f"{cat} {pct(w[cat])}%" for cat in ALL_CATS) if weights else
                "EQUALLY (trainkb_stats.json was not found: not the weights of the criterion)") + ".")
    L.append("Accuracy: " + ("the judge's semantic score." if use_sem else
                             f"LENIENT (semantic scores exist for {n_sem} of {len(every)} episodes only; "
                             "run the rescore stage and report again).")
             + (f" Not in every category, left out: {', '.join(partial)}." if partial else "") + "\n")

    # ------------------------------------------------------------------ 1 accuracy and cost
    L.append("## 1. Accuracy and cost per question\n")
    L.append("| cond | what the agent has | NP | NA | NB | NN | whole KB | whole KB: Search-R1 EM | unknown | wrong | "
             "tool calls | searches | model calls | prompt kchars |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    unknown = lambda e: float(bool(e["unknown"]))                            # noqa: E731
    wrong = lambda e: float(not acc(e) and not e["unknown"])                 # noqa: E731
    for c in ran:
        L.append(f"| {c} | {LABEL.get(c, '')} | "
                 + " | ".join(pct(mean(acc(e) for e in rows[c][cat])) for cat in ALL_CATS)
                 + f" | **{pct(whole(c, acc))}** | {pct(whole(c, lambda e: e['_em']))} | {pct(whole(c, unknown))} | "
                 f"{pct(whole(c, wrong))} | {whole(c, lambda e: float(e['n_tool_calls'])):.2f} | "
                 f"{whole(c, lambda e: float(e['_searches'])):.2f} | {whole(c, lambda e: float(e['_llm'])):.2f} | "
                 f"{whole(c, lambda e: e['_chars']):.1f} |")

    # ------------------------------------------------------------------ 2 differences
    pairs = [(method, baseline), (method, "2"), (method, "3"), (method, "4p"), (method, "4u"),
             ("4p", baseline), ("3", baseline), (baseline, "2")]
    pairs = [p for i, p in enumerate(pairs) if p[0] in ran and p[1] in ran and p[0] != p[1] and p not in pairs[:i]]
    L.append("\n## 2. Differences on the same questions (pp or per question, 95% CI)\n")
    L.append("| contrast | Δ whole KB accuracy | Δ whole KB Search-R1 EM | Δ tool calls | Δ model calls | "
             "Δ prompt kchars | Δ accuracy by category: NP / NA / NB / NN |")
    L.append("|---|---|---|---|---|---|---|")
    for c2, c1 in pairs:
        per = " / ".join(f"{100 * mean(acc(a) - acc(b) for a, b in zip(rows[c2][cat], rows[c1][cat])):+.1f}"
                         for cat in ALL_CATS)
        L.append(f"| {c2} − {c1} | {ci_cell(delta(c2, c1, acc))} | {ci_cell(delta(c2, c1, lambda e: e['_em']))} | "
                 f"{ci_cell(delta(c2, c1, lambda e: float(e['n_tool_calls'])), 1.0, 2)} | "
                 f"{ci_cell(delta(c2, c1, lambda e: float(e['_llm'])), 1.0, 2)} | "
                 f"{ci_cell(delta(c2, c1, lambda e: e['_chars']), 1.0, 1)} | {per} |")

    # ------------------------------------------------------------------ criterion
    d_acc = delta(method, baseline, acc)
    d_calls = delta(method, baseline, lambda e: float(e["n_tool_calls"]))
    a_pp = 100 * d_acc[0]
    v = verdict(a_pp, d_calls[0])
    if a_pp >= GO_ACC:
        why = f"accuracy {a_pp:+.1f} pp reaches the GO line (+{GO_ACC:.1f})"
    elif a_pp < STOP_ACC:
        why = f"accuracy {a_pp:+.1f} pp is below the STOP line (+{STOP_ACC:.1f})"
    else:
        why = f"accuracy {a_pp:+.1f} pp is between the STOP line (+{STOP_ACC:.1f}) and the GO line (+{GO_ACC:.1f})"
    why += (f"; tool calls {d_calls[0]:+.2f} per question, "
            + ("within" if d_calls[0] <= GO_CALLS else "ABOVE") + f" the limit (+{GO_CALLS:.2f})")
    L.append("\n## 3. The criterion fixed before the first run\n")
    L.append(f"{method} − {baseline}, whole KB, same questions: accuracy {ci_cell(d_acc)} pp, "
             f"tool calls {ci_cell(d_calls, 1.0, 2)} per question.")
    L.append(f"GO: accuracy ≥ +{GO_ACC:.1f} pp and tool calls ≤ +{GO_CALLS:.2f}. STOP: accuracy < +{STOP_ACC:.1f} pp. "
             "DISCUSS: anything else. The rule reads the point estimates; the intervals are for the reader.")
    flags = ([] if use_sem else ["accuracy is lenient, not the judge's score"]) + \
            ([] if weights else ["the categories are weighted equally, not by how often they occur"])
    L.append(f"\n**VERDICT ({name}): {v}** — {why}." + (f" Provisional: {'; '.join(flags)}." if flags else ""))
    out.update(verdict=v, d_acc=d_acc, d_calls=d_calls, base=whole(baseline, acc), meth=whole(method, acc),
               n=sum(len(common[cat]) for cat in ALL_CATS), provisional=bool(flags))

    # ------------------------------------------------------------------ 4-7 inside kb_fill
    fill_conds = [c for c in ran if any(x.get("tool") == "kb_fill" for cat in ALL_CATS for e in rows[c][cat]
                                        for x in e.get("fills") or [])]
    if fill_conds:
        L.append("\n## 4. kb_fill, call by call\n")
        L.append("\"added at search 1 / 2 / 3\": share of the added facts by the search that found them (the plain "
                 "\"subject relation\", the fact as a question, the subject alone).\n")
        L.append("| cond | category | questions | with a kb_fill call | kb_fill calls / question | searches / call | "
                 "added | already in the KB | not found | repeated | malformed or out of budget | "
                 "added at search 1 / 2 / 3 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in fill_conds:
            for cat in ALL_CATS:
                xs = rows[c][cat]
                fs = [x for e in xs for x in e.get("fills") or [] if x.get("tool") == "kb_fill"]
                res = Counter(x["result"] for x in fs)
                at = Counter(len(x["tries"]) for x in fs if x["result"] == "added")
                share = lambda k: pct(k / len(fs)) if fs else "–"            # noqa: E731
                L.append(f"| {c} | {cat} | {len(xs)} | {pct(mean(bool(e.get('fills')) for e in xs))} | "
                         f"{len(fs) / len(xs):.2f} | "
                         + (f"{mean(len(x['tries']) for x in fs):.2f}" if fs else "–")
                         + f" | {share(res['added'])} | {share(res['exists'])} | {share(res['not_found'])} | "
                         f"{share(res['repeat'])} | {share(res['malformed'] + res['budget'])} | "
                         + (" / ".join(pct(at[k] / res["added"]) for k in (1, 2, 3)) if res["added"] else "–") + " |")

        L.append("")
        for c in [k for k in ran if k in fill_conds or k == "4p"]:
            xs = [e for cat in ALL_CATS for e in rows[c][cat]]
            fin = Counter(e.get("finish") for e in xs)
            own = {"kb_lookup", "find", "read"} if c == "4p" else {"kb_lookup", "kb_fill"}
            other = mean(sum(v for k, v in (e.get("calls") or {}).items() if k not in own) for e in xs)
            L.append(f"How the conversations of {c} ended: answer {pct(fin['answer'] / len(xs))}%, tool budget "
                     f"{pct(fin['budget'] / len(xs))}%, format errors {pct(fin['format'] / len(xs))}%, context "
                     f"{pct(fin['context'] / len(xs))}%. Per question: {mean(e.get('format_errors', 0) for e in xs):.2f} "
                     f"format errors, {other:.2f} calls to a tool the condition does not have.")

        L.append("\n## 5. The chain facts the KB lacks: named, found, added\n")
        L.append("Per question. \"named\": some kb_fill call was about that fact (the second fact of NN can only be "
                 "named once the first is known). \"a source passage retrieved\": among the passages kb_fill retrieved "
                 "for it was one judged at selection to state the fact (other passages may state it too). The last "
                 "three columns are shares of the questions that named the fact.\n")
        L.append("| cond | category | missing fact | questions | named | a source passage retrieved | added | "
                 "added with the right value | added with another value |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for c in fill_conds:
            for cat, hops in MISSING.items():
                for h in hops:
                    xs = rows[c][cat]
                    per = [[x for x in e.get("fills") or [] if x.get("tool") == "kb_fill" and x.get("hop") == h]
                           for e in xs]
                    named = [fs for fs in per if fs]
                    src = [any(x.get("src_retrieved") for x in fs) for fs in named
                           if any(x.get("src_retrieved") is not None for x in fs)]
                    added = [[x for x in fs if x["result"] == "added"] for fs in named]
                    L.append(f"| {c} | {cat} | {'first' if h == 1 else 'second'} | {len(xs)} | "
                             f"{pct(len(named) / len(xs))} | {pct(mean(src)) if src else '–'} | "
                             + (f"{pct(mean(bool(a) for a in added))} | "
                                f"{pct(mean(any(x.get('correct') for x in a) for a in added))} | "
                                f"{pct(mean(any(x.get('correct') is False for x in a) for a in added))}"
                                if named else "– | – | –") + " |")

        L.append("\n## 6. Every search inside kb_fill: what came of it\n")
        L.append("| cond | searches | no passage came back | the model said none | pick refused: no such passage | "
                 "refused: names not in the passage | refused: the judge says not stated | added | "
                 "reply without a <found> tag |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for c in fill_conds:
            ts = [t for cat in ALL_CATS for e in rows[c][cat] for x in e.get("fills") or []
                  if x.get("tool") == "kb_fill" for t in x["tries"]]
            vd = Counter(t["verdict"] for t in ts)
            share = lambda k: pct(k / len(ts)) if ts else "–"                # noqa: E731
            L.append(f"| {c} | {len(ts)} | {share(vd['no_passages'])} | {share(vd['none'])} | {share(vd['no_passage'])} | "
                     f"{share(vd['not_in_passage'])} | {share(vd['not_stated'])} | {share(vd['added'])} | "
                     f"{share(sum(t.get('tagged') is False for t in ts))} |")

        L.append("\n## 7. Right after kb_fill added a fact, the agent ...\n")
        L.append("First fact (the bridge): the next step is in the KB. Second fact: it is the answer.\n")
        L.append("| cond | added fact | n | looked the new entity up in the KB | called kb_fill about it | "
                 "answered | something else |")
        L.append("|---|---|---|---|---|---|---|")
        for c in fill_conds:
            for h in (1, 2):
                ks = Counter(k for cat in ALL_CATS for e in rows[c][cat] for hop, k in e["_after"] if hop == h)
                n = sum(ks.values())
                if n:
                    L.append(f"| {c} | {'first' if h == 1 else 'second'} | {n} | "
                             + " | ".join(pct(ks[k] / n) for k in ("lookup", "fill", "answer", "other")) + " |")

        # ---------------------------------------------------------------- samples (the method only)
        if method in fill_conds:
            def gold_of(x, e):
                return ((e.get("t1") if x.get("hop") == 1 else e.get("t2")) or [None, None, None])[2]

            def tries_of(x, e):
                head = (f"- [{e['cat']}] {x['subject']} | {x['relation']} | ?   gold: {gold_of(x, e)!r}   "
                        f"result: {x['result']}" + (f" {x['object']!r}" if x.get("object") else ""))
                body = [f"    search {k}: {t['query']!r} -> {t['verdict']}"
                        + (f"   picked {t.get('value')!r} in P{t.get('passage_id')}" if t.get("value") else "")
                        + (f"   reply: {' '.join(str(t.get('reply') or '').split())[-160:]!r}"
                           if t["verdict"] in ("none", "no_passage") else "")
                        for k, t in enumerate(x["tries"], start=1)]
                return [head] + body
            pool = [(x, e) for cat in ALL_CATS for e in rows[method][cat] for x in e.get("fills") or []
                    if x.get("tool") == "kb_fill" and x.get("hop")]
            kinds = (("a source passage was retrieved, nothing was added",
                      lambda x, e: x.get("src_retrieved") and x["result"] in ("not_found", "budget")),
                     ("the check refused a pick that had the gold value",
                      lambda x, e: any(t["verdict"] in ("not_stated", "not_in_passage")
                                       and B.same(t.get("value"), gold_of(x, e)) for t in x["tries"])),
                     ("a fact was added with another value than the gold one",
                      lambda x, e: x["result"] == "added" and x.get("correct") is False))
            L.append(f"\n## 8. Examples from condition {method} (up to 3 of each kind)\n")
            for title, f in kinds:
                hit = [(x, e) for x, e in pool if f(x, e)]
                L.append(f"{title}: {len(hit)} kb_fill calls")
                for x, e in hit[:3]:
                    L += tries_of(x, e)
    return "\n".join(L) + "\n", out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories, e.g. runs/qwen3-32b-w18 (the first is the main model)")
    ap.add_argument("--conds", default=DEFAULT_CONDS)
    ap.add_argument("--method", default="4")
    ap.add_argument("--baseline", default="2r")
    ap.add_argument("--flashrag", default=os.path.join("data", "flashrag", "2wikimultihopqa", "dev.jsonl"))
    ap.add_argument("--trainkb-data-dir", default="data_wiki18_trainkb")
    ap.add_argument("--out", default=None, help="write every page and the cross-model table here")
    a = ap.parse_args()
    conds = [c.strip() for c in a.conds.split(",") if c.strip()]
    for c in (a.baseline, a.method):
        if c not in conds:
            conds.append(c)
    paths = [r for r in a.runs if os.path.exists(os.path.join(r, "trainkb", "episodes.jsonl"))]
    for r in a.runs:
        if r not in paths:
            print(f"[fill] no episodes in {r}/trainkb (skipped)")
    if not paths:
        raise SystemExit("no train-only-KB runs found")
    S, by_gold = T.load_gold(a.flashrag)
    weights = T.load_weights(a.trainkb_data_dir)
    pages, rows = [], []
    for r in paths:
        md, o = report(r, conds, a.method, a.baseline, S, by_gold, weights)
        with open(os.path.join(r, "trainkb", "summary_fill.md"), "w", encoding="utf-8") as f:
            f.write(md)
        print(md)
        pages.append(md)
        if o["verdict"]:
            rows.append(f"| {o['name']} | {o['n']} | {pct(o['base'])} | {pct(o['meth'])} | {ci_cell(o['d_acc'])} | "
                        f"{ci_cell(o['d_calls'], 1.0, 2)} | {o['verdict']}{' (provisional)' if o['provisional'] else ''} |")
    table = ""
    if rows:
        table = "\n".join([
            f"# Fill as a procedure — across models ({a.method} against {a.baseline}, whole KB, same questions)\n",
            f"The criterion was fixed for the main model ({os.path.basename(paths[0].rstrip('/'))}); the other rows "
            "apply the same rule for reference.\n",
            f"| model | questions | {a.baseline} | {a.method} | Δ accuracy (pp, 95% CI) | Δ tool calls (95% CI) | rule |",
            "|---|---|---|---|---|---|---|"] + rows) + "\n"
        print(table)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(table + "\n" + "\n".join(pages))
        print(f"[fill] wrote {a.out}")


if __name__ == "__main__":
    main()
