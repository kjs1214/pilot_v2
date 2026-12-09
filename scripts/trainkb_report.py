"""Train-only KB: does the agent use the KB the same way when no fact was deleted on purpose?

python scripts/trainkb_report.py runs/qwen3-32b-w18 [runs/<other>-w18 ...] [--out runs/trainkb_summary.md]
Reads <run>/trainkb/ (scripts/run_trainkb.py), writes <run>/trainkb/summary_trainkb.md and
<run>/trainkb/searchr1_em.jsonl, and prints one page per model plus a table across models.

The KB is built from the 2Wiki train split alone; the questions are dev chain questions
X --r1--> D --r2--> Y, grouped by what that KB happens to contain:
  NP  both chain facts are in the KB                     (nothing missing; compare with 0s)
  NA  the first-hop fact is missing, the second is there  (compare with gaps A and C)
  NB  the first-hop fact is there, the second is missing
  NN  both are missing                                    (going back to the KB finds nothing)
Conditions: 2 (the base rule), 2r ("go back to the KB" in the rules), 2s ("stay with the passages"),
2rt (the 2r sentence appended once to the first search or read result that shows D: the run knows the
moment), 2ra (the 2r sentence appended to every search and read result: nothing about the question is used).
What the agent did after a passage showed the bridge D is classified as in scripts/cause_report.py:
  KB            looked D up in the KB
  searched on   no such lookup, at least one more search
  answered      no further search and no such lookup
D is recognised under its KB name or its Wikipedia page title (the passages use the page title; the
train-only KB does not know every title as an alias). summary_cause.md matches the KB name only.
Accuracy: lenient (exact / contains / same entity), Search-R1 EM (FlashRAG golden answers) and the
judge's semantic score when <run>/trainkb/semantic.jsonl exists.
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
from kbgap.pipeline import read_jsonl  # noqa: E402
from kbgap.searchr1_em import em_check  # noqa: E402

CAT_NAME = {"NP": "NP both facts in the KB", "NA": "NA first-hop fact missing", "NB": "NB second-hop fact missing",
            "NN": "NN both facts missing"}
X_NAME = {"absent": "X is not in the KB at all", "no_subject": "X is known only as an object",
          "other_facts": "X has other facts"}
PATHS = ("kb", "search", "answer", "other")
CONTRASTS = [("2r", "2"), ("2s", "2"), ("2r", "2s"), ("2rt", "2"), ("2rt", "2r"),
             ("2ra", "2"), ("2ra", "2r"), ("2ra", "2rt")]
ALL_CATS = ("NP", "NA", "NB", "NN")
pct, mean = CR.pct, CR.mean


def load_weights(data_dir):
    """Share of the prepared dev questions in each category (trainkb_stats.json of scripts/prepare_trainkb.py):
    how often each kind of gap occurs in the train-only KB. None if the file is not there."""
    try:
        with open(os.path.join(data_dir, "trainkb_stats.json"), encoding="utf-8") as f:
            n = json.load(f)["prepared"]
        total = sum(n[c] for c in ALL_CATS)
        return {c: n[c] / total for c in ALL_CATS}
    except Exception as e:  # noqa: BLE001
        print(f"[trainkb] no category counts in {data_dir} ({type(e).__name__}: {e}): no whole-KB numbers")
        return None


def whole(by, cond, weights, f):
    """Mean of f over the whole KB: the category means weighted by how often the categories occur.
    None unless the condition ran in every category."""
    if not weights or any(not by.get((c, cond)) for c in ALL_CATS):
        return None
    return sum(weights[c] * mean(f(e) for e in by[(c, cond)]) for c in ALL_CATS)


def whole_delta(by, c2, c1, weights, f, scale=100.0, digits=1, b=2000):
    """c2 - c1 over the whole KB on the same questions (resampled within each category); "–" if a
    category is missing in one of the two."""
    if not weights:
        return "–"
    d = {}
    for c in ALL_CATS:
        x = {e["qid"]: e for e in by.get((c, c2), [])}
        y = {e["qid"]: e for e in by.get((c, c1), [])}
        d[c] = [f(x[q]) - f(y[q]) for q in sorted(set(x) & set(y))]
        if not d[c]:
            return "–"
    rnd = random.Random(0)
    m = sum(weights[c] * mean(d[c]) for c in ALL_CATS)
    ms = sorted(sum(weights[c] * mean(rnd.choice(d[c]) for _ in d[c]) for c in ALL_CATS) for _ in range(b))
    lo, hi = ms[int(0.025 * b)], ms[int(0.975 * b)]
    return f"{scale * m:+.{digits}f} [{scale * lo:+.{digits}f}, {scale * hi:+.{digits}f}]"


def load_gold(path):
    """FlashRAG golden answers by question text; {} if the file cannot be had (then the 2Wiki answer alone)."""
    try:
        import score_searchr1 as S
        return S, S.load_gold(S.flashrag_path(path))
    except Exception as e:  # noqa: BLE001
        print(f"[trainkb] no FlashRAG golden answers ({type(e).__name__}: {e}); Search-R1 EM uses the 2Wiki answer only")
        import score_searchr1 as S
        return S, {}


def path_of(e, d_names, x_names):
    """(what the agent did after a passage showed D or None, looked D up at any point, searches).
    Same rules as cause_report.classify, with D (and X) recognised under every given name."""
    acts = B.actions(e)
    d_keys = [k for k in (B.key(n) for n in d_names) if k]

    def is_d(ent):
        return any(B.same(ent, n) for n in d_names)
    lookup = any(n == "kb_lookup" and is_d(CR.entity_of(a)) for n, a, _ in acts)
    searches = sum(n == "search" for n, _, _ in acts)
    at = next((i for i, (n, _, o) in enumerate(acts)
               if n in ("search", "read") and any(k in B.key(o) for k in d_keys)), None)
    if at is None:
        return None, lookup, searches
    other = searched = False
    for n, a, obs in acts[at + 1:]:
        if n == "kb_lookup":
            ent = CR.entity_of(a)
            if is_d(ent):
                return "kb", lookup, searches
            if not (any(B.same(ent, x) for x in x_names) or set(x_names) & CR.kb_subjects(obs)):
                other = True            # some other entity (a second look at X is not counted as one)
        elif n == "search":
            searched = True
    if other:
        return "other", lookup, searches
    return ("search" if searched else "answer"), lookup, searches


def load_run(run_dir, S, by_q):
    d = os.path.join(run_dir, "trainkb")
    sem = CR.load_scores(os.path.join(d, "semantic.jsonl"), "sem") or {}
    eps = []
    with open(os.path.join(d, "episodes.jsonl"), encoding="utf-8") as f, \
            open(os.path.join(d, "searchr1_em.jsonl"), "w", encoding="utf-8") as out:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            acts = B.actions(e)
            if e.get("fact_hop") == 1:
                e["_path"], e["_lookup"], e["_searches"] = path_of(
                    e, [e["gold_fill"], e.get("title1")], [e["gap"][0], e.get("title0")])
                d_keys = [k for k in (B.key(n) for n in (e["gold_fill"], e.get("title1"))) if k]
                e["_at"] = next((i for i, (n, _, o) in enumerate(acts)
                                 if n in ("search", "read") and any(k in B.key(o) for k in d_keys)), None)
            else:
                e["_path"], e["_lookup"], e["_at"] = None, None, None
                e["_searches"] = sum(n == "search" for n, _, _ in acts)
            e["_searches"] += e.get("fill_searches") or 0        # searches made inside kb_fill / by find (conditions 4*)
            results = [o for n, _, o in acts if n in ("search", "read") and o.startswith("Observation:")]
            e["_results"], e["_noted"] = len(results), sum("\n\nNote: " in o for o in results)
            golds, _, _ = S.gold_for(e, by_q)
            pred = S.answer_of(e)
            e["_em"] = float(em_check(pred, golds)) if pred is not None else 0.0
            e["_sem"] = sem.get((e["key"], e["condition"]))
            out.write(json.dumps({"key": e["key"], "condition": e["condition"], "answer": pred, "em": e["_em"],
                                  "n_gold": len(golds)}, ensure_ascii=False) + "\n")
            e.pop("messages", None)
            eps.append(e)
    return eps


def best(e):
    """The judge's semantic score when the episode has one, else lenient."""
    return e["_sem"] if e["_sem"] is not None else B.lenient(e)


def sem_cell(xs):
    return pct(mean(e["_sem"] for e in xs)) if xs and all(e["_sem"] is not None for e in xs) else "–"


def ci(vals, scale=100.0, digits=1):
    if not vals:
        return "–"
    m, lo, hi = B.boot(vals)
    return f"{scale * m:+.{digits}f} [{scale * lo:+.{digits}f}, {scale * hi:+.{digits}f}]"


def constructed(run_dir, titles):
    """The same measures on the constructed gaps of the main run (R+, gaps A and C pooled), if it is there.
    titles: instance key -> (page title of X, page title of D), so that D is matched as it is here."""
    path = os.path.join(run_dir, "pilot", "episodes.jsonl")
    if not os.path.exists(path):
        return None
    em = CR.load_scores(os.path.join(run_dir, "pilot", "searchr1_em.jsonl"), "em") or {}
    out = defaultdict(lambda: {"n": 0, "shown": 0, "kb": 0, "lookup": 0, "em": []})
    with open(path, encoding="utf-8") as f:
        for line in f:
            if '"rmode": "R+"' not in line or not any(f'"condition": "{c}"' in line for c in ("0s", "2", "2r")):
                continue                     # cheap pre-filter: most lines are other conditions
            e = json.loads(line)
            c = e["condition"]
            if c not in ("0s", "2", "2r") or e["variant"] not in ("A", "C") or e["rmode"] != "R+":
                continue
            o = out[c]
            o["n"] += 1
            t0, t1 = titles.get(e["key"], (None, None))
            p, lk, _ = path_of(e, [e["gold_fill"], t1], [e["gap"][0], t0])
            o["lookup"] += lk
            o["shown"] += p is not None
            o["kb"] += p == "kb"
            v = em.get((e["key"], c))
            if v is not None:
                o["em"].append(v)
    return out


def whole_section(by, weights):
    """Section 5: the four categories put together, weighted by how often they occur."""
    conds = [c for c in sorted({k[1] for k in by}) if all(by.get((cat, c)) for cat in ALL_CATS)]
    if not weights or not conds:
        return []
    em = lambda e: e["_em"]                                    # noqa: E731
    calls = lambda e: float(e["n_tool_calls"])                 # noqa: E731
    L = ["\n## 5. The KB as a whole (%)\n",
         "The four categories weighted by how often they occur among the prepared dev questions ("
         + ", ".join(f"{c} {pct(weights[c])}%" for c in ALL_CATS) + "). Accuracy: the judge's semantic score when "
         "the episode has one, else lenient. Only conditions that ran in every category.\n",
         "| cond | NP | NA | NB | NN | whole KB | whole KB: Search-R1 EM | whole KB: tool calls | whole KB: searches |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        L.append(f"| {c} | " + " | ".join(pct(mean(best(e) for e in by[(cat, c)])) for cat in ALL_CATS)
                 + f" | {pct(whole(by, c, weights, best))} | {pct(whole(by, c, weights, em))} | "
                 f"{whole(by, c, weights, calls):.2f} | {whole(by, c, weights, lambda e: float(e['_searches'])):.2f} |")
    sizes = {c: tuple(len(by[(cat, c)]) for cat in ALL_CATS) for c in conds}
    if len(set(sizes.values())) > 1:        # e.g. scripts/fill.sh runs its conditions on the first 100 questions
        L.append("\nThe rows above are NOT on the same questions (questions per category: "
                 + "; ".join(f"{c} {'/'.join(map(str, n))}" for c, n in sizes.items())
                 + "). scripts/fill_report.py compares the conditions on the questions they share.")
    pairs = [(c2, c1) for c2, c1 in CONTRASTS if c2 in conds and c1 in conds]
    if pairs:
        L += ["\nSame questions (pp or calls, 95% CI; resampled within each category).\n",
              "| contrast | Δ whole KB accuracy | Δ whole KB Search-R1 EM | Δ whole KB tool calls | "
              "Δ accuracy by category: NP / NA / NB / NN |", "|---|---|---|---|---|"]
        for c2, c1 in pairs:
            per = []
            for cat in ALL_CATS:
                x = {e["qid"]: e for e in by[(cat, c2)]}
                y = {e["qid"]: e for e in by[(cat, c1)]}
                qs = sorted(set(x) & set(y))
                per.append(f"{100 * mean(best(x[q]) - best(y[q]) for q in qs):+.1f}" if qs else "–")
            L.append(f"| {c2} − {c1} | {whole_delta(by, c2, c1, weights, best)} | "
                     f"{whole_delta(by, c2, c1, weights, em)} | {whole_delta(by, c2, c1, weights, calls, 1.0, 2)} | "
                     + " / ".join(per) + " |")
    return L


def report(run_dir, S, by_q, titles, weights=None):
    d = os.path.join(run_dir, "trainkb")
    eps = load_run(run_dir, S, by_q)
    by = defaultdict(list)
    for e in eps:
        by[(e["cat"], e["condition"])].append(e)
    cats = [c for c in ("NP", "NA", "NB", "NN") if any(k[0] == c for k in by)]
    name = os.path.basename(run_dir.rstrip("/"))
    model = Counter(e.get("model", "?") for e in eps).most_common(1)[0][0] if eps else "?"
    L = [f"# Train-only KB — {name} ({model})\n",
         "The KB holds the evidence triples of the 2Wiki train questions only; no dev fact is in it and nothing "
         "was deleted. Questions: dev chain questions, grouped by what that KB contains. Same corpus and search "
         "as the main runs; nothing is blocked.\n"]

    sel = read_jsonl(os.path.join(d, "selection.jsonl"))
    if sel:
        L.append("## 0. Selection\n")
        L.append("| category | tried | accepted | used | closed-book correct | a chain fact not stated in a passage | "
                 "wrong with the whole chain in the KB |")
        L.append("|---|---|---|---|---|---|---|")
        for c in cats:
            rows = [r for r in sel if r["cat"] == c]
            why = Counter(r["reason"] for r in rows)
            used = len({e["qid"] for e in eps if e["cat"] == c})
            L.append(f"| {CAT_NAME[c]} | {len(rows)} | {why['ok']} | {used} | {why['closed_book_correct']} | "
                     f"{why['source_not_stated']} | {why['full_kb_wrong']} |")

    L.append("\n## 1. What the agent did (%)\n")
    L.append("\"looked D up\": share of all episodes with a KB lookup of the bridge D. The columns after "
             "\"a passage showed D\" are shares of those episodes.\n")
    L.append("| category | cond | n | looked D up in the KB | a passage showed D | then: KB | then: searched on | "
             "then: answered right away | then: other KB entity only | tool calls | searches |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cats:
        for cond in sorted({k[1] for k in by if k[0] == c}):
            xs = by[(c, cond)]
            if xs[0].get("fact_hop") != 1:
                L.append(f"| {CAT_NAME[c]} | {cond} | {len(xs)} | – | – | – | – | – | – | "
                         f"{mean(e['n_tool_calls'] for e in xs):.2f} | {mean(e['_searches'] for e in xs):.2f} |")
                continue
            found = [e for e in xs if e["_path"] is not None]
            n = Counter(e["_path"] for e in found)
            share = [pct(n[p] / len(found)) if found else "–" for p in PATHS]
            L.append(f"| {CAT_NAME[c]} | {cond} | {len(xs)} | {pct(mean(e['_lookup'] for e in xs))} | "
                     f"{pct(len(found) / len(xs))} | " + " | ".join(share) +
                     f" | {mean(e['n_tool_calls'] for e in xs):.2f} | {mean(e['_searches'] for e in xs):.2f} |")

    if any(k[0] == "NA" for k in by):
        L.append("\n### NA by what the KB has for the question's subject X (episodes where a passage showed D)\n")
        L.append("| cond | X in the KB | n | KB | searched on | answered right away |")
        L.append("|---|---|---|---|---|---|")
        for cond in sorted({k[1] for k in by if k[0] == "NA"}):
            for st in ("absent", "no_subject", "other_facts"):
                found = [e for e in by[("NA", cond)] if e["_path"] is not None and e.get("x_status") == st]
                if not found:
                    continue
                n = Counter(e["_path"] for e in found)
                L.append(f"| {cond} | {X_NAME[st]} | {len(found)} | " +
                         " | ".join(pct(n[p] / len(found)) for p in ("kb", "search", "answer")) + " |")

    L.append("\n## 2. Accuracy (%)\n")
    L.append("By path: the judge's semantic score when the episode has one, else lenient.\n")
    L.append("| category | cond | n | lenient | Search-R1 EM | semantic | by path: KB / searched on / answered right away |")
    L.append("|---|---|---|---|---|---|---|")
    for c in cats:
        for cond in sorted({k[1] for k in by if k[0] == c}):
            xs = by[(c, cond)]
            paths = "–"
            if xs[0].get("fact_hop") == 1 and any(e["_path"] for e in xs):
                paths = " / ".join(f"{pct(mean(best(e) for e in xs if e['_path'] == p))} "
                                   f"(n={sum(e['_path'] == p for e in xs)})" for p in ("kb", "search", "answer"))
            L.append(f"| {CAT_NAME[c]} | {cond} | {len(xs)} | {pct(mean(map(B.lenient, xs)))} | "
                     f"{pct(mean(e['_em'] for e in xs))} | {sem_cell(xs)} | {paths} |")

    rows = []
    for c2, c1 in CONTRASTS:
        for c in cats:
            a = {e["qid"]: e for e in by.get((c, c2), [])}
            b = {e["qid"]: e for e in by.get((c, c1), [])}
            qs = sorted(set(a) & set(b))
            if not qs:
                continue
            hop1 = a[qs[0]].get("fact_hop") == 1      # NB is about the second hop: no "back to the KB" there
            both_sem = all(a[q]["_sem"] is not None and b[q]["_sem"] is not None for q in qs)
            shown = [q for q in qs if a[q]["_path"] is not None and b[q]["_path"] is not None]
            kb = [float(a[q]["_path"] == "kb") - float(b[q]["_path"] == "kb") for q in shown]
            rows.append(f"| {c2} − {c1} | {CAT_NAME[c]} | {len(qs)} | "
                        + (f"{ci([float(a[q]['_lookup']) - float(b[q]['_lookup']) for q in qs])} | {ci(kb)} | "
                           f"{ci([float(a[q]['_path'] == 'answer') - float(b[q]['_path'] == 'answer') for q in shown])}"
                           if hop1 else "– | – | –") +
                        f" | {ci([B.lenient(a[q]) - B.lenient(b[q]) for q in qs])} | "
                        f"{ci([a[q]['_em'] - b[q]['_em'] for q in qs])} | "
                        + (ci([a[q]['_sem'] - b[q]['_sem'] for q in qs]) if both_sem else "–") +
                        f" | {ci([float(a[q]['n_tool_calls'] - b[q]['n_tool_calls']) for q in qs], 1.0, 2)} | "
                        f"{ci([float(a[q]['_searches'] - b[q]['_searches']) for q in qs], 1.0, 2)} |")
    if rows:
        L.append("\n## 3. One more sentence, same questions (pp or calls, 95% CI)\n")
        L.append("2r: \"go back to the KB\" in the rules. 2s: the same kind of sentence with the passages as the "
                 "target (\"stay with the passages\"). 2r − 2s is what going to the KB adds over being told to take "
                 "one more step: it should show in NA (the KB has the next fact) and not in NN (the KB has nothing). "
                 "2rt: the 2r sentence appended once to the first search or read result that shows D (the run knows "
                 "the moment). 2ra: the 2r sentence appended to every search and read result (nothing about the "
                 "question is used). \"back to the KB\" and \"answered right away\": among questions where a passage "
                 "showed D in both conditions.\n")
        L.append("| contrast | category | n | Δ looked D up in the KB (any point) | Δ back to the KB | "
                 "Δ answered right away | Δ lenient | Δ Search-R1 EM | Δ semantic | Δ tool calls | Δ searches |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        L += rows
    timed = [e for e in eps if e.get("note_when") == "moment"]
    always = [e for e in eps if e.get("note_when") == "always"]
    if timed:
        given = [e for e in timed if e.get("note_at") is not None]
        L.append(f"\nNote check, 2rt: given in {len(given)} of {len(timed)} episodes; in "
                 f"{pct(mean(e['note_at'] == e['_at'] for e in given)) if given else '–'}% of them at the result in "
                 f"which this report first finds D; "
                 f"{sum(e['_at'] is not None and e.get('note_at') is None for e in timed)} episodes with D shown and no note.")
    if always:
        L.append(f"\nNote check, 2ra: on {sum(e['_noted'] for e in always)} of {sum(e['_results'] for e in always)} "
                 f"search and read results of {len(always)} episodes (it should be all of them).")

    try:
        con = constructed(run_dir, titles)
    except Exception as e:  # noqa: BLE001
        con = None
        print(f"[trainkb] main-run comparison skipped ({type(e).__name__}: {e})")
    if con:
        def con_cell(c, k, denom):
            o = con.get(c)
            return f"{pct(o[k] / o[denom])} (n={o[denom]})" if o and o[denom] else "–"

        def nat_cell(c, cond, f, flt=lambda e: True):
            xs = [e for e in by.get((c, cond), []) if flt(e)]
            return f"{pct(mean(map(f, xs)))} (n={len(xs)})" if xs else "–"

        def con_em(c):
            o = con.get(c)
            return f"{pct(mean(o['em']))} (n={len(o['em'])})" if o and o["em"] else "–"
        shown = lambda e: e["_path"] is not None      # noqa: E731
        L.append("\n## 4. Next to the constructed gaps of the main run (%)\n")
        L.append("Constructed: the KB of the main runs (dev + train triples) with one fact deleted, gaps A and C "
                 "pooled, R+. Train-only: this run. The questions differ. D counts under its KB name or its page "
                 "title in both columns"
                 + ("" if titles else " (page titles of the main run were not found: KB name only there)")
                 + ", so the constructed numbers can be slightly above those of summary_cause.md.\n")
        L.append("| measure | constructed gap | train-only KB |")
        L.append("|---|---|---|")
        L.append(f"| nothing missing: looked D up in the KB | 0s: {con_cell('0s', 'lookup', 'n')} | "
                 f"NP, cond 2: {nat_cell('NP', '2', lambda e: float(e['_lookup']))} |")
        for cond in ("2", "2r"):
            L.append(f"| first-hop fact missing, cond {cond}: back to the KB after a passage showed D | "
                     f"{con_cell(cond, 'kb', 'shown')} | "
                     f"NA: {nat_cell('NA', cond, lambda e: float(e['_path'] == 'kb'), shown)} |")
            L.append(f"| first-hop fact missing, cond {cond}: Search-R1 EM | {con_em(cond)} | "
                     f"NA: {nat_cell('NA', cond, lambda e: e['_em'])} |")

    try:
        L += whole_section(by, weights)
    except Exception as e:  # noqa: BLE001  (a new table must not take the earlier ones down with it)
        import traceback
        traceback.print_exc()
        L.append(f"\n[section 5 could not be built: {type(e).__name__}: {e}]")

    md = "\n".join(L) + "\n"
    with open(os.path.join(d, "summary_trainkb.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md, by, name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories, e.g. runs/qwen3-32b-w18")
    ap.add_argument("--flashrag", default=os.path.join("data", "flashrag", "2wikimultihopqa", "dev.jsonl"))
    ap.add_argument("--ref-data-dir", default="data_wiki18",
                    help="data dir of the main runs (page titles for the comparison in section 4)")
    ap.add_argument("--trainkb-data-dir", default="data_wiki18_trainkb",
                    help="data dir of scripts/prepare_trainkb.py (category counts for the whole-KB numbers)")
    ap.add_argument("--out", default=None, help="write every page and the cross-model table here")
    a = ap.parse_args()
    paths = [r for r in a.runs if os.path.exists(os.path.join(r, "trainkb", "episodes.jsonl"))]
    for r in a.runs:
        if r not in paths:
            print(f"[trainkb] no episodes in {r}/trainkb (skipped)")
    if not paths:
        raise SystemExit("no train-only-KB runs found")
    S, by_q = load_gold(a.flashrag)
    titles = {r["key"]: (r.get("title0"), r.get("title1"))
              for r in read_jsonl(os.path.join(a.ref_data_dir, "instances.jsonl"))}
    weights = load_weights(a.trainkb_data_dir)
    pages, rows, rows2, rows3 = [], [], [], []
    for r in paths:
        md, by, name = report(r, S, by_q, titles, weights)
        print(md)
        pages.append(md)

        def cell(c, cond, f, flt=lambda e: True):
            xs = [e for e in by.get((c, cond), []) if flt(e)]
            return pct(mean(map(f, xs))) if xs else "–"
        shown = lambda e: e["_path"] is not None      # noqa: E731
        kb = lambda e: float(e["_path"] == "kb")      # noqa: E731
        em = lambda e: e["_em"]                       # noqa: E731
        rows.append(f"| {name} | {cell('NP', '2', lambda e: float(e['_lookup']))} | "
                    f"{cell('NA', '2', kb, shown)} → {cell('NA', '2r', kb, shown)} | "
                    f"{cell('NA', '2', em)} → {cell('NA', '2r', em)} | "
                    f"{cell('NN', '2', kb, shown)} → {cell('NN', '2r', kb, shown)} | "
                    f"{cell('NN', '2', em)} → {cell('NN', '2r', em)} |")
        def dcell(c, c2, c1, f, scale=100.0, digits=1):
            x = {e["qid"]: e for e in by.get((c, c2), [])}
            y = {e["qid"]: e for e in by.get((c, c1), [])}
            qs = sorted(set(x) & set(y))
            if not qs or any(f(x[q]) is None or f(y[q]) is None for q in qs):
                return "–"
            return ci([f(x[q]) - f(y[q]) for q in qs], scale, digits)
        ans = lambda e: float(e["_path"] == "answer")  # noqa: E731
        semf = lambda e: e["_sem"]                     # noqa: E731
        if by.get(("NA", "2s")) or by.get(("NN", "2s")):
            rows2.append(f"| {name} | {cell('NA', '2', ans, shown)} / {cell('NA', '2s', ans, shown)} / "
                         f"{cell('NA', '2r', ans, shown)} | {dcell('NA', '2r', '2s', semf)} | "
                         f"{dcell('NN', '2r', '2s', semf)} | {dcell('NA', '2r', '2s', em)} | "
                         f"{dcell('NN', '2r', '2s', em)} | "
                         f"{dcell('NA', '2r', '2s', lambda e: float(e['n_tool_calls']), 1.0, 2)} | "
                         f"{dcell('NN', '2r', '2s', lambda e: float(e['n_tool_calls']), 1.0, 2)} |")
        if by.get(("NA", "2ra")) or by.get(("NA", "2rt")):
            def trio(c, conds, f, flt=lambda e: True):
                return " / ".join(cell(c, cond, f, flt) for cond in conds)

            def wcell(cond):
                v = whole(by, cond, weights, best)
                return "–" if v is None else pct(v)
            rows3.append(f"| {name} | {trio('NA', ('2', '2r', '2rt', '2ra'), kb, shown)} | "
                         f"{trio('NA', ('2', '2r', '2rt', '2ra'), best)} | {trio('NN', ('2', '2r', '2ra'), best)} | "
                         f"{trio('NP', ('2', '2r', '2ra'), best)} | {trio('NB', ('2', '2r', '2ra'), best)} | "
                         f"{wcell('2')} / {wcell('2r')} / {wcell('2ra')} | "
                         f"{whole_delta(by, '2ra', '2', weights, best)} | {whole_delta(by, '2ra', '2r', weights, best)} | "
                         f"{whole_delta(by, '2ra', '2', weights, lambda e: float(e['n_tool_calls']), 1.0, 2)} |")
    table = "\n".join([
        "# Train-only KB — across models (%)\n",
        "\"back to the KB\": looked the bridge D up in the KB after a passage showed it. a → b: cond 2 → cond 2r "
        "(\"go back to the KB\").\n",
        "| model | NP: looked D up in the KB | NA: back to the KB | NA: Search-R1 EM | "
        "NN: back to the KB (finds nothing) | NN: Search-R1 EM |",
        "|---|---|---|---|---|---|"] + rows) + "\n"
    if rows2:
        table += "\n".join([
            "\n## Go back to the KB (2r) vs stay with the passages (2s), same questions\n",
            "Both sentences name a next step; only the target differs. NA: the KB has the next fact. NN: it has "
            "nothing. Differences are 2r − 2s (pp or calls, 95% CI).\n",
            "| model | NA answered right away: 2 / 2s / 2r | NA Δ semantic | NN Δ semantic | NA Δ Search-R1 EM | "
            "NN Δ Search-R1 EM | NA Δ tool calls | NN Δ tool calls |",
            "|---|---|---|---|---|---|---|---|"] + rows2) + "\n"
    if rows3:
        table += "\n".join([
            "\n## \"Go back to the KB\" in the rules (2r), at the moment (2rt), on every search result (2ra)\n",
            "2rt needs to know which result shows the bridge; 2r and 2ra use nothing about the question. "
            "\"back to the KB\": after a passage showed the bridge D. Accuracy: the judge's semantic score when the "
            "episode has one, else lenient. Whole KB: the four categories weighted by how often they occur"
            + (" (" + ", ".join(f"{c} {pct(weights[c])}%" for c in ALL_CATS) + ")" if weights else "")
            + "; differences on the same questions (pp or calls, 95% CI).\n",
            "| model | NA back to the KB: 2 / 2r / 2rt / 2ra | NA accuracy: 2 / 2r / 2rt / 2ra | "
            "NN accuracy: 2 / 2r / 2ra | NP accuracy: 2 / 2r / 2ra | NB accuracy: 2 / 2r / 2ra | "
            "whole KB accuracy: 2 / 2r / 2ra | whole KB Δ 2ra − 2 | whole KB Δ 2ra − 2r | whole KB Δ tool calls 2ra − 2 |",
            "|---|---|---|---|---|---|---|---|---|---|"] + rows3) + "\n"
    print(table)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(table + "\n" + "\n".join(pages))
        print(f"[trainkb] wrote {a.out}")


if __name__ == "__main__":
    main()
