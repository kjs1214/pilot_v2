"""Re-score the saved episodes the way Search-R1 does. No model calls; CPU only.

python scripts/score_searchr1.py runs/qwen3-32b-w18 runs/qwen3-14b-w18 ... [--flashrag PATH] [--out runs/searchr1_em.md]

Scoring  = Search-R1's qa_em.py (kbgap/searchr1_em.py): lower-case, drop punctuation and a/an/the,
           exact match against any gold answer.
Gold     = FlashRAG 2wikimultihopqa/dev.jsonl `golden_answers` (the 2Wiki answer plus its aliases),
           matched to our questions by question text. Downloaded once if --flashrag is not there.
Answer   = the last closed <answer>...</answer> of the model's final message.

Writes <run>/pilot/searchr1_em.jsonl (one line per episode) and one report across models. The tables
follow scripts/final_report.py (same pairing, same bootstrap), so the two reports line up.
"""
import argparse
import json
import os
import sys
import unicodedata
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import behavior as B  # noqa: E402
import final_report as F  # noqa: E402
from kbgap.searchr1_em import em_check, last_answer, normalize_answer, subem_check  # noqa: E402

HF_REPO, HF_FILE = "RUC-NLPIR/FlashRAG_datasets", "2wikimultihopqa/dev.jsonl"
RQ1 = ("s0", "s0v", "s1", "s2")
RQ1_PAIRS = (("s0v", "s0"), ("s1", "s0"), ("s2", "s0"), ("s1", "s0v"), ("s2", "s0v"), ("s2", "s1"))
RQ2 = ("2", "2r", "3")
RQ2_PAIRS = (("2", "s0"), ("2r", "s0"), ("3", "s0"), ("2r", "2"), ("2r", "3"))


def qkey(q: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", q or "").casefold().split())


def flashrag_path(path: str) -> str:
    if os.path.exists(path):
        return path
    from huggingface_hub import hf_hub_download
    root = path[: -len(HF_FILE)].rstrip("/") if path.endswith(HF_FILE) else os.path.dirname(path)
    print(f"[searchr1] downloading {HF_REPO}/{HF_FILE} (55 MB)", flush=True)
    return hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset", local_dir=root or ".")


def load_gold(path: str) -> dict:
    """question text -> list of golden_answers lists (a question text can occur more than once)."""
    by_q = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                by_q[qkey(d["question"])].append(list(d["golden_answers"]))
    return by_q


def gold_for(e, by_q):
    """(gold answers, matched?, our 2Wiki answer is in the list?)"""
    cands = by_q.get(qkey(e["question"]))
    if not cands:
        return [e["gold"]], False, True
    ours = normalize_answer(e["gold"])
    has = [c for c in cands if ours in {normalize_answer(g) for g in c}]
    golds = list(dict.fromkeys(g for c in (has or cands) for g in c))
    return golds, True, bool(has)


def answer_of(e):
    """Search-R1's extraction on the final message; the stored prediction when no messages were saved."""
    msgs = e.get("messages")
    if not msgs:
        return e.get("prediction")
    last = next((m["content"] for m in reversed(msgs) if m.get("role") == "assistant"), "")
    return last_answer(last)


def score_run(r, by_q):
    st = defaultdict(int)
    out_path = os.path.join(r.path, "pilot", "searchr1_em.jsonl")
    seen_q = {}
    with open(out_path, "w", encoding="utf-8") as f:
        for e in r.eps:
            golds, matched, has = gold_for(e, by_q)
            pred = answer_of(e)
            e["_em"] = float(em_check(pred, golds)) if pred is not None else 0.0
            e["_subem"] = float(subem_check(pred, golds)) if pred is not None else 0.0
            seen_q[e["qid"]] = (matched, has, len(golds))
            st["episodes"] += 1
            st["no_tag"] += pred is None
            st["differs"] += pred is not None and pred.strip() != (e.get("prediction") or "").strip()
            f.write(json.dumps({"key": e["key"], "condition": e["condition"], "answer": pred,
                                "em": e["_em"], "subem": e["_subem"], "n_gold": len(golds)},
                               ensure_ascii=False) + "\n")
            e.pop("messages", None)      # the transcript is not needed again; keeps memory to one model's worth
    st["questions"] = len(seen_q)
    st["matched"] = sum(m for m, _, _ in seen_q.values())
    st["gold_missing"] = sum(m and not h for m, h, _ in seen_q.values())
    st["n_gold"] = sum(n for _, _, n in seen_q.values()) / max(1, len(seen_q))
    return st


def em(e):
    return e["_em"]


def diff(pairs, f):
    """(mean, lo, hi) in points, or None."""
    if not pairs:
        return None
    m, lo, hi = F.boot([f(a) - f(b) for a, b in pairs])
    return 100 * m, 100 * lo, 100 * hi


def show(d):
    if d is None:
        return "–"
    return f"{d[0]:+.1f}" + ("*" if d[1] > 0 or d[2] < 0 else "")


def verdict(a, b):
    """How the Search-R1 EM difference a compares with the reference difference b."""
    if a is None or b is None:
        return None
    sa, sb = (a[1] > 0 or a[2] < 0), (b[1] > 0 or b[2] < 0)
    if sa and sb:
        return None if (a[0] > 0) == (b[0] > 0) else "opposite sign, both significant"
    if sa:
        return "significant only under Search-R1 EM"
    if sb:
        return "significant only under the reference score"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--flashrag", default=os.path.join("data", "flashrag", HF_FILE))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    paths = [p for p in a.runs if os.path.exists(os.path.join(p, "pilot", "episodes.jsonl"))]
    if not paths:
        raise SystemExit("no runs found")
    by_q = load_gold(flashrag_path(a.flashrag))
    runs, stats = [], {}
    for p in paths:                       # one model at a time: load, score, drop the transcripts
        r = F.Run(p)
        stats[r.name] = score_run(r, by_q)
        runs.append(r)
        print(f"[searchr1] {r.name}: {stats[r.name]['episodes']} episodes scored", flush=True)
    ref = "semantic" if all(r.has_sem for r in runs) else "semantic where a model has it, otherwise lenient"
    changes = []          # (model, contrast, EM, reference, what)

    def cell(xs):
        return F.pct(F.mean(map(em, xs))) if xs else "–"

    def both(r, label, pairs):
        d_em, d_ref = diff(pairs, em), diff(pairs, r.score)
        v = verdict(d_em, d_ref)
        if v:
            changes.append((r.name, label, show(d_em), show(d_ref), v))
        return f"{show(d_em)} / {show(d_ref)}"

    L = ["# Search-R1 exact match\n",
         "Scoring: Search-R1's `qa_em.py` — lower-case, drop punctuation and a/an/the, exact match against any gold answer. "
         "Gold answers: FlashRAG `2wikimultihopqa/dev.jsonl` `golden_answers` (the 2Wiki answer plus its aliases), "
         "matched by question text. The answer is the last closed `<answer>…</answer>` of the model's final message.\n",
         f"Accuracy cells: Search-R1 EM (%). Difference cells: Search-R1 EM / reference score ({ref}); "
         "`*` = the 95% CI excludes 0 (paired bootstrap over the same questions). "
         "R- is not re-scored here: its claims rest on the \"unknown\" rate, which uses no gold answer.\n"]

    L.append("## 0. Matching\n")
    L.append("| model | questions | matched to FlashRAG | gold answers per question | our 2Wiki answer not in the list | "
             "episodes | no closed answer tag (scored 0) | last answer tag ≠ stored prediction |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in runs:
        s = stats[r.name]
        L.append(f"| {r.name} | {s['questions']} | {s['matched']} | {s['n_gold']:.1f} | {s['gold_missing']} | "
                 f"{s['episodes']} | {s['no_tag']} | {s['differs']} |")

    # ------------------------------------------------------------------ RQ1
    L.append("\n## 1. RQ1 — no KB at the start (R+)\n")
    L.append("| model | " + " | ".join(RQ1) + " | " + " | ".join(f"{x} − {y}" for x, y in RQ1_PAIRS) + " |")
    L.append("|---|" + "---|" * (len(RQ1) + len(RQ1_PAIRS)))
    for r in runs:
        o = r.open_plus
        cells = []
        for c2, c1 in RQ1_PAIRS:
            qs = sorted(set(o.get(c1, {})) & set(o.get(c2, {})))
            cells.append(both(r, f"RQ1 {c2} − {c1}", [(o[c2][q], o[c1][q]) for q in qs]))
        L.append(f"| {r.name} | " + " | ".join(cell(list(o.get(c, {}).values())) for c in RQ1) + " | " + " | ".join(cells) + " |")

    L.append("\n### Why (searching more, or using it better?) — Search-R1 EM / reference\n")
    L.append("| model | cond | Δ vs s0 where both searched equally often | Δ vs s0 where both had the answer on screen |")
    L.append("|---|---|---|---|")
    for r in runs:
        o = r.open_plus
        for c in RQ1[1:]:
            if not o.get(c) or not o.get("s0"):
                continue
            qs = sorted(set(o["s0"]) & set(o[c]))
            same = [(o[c][q], o["s0"][q]) for q in qs if o[c][q]["_m"]["searches"] == o["s0"][q]["_m"]["searches"]]
            seen = [(o[c][q], o["s0"][q]) for q in qs if o[c][q]["_m"]["answer_seen"] and o["s0"][q]["_m"]["answer_seen"]]
            L.append(f"| {r.name} | {c} | {show(diff(same, em))} / {show(diff(same, r.score))} | "
                     f"{show(diff(seen, em))} / {show(diff(seen, r.score))} |")

    # ------------------------------------------------------------------ RQ2 R+
    L.append("\n## 2. RQ2 — a KB with a gap, the missing fact can be found (R+)\n")
    L.append("| model | gap | s0 (no KB) | " + " | ".join(RQ2) + " | " + " | ".join(f"{x} − {y}" for x, y in RQ2_PAIRS) + " |")
    L.append("|---|---|---|" + "---|" * (len(RQ2) + len(RQ2_PAIRS)))
    share = defaultdict(dict)
    for r in runs:
        for c in RQ1:
            xs = list(r.open_plus.get(c, {}).values())
            share[r.name][c] = (F.mean(map(em, xs)), F.mean(map(r.score, xs))) if xs else None
        for v in "ABC":
            base = r.base("R+", v)
            cur = {c: {e["qid"]: e for e in r.by[("R+", v, c)]} for c in RQ2}
            if not any(cur.values()):
                continue
            cells = []
            for c2, c1 in RQ2_PAIRS:
                x2 = cur[c2] if c2 != "s0" else base
                x1 = cur[c1] if c1 != "s0" else base
                qs = sorted(set(x1) & set(x2))
                cells.append(both(r, f"RQ2 {v}: {c2} − {c1}", [(x2[q], x1[q]) for q in qs]))
            b_eps = [base[q] for q in sorted(set(base) & set().union(*[set(x) for x in cur.values()]))]
            L.append(f"| {r.name} | {v} | {cell(b_eps)} | " + " | ".join(cell(list(cur[c].values())) for c in RQ2)
                     + " | " + " | ".join(cells) + " |")
            for c in RQ2:
                xs = list(cur[c].values())
                share[r.name][(v, c)] = (F.mean(map(em, xs)), F.mean(map(r.score, xs))) if xs else None

    # ------------------------------------------------------------------ where the answer was read
    def ratio(x):
        return f"{100 * x[0] / x[1]:.0f}" if x and x[1] else "–"

    L.append("\n## 3. Does exact match depend on where the answer was read?\n")
    L.append("Search-R1 EM as a share of the reference accuracy (%). KB entity names are the 2Wiki answer strings, so an answer "
             "read from the KB matches exactly; an answer read from a passage may be right in another form. "
             "Gaps A and C keep the answer-side fact in the KB; gap B does not.\n")
    L.append("| model | " + " | ".join(RQ1) + " | A: 2 / 2r / 3 | B: 2 / 2r / 3 | C: 2 / 2r / 3 |")
    L.append("|---|" + "---|" * (len(RQ1) + 3))
    for r in runs:
        s = share[r.name]
        L.append(f"| {r.name} | " + " | ".join(ratio(s.get(c)) for c in RQ1) + " | "
                 + " | ".join(" / ".join(ratio(s.get((v, c))) for c in RQ2) for v in "ABC") + " |")

    # ------------------------------------------------------------------ what changes
    L.append("\n## 4. Contrasts that read differently under Search-R1 EM\n")
    if changes:
        L.append("| model | contrast | Search-R1 EM | reference | what changes |")
        L.append("|---|---|---|---|---|")
        L += [f"| {m} | {c} | {x} | {y} | {w} |" for m, c, x, y, w in changes]
    else:
        L.append("None: every contrast above has the same sign and the same significance under both scores.")
    L.append("\nContrasts not listed agree in sign and significance (or are not significant under either score).")

    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[searchr1] wrote {a.out}")


if __name__ == "__main__":
    main()
