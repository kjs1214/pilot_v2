"""Report of scripts/public571.sh (DESIGN 13.23, part P): the published methods on the 571 questions of 13.13.

python scripts/public_report.py runs/<model>-w18 ... --ckpt-dir runs/searchr1-ckpt [--out runs/public_summary.md]

Every row of a model's table is on the same questions (runs/<model>-w18/trainkb_heldout/heldout_list.json): ours from
<model>/trainkb_heldout (2, 2r, 5c, 5cx; nothing is rerun), the methods from <model>/baselines_heldout, the released
Search-R1 checkpoint from --ckpt-dir/baselines_heldout (one 7B model, the same record next to every model).
Score: the semantic judge (the main model, thinking off); a record the judge has not seen falls back to exact match
or the same KB entity, and the table says how many did. gaps = NA, NB, NN and whole KB = all four, weighted as in
the whole train-only KB. Differences are paired over questions, 95% bootstrap intervals; the means over the models
resample the questions jointly. The readings are DESIGN 13.23's, fixed before the run.
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import baselines_report as BR  # noqa: E402

OURS = ("2", "2r", "5c", "5cx")
METHODS = ("B:sr1", "B:sr1ckpt", "B:migres", "B:migres+kb", "B:gog", "B:dom")
NP_MARGIN = 20.0       # 13.4, check 2: a KG method this far below 2r on NP (nothing missing) fails at the KB
FAIL_LIMIT = 0.10      # 13.23: above this share of errors of the run (not answers of the method) a row is not read


def load(run_dir, from_sub, sub, ck):
    sel = os.path.join(run_dir, from_sub, "selection.jsonl")
    keys = BR.listed_keys(sel, 0) if os.path.exists(sel) else {}
    recs = {}
    for d in (from_sub, sub):
        if os.path.exists(os.path.join(run_dir, d, "episodes.jsonl")):
            recs.update({k: v for k, v in BR.load_scores(os.path.join(run_dir, d)).items() if k[0] in keys})
    if ck:
        recs.update({k: v for k, v in ck.items() if k[0] in keys})
    return recs, keys


def n_of(recs, keys, cond):
    return sum((k, cond) in recs for k in keys)


_NO_ANSWER = re.compile(r"^(dom|gog|migres|sr1): no (final )?answer( written)?$")


def run_error(r) -> bool:
    """A record that is an error of the run (an exception in the method's code or its adapter, a model call that
    failed), not the method ending without an answer: that is an outcome of the method and counts as wrong."""
    return bool(r.get("failed")) and not _NO_ANSWER.match(str(r.get("error") or ""))


def word(p, yes, no, below):
    if p is None:
        return "not run"
    return yes if p[1] > 0 else below if p[2] < 0 else no


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--from-sub", default="trainkb_heldout")
    ap.add_argument("--sub", default="baselines_heldout")
    ap.add_argument("--list", default="heldout_list.json")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    L = ["# Published methods on the questions of 13.13 (DESIGN 13.23, part P)", "",
         "Semantic judge scores (%). Every row of a model's table is on the same 571 questions, the ones 2, 2r, 5c and "
         "5cx ran on (those rows are their records of 13.13, 13.18 and 13.20; nothing was rerun). The methods run with "
         "their own code and settings; what the adapters change is listed in kbgap/baselines/ and DESIGN 13.1. "
         "*gaps* = NA, NB, NN and *whole KB* = all four, weighted as in the whole train-only KB.", ""]
    ck = None
    cdir = os.path.join(a.ckpt_dir, a.sub) if a.ckpt_dir else None
    if cdir and os.path.exists(os.path.join(cdir, "episodes.jsonl")):
        ck = BR.load_scores(cdir)
    models = []
    for rd in a.run_dirs:
        tag = os.path.basename(os.path.normpath(rd))
        recs, keys = load(rd, a.from_sub, a.sub, ck)
        if not keys:
            L += [f"## {tag}", "", f"(no question list in {rd}/{a.from_sub})", ""]
            continue
        models.append((tag, recs, keys))
    flagged, broken = set(), {}
    for tag, recs, keys in models:
        L += [f"## {tag}", ""]
        BR.model_table(tag, recs, keys, OURS + METHODS, L)
        L.append("")
        ends = []
        for m in METHODS:
            rs = [recs[(k, m)] for k in keys if (k, m) in recs]
            if not rs:
                continue
            ne = sum(run_error(r) for r in rs)
            na = sum(bool(r.get("failed")) for r in rs) - ne
            if ne or na:
                ends.append(f"{BR.NAMES[m]}: {na} without an answer, {ne} errors of the run")
            if ne / len(rs) > FAIL_LIMIT:
                broken.setdefault(m, []).append(f"{tag} ({ne} of {len(rs)})")
        if ends:
            L += ["The *failed* column, split (a method that ends without an answer is wrong; an error of the run is "
                  "not an answer of the method): " + "; ".join(ends) + ".", ""]
        gog = [recs[(k, "B:gog")] for k in keys if (k, "B:gog") in recs]
        if gog:
            nk = sum(bool(r.get("no_kg_answer")) for r in gog)
            L += [f"GoG answered from the question alone (its own fallback, no KG) on {nk} of {len(gog)} questions.", ""]
        np2r = BR.acc(recs, keys, "2r", ("NP",))["NP"]
        for m in BR.KG_METHODS:
            npm = BR.acc(recs, keys, m, ("NP",))["NP"]
            if np2r and npm and 100 * (sum(np2r) / len(np2r) - sum(npm) / len(npm)) > NP_MARGIN:
                flagged.add((tag, m))
        L += ["Paired differences, pp (95% CI; positive in the first three columns: ours is higher):", "",
              "| method | 5cx − method, gaps | 5cx − method, whole KB | 5c − method, gaps | method − 2r, gaps | method − 2, gaps |",
              "|---|---|---|---|---|---|"]
        for m in METHODS:
            if n_of(recs, keys, m):
                L.append(f"| {BR.NAMES[m]} | {BR.fmt_diff(BR.paired(recs, keys, '5cx', m, BR.W_GAP))} | "
                         f"{BR.fmt_diff(BR.paired(recs, keys, '5cx', m, BR.W_ALL))} | "
                         f"{BR.fmt_diff(BR.paired(recs, keys, '5c', m, BR.W_GAP))} | "
                         f"{BR.fmt_diff(BR.paired(recs, keys, m, '2r', BR.W_GAP))} | "
                         f"{BR.fmt_diff(BR.paired(recs, keys, m, '2', BR.W_GAP))} |")
        L.append("")

    # ---- means over the models
    L += ["## Means over the models (the same questions for every model; the intervals resample them jointly)", "",
          "| method | models | 5cx − method, gaps | 5cx − method, whole KB | 5c − method, gaps | method − 2r, gaps | method − 2, gaps |",
          "|---|---|---|---|---|---|---|"]
    res = {}
    for m in METHODS:
        rows = [(r, k) for _, r, k in models if n_of(r, k, m) and n_of(r, k, "5cx")]
        rows2r = [(r, k) for _, r, k in models if n_of(r, k, m) and n_of(r, k, "2r")]
        if not rows and not rows2r:
            continue
        g = BR.pooled(rows, "5cx", m, BR.W_GAP) if rows else None
        w = BR.pooled(rows, "5cx", m, BR.W_ALL) if rows else None
        c = BR.pooled([(r, k) for r, k in rows if n_of(r, k, "5c")], "5c", m, BR.W_GAP) if rows else None
        b = BR.pooled(rows2r, m, "2r", BR.W_GAP) if rows2r else None
        rows2 = [(r, k) for r, k in rows2r if n_of(r, k, "2")]
        b2 = BR.pooled(rows2, m, "2", BR.W_GAP) if rows2 else None
        res[m] = (len(rows), g, w, b)
        L.append(f"| {BR.NAMES[m]} | {len(rows)} | {BR.fmt_diff(g)} | {BR.fmt_diff(w)} | {BR.fmt_diff(c)} | "
                 f"{BR.fmt_diff(b)} | {BR.fmt_diff(b2)} |")
    L.append("")
    L += ["Accuracy on the gaps, mean over the models that have the row (for the table of the paper):", "",
          "| row | models | gaps | whole KB |", "|---|---|---|---|"]
    for c in OURS + METHODS:
        gs, ws = [], []
        for _, recs, keys in models:
            by = BR.acc(recs, keys, c)
            if sum(len(v) for v in by.values()):
                gs.append(BR.weighted(by, BR.W_GAP))
                ws.append(BR.weighted(by, BR.W_ALL))
        if gs:
            L.append(f"| {BR.NAMES.get(c, c)} | {len(gs)} | {sum(gs) / len(gs):.1f} | {sum(ws) / len(ws):.1f} |")
    L.append("")

    # ---- the KB connection (13.4, check 2)
    if flagged:
        L += ["**KB connection (13.4, check 2):** on NP, where nothing is missing, these are more than "
              f"{NP_MARGIN:.0f} pp below 2r: " + ", ".join(f"{t} / {BR.NAMES[m]}" for t, m in sorted(flagged))
              + ". Their numbers are not used before their conversations have been read (the adapter may not have "
              "put the KB facts in front of the method).", ""]
    else:
        L += ["KB connection (13.4, check 2): no KG method is more than "
              f"{NP_MARGIN:.0f} pp below 2r on NP (where nothing is missing).", ""]

    if broken:
        L += [f"**Errors of the run:** more than {100 * FAIL_LIMIT:.0f}% of the records of these rows are errors of the run "
              "(the method's code or its adapter stopped; see <method>.traces.jsonl), which the tables count as wrong: "
              + "; ".join(f"{BR.NAMES[m]}: {', '.join(v)}" for m, v in broken.items())
              + ". These rows are not read below. P_RETRY_FAILED=1 runs the failed questions again.", ""]

    # ---- the reading of 13.23
    n_models = len(models)
    L += ["## Reading (DESIGN 13.23, fixed before the run)", ""]
    for m in broken:
        L.append(f"- {BR.NAMES[m]}: not read (errors of the run, above).")
    res = {m: v for m, v in res.items() if m not in broken}
    short = {}                         # a method some model has not finished (or not started)
    for m in res:
        miss = [f"{tag} {n_of(recs, keys, m)}/{len(keys)}" for tag, recs, keys in models if n_of(recs, keys, m) < len(keys)]
        if miss:
            short[m] = miss
    done = {m: v for m, v in res.items() if m not in short and v[1] is not None}
    part = {m: v for m, v in res.items() if m in short}
    for m in METHODS:
        if m in done:
            _, g, w, b = done[m]
            L.append(f"- {BR.NAMES[m]}: " + word(g, "5cx is above it on the gaps", "5cx is not shown above it on the gaps",
                                                 "it is above 5cx on the gaps")
                     + f" ({g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}]; whole KB {w[0]:+.1f}). "
                     + word(b, "It is above 2r: a stronger baseline than 2r on these questions.",
                            "It is not above 2r.", "It is below 2r.")
                     + (" (flagged above for some model)" if any(mm == m for _, mm in flagged) else ""))
        elif m in part:
            L.append(f"- {BR.NAMES[m]}: not decided yet (questions done: {', '.join(short[m])}; the same command "
                     "runs the rest).")
    L.append("")
    if done and len(done) == len([m for m in METHODS if m in res]) and not part and not broken:
        above = [m for m, (_, g, w, _) in done.items() if g[1] > 0 and w[0] >= 0]
        stronger = [m for m, (_, _, _, b) in done.items() if b is not None and b[1] > 0]
        beat = [m for m, (_, g, _, _) in done.items() if g[2] < 0]
        if len(above) == len(done):
            L.append("**P1.** 5cx is above every published method that was run, on the gaps, and not below any of them "
                     "on the whole KB.")
        else:
            rest = [BR.NAMES[m] for m in done if m not in above]
            L.append("**P1.** 5cx is not shown above every published method: " + "; ".join(rest) + "."
                     + (" Above 5cx: " + "; ".join(BR.NAMES[m] for m in beat) + "." if beat else ""))
        if stronger:
            L.append("**P2.** A published method is above 2r on the gaps (" + "; ".join(BR.NAMES[m] for m in stronger)
                     + "): 2r is not the strongest baseline on these questions, and the comparison of the paper is "
                     "against that method.")
        else:
            L.append("**P2.** No published method is above 2r on the gaps: 2r stays the reference, as on the earlier "
                     "questions (13.10).")
    else:
        L.append("P1 and P2 are read when every method that was started has all models and no row is left unread.")
    L += ["", "Known before the run (13.23): the methods' prompts and examples were written for Freebase and GPT-3.5 and "
          "are used as published; GoG has no text search by design; MIGRES runs without its T5-XXL entailment filter; "
          "DoM reads wiki-18 articles instead of live Wikipedia; the checkpoint is one 7B model. A low score alone "
          "does not say a method is poor. 5c and 5cx were developed on other questions of this dataset and with these "
          "models; the published methods were not.", ""]
    text = "\n".join(L)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
