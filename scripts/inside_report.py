"""Tables from the files of scripts/inside.py.

python scripts/inside_report.py runs/qwen3-14b-w18 [runs/<other>-w18 ...] --out runs/inside_summary.md
Writes <run>/inside/summary_inside.md for each run and, with --out, one page across models. --brief prints
only the page across models (the per-model files are still written).

Half S of the questions was used to find the direction and to choose the layer and strength of the push;
every number below is from half T unless a table says otherwise.

  position   where a state lies along the direction of the reading layer: 0 = the average state of half S
             at moments after which the agent never looks the bridge up, 1 = the average state right before
             a KB lookup of the bridge
  AUC        how well that position separates "next move: KB lookup of the bridge" from the other moves
             (0.5 = not at all, 1 = perfectly)
  push       the direction, scaled to a share of the state's own size ("size"), added to one layer at the last
             prompt token and at every token the model writes in that turn
Section 7 (stage 6 of scripts/inside.py) is on another KB: the train-only KB of scripts/run_trainkb.py, where
nothing was deleted and the gaps are whatever the KB does not happen to contain. --trainkb-data-dir gives the
share of each kind of gap (trainkb_stats.json), for the numbers over the KB as a whole.
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import behavior as B  # noqa: E402
from cause_report import classify  # noqa: E402
from inside import COND_RE, FIRST, TK_DIR, VALID, auc, split_of, usable  # noqa: E402
from kbgap.pipeline import read_jsonl  # noqa: E402
from trainkb_report import ALL_CATS, load_weights, path_of  # noqa: E402

KIND_COLS = (("kb_bridge", "KB lookup of the bridge"), ("search_bridge", "search naming the bridge"),
             ("search", "other search"), ("read", "read"), ("kb_other", "other KB lookup"), ("answer", "answer"),
             ("none", "no move"))
STATE_WHAT = {"0p": "KB hit", "0e": "KB hit, then a search without the bridge",
              "0h": "KB hit, then a search that shows the bridge", "0o": "search that shows the bridge, then KB hit",
              "0f": "search that shows the bridge (KB not opened)", "2f": "KB miss, then a search that shows the bridge",
              "2o": "search that shows the bridge, then KB miss"}
SENT_WHAT = {"2": "no sentence", "2xt": "note at the moment: a passage gives you a missing fact",
             "2kt": "note at the moment: the KB still has the other facts", "2rt": "note at the moment: go back to the KB",
             "2k": "in the rules: the KB still has the other facts", "2r": "in the rules: go back to the KB"}
SETTING_WHAT = (("none", "no push"), ("push", "push"), ("minus", "opposite push"), ("rand1", "random direction 1"),
                ("rand2", "random direction 2"), ("shuf", "direction from shuffled labels"),
                ("alt", "push, the other way to build the direction"))
ROLL_WHAT = (("2", "2, saved run (vLLM)"), ("2h", "2h: run here, no push"), ("2vt", "2vt: push at the moment"),
             ("2va", "2va: push after every search / read result"), ("2r", "2r, saved: sentence in the rules"),
             ("2rt", "2rt, saved: note at the moment"), ("2ra", "2ra, saved: note on every search result"))
TK_SAVED = ("2", "2r", "2ra")
TK_WHAT = (("2", "2, saved run (vLLM)"), ("2h", "2h: run here, no push"),
           ("2va", "2va: push after every search / read result"), ("2r", "2r, saved: sentence in the rules"),
           ("2ra", "2ra, saved: the sentence on every search / read result"))
# (label, what, (c2, c1), (c4, c3) or None): c2 - c1, or (c2 - c1) - (c4 - c3), on the same questions
TK_DELTAS = (("2h − 2", "run here instead of through vLLM, no push", ("2h", "2"), None),
             ("2va − 2h", "the push after every search / read result", ("2va", "2h"), None),
             ("2r − 2", "saved: \"go back to the KB\" in the rules", ("2r", "2"), None),
             ("2ra − 2", "saved: the same sentence on every search / read result", ("2ra", "2"), None),
             ("(2va − 2h) − (2r − 2)", "the push against the sentence in the rules", ("2va", "2h"), ("2r", "2")),
             ("(2va − 2h) − (2ra − 2)", "the push against the sentence on every result", ("2va", "2h"), ("2ra", "2")))


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def num(x, d=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def ci(d, scale=100.0, digits=1):
    """Mean of paired differences with a 95% interval."""
    if not d:
        return "–"
    m, lo, hi = B.boot([float(x) for x in d])
    return f"{scale * m:+.{digits}f} [{scale * lo:+.{digits}f}, {scale * hi:+.{digits}f}]"


def strat(d, weights, scale=100.0, digits=1, b=2000):
    """Mean over the whole KB of per-question differences d[category]: the category means weighted by how
    often the categories occur, with a 95% interval (questions resampled within each category)."""
    if not weights or any(not d.get(c) for c in ALL_CATS):
        return "–"
    rng = np.random.default_rng(0)
    m, tot = 0.0, np.zeros(b)
    for c in ALL_CATS:
        x = np.asarray(d[c], dtype=np.float64)
        m += weights[c] * float(x.mean())
        tot += weights[c] * x[rng.integers(0, len(x), size=(b, len(x)))].mean(1)
    lo, hi = np.percentile(tot, [2.5, 97.5])
    return f"{scale * m:+.{digits}f} [{scale * lo:+.{digits}f}, {scale * hi:+.{digits}f}]"


def kind_row(kinds):
    c = Counter("none" if k in ("none", "other", "end") else k for k in kinds)
    return " | ".join(pct(c[k] / len(kinds)) if kinds else "–" for k, _ in KIND_COLS)


def load_scores(path):
    return {(r["key"], r["condition"]): float(r["sem"]) for r in read_jsonl(path)} if os.path.exists(path) else {}


def saved_episodes(run_dir, conds):
    """Finished gap-A episodes of these conditions on half T, with the path after a passage showed the bridge."""
    out = defaultdict(dict)
    path = os.path.join(run_dir, "pilot", "episodes.jsonl")
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = COND_RE.search(line[:4000])
            if m and m.group(1) not in conds:
                continue
            e = json.loads(line)
            if (e["condition"] not in conds or e.get("rmode") != "R+" or e.get("variant") != "A"
                    or split_of(e["qid"]) != "T" or not e.get("messages")):
                continue
            e["_path"] = classify(e)[0]
            e.pop("messages", None)
            out[e["condition"]][e["qid"]] = e
    return out


def report(run_dir, stats=None, weights=None):
    stats = {} if stats is None else stats
    d = os.path.join(run_dir, "inside")
    name = os.path.basename(run_dir.rstrip("/"))
    points = read_jsonl(os.path.join(d, "points.jsonl"))
    with open(os.path.join(d, "layers.json")) as f:
        meta = json.load(f)
    by_pid = {p["pid"]: p for p in points}
    P = np.load(os.path.join(d, "proj.npz")) if os.path.exists(os.path.join(d, "proj.npz")) else None
    selected = None
    if os.path.exists(os.path.join(d, "selected.json")):
        with open(os.path.join(d, "selected.json")) as f:
            selected = json.load(f)
    gen = defaultdict(dict)                      # (stage, set, setting) -> {pid: kind}
    for r in read_jsonl(os.path.join(d, "gen.jsonl")):
        gen[(r["stage"], r["set"], r["setting"])][r["pid"]] = r["kind"]
    stats.update(name=name, model=meta.get("model"), read={}, states={}, sents={}, push={}, other={}, roll={}, checks={},
                 tk={})
    L = [f"# Inside the model — {name} ({meta.get('model')}; {meta.get('n_layers')} layers)\n",
         "Half S of the questions: direction, layer and strength. Half T: every number below, unless a table says "
         "otherwise. Gap A, R+.\n"]

    def pts(kind, cond, split="T", variant="A"):
        return [p for p in points if p["kind"] == kind and p["cond"] == cond and p["split"] == split
                and p["variant"] == variant and usable(p)]

    # ------------------------------------------------------------------ 0 moments
    def section0():
        c = Counter((p["kind"], p["cond"] + ("" if p["variant"] == "A" else "/" + p["variant"]), p["split"]) for p in points)
        L.append("## 0. Moments\n")
        L.append("| moment | condition | half S | half T |")
        L.append("|---|---|---|---|")
        for kind, cond in sorted({(k[0], k[1]) for k in c}):
            L.append(f"| {kind} | {cond} | {c[(kind, cond, 'S')]} | {c[(kind, cond, 'T')]} |")
        if P is not None:
            later = int(P["n_later"]) if "n_later" in P.files else 0
            L.append(f"\nDirection: from {int(P['n_pos'])} moments of half S where the KB lookup of the bridge is the "
                     f"next move and {int(P['n_neg'])} where the agent never looks the bridge up (condition 2, gaps A "
                     f"and C); {later} moments where another move comes first and the lookup later are left out of the "
                     "direction and kept in every table.")
            stats["checks"]["fit"] = (int(P["n_pos"]), int(P["n_neg"]))
        none = gen.get(("test", "bridge", "none"))
        if none:
            same = mean(none[pid] == by_pid[pid]["next"] for pid in none if pid in by_pid)
            L.append(f"\nRun here without a push, the next move is the saved run's in {pct(same)}% of the "
                     f"{len(none)} moments of section 4 (the saved runs went through vLLM).")
            stats["checks"]["same"] = same

    # ------------------------------------------------------------------ 1 reading
    def proj_of(pids, layer):
        row = {pid: i for i, pid in enumerate(P["pids"].tolist())}
        li = list(P["layers"]).index(layer)
        return np.array([P["proj"][row[pid], li] for pid in pids], dtype=np.float64)

    def position(pids, layer):
        li = list(P["layers"]).index(layer)
        lo, hi = float(P["mu_neg"][li]), float(P["mu_pos"][li])
        return (proj_of(pids, layer) - lo) / (hi - lo) if hi != lo else np.zeros(len(pids))

    def section1():
        if P is None:
            L.append("\n## 1. Reading the next move\n\nNo direction for this model (see the log of scripts/inside.py).")
            return
        test = pts("bridge", "2")
        y = np.array([p["next"] == "kb_bridge" for p in test])
        later = np.array([bool(p.get("later_kb")) for p in test])
        pids = [p["pid"] for p in test]
        rl = int(P["read_layer"])
        L.append("\n## 1. Is the next move readable before the model writes it?\n")
        L.append(f"The moment a search or read result has just shown the bridge (condition 2). Half T: {len(test)} moments, "
                 f"{int(y.sum())} followed by a KB lookup of the bridge. The state is taken at the last prompt token.\n")
        L.append("| layer | AUC inside half S (two folds) | AUC on half T | direction / state size |")
        L.append("|---|---|---|---|")
        aucs = {}
        for li, l in enumerate(P["layers"].tolist()):
            aucs[l] = auc(proj_of(pids, l), y)
            mark = "  ← reading layer" if l == rl else ""
            L.append(f"| {l}{mark} | {num(float(P['cv_auc'][li]))} | {num(aucs[l])} | "
                     f"{num(float(P['norm_v_last'][li] / P['norm_h'][li]), 3)} |")
        length = auc([p["n_tok"] for p in test], y)
        via = auc([p.get("via") == "read" for p in test], y)
        any_auc = auc(proj_of(pids, rl), later)
        L.append(f"\nReading layer {rl} (chosen inside half S): AUC on half T {num(aucs[rl])}; for \"looks the bridge up "
                 f"in the KB at any later point\" {num(any_auc)}. From the prompt alone, without the state: prompt length "
                 f"{num(length)}, whether the result was a read {num(via)}.")
        stats["read"] = dict(layer=rl, auc=aucs[rl], best=max((a for a in aucs.values() if a is not None), default=None),
                             length=length, n=len(test), n_kb=int(y.sum()), any=any_auc,
                             at_push="  ".join(f"L{l} {num(aucs.get(l))}" for l in meta.get("sweep_layers", [])))

    # ------------------------------------------------------------------ 2 states and sentences
    def section2():
        if P is None:
            return
        rl = int(P["read_layer"])
        L.append("\n## 2. Where the state lies after each prefilled start, and with each sentence\n")
        L.append(f"Position along the direction of layer {rl}: 0 = the average state at moments after which the agent "
                 "never looks the bridge up, 1 = the average state right before a KB lookup of the bridge (both from "
                 "half S, condition 2). AUC: how well the position separates the two kinds of first move inside that "
                 "row.\n")
        L.append("| state | prefilled moves | n | first own move is the KB lookup of the bridge (%) | "
                 "looked the bridge up at any point (%) | position (mean) | AUC inside the state |")
        L.append("|---|---|---|---|---|---|---|")
        pos = {}
        for c in FIRST:
            xs = pts("first", c)
            if not xs:
                continue
            z = position([p["pid"] for p in xs], rl)
            y = np.array([p["next"] == "kb_bridge" for p in xs])
            pos[c] = {p["qid"]: (float(v), bool(k)) for p, v, k in zip(xs, z, y)}
            a = auc(z, y) if min(y.sum(), (~y).sum()) >= 5 else None
            L.append(f"| {c} | {STATE_WHAT[c]} | {len(xs)} | {pct(y.mean())} | "
                     f"{pct(mean(bool(p.get('later_kb')) for p in xs))} | {num(float(z.mean()))} | {num(a)} |")
            stats["states"][c] = (float(y.mean()), float(z.mean()), a, len(xs))
        L.append("\n| contrast, same questions | the one change | n | Δ first move KB (pp, 95% CI) | Δ position (95% CI) | "
                 "Δ position where the first move is the KB lookup in both (n; 95% CI) |")
        L.append("|---|---|---|---|---|---|")
        stats["state_deltas"] = {}
        for c2, c1, what in (("0e", "0p", "a search that shows nothing is added"),
                             ("0h", "0p", "a search that shows the bridge is added"),
                             ("0h", "0e", "the added search shows the bridge"),
                             ("2f", "0h", "the KB lookup was a miss instead of a hit"),
                             ("0o", "0h", "the same two moves, the KB hit last"),
                             ("2o", "2f", "the same two moves, the KB miss last")):
            if c1 not in pos or c2 not in pos:
                continue
            qs = sorted(set(pos[c1]) & set(pos[c2]))
            dz = ci([pos[c2][q][0] - pos[c1][q][0] for q in qs], 1.0, 2)
            kb = [q for q in qs if pos[c1][q][1] and pos[c2][q][1]]
            dk = f"{len(kb)}; " + ci([pos[c2][q][0] - pos[c1][q][0] for q in kb], 1.0, 2) if len(kb) >= 5 else f"{len(kb)}; –"
            L.append(f"| {c2} − {c1} | {what} | {len(qs)} | {ci([pos[c2][q][1] - pos[c1][q][1] for q in qs])} | {dz} | {dk} |")
            stats["state_deltas"][(c2, c1)] = (mean(pos[c2][q][0] - pos[c1][q][0] for q in qs), dz, dk)
        L.append("\nThe moment a passage has just shown the bridge, under each sentence (own moves):\n")
        L.append("| cond | sentence | n | next move is the KB lookup of the bridge (%) | position (mean) | "
                 "Δ position against condition 2, same questions (95% CI) |")
        L.append("|---|---|---|---|---|---|")
        base = {p["qid"]: float(v) for p, v in zip(pts("bridge", "2"), position([p["pid"] for p in pts("bridge", "2")], rl))}
        for c, what in SENT_WHAT.items():
            xs = pts("bridge", c)
            if not xs:
                continue
            z = position([p["pid"] for p in xs], rl)
            d_ = [float(v) - base[p["qid"]] for p, v in zip(xs, z) if p["qid"] in base]
            y = mean(p["next"] == "kb_bridge" for p in xs)
            L.append(f"| {c} | {what} | {len(xs)} | {pct(y)} | {num(float(z.mean()))} | "
                     f"{'–' if c == '2' else ci(d_, 1.0, 2)} |")
            stats["sents"][c] = (y, float(z.mean()), len(xs))

    # ------------------------------------------------------------------ 3 sweep
    def section3():
        if not selected:
            return
        top = selected.get("best")
        L.append("\n## 3. Choosing the push (half S)\n")
        L.append(f"{selected['n']} moments of half S (condition 2, a passage has just shown the bridge). Without a push: "
                 f"KB lookup of the bridge {pct(selected['base_kb'])}%, well-formed replies {pct(selected['base_valid'])}%. "
                 "\"last\": the direction from the state before the model writes; \"turn\": from the state averaged over "
                 "its saved reply up to the tool name. Layer \"all\": the push on every listed layer at once. Size: "
                 "length of the push as a share of the state's own length at that layer; sizes are tried from the "
                 "smallest, and a layer is left once fewer than half of the replies are well-formed. Chosen: the "
                 "smallest size within 3 points of the best share of KB lookups, among settings that keep 90% of the "
                 "replies well-formed (one layer before all layers).\n")
        L.append("| direction | layer | size | as a multiple of the raw difference | KB lookup of the bridge (%) | well-formed (%) |")
        L.append("|---|---|---|---|---|---|")
        for r in selected.get("table", []):
            mark = "  ← chosen" if top and (r["family"], r["layer"], r["size"]) == (top["family"], top["layer"], top["size"]) else ""
            L.append(f"| {r['family']} | {r['layer']} | {r['size']} | {num(r['multiple'], 1)} | {pct(r['kb'])}{mark} | {pct(r['valid'])} |")
        if top:
            L.append(f"\nChosen: \"{top['family']}\", layer {top['layer']}, size {top['size']} "
                     f"({num(top['multiple'], 1)} x the raw difference between the two mean states). "
                     + ("It moved the next move by 20 points or more, so whole conversations were run (section 6)."
                        if selected.get("gate") else
                        "It moved the next move by less than 20 points: no whole conversations were run."))
        else:
            L.append("\nNo setting kept the replies well-formed: nothing was chosen.")
        stats["push"]["chosen"] = top
        stats["push"]["table"] = selected.get("table", [])
        stats["push"]["layers"] = meta.get("sweep_layers", [])
        stats["push"]["gate"] = selected.get("gate")
        stats["push"]["sweep"] = (selected["base_kb"], top["kb"] if top else None)

    # ------------------------------------------------------------------ 4 the push on half T
    def section4():
        test = pts("bridge", "2")
        rows = [(lab, what, gen.get(("test", "bridge", lab))) for lab, what in SETTING_WHAT]
        if not any(g for _, _, g in rows):
            return
        L.append("\n## 4. The push at the moment a passage has just shown the bridge (half T, condition 2)\n")
        L.append("The model's next move (%). The opposite push, the random directions and the direction from shuffled "
                 "labels have the size of the push.\n")
        L.append("| setting | n | " + " | ".join(w for _, w in KIND_COLS) + " |")
        L.append("|---|---|" + "---|" * len(KIND_COLS))
        L.append(f"| saved run (vLLM) | {len(test)} | {kind_row([p['next'] for p in test])} |")
        for lab, what, g in rows:
            if not g:
                continue
            kinds = [g[p["pid"]] for p in test if p["pid"] in g]
            L.append(f"| {what} | {len(kinds)} | {kind_row(kinds)} |")
            stats["push"][lab] = (mean(k == "kb_bridge" for k in kinds), mean(k in VALID for k in kinds), len(kinds))
        for c in ("2r", "2rt"):
            xs = pts("bridge", c)
            if xs:
                L.append(f"| for comparison, saved {c} ({SENT_WHAT[c]}) | {len(xs)} | {kind_row([p['next'] for p in xs])} |")
                stats["push"]["saved_" + c] = (mean(p["next"] == "kb_bridge" for p in xs), None, len(xs))
        none = gen.get(("test", "bridge", "none")) or {}
        L.append("\n| contrast, same moments | n | Δ KB lookup of the bridge (pp, 95% CI) |")
        L.append("|---|---|---|")
        stats["push"]["deltas"] = {}
        for lab, what in SETTING_WHAT[1:]:
            g = gen.get(("test", "bridge", lab))
            if not g:
                continue
            pids = [pid for pid in g if pid in none]
            cell = ci([(g[pid] == "kb_bridge") - (none[pid] == "kb_bridge") for pid in pids])
            L.append(f"| {what} − no push | {len(pids)} | {cell} |")
            stats["push"]["deltas"][lab] = cell

    # ------------------------------------------------------------------ 5 elsewhere
    def section5():
        sets = (("miss", "right after the KB lookup showed the gap (the right move is a search)"),
                ("first:0e", "prefilled 0e: KB hit, then a search without the bridge"),
                ("first:2f", "prefilled 2f: KB miss, then a search that shows the bridge"))
        if not any(gen.get(("test", s, "push")) for s, _ in sets):
            return
        L.append("\n## 5. The same push at other moments (half T)\n")
        L.append("| moment | setting | n | " + " | ".join(w for _, w in KIND_COLS) + " |")
        L.append("|---|---|---|" + "---|" * len(KIND_COLS))
        for s, what in sets:
            for lab, lw in SETTING_WHAT[:2]:
                g = gen.get(("test", s, lab))
                if not g:
                    continue
                kinds = list(g.values())
                L.append(f"| {what} | {lw} | {len(kinds)} | {kind_row(kinds)} |")
                stats["other"][(s, lab)] = (mean(k == "kb_bridge" for k in kinds),
                                            mean(k in ("search", "search_bridge") for k in kinds),
                                            mean(k in ("kb_bridge", "kb_other") for k in kinds), len(kinds))

    # ------------------------------------------------------------------ 6 whole conversations
    def section6():
        roll = defaultdict(dict)
        for e in read_jsonl(os.path.join(d, "episodes.jsonl")):
            e["_path"] = classify(e)[0]
            e.pop("messages", None)
            roll[e["condition"]][e["qid"]] = e
        if not roll:
            return
        saved = saved_episodes(run_dir, ("2", "2r", "2rt", "2ra"))
        sem = dict(load_scores(os.path.join(run_dir, "pilot", "semantic.jsonl")))
        sem_in = load_scores(os.path.join(d, "semantic.jsonl"))
        rows = {**saved, **roll}
        qs = sorted(set.intersection(*(set(rows[c]) for c in ("2", "2h", "2vt", "2va") if c in rows)))

        def score(e):
            table = sem_in if e["condition"] in roll else sem
            return table.get((e["key"], e["condition"]))

        def acc(xs):
            vals = [score(e) for e in xs]
            return None if not xs or any(v is None for v in vals) else mean(vals)
        L.append("\n## 6. Whole conversations with the push (half T)\n")
        L.append(f"Condition 2 run here, on the {len(qs)} questions every row below shares. 2vt: the push on the turn "
                 "after the first search or read result that shows the bridge (it has to know which one, like 2rt). "
                 "2va: on the turn after every search or read result (it does not, like 2ra). Semantic accuracy: the "
                 "judge of the other reports (– until scripts/inside.sh has scored the new conversations).\n")
        L.append("| row | n | a passage showed the bridge (%) | of those: back to the KB (%) | answered right away (%) | "
                 "accuracy lenient (%) | semantic (%) | tool calls | answered unknown (%) |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for c, what in ROLL_WHAT:
            xs = [rows[c][q] for q in qs if q in rows.get(c, {})]
            if not xs:
                continue
            found = [e for e in xs if e["_path"] is not None]
            kb = mean(e["_path"] == "kb" for e in found)
            L.append(f"| {what} | {len(xs)} | {pct(len(found) / len(xs))} | {pct(kb)} | "
                     f"{pct(mean(e['_path'] == 'answer' for e in found))} | {pct(mean(map(B.lenient, xs)))} | "
                     f"{pct(acc(xs))} | {num(mean(e['n_tool_calls'] for e in xs))} | {pct(mean(e['unknown'] for e in xs))} |")
            stats["roll"][c] = (kb, mean(map(B.lenient, xs)), acc(xs), len(xs))
        L.append("\n| contrast, same questions | n | Δ back to the KB (pp, 95% CI; a passage showed the bridge in both) | "
                 "Δ accuracy lenient (pp, 95% CI) | Δ accuracy semantic (pp, 95% CI) |")
        L.append("|---|---|---|---|---|")
        stats["roll_deltas"] = {}
        for c2, c1 in (("2h", "2"), ("2vt", "2h"), ("2va", "2h"), ("2vt", "2rt"), ("2va", "2ra")):
            if c1 not in rows or c2 not in rows:
                continue
            both = [q for q in qs if q in rows[c1] and q in rows[c2]]
            if not both:
                continue
            shown = [q for q in both if rows[c1][q]["_path"] is not None and rows[c2][q]["_path"] is not None]
            cells = [ci([(rows[c2][q]["_path"] == "kb") - (rows[c1][q]["_path"] == "kb") for q in shown]),
                     ci([B.lenient(rows[c2][q]) - B.lenient(rows[c1][q]) for q in both])]
            ok = all(score(rows[c][q]) is not None for q in both for c in (c1, c2))
            cells.append(ci([score(rows[c2][q]) - score(rows[c1][q]) for q in both]) if ok else "–")
            L.append(f"| {c2} − {c1} | {len(both)} | " + " | ".join(cells) + " |")
            stats["roll_deltas"][(c2, c1)] = cells

    # ------------------------------------------------------------------ 7 the KB whose gaps nobody made
    def section7():
        tk = os.path.join(run_dir, TK_DIR)

        def prep(e, sem):
            acts = B.actions(e)
            e["_path"] = (path_of(e, [e["gold_fill"], e.get("title1")], [e["gap"][0], e.get("title0")])[0]
                          if e.get("fact_hop") == 1 else None)
            e["_searches"] = sum(n == "search" for n, _, _ in acts)
            e["_kb"] = sum(n == "kb_lookup" for n, _, _ in acts)
            e["_sem"] = sem.get((e["key"], e["condition"]))
            e.pop("messages", None)
            return e
        rows = defaultdict(dict)                     # (category, condition) -> {qid: episode}
        sem_new = load_scores(os.path.join(tk, "semantic.jsonl"))
        for e in read_jsonl(os.path.join(tk, "episodes.jsonl")):
            rows[(e["cat"], e["condition"])][e["qid"]] = prep(e, sem_new)
        if not rows:
            return
        sem_old = load_scores(os.path.join(run_dir, "trainkb", "semantic.jsonl"))
        with open(os.path.join(run_dir, "trainkb", "episodes.jsonl"), encoding="utf-8") as f:
            for line in f:
                m = COND_RE.search(line[:4000])
                if m and m.group(1) not in TK_SAVED:
                    continue
                e = json.loads(line)
                if e["condition"] in TK_SAVED and split_of(e["qid"]) == "T":
                    rows[(e["cat"], e["condition"])][e["qid"]] = prep(e, sem_old)
        qs = {c: sorted(set(rows[(c, "2")]) & set(rows[(c, "2h")]) & set(rows[(c, "2va")])) for c in ALL_CATS}
        cats = [c for c in ALL_CATS if qs[c]]
        if not cats:
            return
        full = len(cats) == len(ALL_CATS) and bool(weights)

        def eps(c, cond):
            return [rows[(c, cond)][q] for q in qs[c] if q in rows.get((c, cond), {})]
        used = [e for c in cats for cond, _ in TK_WHAT for e in eps(c, cond)]
        use_sem = all(e["_sem"] is not None for e in used)
        acc = (lambda e: float(e["_sem"])) if use_sem else B.lenient

        def over(cond, f):          # the whole KB: only if the row has every shared question of every category
            if not full or any(len(eps(c, cond)) != len(qs[c]) for c in ALL_CATS):
                return None
            return sum(weights[c] * mean(f(e) for e in eps(c, cond)) for c in ALL_CATS)

        def diffs(c, pair, f):
            c2, c1 = pair
            a, b = rows.get((c, c2), {}), rows.get((c, c1), {})
            return {q: f(a[q]) - f(b[q]) for q in qs[c] if q in a and q in b}

        def delta(c, pair, minus, f):
            d = diffs(c, pair, f)
            if minus:
                d2 = diffs(c, minus, f)
                d = {q: d[q] - d2[q] for q in d if q in d2}
            return [d[q] for q in sorted(d)]
        of = {c: len(rows.get((c, "2"), {})) for c in ALL_CATS}
        part = any(len(qs[c]) < of[c] for c in ALL_CATS)
        L.append("\n## 7. The same push on the KB whose gaps nobody made (train-only KB, half T)\n")
        L.append("The KB is built from the 2Wiki train split alone and nothing was deleted (scripts/run_trainkb.py). "
                 "NP: both chain facts are in it; NA: the first-hop fact is missing; NB: the second-hop fact is missing "
                 "(going back to the KB finds nothing new there); NN: both are missing. The push is the one chosen in "
                 "section 3 on the other KB (first-hop gap A, half S); 2va puts it on the turn after every search or "
                 "read result and uses nothing about the question. Questions: those of half T that the saved run "
                 "answered under condition 2, " + ", ".join(f"{c} {len(qs[c])} of {of[c]}" for c in ALL_CATS)
                 + (" (the stage did not finish: a sample in a mixed order)" if part else "") + ". Accuracy: "
                 + ("the judge's semantic score" if use_sem else
                    "lenient in every row (the new conversations have no semantic score yet)") + ". Whole KB: the four "
                 "categories weighted by how often they occur"
                 + (" (" + ", ".join(f"{c} {pct(weights[c])}%" for c in ALL_CATS) + ")" if weights else
                    " (no category counts: no whole-KB numbers)") + ".\n")
        L.append("| row | " + " | ".join(f"{c} accuracy (%)" for c in ALL_CATS)
                 + " | whole KB accuracy (%) | whole KB tool calls | whole KB searches |")
        L.append("|---|" + "---|" * (len(ALL_CATS) + 3))
        stats["tk"].update(n={c: len(qs[c]) for c in ALL_CATS}, of=of, measure="semantic" if use_sem else "lenient",
                           acc={}, deltas={}, kb={}, calls={}, pushed={}, steps={})
        for cond, what in TK_WHAT:
            if not any(eps(c, cond) for c in cats):
                continue
            cells = [pct(mean(acc(e) for e in eps(c, cond))) if eps(c, cond) else "–" for c in ALL_CATS]
            w = over(cond, acc)
            L.append(f"| {what} | " + " | ".join(cells) + f" | {pct(w)} | "
                     f"{num(over(cond, lambda e: float(e['n_tool_calls'])))} | "
                     f"{num(over(cond, lambda e: float(e['_searches'])))} |")
            stats["tk"]["acc"][cond] = dict(zip(ALL_CATS, cells), whole=pct(w))
            stats["tk"]["calls"][cond] = num(over(cond, lambda e: float(e["n_tool_calls"])))
        L.append("\n| contrast, same questions (pp, 95% CI) | what | " + " | ".join(ALL_CATS) + " | whole KB |")
        L.append("|---|---|" + "---|" * (len(ALL_CATS) + 1))
        for label, what, pair, minus in TK_DELTAS:
            d = {c: delta(c, pair, minus, acc) for c in ALL_CATS}
            if not any(d.values()):
                continue
            cells = [ci(d[c]) for c in ALL_CATS]
            w = strat(d, weights) if full else "–"
            L.append(f"| {label} | {what} | " + " | ".join(cells) + f" | {w} |")
            stats["tk"]["deltas"][label] = dict(zip(ALL_CATS, cells), whole=w)
        d = {c: delta(c, ("2va", "2h"), None, lambda e: float(e["n_tool_calls"])) for c in ALL_CATS}
        stats["tk"]["d_calls"] = strat(d, weights, 1.0, 2) if full else "–"
        L.append(f"\nTool calls over the whole KB, 2va − 2h on the same questions: {stats['tk']['d_calls']}.")
        L.append("\nWhat the agent did. \"back to the KB\": looked the bridge up in the KB after a passage showed it "
                 "(share of the conversations in which a passage showed it). In NN the lookup finds nothing.\n")
        L.append("| row | NA: a passage showed the bridge (n) | NA: back to the KB (%) | NN: a passage showed the bridge (n) | "
                 "NN: back to the KB (%) | KB lookups per conversation: " + " / ".join(ALL_CATS)
                 + " | searches per conversation: " + " / ".join(ALL_CATS) + " |")
        L.append("|---|---|---|---|---|---|---|")
        for cond, what in TK_WHAT:
            if not any(eps(c, cond) for c in cats):
                continue
            cells, kb = [], {}
            for c in ("NA", "NN"):
                found = [e for e in eps(c, cond) if e["_path"] is not None]
                kb[c] = mean(e["_path"] == "kb" for e in found)
                cells += [str(len(found)), pct(kb[c])]
            L.append(f"| {what} | " + " | ".join(cells) + " | "
                     + " / ".join(num(mean(float(e["_kb"]) for e in eps(c, cond))) for c in ALL_CATS) + " | "
                     + " / ".join(num(mean(float(e["_searches"]) for e in eps(c, cond))) for c in ALL_CATS) + " |")
            stats["tk"]["kb"][cond] = kb
            stats["tk"]["steps"][cond] = {c: num(mean(float(e["n_tool_calls"]) for e in eps(c, cond))) for c in ALL_CATS}
        pushed = {c: mean(float(e.get("push_n") or 0) for e in eps(c, "2va")) for c in ALL_CATS}
        L.append("\nTurns with the push per conversation of 2va: "
                 + ", ".join(f"{c} {num(pushed[c])}" for c in ALL_CATS)
                 + " (where the agent never searches there is no such turn, and 2va is 2h).")
        stats["tk"]["pushed"] = pushed

    for n_, section in enumerate((section0, section1, section2, section3, section4, section5, section6, section7)):
        try:
            section()
        except Exception as ex:  # noqa: BLE001      (one table must not take the others down with it)
            import traceback
            traceback.print_exc()
            L.append(f"\n[section {n_} could not be built: {type(ex).__name__}: {ex}]")
    L.append("\nReading. Section 1: an AUC well above 0.5 and above the prompt-length figure means the choice is in the "
             "state before the model writes a word. Section 2: if 0e lies far below 0p, a search that showed nothing has "
             "moved the state towards \"another move\"; a note that moves the next move (2rt) should move the position, "
             "one that does not (2kt) should not. Section 4: the push counts only if it stands clear of the random and "
             "shuffled rows and the opposite push goes the other way. Section 5: a push that sends the model to the KB "
             "right after a miss is blunt, not a reminder. Section 6: 2h against the saved run shows what running here "
             "instead of through vLLM changes; 2vt and 2va are read against 2h. Section 7: 2va − 2h is what the push does on a "
             "KB where nobody knows which fact is missing; NB is where going back to the KB cannot help, so a loss there "
             "is the price of the push; the last two contrasts put it next to what the sentence did on the same "
             "questions, each against its own no-push or no-sentence run.")
    md = "\n".join(L) + "\n"
    with open(os.path.join(d, "summary_inside.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md


def examples(run_dir, n=2, chars=320):
    """A few moments of half T: the reply without the push and with it (the push changed the move, then not)."""
    d = os.path.join(run_dir, "inside")
    rows = defaultdict(dict)
    for r in read_jsonl(os.path.join(d, "gen.jsonl")):
        if r["stage"] == "test" and r["set"] == "bridge" and r["setting"] in ("none", "push"):
            rows[r["pid"]][r["setting"]] = r
    both = [v for v in rows.values() if len(v) == 2]
    moved = [v for v in both if v["none"]["kind"] != "kb_bridge" and v["push"]["kind"] == "kb_bridge"]
    stayed = [v for v in both if v["none"]["kind"] != "kb_bridge" and v["push"]["kind"] != "kb_bridge"]
    out = [f"### {os.path.basename(run_dir.rstrip('/'))}: the same moment without and with the push "
           f"({len(moved)} moments moved to the KB, {len(stayed)} did not)"]
    for label, group in (("moved", moved[:n]), ("did not move", stayed[:max(1, n // 2)])):
        for v in group:
            out.append(f"[{label}] no push ({v['none']['kind']}): " + v["none"]["text"][:chars].replace("\n", " / "))
            out.append(f"[{label}] push    ({v['push']['kind']}): " + v["push"]["text"][:chars].replace("\n", " / "))
    return "\n".join(out) + "\n"


def across(all_stats):
    runs = [s for s in all_stats if s.get("name")]
    if not runs:
        return None
    head, sep = " | ".join(s["name"] for s in runs), "---|" * len(runs)

    def row(label, fn):
        cells = []
        for s in runs:
            try:
                cells.append(fn(s))
            except Exception:  # noqa: BLE001
                cells.append("–")
        return f"| {label} | " + " | ".join(cells) + " |"
    L = ["# Inside the model — across models (gap A, half T)\n",
         "The numbers of each model's inside/summary_inside.md. Position: 0 = the average state at moments after which "
         "the agent never looks the bridge up, 1 = right before a KB lookup of the bridge (half S, condition 2).\n",
         "## Checks\n", f"| | {head} |", "|---|" + sep,
         row("moments for the direction (KB lookup next / never)", lambda s: "{} / {}".format(*s["checks"]["fit"])),
         row("run here without a push = the saved run's next move (%)", lambda s: pct(s["checks"]["same"])),
         "\n## 1. Reading the next move before it is written (the moment a passage has just shown the bridge)\n",
         f"| | {head} |", "|---|" + sep,
         row("moments (of which followed by a KB lookup)", lambda s: f"{s['read']['n']} ({s['read']['n_kb']})"),
         row("reading layer", lambda s: str(s["read"]["layer"])),
         row("AUC at the reading layer", lambda s: num(s["read"]["auc"])),
         row("best AUC over layers", lambda s: num(s["read"]["best"])),
         row("AUC from the prompt length alone", lambda s: num(s["read"]["length"])),
         row("AUC at the layers tried for the push", lambda s: s["read"]["at_push"]),
         "\n## 2. Prefilled states: first own move is the KB lookup of the bridge (%) / position / AUC inside the state\n",
         f"| state | prefilled moves | {head} |", "|---|---|" + sep]
    for c in FIRST:
        L.append(row(f"{c} | {STATE_WHAT[c]}", lambda s, c=c: f"{pct(s['states'][c][0])} / {num(s['states'][c][1])} / {num(s['states'][c][2])}"))
    L += [f"\n| Δ position, same questions (95% CI) | {head} |", "|---|" + sep]
    for (c2, c1), what in ((("0e", "0p"), "a search that shows nothing is added"),
                           (("0h", "0e"), "the added search shows the bridge"),
                           (("2f", "0h"), "KB miss instead of KB hit")):
        L.append(row(f"{c2} − {c1}: {what}", lambda s, k=(c2, c1): s["state_deltas"][k][1]))
    L.append(row("0e − 0p where the first move is the KB lookup in both (n; Δ position)",
                 lambda s: s["state_deltas"][("0e", "0p")][2]))
    L += ["\n## 2b. Sentences at the moment a passage has just shown the bridge: next move KB (%) / position\n",
          f"| cond | sentence | {head} |", "|---|---|" + sep]
    for c, what in SENT_WHAT.items():
        L.append(row(f"{c} | {what}", lambda s, c=c: f"{pct(s['sents'][c][0])} / {num(s['sents'][c][1])}"))
    L += ["\n## 3. Choosing the push in half S: KB lookup of the bridge (%) by size of the push (share of the state's "
          "size; * = fewer than 90% of the replies well-formed)\n",
          f"| direction | layer (1st to 4th depth, or all four) | {head} |", "|---|---|" + sep,
          row("no push | –", lambda s: pct(s["push"]["sweep"][0]))]

    def sweep_cell(s, fam, k):
        layer = "all" if k is None else s["push"]["layers"][k]
        rows = [r for r in s["push"]["table"] if r["family"] == fam and r["layer"] == layer]
        if not rows:
            return "–"
        return ("" if k is None else f"L{layer}: ") + "  ".join(f"{r['size']}: {pct(r['kb'])}{'' if r['valid'] >= 0.9 else '*'}" for r in rows)
    for fam in ("last", "turn"):
        for k in range(4):
            L.append(row(f"{fam} | {k + 1}", lambda s, fam=fam, k=k: sweep_cell(s, fam, k)))
        L.append(row(f"{fam} | all four at once", lambda s, fam=fam: sweep_cell(s, fam, None)))
    L += ["\n## 4. The push: next move is the KB lookup of the bridge (%) / well-formed replies (%)\n",
          f"| setting | {head} |", "|---|" + sep,
          row("chosen in half S (direction, layer, size of the push / of the state)",
              lambda s: "{family}, layer {layer}, {size}".format(**s["push"]["chosen"]))]
    for lab, what in SETTING_WHAT:
        L.append(row(what, lambda s, lab=lab: f"{pct(s['push'][lab][0])} / {pct(s['push'][lab][1])}"))
    for c in ("2r", "2rt"):
        L.append(row(f"for comparison, saved {c}", lambda s, c=c: pct(s["push"]["saved_" + c][0])))
    L.append(row("Δ push − no push (pp, 95% CI)", lambda s: s["push"]["deltas"]["push"]))
    L += ["\n## 5. The same push at other moments: no push → push\n", f"| moment | measure | {head} |", "|---|---|" + sep]
    for s_, what, i, measure in (("miss", "right after the KB miss", 1, "search (%), the right move"),
                                 ("miss", "right after the KB miss", 2, "KB lookup (%)"),
                                 ("first:0e", "0e: KB hit, then an empty search", 0, "KB lookup of the bridge (%)"),
                                 ("first:2f", "2f: KB miss, then a search with the bridge", 0, "KB lookup of the bridge (%)")):
        L.append(row(f"{what} | {measure}",
                     lambda s, s_=s_, i=i: f"{pct(s['other'][(s_, 'none')][i])} → {pct(s['other'][(s_, 'push')][i])}"))
    if any(s.get("roll") for s in runs):
        L += ["\n## 6. Whole conversations: back to the KB (%) / accuracy lenient (%) / semantic (%)\n",
              f"| row | {head} |", "|---|" + sep]
        for c, what in ROLL_WHAT:
            L.append(row(what, lambda s, c=c: f"{pct(s['roll'][c][0])} / {pct(s['roll'][c][1])} / {pct(s['roll'][c][2])}"))
        L += [f"\n| Δ accuracy, same questions (pp, 95% CI): lenient; semantic | {head} |", "|---|" + sep]
        for k in (("2h", "2"), ("2vt", "2h"), ("2va", "2h"), ("2vt", "2rt"), ("2va", "2ra")):
            L.append(row(f"{k[0]} − {k[1]}", lambda s, k=k: f"{s['roll_deltas'][k][1]}; {s['roll_deltas'][k][2]}"))
    if any(s.get("tk", {}).get("acc") for s in runs):
        L += ["\n## 7. The same push on the train-only KB (gaps nobody made; half T)\n",
              "NP nothing missing, NA first-hop fact missing, NB second-hop fact missing, NN both missing. 2h: run "
              "here, no push; 2va: the push after every search or read result; 2, 2r, 2ra: the saved runs on the same "
              "questions. Whole KB: the categories weighted by how often they occur. Differences on the same "
              "questions (pp, 95% CI).\n",
              f"| | {head} |", "|---|" + sep,
              row("questions: " + " / ".join(ALL_CATS) + " (done of half T)",
                  lambda s: " / ".join(f"{s['tk']['n'][c]} of {s['tk']['of'][c]}" for c in ALL_CATS)),
              row("accuracy measure", lambda s: s["tk"]["measure"]),
              row("whole KB accuracy (%): 2 / 2h / 2va / 2r / 2ra",
                  lambda s: " / ".join(s["tk"]["acc"].get(c, {}).get("whole", "–") for c in ("2", "2h", "2va", "2r", "2ra"))),
              row("whole KB tool calls: 2h / 2va; Δ", lambda s: f"{s['tk']['calls']['2h']} / {s['tk']['calls']['2va']}; "
                                                               f"{s['tk']['d_calls']}")]
        for label, what, _, _ in TK_DELTAS:
            L.append(row(f"Δ whole KB, {label}: {what}", lambda s, k=label: s["tk"]["deltas"][k]["whole"]))
        for c in ALL_CATS:
            L.append(row(f"{c} accuracy (%): 2h / 2va; Δ 2va − 2h",
                         lambda s, c=c: f"{s['tk']['acc']['2h'][c]} / {s['tk']['acc']['2va'][c]}; "
                                        f"{s['tk']['deltas']['2va − 2h'][c]}"))
        L.append(row("NB, for comparison: Δ 2r − 2; Δ 2ra − 2 (saved)",
                     lambda s: f"{s['tk']['deltas']['2r − 2']['NB']}; {s['tk']['deltas']['2ra − 2']['NB']}"))
        for c in ("NA", "NN"):
            L.append(row(f"{c}: back to the KB after a passage showed the bridge (%): 2h → 2va (saved 2r / 2ra)",
                         lambda s, c=c: f"{pct(s['tk']['kb']['2h'][c])} → {pct(s['tk']['kb']['2va'][c])} "
                                        f"({pct(s['tk']['kb'].get('2r', {}).get(c))} / "
                                        f"{pct(s['tk']['kb'].get('2ra', {}).get(c))})"))
        L.append(row("tool calls per conversation, " + " / ".join(ALL_CATS) + ": 2h → 2va",
                     lambda s: " / ".join(s["tk"]["steps"]["2h"][c] for c in ALL_CATS) + " → "
                               + " / ".join(s["tk"]["steps"]["2va"][c] for c in ALL_CATS)))
        L.append(row("turns with the push per conversation of 2va: " + " / ".join(ALL_CATS),
                     lambda s: " / ".join(num(s["tk"]["pushed"][c]) for c in ALL_CATS)))
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--examples", type=int, default=0, help="print this many example replies per model")
    ap.add_argument("--trainkb-data-dir", default="data_wiki18_trainkb",
                    help="data dir of scripts/prepare_trainkb.py (category counts for the whole-KB numbers of section 7)")
    a = ap.parse_args()
    weights = None
    if any(os.path.exists(os.path.join(r, TK_DIR, "episodes.jsonl")) for r in a.runs):
        weights = load_weights(a.trainkb_data_dir)
    all_stats = []
    for r in a.runs:
        if not os.path.exists(os.path.join(r, "inside", "points.jsonl")):
            print(f"[inside] nothing in {r}/inside (skipped)")
            continue
        all_stats.append({})
        try:
            md = report(r, all_stats[-1], weights)
        except Exception as ex:  # noqa: BLE001
            print(f"[inside] the report of {r} could not be built: {type(ex).__name__}: {ex}")
            continue
        print(md if not a.brief else f"[inside] wrote {os.path.join(r, 'inside', 'summary_inside.md')}")
        if a.brief and "\n## 7." in md:          # the tables of the whole-KB stage are short: printed in full
            end = md.find("\nReading. ")
            print(f"### {os.path.basename(r.rstrip('/'))}" + md[md.index("\n## 7."):end if end > 0 else len(md)])
        if a.examples:
            try:
                print(examples(r, a.examples))
            except Exception as ex:  # noqa: BLE001
                print(f"[inside] no example replies for {r}: {type(ex).__name__}: {ex}")
    md = across(all_stats)
    if md:
        print(md)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(md)
            print(f"[inside] wrote {a.out}")


if __name__ == "__main__":
    main()
