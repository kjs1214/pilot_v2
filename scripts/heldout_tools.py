"""Helpers of scripts/heldout5c.sh (DESIGN 13.13). No model calls.

python scripts/heldout_tools.py used RUNS_DIR --skip trainkb_heldout,trainkb_gate5c --out runs/heldout_used_qids.json
    Every question some earlier run touched: a qid in any episodes.jsonl or *.traces.jsonl, or in ANY row of any
    selection.jsonl under RUNS_DIR, rejected rows included (the subdirectories named in --skip, the new run's own,
    are left out). A selection tries the questions of a shuffled order until enough pass its filters, so what it
    tried is a random prefix of that order; leaving out the whole prefix keeps the rest a random sample, while
    leaving out only the questions that passed would take filter-passing questions out of the held-out pool.
    Written once: if --out exists it is kept as it is, so the held-out questions stay the same when the job is
    run again.
python scripts/heldout_tools.py overlap NEW_LIST OLD_FILE [OLD_FILE ...]
    Exit 5 if a question of NEW_LIST (the held-out list, or a selection) is in one of the older selection /
    episode files (missing files are skipped).
python scripts/heldout_tools.py same LIST [LIST ...]
    Exit 6 unless every file lists the same questions (every model runs the same held-out questions).
python scripts/heldout_tools.py pool --data-dir TK_DATA --ref-data-dir W18_DATA --used USED --seed 7 --offset 150 \
        --n 150 --min 100
    How many unused questions each category has after --offset: the sampling of run_trainkb.py --unfiltered
    --offset --exclude-used, without loading the KB or the retriever (a check before the GPU work starts). Exit 7
    if a category has fewer than --min.
python scripts/heldout_tools.py gate RUN_DIR --cond 5c --min 0.5 [--need 102] [--compare OLD_RUN_DIR --compare-cond 5s]
    The share of gap questions (NA, NB, NN) on which COND called kb_chain at least once. Exit 0 if it is at least
    --min, 4 if not; 2 if there is no such episode, 3 if there are fewer than --need (the gate has not run yet).
    --compare prints the same share for COMPARE_COND on the same questions in another run (13.12's 5s).
"""
import argparse
import glob
import json
import os
import random
import re
import sys

GAPS = ("NA", "NB", "NN")
QID_RE = re.compile(r'"qid": "([^"]+)"')
KEY_RE = re.compile(r'"key": "([^"|]+)\|')


def qids_of(path):
    """Question ids in a JSONL file (episodes, traces or a selection), read without parsing whole records, or in a
    JSON list {"qids": [...]} (the held-out list run_trainkb.py --heldout-out writes)."""
    out = set()
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        return set(obj["qids"] if isinstance(obj, dict) else obj)
    with open(path, encoding="utf-8") as f:
        for line in f:
            head = line[:20000]
            m = QID_RE.search(head) or KEY_RE.search(head)
            if m:
                out.add(m.group(1))
            elif line.strip():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                q = r.get("qid") or str(r.get("key", "")).split("|")[0]
                if q:
                    out.add(q)
    return out


def used(a):
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            n = len(json.load(f)["qids"])
        print(f"[used] kept {a.out} ({n} questions; written by the first run of this job)", flush=True)
        return 0
    skip = {s for s in a.skip.split(",") if s}
    files, qids = [], set()
    for path in sorted(glob.glob(os.path.join(a.runs_dir, "**", "*.jsonl"), recursive=True)):
        name = os.path.basename(path)
        parts = os.path.relpath(path, a.runs_dir).split(os.sep)
        if any(p in skip for p in parts[:-1]):
            continue
        if not (name in ("episodes.jsonl", "selection.jsonl") or name.endswith(".traces.jsonl")):
            continue
        got = qids_of(path)
        if got:
            files.append(f"{os.path.relpath(path, a.runs_dir)}: {len(got)}")
            qids |= got
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"qids": sorted(qids), "n": len(qids), "files": files}, f, indent=0)
    print(f"[used] {len(qids)} questions touched by earlier runs ({len(files)} files) -> {a.out}", flush=True)
    return 0


def overlap(a):
    new = qids_of(a.new)
    bad = 0
    for p in a.old:
        if not os.path.exists(p):
            continue
        both = new & qids_of(p)
        if both:
            print(f"[overlap] {len(both)} of the {len(new)} held-out questions are in {p}", flush=True)
        bad += len(both)
    if bad:
        print("[overlap] the held-out questions overlap questions used before: stop (DESIGN 13.13 runs on unused "
              "questions only)", flush=True)
        return 5
    print(f"[overlap] {len(new)} held-out questions, none in the {sum(os.path.exists(p) for p in a.old)} earlier "
          "selections checked", flush=True)
    return 0


def same(a):
    sets = [(p, qids_of(p)) for p in a.files if os.path.exists(p)]
    if not sets:
        print("[same] no held-out list found", flush=True)
        return 6
    base = sets[0][1]
    bad = [p for p, s in sets[1:] if s != base]
    for p in bad:
        print(f"[same] {p} lists other questions than {sets[0][0]}", flush=True)
    if bad:
        return 6
    print(f"[same] {len(sets)} models, the same {len(base)} held-out questions", flush=True)
    return 0


def jsonl_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dev_qids(ref_dir, seeds, n):
    """The dev-check questions of the main runs, left out of every train-only-KB sample (run_trainkb.dev_qids)."""
    by_q = {}
    for r in jsonl_rows(os.path.join(ref_dir, "instances.jsonl")):
        by_q.setdefault(r["qid"], set()).add((r["variant"], r["rmode"]))
    base = sorted(q for q, d in by_q.items() if {("A", "R+"), ("B", "R+"), ("C", "R+")} <= d)
    out = set()
    for sd in seeds:
        order = list(base)
        random.Random(sd).shuffle(order)
        out |= set(order[:n])
    return out


def pool(a):
    side = {r["qid"]: r for r in jsonl_rows(os.path.join(a.data_dir, "trainkb.jsonl"))}
    inst = {(r["qid"], r["variant"]) for r in jsonl_rows(os.path.join(a.data_dir, "instances.jsonl"))
            if r.get("rmode") == "R+"}
    seeds = [int(x) for x in str(a.exclude_seeds).split(",") if x.strip()]
    excluded = dev_qids(a.ref_data_dir, seeds, a.exclude_n) if seeds else set()
    with open(a.used, encoding="utf-8") as f:
        used_q = set(json.load(f)["qids"])
    low = []
    for cat in ("NP", "NA", "NB", "NN"):
        cands = sorted(q for q, s in side.items() if s["cat"] == cat and (q, cat) in inst)
        random.Random(a.seed).shuffle(cands)
        rest = [q for q in cands if q not in excluded][a.offset:]
        left = [q for q in rest if q not in used_q]
        take = min(len(left), a.n)
        print(f"[pool] {cat}: {len(cands)} questions; after position {a.offset}: {len(rest)}, of which "
              f"{len(rest) - len(left)} touched before, {len(left)} left -> {take} held-out", flush=True)
        if take < a.min:
            low.append(cat)
    if low:
        print(f"[pool] fewer than {a.min} unused questions in {', '.join(low)}: the held-out run cannot start "
              "(DESIGN 13.13)", flush=True)
        return 7
    return 0


def gap_episodes(path, cond):
    """{key: episode} of COND on the gap categories (the last record of a key counts, as in the reports)."""
    out = {}
    if not os.path.exists(path):
        return out
    tag = f'"condition": "{cond}"'
    with open(path, encoding="utf-8") as f:
        for line in f:
            if tag not in line:
                continue
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("condition") == cond and e.get("variant") in GAPS and e.get("rmode", "R+") == "R+":
                out[e["key"]] = e
    return out


def chain_used(e):
    return int((e.get("calls") or {}).get("kb_chain", 0)) > 0


def gate(a):
    path = os.path.join(a.run_dir, "episodes.jsonl")
    eps = gap_episodes(path, a.cond)
    if not eps:
        print(f"[gate] no {a.cond} episode in {path}", flush=True)
        return 2
    n = len(eps)
    if a.need and n < a.need:
        print(f"[gate] {n} of {a.need} {a.cond} gap episodes so far", flush=True)
        return 3
    k = sum(chain_used(e) for e in eps.values())
    ok = k / n >= a.min
    tag = os.path.basename(os.path.dirname(os.path.normpath(a.run_dir)))
    print(f"[gate] {tag}: {a.cond} called kb_chain on {k} of {n} gap questions ({100 * k / n:.0f}%); "
          f"needed {100 * a.min:.0f}%", flush=True)
    if a.compare:
        old = gap_episodes(os.path.join(a.compare, "episodes.jsonl"), a.compare_cond)
        both = [key for key in eps if key in old]
        if both:
            ko = sum(chain_used(old[key]) for key in both)
            print(f"[gate] the same questions under {a.compare_cond} ({a.compare}): kb_chain on {ko} of {len(both)} "
                  f"({100 * ko / len(both):.0f}%)", flush=True)
    print("[gate] " + ("PASS: go on to the held-out questions" if ok else
                       "STOP: 5c did not get this model to call kb_chain (DESIGN 13.13)"), flush=True)
    return 0 if ok else 4


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("used")
    u.add_argument("runs_dir")
    u.add_argument("--skip", default="trainkb_heldout,trainkb_gate5c")
    u.add_argument("--out", required=True)
    o = sub.add_parser("overlap")
    o.add_argument("new")
    o.add_argument("old", nargs="+")
    s = sub.add_parser("same")
    s.add_argument("files", nargs="+")
    p = sub.add_parser("pool")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--ref-data-dir", required=True)
    p.add_argument("--used", required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--offset", type=int, default=150)
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--min", type=int, default=100)
    p.add_argument("--exclude-seeds", default="999")
    p.add_argument("--exclude-n", type=int, default=64)
    g = sub.add_parser("gate")
    g.add_argument("run_dir")
    g.add_argument("--cond", default="5c")
    g.add_argument("--min", type=float, default=0.5)
    g.add_argument("--need", type=int, default=0)
    g.add_argument("--compare", default=None)
    g.add_argument("--compare-cond", default="5s")
    a = ap.parse_args()
    sys.exit({"used": used, "overlap": overlap, "same": same, "pool": pool, "gate": gate}[a.cmd](a))


if __name__ == "__main__":
    main()
