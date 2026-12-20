"""Small steps of scripts/think.sh (DESIGN 13.23): the same questions in a new folder, and a look at the first calls.

python scripts/think_tools.py copy runs/<model>-w18/trainkb_heldout runs/<model>-w18/trainkb_heldout_think
    The selection and the list of the run that is repeated, copied into the folder of the thinking run (once). If the
    folder has them already they must name the same questions, in the same order: exit 1 otherwise.
python scripts/think_tools.py check runs/<model>-w18/trainkb_heldout_think [--min-thoughts 0.5] [--max-cut 0.5]
    Reads think_calls.jsonl (one line per model call, written by kbgap/llm.py in thinking mode).
    exit 0  thinking is on and the replies arrive
         2  no call was logged
         4  stop: fewer than --min-thoughts of the calls have a thinking block (the switch does nothing on this server or
            model), or more than --max-cut of them ran out of tokens inside the thoughts (THINK_MAX_TOKENS too low)
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kbgap.pipeline import read_jsonl  # noqa: E402

LIST, SEL = "heldout_list.json", "selection.jsonl"


def qids_of(path):
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    return list(obj["qids"] if isinstance(obj, dict) else obj)


def copy(src, dst):
    for name in (LIST, SEL):
        if not os.path.exists(os.path.join(src, name)):
            print(f"[think] no {os.path.join(src, name)}: the run that is repeated has to exist first "
                  "(scripts/heldout5c.sh)")
            return 1
    want = qids_of(os.path.join(src, LIST))
    rows = {r["qid"]: r for r in read_jsonl(os.path.join(src, SEL)) if r.get("accepted")}
    missing = [q for q in want if q not in rows]
    if missing:
        print(f"[think] {len(missing)} of the {len(want)} listed questions are not in {os.path.join(src, SEL)}")
        return 1
    os.makedirs(dst, exist_ok=True)
    dl, ds = os.path.join(dst, LIST), os.path.join(dst, SEL)
    if os.path.exists(dl) or os.path.exists(ds):
        have = qids_of(dl) if os.path.exists(dl) else None
        sel = [r["qid"] for r in read_jsonl(ds) if r.get("accepted")] if os.path.exists(ds) else None
        if have != want or sel is None or sorted(sel) != sorted(want):
            print(f"[think] {dst} holds another list of questions than {src}: nothing is run "
                  "(move that folder away to start again)")
            return 1
        print(f"[think] {dst}: the {len(want)} questions of {src} (already there)")
        return 0
    with open(ds + ".tmp", "w", encoding="utf-8") as f:           # the listed questions only, in the list's order
        for q in want:
            f.write(json.dumps(rows[q], ensure_ascii=False) + "\n")
    os.replace(ds + ".tmp", ds)
    shutil.copyfile(os.path.join(src, LIST), dl + ".tmp")
    os.replace(dl + ".tmp", dl)
    by = {}
    for q in want:
        by[rows[q]["cat"]] = by.get(rows[q]["cat"], 0) + 1
    print(f"[think] {dst}: the {len(want)} questions of {src} {dict(sorted(by.items()))}")
    return 0


def stats(d):
    calls = read_jsonl(os.path.join(d, "think_calls.jsonl"))
    n = len(calls)
    if not n:
        return None
    with_th = sum(bool(c.get("tagged")) or c.get("think_chars", 0) > 0 for c in calls)
    cut = sum(bool(c.get("cut")) for c in calls)
    tok = sum(c.get("completion_tokens", 0) for c in calls)
    sec = sum(c.get("seconds", 0.0) for c in calls)
    small = sum(c.get("room") is not None and c.get("room") < max(x.get("room") or 0 for x in calls) for c in calls)
    return dict(n=n, thoughts=with_th / n, cut=cut / n, tokens=tok / n, seconds=sec / n, small_room=small / n)


def check(d, min_thoughts, max_cut):
    s = stats(d)
    if s is None:
        print(f"[think] {d}: no model call was logged (think_calls.jsonl is empty or missing)")
        return 2
    eps = read_jsonl(os.path.join(d, "episodes.jsonl"))
    th = [e for e in eps if e.get("thinking")]
    ans = sum(e.get("finish") == "answer" for e in th)
    print(f"[think] {d}: {s['n']} calls, a thinking block in {100 * s['thoughts']:.0f}%, cut inside the thoughts "
          f"{100 * s['cut']:.0f}%, {s['tokens']:.0f} tokens and {s['seconds']:.1f}s per call; "
          f"{len(th)} episodes, {ans} ended with an answer")
    if s["thoughts"] < min_thoughts:
        print(f"[think] STOP: fewer than {100 * min_thoughts:.0f}% of the calls have a thinking block. The switch does nothing "
              "here (a server or a model without it): these would be the thinking-off runs again, with sampling.")
        return 4
    if s["cut"] > max_cut:
        print(f"[think] STOP: more than {100 * max_cut:.0f}% of the calls ran out of tokens inside the thoughts. "
              "Raise THINK_MAX_TOKENS (scripts/env.sh) before spending the budget.")
        return 4
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("copy")
    c.add_argument("src")
    c.add_argument("dst")
    k = sub.add_parser("check")
    k.add_argument("dir")
    k.add_argument("--min-thoughts", type=float, default=0.5)
    k.add_argument("--max-cut", type=float, default=0.5)
    a = ap.parse_args()
    if a.cmd == "copy":
        raise SystemExit(copy(a.src, a.dst))
    raise SystemExit(check(a.dir, a.min_thoughts, a.max_cut))


if __name__ == "__main__":
    main()
