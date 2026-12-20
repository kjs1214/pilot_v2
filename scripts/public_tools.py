"""Small steps of scripts/public571.sh (DESIGN 13.23).

python scripts/public_tools.py todo <records dir> <heldout_list.json> <condition> [<condition> ...]
    Prints how many (question, condition) records of the listed questions are still missing in
    <records dir>/episodes.jsonl (a failed record counts as there: the runner does not run it again either,
    unless --retry-failed).
    Prints the full count when the folder or the file does not exist yet.
python scripts/public_tools.py unscored <records dir> [<records dir> ...]
    Prints how many episodes of these folders have no semantic score yet (0: the judge has nothing to do).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kbgap.pipeline import read_jsonl  # noqa: E402


def todo(d, list_path, conds, retry_failed=False):
    with open(list_path, encoding="utf-8") as f:
        obj = json.load(f)
    qids = set(obj["qids"] if isinstance(obj, dict) else obj)
    have = set()
    path = os.path.join(d, "episodes.jsonl")
    if os.path.exists(path):
        for r in read_jsonl(path):
            if r.get("qid") in qids and r.get("condition") in conds and not (retry_failed and r.get("failed")):
                have.add((r["qid"], r["condition"]))
    return len(qids) * len(conds) - len(have)


def unscored(dirs):
    n = 0
    for d in dirs:
        ep = os.path.join(d, "episodes.jsonl")
        if not os.path.exists(ep):
            continue
        sem = os.path.join(d, "semantic.jsonl")
        done = {(r["key"], r["condition"]) for r in read_jsonl(sem)} if os.path.exists(sem) else set()
        n += sum((e["key"], e["condition"]) not in done for e in read_jsonl(ep))
    return n


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("todo")
    t.add_argument("dir")
    t.add_argument("list")
    t.add_argument("--retry-failed", action="store_true", help="a failed record counts as missing")
    t.add_argument("conds", nargs="+")
    u = sub.add_parser("unscored")
    u.add_argument("dirs", nargs="+")
    a = ap.parse_args()
    if a.cmd == "unscored":
        print(unscored(a.dirs))
        return
    print(todo(a.dir, a.list, set(a.conds), a.retry_failed))


if __name__ == "__main__":
    main()
