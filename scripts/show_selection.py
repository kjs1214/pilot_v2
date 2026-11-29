"""Look at the questions selection threw out, e.g. those whose source passage does not state the fact.

python scripts/show_selection.py runs/qwen3-32b/dev                      # source_not_stated, 10 shown
python scripts/show_selection.py runs/qwen3-32b/pilot --reason full_kb_wrong --limit 5
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kbgap.pipeline import load_workspace, read_jsonl  # noqa: E402
from kbgap.retriever import doc_string  # noqa: E402
from kbgap.text import norm  # noqa: E402


def sentence_with(text: str, forms) -> str:
    for s in re.split(r"(?<=[.;])\s+", text):
        if any(f in norm(s) for f in forms):
            return s.strip()
    return text[:300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--reason", default="source_not_stated")
    ap.add_argument("--limit", type=int, default=10)
    a = ap.parse_args()
    rows = [r for r in read_jsonl(os.path.join(a.run_dir, "selection.jsonl")) if r.get("reason") == a.reason]
    print(f"{len(rows)} questions with reason {a.reason}")
    ws = load_workspace(a.data_dir)
    for r in rows[:a.limit]:
        print("=" * 100)
        print(f"{r['qid']}  Q: {r['question']}  (answer: {r['answer']})")
        for v in r.get("not_stated") or ["A"]:
            inst = ws.instances[r["qid"]][(v, "R+")]
            forms = [f for f in ws.kb.forms(inst.gold_fill) if len(f) >= 3]
            print(f"  [{v}] fact: {inst.gap_subject} | {inst.gap_relation} | {inst.gold_fill}")
            for pid in list(inst.source_docs)[:4]:
                print(f"      P{pid}: {sentence_with(doc_string(ws.search.docs[pid]), forms)[:300]}")


if __name__ == "__main__":
    main()
