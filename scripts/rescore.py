"""Semantic re-scoring: one judge model decides whether each answer means the reference answer.

Exact match is too strict ("France" vs "French") and "the reference is contained in the answer" is too
lenient; this third score sits between them and is what the lenient/strict disagreement is checked
against. Use ONE judge for all models' runs so that scores are comparable.

python scripts/rescore.py runs/a/pilot runs/b/pilot ... --model Qwen/Qwen3-32B --base-url http://localhost:8000/v1
Writes <run_dir>/semantic.jsonl ({key, condition, sem, judged}); finished episodes are skipped.
No judge call is made for "unknown" (not correct) or for an exact / same-entity match (correct).
--out-name semantic_alt.jsonl: the same scoring by a second judge, kept in its own file
(scripts/judge_agreement.py compares the two).
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kbgap.judge import same_answer  # noqa: E402
from kbgap.pipeline import read_jsonl, repair_tail  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--out-name", default="semantic.jsonl", help="file name inside each run dir")
    a = ap.parse_args()
    from kbgap.llm import ChatLLM
    llm = ChatLLM(a.model, a.base_url, a.api_key, max_tokens=64, no_thinking=a.no_thinking)
    lock = threading.Lock()
    for d in a.run_dirs:
        path = os.path.join(d, "episodes.jsonl")
        if not os.path.exists(path):
            print(f"[rescore] skip {d}: no episodes", flush=True)
            continue
        out_path = os.path.join(d, a.out_name)
        done = {(r["key"], r["condition"]) for r in read_jsonl(out_path)} if os.path.exists(out_path) else set()
        todo = [e for e in read_jsonl(path) if (e["key"], e["condition"]) not in done]
        t0 = time.time()
        stats = {"judged": 0, "yes": 0, "n": 0}

        def score(e, f):
            pred = str(e.get("prediction") or "").strip()
            if e.get("unknown") or not pred:
                sem, judged = False, False
            elif e["em"] > 0 or e.get("alias", 0) > 0:
                sem, judged = True, False
            else:
                sem, judged = same_answer(llm, e["question"], str(e["gold"]), pred), True
            with lock:
                f.write(json.dumps({"key": e["key"], "condition": e["condition"], "sem": sem, "judged": judged,
                                    "judge": a.model}) + "\n")
                f.flush()
                stats["n"] += 1
                stats["judged"] += judged
                stats["yes"] += judged and sem
                if stats["n"] % 2000 == 0:
                    print(f"[rescore] {d}: {stats['n']}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)

        repair_tail(out_path)            # a line cut off by a stopped job is dropped and scored again
        with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(lambda e: score(e, f), todo))
        print(f"[rescore] {d}: {len(todo)} new episodes, {stats['judged']} judged "
              f"({stats['yes']} accepted), {len(done)} already scored ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
