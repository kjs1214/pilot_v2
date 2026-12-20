"""Run one published method on our held-out questions, with its own code (kbgap/baselines/).

python scripts/run_baselines.py --method gog --src-root $WORK/baselines_src \
    --data-dir data_wiki18_trainkb --ref-data-dir data_wiki18 --run-dir runs/qwen3-32b-w18 \
    --model Qwen/Qwen3-32B --no-thinking --n 100

  --method   sr1 (Search-R1's loop and prompt, the served model), migres (B:migres and B:migres+kb; with
             MIGRES_NLI=on, B:migres+nli and B:migres+kb+nli), gog, dom,
             sr1-repro (the released checkpoint on a FlashRAG 2Wiki dev sample: the environment check)
  questions  the first --n per category of the held-out list of every run in --question-runs (default: --run-dir),
             or of --questions-file (a selection-like file, e.g. the unfiltered sample); with --only-qids LIST,
             exactly the questions of that list (scripts/public571.sh)
  records    <run-dir>/baselines/episodes.jsonl (our episode format; scripts/rescore.py scores them) and
             <run-dir>/baselines/<method>.traces.jsonl. Finished questions are skipped, so the same command
             continues an interrupted run; --retry-failed runs the failed ones again.
The clones of the methods are read from --src-root/<name> (scripts/baselines_fetch.sh); nothing of them is in
this repository.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from kbgap.baselines import common, llm_patch  # noqa: E402

SRC = {"sr1": "searchr1", "sr1-repro": "searchr1", "migres": "migres", "gog": "gog", "dom": "dom"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=sorted(SRC))
    ap.add_argument("--src-root", default=os.path.join(os.environ.get("WORK", os.path.expanduser("~")), "baselines_src"))
    ap.add_argument("--data-dir", default="data_wiki18_trainkb")
    ap.add_argument("--ref-data-dir", default="data_wiki18")
    ap.add_argument("--run-dir", required=True, help="runs/<model>-w18 (records go to its baselines/ folder)")
    ap.add_argument("--question-runs", nargs="*", default=None,
                    help="run dirs whose held-out lists give the questions (default: --run-dir)")
    ap.add_argument("--questions-file", default=None, help="a selection-like jsonl instead of the held-out lists")
    ap.add_argument("--only-qids", default=None,
                    help="with --questions-file: a JSON list ({'qids': [...]}, e.g. heldout_list.json); exactly these "
                         "questions are run, in its order, and the run stops if the file lacks one of them "
                         "(scripts/public571.sh: the questions 2r, 5c and 5cx ran on)")
    ap.add_argument("--out-dir", default=None, help="default: <run-dir>/baselines")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--tokenizer", default=None, help="sr1: tokenizer to build the prompt with (default --model)")
    ap.add_argument("--condition", default=None, help="sr1: record name (default B:sr1)")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--n", type=int, default=100, help="questions per category (0: all)")
    ap.add_argument("--cats", default="NP,NA,NB,NN")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=48, help="migres: questions per batch of its pipeline")
    ap.add_argument("--deadline", type=float, default=0.0, help="unix time after which no question is started")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--conditions", default=None, help="migres: B:migres,B:migres+kb (default both)")
    ap.add_argument("--flashrag", default="data/flashrag/2wikimultihopqa/dev.jsonl", help="sr1-repro")
    ap.add_argument("--repro-n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = os.path.abspath(os.path.join(a.src_root, SRC[a.method]))
    if not os.path.isdir(root):
        raise SystemExit(f"[baselines] no clone at {root}: run scripts/baselines_fetch.sh")
    for attr in ("data_dir", "ref_data_dir", "run_dir", "out_dir", "questions_file", "only_qids", "flashrag"):
        v = getattr(a, attr)
        if v:
            setattr(a, attr, os.path.abspath(v))
    a.question_runs = [os.path.abspath(x) for x in (a.question_runs or [a.run_dir])]
    out_dir = a.out_dir or os.path.join(a.run_dir, "baselines")
    os.makedirs(out_dir, exist_ok=True)
    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    t0 = time.time()

    if a.method == "sr1-repro":
        from kbgap.baselines import sr1
        env = common.Env(a.data_dir, None)
        runner = sr1.SearchR1(root, env, a.model, a.base_url, a.tokenizer, no_thinking=a.no_thinking)
        tag = a.model.split("/")[-1]
        sr1.reproduce(runner, os.path.join(out_dir, f"repro_{tag}.jsonl"), a.flashrag, a.repro_n, a.seed,
                      a.workers, a.deadline, sr1.SR1_PAPER_EM.get(a.model))
        return

    env = common.Env(a.data_dir, a.ref_data_dir)
    cats = [c.strip() for c in a.cats.split(",") if c.strip()]
    if a.only_qids and not a.questions_file:
        raise SystemExit("[baselines] --only-qids needs --questions-file")
    if a.questions_file:
        questions = common.listed_questions(env, a.questions_file, a.n, cats, a.only_qids)
    else:
        questions, seen = [], set()
        for rd in a.question_runs:
            for inst, sel in common.heldout_questions(env, rd, a.n, cats):
                if inst.key not in seen:
                    seen.add(inst.key)
                    questions.append((inst, sel))
    if not questions:
        raise SystemExit("[baselines] no questions")

    if a.method == "sr1":
        from kbgap.baselines import sr1
        cond = a.condition or "B:sr1"
        rec = common.Recorder(out_dir, "sr1" if cond == "B:sr1" else cond.split(":")[-1], cond, env, a.model)
        runner = sr1.SearchR1(root, env, a.model, a.base_url, a.tokenizer, no_thinking=a.no_thinking)

        def one(inst, sel):
            t = time.time()
            try:
                r = runner.run(inst.question)
                rec.write(inst, sel, r["answer"], r["usage"], time.time() - t, {"turns": r["turns"]},
                          extra={"searches": r["searches"], "finished": r["finished"]})
            except Exception as e:  # noqa: BLE001
                rec.write(inst, sel, None, {}, time.time() - t, {}, error=f"{type(e).__name__}: {e}")
        todo = rec.todo(questions, a.retry_failed)
        print(f"[sr1] {cond}: {len(todo)} questions to run ({len(rec.done)} done)", flush=True)
        common.run_questions(todo, one, a.workers, a.deadline, label="sr1")
    else:
        llm_patch.install(a.base_url, a.model, os.environ["OPENAI_API_KEY"], no_thinking=a.no_thinking)
        if a.method == "migres":
            from kbgap.baselines import migres
            conds = tuple(c.strip() for c in (a.conditions or "B:migres,B:migres+kb").split(",") if c.strip())
            # with its entailment filter on (MIGRES_NLI), the records get their own names: B:migres+nli, ...
            suf = "+nli" if migres.nli_wanted(a.model) else ""
            r1 = common.Recorder(out_dir, "migres" + suf.replace("+", "_"), "B:migres" + suf, env, a.model)
            r2 = common.Recorder(out_dir, "migres_kb" + suf.replace("+", "_"), "B:migres+kb" + suf, env, a.model)
            migres.run(env, questions, r1, r2, root, a.model, a.workers, a.chunk, a.deadline, a.retry_failed, conds)
        elif a.method == "gog":
            from kbgap.baselines import gog
            rec = common.Recorder(out_dir, "gog", "B:gog", env, a.model)
            gog.run(env, questions, rec, root, a.model, a.workers, a.deadline, a.retry_failed)
        elif a.method == "dom":
            from kbgap.baselines import dom
            rec = common.Recorder(out_dir, "dom", "B:dom", env, a.model)
            dom.run(env, questions, rec, root, a.model, a.workers, a.deadline, a.retry_failed)
    print(f"[baselines] {a.method} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
