"""Search-R1 (Jin et al., 2025), run with its own inference code in our environment.

What is Search-R1's own (search_r1/llm_agent/generation.py of the pinned clone, imported unchanged):
  * the prompt (scripts/data_process/qa_search_test_merge.py, template "base"), through the model's chat template;
  * LLMGenerationManager._postprocess_responses  (cut each turn at the first </search> or </answer>),
    .execute_predictions / .postprocess_predictions (parse the action; the <information> block or the
    "My previous action is invalid" message), ._passages2string ("Doc i(Title: ...) text"), ._process_next_obs
    (observation cut at max_obs_length tokens);
  * the settings of its evaluation script (scripts/nq_hotpotqa/evaluate.sh): max_turns 4, 500 new tokens per
    turn, observations cut at 500 tokens, prompt kept to its last 4096 tokens, top-3 passages, greedy decoding
    (its validation sets do_sample False), then one last turn without search;
  * the answer: the last <answer>...</answer>; exact match with its qa_em.py (kbgap/searchr1_em.py).
What is ours: the generation call (vLLM's completions endpoint, stopping at </search> / </answer>, which with
greedy decoding keeps the same text as generating 500 tokens and cutting), and the search behind their
_batch_search (E5 over wiki-18, the retriever their own server runs, top 3).

Two uses:
  ckpt     the released checkpoint (default the paper's Qwen2.5-7B base PPO, v0.2) - the environment check:
           on a random FlashRAG 2Wiki dev sample its EM should come near the paper's 0.382;
  prompt   Search-R1's loop and prompt with each of our models (no RL training): a search-only agent.
Search-R1 has no KB: it searches the corpus only.
"""
from __future__ import annotations

import json
import os
import random
import sys
import threading
import time

from ..searchr1_em import em_check, last_answer, subem_check
from . import common

SR1_PAPER_EM = {   # Search-R1 paper (arXiv 2503.09516, v0.2 checkpoints), 2WikiMultiHopQA, E5 top-3, wiki-18
    "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo-v0.2": 0.382,
    "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-ppo-v0.2": 0.414,
    "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-grpo-v0.2": 0.297,
    "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.2": 0.346,
    "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.2": 0.273,
    "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2": 0.319,
}
DEFAULT_CKPT = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo-v0.2"
STOP = ["</search>", "</answer>"]


def import_generation(root: str):
    """search_r1.llm_agent.generation from the clone. Its verl imports (DataProto, Tracking) serve the
    training loop only, which is not run: they are stubbed, so their fork of verl (Ray etc.) is not needed."""
    common.stub_module("verl", force=True, DataProto=common._Unused)
    common.stub_module("verl.utils.tracking", force=True, Tracking=common._Unused)
    if root not in sys.path:
        sys.path.insert(0, root)
    from search_r1.llm_agent import generation as gen     # noqa: E402
    prefix_mod = None
    try:
        sys.path.insert(0, os.path.join(root, "scripts", "data_process"))
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "sr1_test_merge", os.path.join(root, "scripts", "data_process", "qa_search_test_merge.py"))
        prefix_mod = importlib.util.module_from_spec(spec)
        common.stub_module("verl.utils.hdfs_io", force=True, copy=None, makedirs=None)
        common.stub_module("datasets", load_dataset=None)
        spec.loader.exec_module(prefix_mod)
    finally:
        sys.path.pop(0)
    return gen, prefix_mod


class SearchR1:
    def __init__(self, root: str, env, model: str, base_url: str, tokenizer_path: str | None = None,
                 no_thinking: bool = False, topk: int = 3, max_turns: int = 4):
        self.gen, self.prefix_mod = import_generation(root)
        import transformers
        self.tok = transformers.AutoTokenizer.from_pretrained(tokenizer_path or model)
        if self.tok.pad_token is None:           # their _batch_tokenize pads (to the longest of one)
            self.tok.pad_token = self.tok.eos_token
        cfg = self.gen.GenerationConfig(max_turns=max_turns, max_start_length=2048, max_prompt_length=4096,
                                        max_response_length=500, max_obs_length=500, num_gpus=1,
                                        no_think_rl=False, search_url="kbgap-retriever", topk=topk)
        mgr = self.gen.LLMGenerationManager.__new__(self.gen.LLMGenerationManager)
        mgr.tokenizer, mgr.config, mgr.is_validation, mgr.actor_rollout_wg = self.tok, cfg, True, None
        mgr._batch_search = self._batch_search
        self.mgr, self.cfg, self.env = mgr, cfg, env
        self.model, self.no_thinking = model, no_thinking
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"), timeout=900,
                             max_retries=3)
        eos = {self.tok.eos_token_id}
        for t in ("<|im_end|>", "<|endoftext|>", "<|end|>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id:
                eos.add(i)
        self.stop_ids = sorted(i for i in eos if i is not None)
        self._lock = threading.Lock()

    # their search call, served by our retriever (same JSON shape as their retrieval server)
    def _batch_search(self, queries):
        return {"result": [[{"document": {"contents": self.env.raw_contents(i)}}
                            for i in self.env.top_ids(q, self.cfg.topk)] for q in queries]}

    def prompt_text(self, question: str) -> str:
        q = question.strip()
        if q and q[-1] != "?":
            q += "?"
        prompt = self.prefix_mod.make_prefix({"question": q}, template_type="base")
        if self.tok.chat_template:
            kw = {"enable_thinking": False} if self.no_thinking else {}
            return self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                                tokenize=False, **kw)
        return prompt

    def _generate(self, ids: list[int], usage: dict) -> str:
        r = self.client.completions.create(
            model=self.model, prompt=ids, max_tokens=self.cfg.max_response_length, temperature=0.0, top_p=1.0,
            stop=STOP, extra_body={"include_stop_str_in_output": True, "skip_special_tokens": True,
                                   "stop_token_ids": self.stop_ids, "top_k": -1, "min_p": 0.0,
                                   "repetition_penalty": 1.0})
        usage["calls"] += 1
        if getattr(r, "usage", None) is not None:
            usage["prompt_tokens"] += r.usage.prompt_tokens or 0
            usage["completion_tokens"] += r.usage.completion_tokens or 0
        return r.choices[0].text or ""

    def run(self, question: str) -> dict:
        import torch
        tok, mgr, cfg = self.tok, self.mgr, self.cfg
        usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0}
        ids = tok(self.prompt_text(question), add_special_tokens=False)["input_ids"][-cfg.max_start_length:]
        turns, responses, done = [], [], False
        for step in range(cfg.max_turns + 1):
            final = step == cfg.max_turns                       # their last rollout: no search is run
            text = self._generate(ids, usage)
            raw_ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
            if raw_ids.shape[1] == 0:
                raw_ids = torch.zeros((1, 0), dtype=torch.long)
            resp_ids, resp_str = mgr._postprocess_responses(raw_ids)
            resp_str = resp_str[0]
            next_obs, dones, valid, is_search = mgr.execute_predictions([resp_str], tok.pad_token, [True],
                                                                       do_search=not final)
            responses.append(resp_str)
            turns.append({"response": resp_str, "valid": valid[0], "search": is_search[0],
                          "obs": common.short(next_obs[0], 1500)})
            if dones[0] or final:
                done = bool(dones[0])
                break
            obs_ids = mgr._process_next_obs([next_obs[0]])[0].tolist() if next_obs[0] else []
            ids = (ids + resp_ids[0].tolist() + obs_ids)[-cfg.max_prompt_length:]
        answer = last_answer("".join(responses))
        return {"answer": answer, "turns": turns, "finished": done, "usage": usage,
                "searches": sum(t["search"] for t in turns)}


# ---------------------------------------------------------------------------- FlashRAG reproduction
def flashrag_dev(path: str) -> list[dict]:
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        root = os.path.dirname(os.path.dirname(path)) or "."
        print("[sr1] downloading RUC-NLPIR/FlashRAG_datasets 2wikimultihopqa/dev.jsonl", flush=True)
        path = hf_hub_download("RUC-NLPIR/FlashRAG_datasets", "2wikimultihopqa/dev.jsonl", repo_type="dataset",
                               local_dir=root)
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def reproduce(sr1: SearchR1, out_path: str, flashrag_path: str, n: int, seed: int, workers: int,
              deadline: float = 0.0, paper_em: float | None = None):
    rows = flashrag_dev(flashrag_path)
    rng = random.Random(seed)
    sample = rng.sample(rows, min(n, len(rows)))
    done = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for x in f:
                if x.strip():
                    d = json.loads(x)
                    done[d["id"]] = d
    todo = [d for d in sample if str(d["id"]) not in done]
    print(f"[sr1] reproduction: {len(sample)} FlashRAG 2Wiki dev questions (seed {seed}), {len(todo)} to run",
          flush=True)
    lock = threading.Lock()

    def one(d):
        if deadline and time.time() > deadline:
            return "skip"
        t0 = time.time()
        try:
            r = sr1.run(d["question"])
            pred, err = r["answer"], None
        except Exception as e:  # noqa: BLE001
            r, pred, err = {"turns": [], "usage": {}}, None, f"{type(e).__name__}: {e}"
        rec = {"id": str(d["id"]), "question": d["question"], "golden_answers": d["golden_answers"],
               "type": (d.get("metadata") or {}).get("type"), "prediction": pred,
               "em": int(bool(pred) and em_check(pred, d["golden_answers"])),
               "subem": int(bool(pred) and subem_check(pred, d["golden_answers"])),
               "searches": r.get("searches"), "calls": r.get("usage", {}).get("calls"), "error": err,
               "seconds": round(time.time() - t0, 1)}
        with lock, open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    with open(out_path, encoding="utf-8") as f:
        recs = [json.loads(x) for x in f if x.strip()]
    ids = {str(d["id"]) for d in sample}
    recs = [r for r in recs if r["id"] in ids and not r.get("error")]
    em = sum(r["em"] for r in recs) / max(1, len(recs))
    msg = f"[sr1] reproduction EM {em:.3f} on {len(recs)} questions"
    if paper_em is not None:
        msg += f" (paper: {paper_em:.3f}, difference {em - paper_em:+.3f})"
    print(msg, flush=True)
    return em, len(recs)
