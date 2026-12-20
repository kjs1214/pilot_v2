"""OpenAI-compatible stand-in for the model server, driven by the scripted gold policy.

Lets the whole flow (server start, HTTP client, filters, episodes, analysis) run on a CPU:
    MOCK_LLM=1 bash scripts/run_all.sh dev
Never use its numbers as results: it reads the gold chain.
MOCK_POLICY=lazy: a gold policy that does not always go back to the KB (scripts/inside_fake.py), so that
the mock runs have next moves of both kinds for scripts/inside.sh.
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kbgap.text import norm, strip_paren  # noqa: E402
from kbgap.judge import ANSWER_SYSTEM, JUDGE_SYSTEM, REL_SYSTEM  # noqa: E402
from kbgap.oracle import FACT_RE, OracleLLM, fill_reply  # noqa: E402
from kbgap.prompts import FILL_SYSTEM  # noqa: E402
from kbgap.pipeline import read_jsonl  # noqa: E402
from kbgap.variants import Instance  # noqa: E402

CB_RE = re.compile(r"Question: (.*)\nAnswer:\s*$", re.S)


def build(data_dir):
    """data_dir: one data directory, or several separated by commas (scripts/metaqa.sh: the test and the dev one)."""
    by_question, by_probe, by_fact = {}, {}, {}
    rows = [r for d in data_dir.split(",") if d for r in read_jsonl(os.path.join(d, "instances.jsonl"))]
    for row in rows:
        inst = Instance.from_dict(row)
        by_question.setdefault(inst.question, inst)       # the gold chain is the same for every variant
        for q in inst.probes or [inst.probe]:
            by_probe[q] = inst
        (x, r1, d), (_, r2, y) = inst.t1, inst.t2        # chain facts by name: step 4 of kb_fill sees no question
        for names, rel, value in (((x, inst.title0), r1, d), ((d, inst.title1), r2, y)):
            for n in names:
                if n:
                    by_fact.setdefault((norm(strip_paren(n)), rel), value)
    return by_question, by_probe, by_fact


def decorate(messages, out):
    """2d and sa (DESIGN 13.15): the scripted policy writes the plan / the follow-up line those prompts ask for, so a
    mock run exercises their counters (scripts/defence_report.py)."""
    sys_text = messages[0]["content"]
    first = not any(m["role"] == "assistant" for m in messages)
    if "<plan>...</plan>" in sys_text and first and "<action>" in out:
        return "<plan>1. the first fact 2. the second fact</plan>\n" + out
    if 'starting with "Follow up:"' in sys_text and '"tool": "search"' in out:
        q = re.search(r'"query": "([^"]*)"', out)
        return f"Follow up: {q.group(1) if q else '?'}\n" + out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--name", default="mock")
    a = ap.parse_args()
    by_question, by_probe, by_fact = build(a.data_dir)
    oracle = OracleLLM()
    if os.environ.get("MOCK_POLICY") == "lazy":        # for scripts/inside.sh: next moves of both kinds
        from inside_fake import LazyOracle
        oracle = LazyOracle()

    def reply(messages):
        if messages and messages[0]["content"] in (JUDGE_SYSTEM, REL_SYSTEM):
            return "yes"
        if messages and messages[0]["content"] == FILL_SYSTEM:        # step 4 of kb_fill: the gold value, if shown
            m = FACT_RE.search(messages[-1]["content"])
            value = by_fact.get((norm(strip_paren(m.group(1))), m.group(2))) if m else None
            return fill_reply(messages[-1]["content"], value)
        if messages and messages[0]["content"] == ANSWER_SYSTEM:      # same answer if one contains the other
            body = messages[-1]["content"]
            gold = norm(body.split("Reference answer:")[1].split("\n")[0])
            pred = norm(body.split("Submitted answer:")[1].split("\n")[0])
            return "yes" if gold and pred and (gold in pred or pred in gold) else "no"
        if messages and messages[0]["role"] == "system":
            q = next((m["content"][len("Question: "):] for m in messages
                      if m["role"] == "user" and m["content"].startswith("Question: ")), None)
            inst = by_question.get(q)
            return decorate(messages, oracle.chat(messages, meta={"inst": inst})) if inst \
                else "<answer>unknown</answer>"
        m = CB_RE.search(messages[-1]["content"]) if messages else None
        inst = by_probe.get(m.group(1)) if m else None
        return oracle.chat(messages, meta={"inst": inst, "condition": "probe"}) if inst else "unknown"

    think_n, think_lock = [0], threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                self.send_json({"object": "list", "data": [{"id": a.name, "object": "model"}]})
            else:
                self.send_json({"error": "not found"}, 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            text = reply(req.get("messages", []))
            finish, usage = "stop", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            if (req.get("chat_template_kwargs") or {}).get("enable_thinking") is True \
                    and not os.environ.get("MOCK_THINK_OFF"):
                # scripts/think.sh: a model that thinks first. MOCK_THINK_CUT=N: every Nth such reply runs out of
                # tokens inside its thoughts (no reply), as a real one can at THINK_MAX_TOKENS. MOCK_THINK_OFF=1: a
                # server on which the switch does nothing (the check of the first calls must stop the part).
                with think_lock:
                    think_n[0] += 1
                    k = think_n[0]
                cut = int(os.environ.get("MOCK_THINK_CUT", 0) or 0)
                if cut and k % cut == 0:
                    text, finish = "<think>\nLet me look at what the question needs and", "length"
                else:
                    text = "<think>\nThe question needs two facts. I will take them one at a time.\n</think>\n\n" + text
                usage = {"prompt_tokens": 100, "completion_tokens": len(text) // 4, "total_tokens": 100 + len(text) // 4}
            self.send_json({
                "id": "mock", "object": "chat.completion", "created": int(time.time()),
                "model": req.get("model", a.name),
                "choices": [{"index": 0, "finish_reason": finish,
                             "message": {"role": "assistant", "content": text}}],
                "usage": usage,
            })

    ThreadingHTTPServer(("0.0.0.0", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
