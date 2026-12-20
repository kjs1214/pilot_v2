"""Checks before scripts/think.sh spends anything (CPU, a second; no server): thinking mode changes what it should
and nothing else. Prints one line per check; exit 1 if any fails.

  * the calls of every other run are what they were: with thinking off the request has the five fields it always
    had (model, messages, temperature 0, max_tokens 768, the switch set to off) and the output is returned as it is;
  * with thinking on the request switches it on and carries the settings of scripts/env.sh (THINK_*), the thoughts
    are cut off the output, an output that ends inside its thoughts gives no reply, and a conversation too long for
    the full room is asked again with less room before the episode is given up;
  * what the agent parses is the reply without the thoughts.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kbgap.agent import parse_turn  # noqa: E402
from kbgap.errors import ContextOverflow  # noqa: E402
from kbgap.llm import ChatLLM, split_thinking  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"[check] {'ok  ' if ok else 'FAIL'} {name}" + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


class _Msg:
    def __init__(self, content, reasoning=None):
        self.content = content
        if reasoning is not None:
            self.reasoning_content = reasoning


class _Choice:
    def __init__(self, content, finish="stop", reasoning=None):
        self.message, self.finish_reason = _Msg(content, reasoning), finish


class _Usage:
    prompt_tokens, completion_tokens = 11, 7


class _Resp:
    def __init__(self, content, finish="stop", reasoning=None):
        self.choices, self.usage = [_Choice(content, finish, reasoning)], _Usage()


def fake(llm, outputs):
    """Replace the HTTP call: records every request, returns the scripted outputs in turn (an Exception is raised)."""
    seen = []

    def create(**kw):
        seen.append(kw)
        out = outputs[min(len(seen), len(outputs)) - 1]
        if isinstance(out, Exception):
            raise out
        return out
    llm.client.chat.completions.create = create
    return seen


def overflow():
    """The server's answer to a conversation that does not fit (None if this openai version builds its errors in
    another way: the two checks that need it are then left out, which is said, not failed)."""
    try:
        from openai import BadRequestError
        import httpx
        req = httpx.Request("POST", "http://localhost/v1/chat/completions")
        return BadRequestError("This model's maximum context length is 16384 tokens.",
                               response=httpx.Response(400, request=req), body=None)
    except Exception as e:  # noqa: BLE001
        print(f"[check] note: cannot build a context-limit error here ({type(e).__name__}); two checks left out")
        return None


def main():
    msgs = [{"role": "user", "content": "Question: x"}]
    action = '<action>{"tool": "kb_lookup", "args": {"entity": "X"}}</action>'

    # ---- thinking off: the request of every other run
    off = ChatLLM("m", "http://localhost:1/v1", no_thinking=True)
    seen = fake(off, [_Resp("<think>\n\n</think>\n\n" + action)])
    out = off.chat(msgs, meta={"condition": "2r"})
    check("off: the request has the five fields it always had",
          seen and seen[0] == dict(model="m", messages=msgs, temperature=0.0, max_tokens=768,
                                   extra_body={"chat_template_kwargs": {"enable_thinking": False}}), str(seen))
    check("off: the output is returned as it is", out == "<think>\n\n</think>\n\n" + action, repr(out))
    plain = ChatLLM("m", "http://localhost:1/v1")
    seen = fake(plain, [_Resp("x")])
    plain.chat(msgs)
    check("no flag: no switch is sent (models without it)", seen[0].get("extra_body") is None
          and set(seen[0]) == {"model", "messages", "temperature", "max_tokens", "extra_body"}, str(seen))
    both = ChatLLM("m", "http://localhost:1/v1", no_thinking=True, thinking={"temperature": 0.6})
    check("off wins over a thinking setting given by mistake", both.thinking is None and both.temperature == 0.0)

    # ---- thinking on
    log = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"check_think_{os.getpid()}.jsonl")
    cfg = dict(temperature=float(os.environ.get("THINK_TEMPERATURE", 0.6)), top_p=float(os.environ.get("THINK_TOP_P", 0.95)),
               top_k=int(os.environ.get("THINK_TOP_K", 20)), max_tokens=int(os.environ.get("THINK_MAX_TOKENS", 4096)),
               seed=int(os.environ.get("THINK_SEED", 0)), log=log)
    on = ChatLLM("m", "http://localhost:1/v1", thinking=cfg)
    seen = fake(on, [_Resp("<think>\nfirst the director, then the birthplace\n</think>\n\n" + action)])
    out = on.chat(msgs, meta={"condition": "2r"})
    kw = seen[0]
    check("on: the request switches thinking on", (kw.get("extra_body") or {}).get("chat_template_kwargs")
          == {"enable_thinking": True}, str(kw.get("extra_body")))
    check("on: the settings of scripts/env.sh are sent",
          kw["temperature"] == cfg["temperature"] and kw["top_p"] == cfg["top_p"] and kw["max_tokens"] == cfg["max_tokens"]
          and kw["extra_body"].get("top_k") == cfg["top_k"] and kw["seed"] == cfg["seed"], str(kw))
    check("on: the thoughts are cut off the output", out == action, repr(out))
    kind, payload, _, _ = parse_turn(out)
    check("on: the agent parses the reply", kind == "action" and '"kb_lookup"' in (payload or ""), f"{kind} {payload}")
    seen = fake(on, [_Resp("<think>\nstill working out which", finish="length")])
    out = on.chat(msgs, meta={"condition": "2r"})
    check("on: an output that ends inside its thoughts gives no reply", out == "" and parse_turn(out)[0] == "none",
          repr(out))
    seen = fake(on, [_Resp(action, reasoning="thoughts kept apart by the server")])
    check("on: a server that separates the thoughts itself", on.chat(msgs) == action)
    seen = fake(on, [_Resp("no tags at all " + action)])
    check("on: an output without thoughts is returned whole", on.chat(msgs) == "no tags at all " + action)
    check("on: a closing tag inside the thoughts does not end them early",
          split_thinking("<think>a </think> b</think>\nreply") == ("a </think> b", "reply", False),
          str(split_thinking("<think>a </think> b</think>\nreply")))
    # too long for the full room: asked again with less, then given up as every other run does
    n_log = 4
    if overflow() is not None:
        seen = fake(on, [overflow(), _Resp("<think>\nshort\n</think>\n" + action)])
        out = on.chat(msgs, meta={"condition": "5cx"})
        rooms = [k["max_tokens"] for k in seen]
        check("on: a long conversation is asked again with less room",
              out == action and len(rooms) == 2 and rooms[0] == cfg["max_tokens"] and rooms[1] < rooms[0], str(rooms))
        n_log = 5
        seen = fake(on, [overflow()])
        try:
            on.chat(msgs)
            gave_up = False
        except ContextOverflow:
            gave_up = True
        rooms = [k["max_tokens"] for k in seen]
        check("on: at the room of the other runs the episode ends on the context limit, as theirs does",
              gave_up and rooms[-1] == min(768, cfg["max_tokens"]) and rooms == sorted(rooms, reverse=True), str(rooms))
    # the log
    import json
    with open(log, encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    os.remove(log)
    check("on: one line per answered call in the log, with the thoughts' size and whether they were cut",
          len(rows) == n_log and rows[0]["think_chars"] > 0 and rows[0]["condition"] == "2r" and not rows[0]["cut"]
          and rows[1]["cut"] and rows[1]["finish"] == "length"
          and (n_log == 4 or rows[4]["room"] < cfg["max_tokens"]), str(rows))

    if FAILS:
        print(f"[check] {len(FAILS)} FAILED: " + "; ".join(FAILS))
        raise SystemExit(1)
    print("[check] thinking mode: all checks passed")


if __name__ == "__main__":
    main()
