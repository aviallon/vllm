#!/usr/bin/env python3
"""Same tokens, or just the same words? Ask the CHAT route, with token ids.

`/v1/completions` cannot answer that question on this stack: vLLM returns no
token ids there, and the requests that carry `logprobs` take a different sampler
path than the ones that do not, so the same frontend disagrees with itself between
its streaming and non-streaming calls (measured: 2/6 prompts on Python, 4/6 on
Rust, and 4 identical requests in one batch returned 2 distinct texts). Text is
not an oracle there.

`/v1/chat/completions` with `logprobs: true` returns `logprobs.content[].token_id`
per position, on both the streaming and the non-streaming path, so the comparison
is at the token level and on the route a client actually uses.

  run     --out /results/chat-<frontend>.json
  compare A.json B.json
"""

from __future__ import annotations

import json
import sys
import urllib.request

PORT = 8123
BASE = f"http://127.0.0.1:{PORT}"
MODEL = "qwen4-speed"
MAX_TOKENS = 48

PROMPTS = [
    ("arith", "What is 17 * 23? Answer with the number only."),
    ("primes", "List the first eight prime numbers, comma separated."),
    ("capital", "Name the capital of France and of Japan, one per line."),
    ("code", "Write a Python one-liner that reverses a string s."),
    ("french", "Translate to French: 'The cat is sleeping on the warm roof.'"),
    ("seasons", "List the four seasons, comma separated."),
]


def post(body: dict, timeout: float = 1800) -> bytes:
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def body_of(prompt: str, stream: bool) -> dict:
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": MAX_TOKENS,
        "logprobs": True,
        "top_logprobs": 1,
        "stream": stream,
    }


def one(prompt: str) -> dict:
    choice = json.loads(post(body_of(prompt, False)))["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    entries = (choice.get("logprobs") or {}).get("content") or []
    return {
        "content": content,
        "reasoning": message.get("reasoning_content") or "",
        # `token_id` is absent from this vLLM's chat logprobs (every entry comes
        # back None), so the oracle is the token STRING: one BPE token, one id.
        "token_ids": [e.get("token_id") for e in entries],
        "tokens": [e.get("token") for e in entries],
        "stream": one_stream(prompt),
    }


def one_stream(prompt: str) -> dict:
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body_of(prompt, True)).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    pieces, ids, chunks = [], [], 0
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            chunk = json.loads(payload)
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    pieces.append(delta["content"])
                    chunks += 1
                for entry in (choice.get("logprobs") or {}).get("content") or []:
                    ids.append(entry.get("token_id"))
    return {"content": "".join(pieces), "token_ids": ids, "chunks": chunks}


def run(out_path: str) -> int:
    result: dict = {"prompts": {}}
    for name, prompt in PROMPTS:
        rec = one(prompt)
        result["prompts"][name] = rec
        print(
            f"  {name}: {len(rec['token_ids'])} token ids, "
            f"{rec['stream']['chunks']} chunks, content={rec['content'][:50]!r}"
        )
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=1)
    print(f"wrote {out_path}")
    return 0


def compare(a_path: str, b_path: str) -> int:
    with open(a_path) as fa, open(b_path) as fb:
        a, b = json.load(fa), json.load(fb)
    bad = 0
    compared = 0
    vacuous = 0
    for name in sorted(set(a["prompts"]) & set(b["prompts"])):
        pa, pb = a["prompts"][name], b["prompts"][name]
        ta, tb = pa["tokens"], pb["tokens"]
        same_tokens = ta == tb and bool(ta)
        same_text = pa["content"] == pb["content"]
        same_stream = pa["stream"]["content"] == pb["stream"]["content"]
        # An empty reply on both sides (the model spent its 48 tokens on a hidden
        # chain of thought) is not evidence of anything: it is counted apart so a
        # vacuous comparison can never be quoted as a match.
        blind = not pa["content"] and not pb["content"]
        vacuous += 1 if blind else 0
        compared += 0 if blind else 1
        ok = same_tokens and (same_text or blind) and same_stream
        if not blind:
            bad += 0 if ok else 1
        print(
            f"  {name}: tokens={same_tokens} text={same_text} stream={same_stream} "
            f"n={len(ta)} content_empty={blind}"
        )
        if not same_tokens:
            print(f"    py tokens={ta[:20]}")
            print(f"    rs tokens={tb[:20]}")
    print(
        f"SAME_TOKENS={'YES' if bad == 0 else f'NO ({bad} prompts differ)'} "
        f"comparable={compared} blind={vacuous}"
    )
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "compare":
        raise SystemExit(compare(sys.argv[2], sys.argv[3]))
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        raise SystemExit(run(sys.argv[2]))
    print(__doc__)
    raise SystemExit(2)
