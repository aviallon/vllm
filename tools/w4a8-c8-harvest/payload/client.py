#!/usr/bin/env python3
"""Client for one measured arm: greedy coherence + a bounded decode load.

Two jobs, one script, so an arm cannot pass on one and skip the other:

  --mode greedy   the campaign's 8-prompt battery at temperature 0 (a fused arm
                  that produces degenerate text is a FINDING, not a slow arm);
  --mode load     N sequential completions of --max-tokens, which is the decode
                  load the census counts dispatches over (c=1: one request in
                  flight, so the kernels named in the trace are the per-step
                  ones).

Usage: client.py --mode greedy|load [--n 40] [--max-tokens 32] [--out /results]
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

URL = "http://127.0.0.1:8123/v1/completions"

PROMPTS = [
    "What is 17 * 23? Answer with the number only, then one short sentence.",
    "Name the capital of France, then of Japan, one per line.",
    "Write a Python one-liner that reverses a string s.",
    "Complete the sentence: The three primary colours are",
    "List the first five prime numbers, comma separated.",
    "Explain in one sentence why the sky is blue.",
    "Translate to French: 'The cat is sleeping on the warm roof.'",
    "Write one sentence about the ocean.",
]


def ask(prompt: str, max_tokens: int) -> dict:
    body = json.dumps({"model": "qwen4-speed", "prompt": prompt,
                       "temperature": 0.0, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("greedy", "load"), required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--tag", default="arm")
    ap.add_argument("--out", default="/results")
    a = ap.parse_args()

    if a.mode == "greedy":
        out = []
        for p in PROMPTS:
            r = ask(p, a.max_tokens)
            txt = r["choices"][0]["text"]
            out.append({"prompt": p, "completion": txt,
                        "usage": r.get("usage"),
                        "finish_reason": r["choices"][0].get("finish_reason")})
            print(f"--- {p}\n{txt!r}\n")
        path = f"{a.out}/greedy-{a.tag}.json"
        json.dump(out, open(path, "w"), indent=1)
        n = sum(1 for o in out if o["completion"].strip())
        print(f"WROTE {path}: {n}/{len(out)} non-empty completions")
        return 0 if n == len(out) else 1

    t0 = time.time()
    toks = 0
    for i in range(a.n):
        r = ask(f"Number {i + 1}: write one sentence about the sea.", a.max_tokens)
        toks += r["usage"]["completion_tokens"]
    dt = time.time() - t0
    print(f"LOAD done: {a.n} requests, {toks} completion tokens, {dt:.1f} s, "
          f"{toks / dt:.2f} tok/s/request")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
