"""Greedy coherence battery, one arm.

Six prompts, temperature 0, 64 tokens each, saved verbatim so the two arms can be
compared token for token. The point is not that the text is pretty: it is that
path N is a summation-order change in dense bf16 GEMMs, so a greedy decode that
diverges between the arms is a fact worth seeing rather than a footnote.
"""

import json
import sys
import urllib.request

flag = sys.argv[1]
PROMPTS = [
    "The capital of France is",
    "17 * 23 =",
    "The first five prime numbers are",
    "The capital of Australia is",
    "Write one sentence about the ocean:",
    "Translate 'the quick brown fox' into French:",
    "def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n",
    "A train leaves at 9:15 and arrives 2 hours 40 minutes later. It arrives at",
]

out = {}
for p in PROMPTS:
    body = json.dumps(
        {"model": "qwen4-speed", "prompt": p, "temperature": 0.0, "max_tokens": 64}
    ).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8123/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    txt = d["choices"][0]["text"]
    out[p] = txt
    print(f"[flag{flag}] {p[:44]!r} -> {txt[:150]!r}")

path = f"/results/coh-flag{flag}.json"
with open(path, "w") as fh:
    json.dump(out, fh, indent=1)
print("wrote", path, "prompts:", len(out), "empty:", sum(1 for v in out.values() if not v.strip()))
