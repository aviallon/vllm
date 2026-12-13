#!/usr/bin/env python3
"""Ask one serving frontend for fixed greedy completions and record the tokens.

The question this answers is the one the repair must pass: does the Rust
frontend return the SAME tokens as the Python frontend for the same prompt, or
does it only return *some* plausible text? Text equality alone can alias (two
different token sequences decoding to the same string), so the oracle is the
sampled token id list from `/v1/completions` (`logprobs.token_ids`), which the
engine reports per position. Raw prompts, not chat messages: no chat template,
no rendering difference between the two frontends, nothing but the engine.

  run     --out /results/text-<frontend>.json   measure one frontend
  compare A.json B.json                          the cross-frontend verdict

Each prompt is asked twice over HTTP: once non-streaming (records the token id
list) and once streaming (records the reassembled text and the chunk count), so
"streaming and non-streaming agree" is checked inside each frontend too. The
first request of the run is reported as `first_request` — the frontend that dies
on the engine's first output dies there.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request

PORT = 8123
BASE = f"http://127.0.0.1:{PORT}"
MODEL = "qwen4-speed"
MAX_TOKENS = 64

PROMPTS = [
    ("arith", "What is 17 * 23? Answer with the number only.\n\nAnswer:"),
    ("primes", "The first eight prime numbers are:\n\n1:"),
    ("capital", "The capital of France is"),
    ("python", "def reverse(s):\n    return"),
    (
        "french",
        "Translate to French: 'The cat is sleeping on the warm roof.'\n\nTranslation:",
    ),
    ("list", "List the four seasons, comma separated:\n\nSeasons:"),
]


def post(body: dict, timeout: float = 1800) -> bytes:
    req = urllib.request.Request(
        BASE + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def one(prompt: str) -> dict:
    body = {
        "model": MODEL,
        "prompt": prompt,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": MAX_TOKENS,
        "logprobs": 1,
        "seed": 42,
    }
    # The token id list is the oracle, but a frontend that does not serve
    # logprobs on this route must still be measurable: fall back to the text and
    # say so, instead of losing the whole arm to a 400.
    logprobs_error = None
    try:
        raw = post(dict(body, stream=False))
    except Exception as e:  # noqa: BLE001
        logprobs_error = f"{type(e).__name__}: {e}"
        raw = post(dict(body, stream=False, logprobs=None))
    choice = json.loads(raw)["choices"][0]
    logprobs = choice.get("logprobs") or {}
    return {
        "text": choice["text"],
        "finish_reason": choice.get("finish_reason"),
        "token_ids": logprobs.get("token_ids") or [],
        "tokens": logprobs.get("tokens") or [],
        "logprobs_error": logprobs_error,
        "stream": one_stream(prompt),
    }


def one_stream(prompt: str) -> dict:
    body = {
        "model": MODEL,
        "prompt": prompt,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": MAX_TOKENS,
        "stream": True,
        "seed": 42,
    }
    req = urllib.request.Request(
        BASE + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    pieces, chunks, ttft = [], 0, None
    t0 = time.monotonic()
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
                text = choice.get("text") or ""
                if not text:
                    continue
                if ttft is None:
                    ttft = time.monotonic() - t0
                pieces.append(text)
                chunks += 1
    return {"text": "".join(pieces), "chunks": chunks, "ttft_s": ttft}


def batch(prompt: str, n: int) -> list:
    """N identical greedy requests at once: within a batch they must agree."""
    got: dict[int, dict] = {}
    lock = threading.Lock()
    barrier = threading.Barrier(n)

    def go(i: int) -> None:
        barrier.wait()
        body = {
            "model": MODEL,
            "prompt": prompt,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": MAX_TOKENS,
            "logprobs": 1,
            "seed": 42,
        }
        try:
            out = json.loads(post(dict(body, stream=False)))["choices"][0]
            rec = {
                "text": out["text"],
                "token_ids": (out.get("logprobs") or {}).get("token_ids") or [],
            }
        except Exception as e:  # noqa: BLE001
            rec = {"error": f"{type(e).__name__}: {e}"}
        with lock:
            got[i] = rec

    threads = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return [got[i] for i in sorted(got)]


def run(out_path: str) -> int:
    result: dict = {"prompts": {}, "first_request": {}}
    # The very first request of the whole run: the frontend that cannot decode
    # the engine's first output fails here, before any measurement exists.
    name, prompt = PROMPTS[0]
    result["first_request"] = one(prompt)
    result["prompts"][name] = result["first_request"]
    for name, prompt in PROMPTS[1:]:
        result["prompts"][name] = one(prompt)
        rec = result["prompts"][name]
        print(
            f"  {name}: {len(rec['token_ids'])} tokens, {rec['stream']['chunks']} "
            f"chunks, text={rec['text'][:60]!r}"
        )
    result["batch4"] = batch(PROMPTS[1][1], 4)
    texts = [r.get("text") for r in result["batch4"]]
    toks = [r.get("token_ids") for r in result["batch4"]]
    result["batch4_identical_text"] = len(set(texts)) == 1
    result["batch4_identical_tokens"] = len(set(map(str, toks))) == 1
    print(
        f"  batch4 identical text={result['batch4_identical_text']} "
        f"tokens={result['batch4_identical_tokens']}"
    )
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=1)
    print(f"wrote {out_path}")
    return 0


def compare(a_path: str, b_path: str) -> int:
    with open(a_path) as fa, open(b_path) as fb:
        a, b = json.load(fa), json.load(fb)
    bad = 0
    for name in sorted(set(a["prompts"]) & set(b["prompts"])):
        pa, pb = a["prompts"][name], b["prompts"][name]
        same_text = pa["text"] == pb["text"]
        # Missing ids on both sides (a frontend that serves no logprobs) leaves
        # the text as the oracle; ids on one side only is a difference.
        ids_a, ids_b = pa["token_ids"], pb["token_ids"]
        same_tokens = ids_a == ids_b
        if not ids_a and not ids_b:
            print(
                f"  {name}: no token ids from either arm "
                f"(py={pa.get('logprobs_error')} rs={pb.get('logprobs_error')})"
            )
        sa, sb = pa.get("stream", {}), pb.get("stream", {})
        same_stream = sa.get("text") == sb.get("text")
        stream_is_ns = pa.get("text") == sa.get("text") and pb.get("text") == sb.get(
            "text"
        )
        ok = same_text and same_tokens and same_stream and stream_is_ns
        bad += 0 if ok else 1
        print(
            f"  {name}: text={same_text} tokens={same_tokens} stream={same_stream} "
            f"stream==nonstream={stream_is_ns} n={len(pa['token_ids'])}"
        )
        if not (same_text and same_tokens):
            print(f"    A text={pa['text']!r}")
            print(f"    B text={pb['text']!r}")
            print(f"    A tokens={pa['token_ids'][:20]}")
            print(f"    B tokens={pb['token_ids'][:20]}")
    bt_a, bt_b = a.get("batch4_identical_tokens"), b.get("batch4_identical_tokens")
    print(f"  batch4 identical tokens: A={bt_a} B={bt_b}")
    bad += 0 if (bt_a and bt_b) else 1
    print(f"SAME_TOKENS={'YES' if bad == 0 else f'NO ({bad} mismatches)'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "compare":
        raise SystemExit(compare(sys.argv[2], sys.argv[3]))
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        raise SystemExit(run(sys.argv[2]))
    print(__doc__)
    raise SystemExit(2)
