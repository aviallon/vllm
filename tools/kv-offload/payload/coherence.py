#!/usr/bin/env python3
"""Coherence gate for the offloaded-KV arms, plus the reuse load.

An arm that loads a wrong KV block from DRAM does not crash: it returns wrong
tokens. So every arm runs a battery whose answers are checkable, at n=1 and at
concurrency, and on prompts that are long enough to be stored in (and reloaded
from) the host tier.

  --mode greedy            the 8-prompt battery, n=1
  --mode batch  --n N      N concurrent requests, each with the SAME long
                           prefix (so the prefix is a shared, cacheable block
                           chain) and a DIFFERENT checkable question
  --mode rounds --n N --rounds R
                           R rounds of the same shared long prefix. Round 1
                           stores it, later rounds find it evicted from GPU and
                           must reload it: this is the offload's load path.

Every answer is scored on its own product; the exit code is non-zero when any
answer is wrong, so a silently corrupting arm fails the session, not the table.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
import urllib.request

PORT = 8123
URL = f"http://127.0.0.1:{PORT}/v1/completions"
MODEL = "qwen4-speed"

WORDS = (
    "harbour ledger mustard cylinder province galaxy lantern fabric orchard "
    "membrane tremor quilt compass brisket ventricle pasture thimble almanac "
    "driftwood raffle spindle turbine vinegar cello mandate gravel palette "
    "sonnet cavity lattice beacon parsnip trundle accordion fountain gantry "
    "hollow inkwell juniper kettle lozenge marble nimbus obelisk pigment "
    "quarry riddle saffron tundra umbrella vellum walnut yeast zephyr anvil "
    "bracket cinder"
).split()

# Checkable products, one per request: a wrong KV block changes the digits.
ARITH = [
    ("What is 12 * 12? Answer with the number only.", "144"),
    ("What is 17 * 23? Answer with the number only.", "391"),
    ("What is 13 * 17? Answer with the number only.", "221"),
    ("What is 19 * 21? Answer with the number only.", "399"),
    ("What is 11 * 29? Answer with the number only.", "319"),
    ("What is 23 * 29? Answer with the number only.", "667"),
    ("What is 31 * 37? Answer with the number only.", "1147"),
    ("What is 41 * 43? Answer with the number only.", "1763"),
]


def filler(tokens: int, seed: int = 11) -> str:
    """A deterministic, word-salad prefix of roughly `tokens` words."""
    rng = random.Random(seed)
    sents: list[str] = []
    while len(" ".join(sents).split()) < tokens:
        sents.append(" ".join(rng.choice(WORDS) for _ in range(rng.randint(9, 16))) + ".")
    return " ".join(sents)


def ask(prompt: str, max_tokens: int = 16, timeout: float = 1800) -> dict:
    body = json.dumps(
        {
            "model": MODEL,
            "prompt": prompt,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "seed": 42,
        }
    ).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def text_of(prompt: str, max_tokens: int) -> tuple[str, str]:
    try:
        r = ask(prompt, max_tokens)
        return r["choices"][0]["text"], "ok"
    except Exception as e:  # noqa: BLE001 -- a dead request is a finding
        return f"ERROR {type(e).__name__}: {e}", "error"


def run_batch(prefix: str, n: int, max_tokens: int) -> list[dict]:
    got: dict[int, dict] = {}
    lock = threading.Lock()
    barrier = threading.Barrier(n)

    def go(i: int) -> None:
        q, want = ARITH[i % len(ARITH)]
        barrier.wait()
        txt, st = text_of(prefix + "\n\n" + q, max_tokens)
        with lock:
            got[i] = {"want": want, "text": txt, "status": st}

    th = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return [got[i] for i in sorted(got)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("greedy", "batch", "rounds"))
    ap.add_argument("--tag", default="arm")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--prefix-tokens", type=int, default=6144)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--out", default="/results")
    a = ap.parse_args()

    prefix = filler(a.prefix_tokens)
    os.makedirs(a.out, exist_ok=True)
    recs: dict = {"tag": a.tag, "mode": a.mode, "prefix_tokens": a.prefix_tokens}
    bad = 0

    if a.mode == "greedy":
        rows = []
        for i, (q, want) in enumerate(ARITH):
            txt, st = text_of(q, a.max_tokens)
            ok = want in txt[:60]
            bad += 0 if ok else 1
            rows.append({"q": q, "want": want, "text": txt, "ok": ok, "status": st})
            print(f"[{a.tag}] greedy {i} want={want} {txt[:70]!r} ok={ok}")
        recs["rows"] = rows
        recs["ok"] = len(rows) - bad
        recs["total"] = len(rows)

    elif a.mode == "batch":
        rows = run_batch(prefix, a.n, a.max_tokens)
        bad = sum(0 if r["want"] in r["text"][:60] else 1 for r in rows)
        for i, r in enumerate(rows):
            print(f"[{a.tag}] batch n={a.n} [{i}] want={r['want']} {r['text'][:70]!r}")
        recs["rows"] = rows
        recs["ok"] = len(rows) - bad
        recs["total"] = len(rows)

    else:
        rounds = []
        for r in range(a.rounds):
            rows = run_batch(prefix, a.n, a.max_tokens)
            bad_r = sum(0 if x["want"] in x["text"][:60] else 1 for x in rows)
            bad += bad_r
            print(
                f"[{a.tag}] round {r}: {len(rows) - bad_r}/{len(rows)} answers correct"
            )
            for i, x in enumerate(rows):
                print(f"    [{i}] want={x['want']} {x['text'][:60]!r}")
            rounds.append({"round": r, "ok": len(rows) - bad_r, "total": len(rows), "rows": rows})
        recs["rounds"] = rounds
        recs["ok"] = a.n * a.rounds - bad
        recs["total"] = a.n * a.rounds

    path = os.path.join(a.out, f"coherence-{a.tag}.json")
    json.dump(recs, open(path, "w"), indent=1)
    print(f"WROTE {path}: {recs['ok']}/{recs['total']} correct")
    print(f"COHERENCE_{a.tag}={'PASS' if bad == 0 else 'FAIL'} ({bad} wrong)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
