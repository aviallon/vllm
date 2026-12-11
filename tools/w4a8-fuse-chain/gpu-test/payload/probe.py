#!/usr/bin/env python3
"""Probe the SERVED engine across the shapes the arms are supposed to agree on.

The kernel harness measures the kernel; this measures the engine, because the
failure that cost a whole session lived in the wrapper between them (a 1-D
accumulator meeting a 2-D destination) and no kernel-level gate could see it.

Three modes, one file, so an arm cannot report the one it likes:

  --mode concurrent   N requests IN FLIGHT AT ONCE (the M = N decode band),
                      each with its generated-token logprobs. Degenerate text is
                      a FINDING, and the logprobs are the numeric fingerprint
                      that `--mode compare` diffs across arms.
  --mode prefill      one ~1024-token prompt with prompt_logprobs: the GEMM band
                      (and the band the memory-profile dummy run crashed in),
                      recorded as top-k (id, logprob) per position.
  --mode compare      every arm in --dir against --ref: token ids must match,
                      and the logprob deltas are the numeric verdict.

Usage:
  probe.py --mode concurrent --n 8 --max-tokens 96 --tag c7 --out /results/probe
  probe.py --mode prefill    --tokens 1024 --tag c7 --out /results/probe
  probe.py --mode compare    --ref c0 --arms c0 c1 c3 c7 --out /results/probe
"""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request

PORT = 8123
URL = f"http://127.0.0.1:{PORT}/v1/completions"
MODEL = "qwen4-speed"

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

WORDS = ("harbour ledger mustard cylinder province galaxy lantern fabric orchard "
         "membrane tremor quilt compass brisket ventricle pasture thimble "
         "almanac driftwood raffle spindle turbine vinegar cello mandate "
         "gravel palette sonnet cavity lattice beacon parsnip trundle "
         "accordion fountain gantry hollow inkwell juniper kettle lozenge "
         "marble nimbus obelisk pigment quarry riddle saffron tundra "
         "umbrella vellum walnut yeast zephyr anvil bracket cinder").split()


def post(body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def top_of(entry) -> list[dict]:
    """vLLM returns either a list of {token, logprob, ...} or {token: {...}}."""
    if entry is None:
        return []
    if isinstance(entry, dict):
        out = []
        for tok, lps in entry.items():
            d = dict(lps) if isinstance(lps, dict) else {"logprob": lps}
            d.setdefault("token", tok)
            out.append(d)
        return out
    return list(entry)


def degenerate(text: str) -> dict:
    toks = text.split()
    pairs = sum(1 for a, b in zip(toks, toks[1:]) if a == b)
    return {"words": len(toks),
            "adjacent_repeats": pairs,
            "repeat_ratio": round(pairs / max(1, len(toks) - 1), 3),
            "distinct_ratio": round(len(set(toks)) / max(1, len(toks)), 3)}


def varied_prompt(tokens: int, seed: int = 7) -> str:
    """~`tokens` tokens of high-entropy prose: a repeated word list would give
    confidently-correct logprobs and discriminate nothing."""
    rng = random.Random(seed)
    sents = []
    while len(" ".join(sents).split()) < tokens * 0.75:
        sents.append(" ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 18))) + ".")
    return " ".join(sents)


def mode_concurrent(a) -> int:
    done: dict[int, dict] = {}
    lock = threading.Lock()
    barrier = threading.Barrier(a.n)

    def one(i: int) -> None:
        barrier.wait()
        t0 = time.time()
        r = post({"model": MODEL, "prompt": PROMPTS[i % len(PROMPTS)],
                  "temperature": 0.0, "max_tokens": a.max_tokens,
                  "logprobs": a.topk, "seed": 42})
        ch = r["choices"][0]
        steps = top_of(ch.get("logprobs", {}).get("top_logprobs")
                       if isinstance(ch.get("logprobs"), dict) else None)
        with lock:
            done[i] = {
                "i": i,
                "prompt": PROMPTS[i % len(PROMPTS)],
                "completion": ch["text"],
                "finish_reason": ch.get("finish_reason"),
                "elapsed_s": round(time.time() - t0, 3),
                "usage": r.get("usage"),
                "top1": [s.get("logprob") if s else None for s in steps],
                "topk_top": [[t.get("token"), t.get("logprob")] for t in steps],
                "degeneracy": degenerate(ch["text"]),
            }

    th = [threading.Thread(target=one, args=(i,)) for i in range(a.n)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.time() - t0
    res = [done[i] for i in sorted(done)]
    toks = sum(r["usage"]["completion_tokens"] for r in res if r.get("usage"))
    rec = {"mode": "concurrent", "tag": a.tag, "n": a.n,
           "max_tokens": a.max_tokens, "wall_s": round(wall, 2),
           "out_tok_s": round(toks / wall, 2) if wall else None, "requests": res}
    for r in res:
        print(f"--- [{r['i']}] {r['completion'][:120]!r} "
              f"{r['degeneracy']} finish={r['finish_reason']}")
    print(f"CONCURRENT {a.tag}: n={a.n} wall={wall:.2f}s out_tok/s={rec['out_tok_s']}")
    save(a, rec)
    return 0 if all(r["completion"].strip() for r in res) else 1


def mode_prefill(a) -> int:
    prompt = varied_prompt(a.tokens)
    body = {"model": MODEL, "prompt": prompt, "temperature": 0.0,
            "max_tokens": 1, "logprobs": a.topk, "prompt_logprobs": a.topk,
            "echo": True, "seed": 42}
    r = post(body)
    ch = r["choices"][0]
    pl = r.get("prompt_logprobs") or ch.get("prompt_logprobs")
    if isinstance(pl, list) and pl:
        positions = [[(t.get("token"), t.get("logprob")) for t in top_of(p)]
                     for p in pl]
        kind = "prompt_logprobs"
    else:  # no prompt logprobs in this build: record what there is, loudly
        gen = top_of(ch.get("logprobs", {}).get("top_logprobs")
                     if isinstance(ch.get("logprobs"), dict) else None)
        positions = [[(t.get("token"), t.get("logprob")) for t in gen]]
        kind = "generated_only"
        print("WARNING: no prompt_logprobs in the response "
              f"(keys={sorted(r)}) — the numeric check covers only the "
              "generated position")
    rec = {"mode": "prefill", "tag": a.tag, "kind": kind,
           "prompt_chars": len(prompt),
           "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
           "positions": positions}
    print(f"PREFILL {a.tag}: kind={kind} tokens={rec['prompt_tokens']} "
          f"positions={len(positions)}")
    save(a, rec)
    return 0


def mode_bracket(a) -> int:
    """Is the ruined text the CONCURRENCY, or the logprobs field this probe adds?

    One prompt with a checkable answer (17*23 -> 391), swept over the number of
    requests in flight and over the logprobs field. The oracle is the answer's
    presence in the first characters: an eyeball cannot tell "wrong from token
    one" from "slow", and the first wrong token is what says the batched
    forward is broken rather than the sampler."""
    cases = [(1, 0), (1, a.topk), (2, 0), (4, 0), (5, 0), (8, 0), (8, a.topk)]
    out = []
    for n, lps in cases:
        res: dict[int, dict] = {}
        lock = threading.Lock()
        barrier = threading.Barrier(n)

        def one(i: int, n=n, lps=lps, res=res, barrier=barrier) -> None:
            barrier.wait()
            body = {"model": MODEL, "prompt": PROMPTS[0], "temperature": 0.0,
                    "max_tokens": a.bracket_tokens, "seed": 42}
            if lps:
                body["logprobs"] = lps
            r = post(body)
            ch = r["choices"][0]
            with lock:
                res[i] = {"text": ch["text"], "ok": "391" in ch["text"][:40],
                          "degeneracy": degenerate(ch["text"])}

        th = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        t0 = time.time()
        for t in th:
            t.start()
        for t in th:
            t.join()
        ok = sum(1 for v in res.values() if v["ok"])
        rec = {"n": n, "logprobs": lps, "wall_s": round(time.time() - t0, 2),
               "answers_ok": ok, "of": n,
               "samples": [res[i]["text"][:60] for i in sorted(res)]}
        out.append(rec)
        print(f"BRACKET {a.tag}: n={n} logprobs={lps} -> {ok}/{n} correct")
        for s in rec["samples"][:2]:
            print(f"    {s!r}")
    save(a, {"mode": "bracket", "tag": a.tag, "cases": out})
    bad = [c for c in out if c["answers_ok"] < c["of"]]
    print(f"BRACKET {a.tag}: {'all correct' if not bad else str(len(bad)) + ' cases wrong'}"
          + ("  <- concurrency threshold at n=" +
             str(min(c['n'] for c in bad)) if bad else ""))
    return 0


def mode_compare(a) -> int:
    def load(tag: str):
        p = os.path.join(a.out, f"probe-{tag}.json")
        return json.load(open(p)) if os.path.exists(p) else None

    ref = load(a.ref)
    if ref is None:
        print(f"FATAL: no probe file for the reference arm {a.ref}")
        return 2
    bad = 0
    for tag in a.arms:
        if tag == a.ref:
            continue
        cur = load(tag)
        if cur is None:
            print(f"SKIP {tag}: no probe file")
            bad += 1
            continue
        print(f"=== {tag} vs {a.ref} ===")
        for kind in ("greedy", "concurrent", "prefill"):
            R, C = ref.get(kind), cur.get(kind)
            if not R or not C:
                print(f"  {kind:11s} MISSING on one side (ref={bool(R)}, {tag}={bool(C)})")
                bad += 1
                continue
            if kind in ("greedy", "concurrent"):
                rr = {r["i"]: r for r in R["requests"]}
                cc = {r["i"]: r for r in C["requests"]}
                # Text is NOT an oracle: two arms of the SAME image diverge (the
                # atomic order moves the last ulp, a near-tie flips, the
                # continuation differs), so equality is informational and the
                # common prefix says whether they agree where it is decided.
                pre = []
                for i in sorted(rr):
                    a_t, b_t = rr[i]["completion"], cc[i]["completion"]
                    n = 0
                    for x, y in zip(a_t, b_t):
                        if x != y:
                            break
                        n += 1
                    pre.append((n, max(len(a_t), len(b_t))))
                same = sum(1 for i in rr
                           if rr[i]["completion"] == cc[i]["completion"])
                worst = min(pre) if pre else (0, 0)
                print(f"  {kind:11s} common prefix {worst[0]}/{worst[1]} chars worst, "
                      f"{sum(1 for p in pre if p[0] == p[1])}/{len(pre)} identical "
                      "(informational)")
            else:
                pr, pc = R["positions"], C["positions"]
                m = min(len(pr), len(pc))
                ids_same = sum(1 for p, q in zip(pr[:m], pc[:m])
                               if [t[0] for t in p] == [t[0] for t in q])
                dmax, n = 0.0, 0
                for p, q in zip(pr[:m], pc[:m]):
                    for (t1, l1), (t2, l2) in zip(p, q):
                        if t1 != t2 or l1 is None or l2 is None:
                            continue
                        dmax = max(dmax, abs(l1 - l2))
                        n += 1
                print(f"  {kind:11s} {R['kind']}: identical top-k ids "
                      f"{ids_same}/{m} positions   max |Δ logprob| {dmax:.3e} "
                      f"over {n} entries")
                if ids_same < m:
                    bad += 1
    print(f"PROBE_COMPARE={'OK' if bad == 0 else f'{bad} DIFFERENCES'}")
    return 0 if bad == 0 else 1


def save(a, rec: dict) -> None:
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, f"probe-{a.tag}.json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    old[rec["mode"]] = rec
    json.dump(old, open(p, "w"), indent=1)
    print(f"WROTE {p}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=("concurrent", "prefill", "bracket", "compare"))
    ap.add_argument("--tag", default="arm")
    ap.add_argument("--out", default="/results/probe")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--bracket-tokens", type=int, default=48)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--ref", default="c0")
    ap.add_argument("--arms", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.mode == "concurrent":
        return mode_concurrent(a)
    if a.mode == "prefill":
        return mode_prefill(a)
    if a.mode == "bracket":
        return mode_bracket(a)
    return mode_compare(a)


if __name__ == "__main__":
    raise SystemExit(main())
