#!/usr/bin/env python3
"""Ask the SERVED engine one question per arm: is the batched decode forward
pass the same function as the single-sequence one?

Every request in a batch carries the SAME prompt and greedy sampling, so all of
them must return the SAME top-k (token, logprob) at every step. Any difference
inside a batch, or against the n = 1 reference of the same arm, is the corruption
itself and not a sampling artefact — the numbers, not the text.

Modes:
  sweep    --tag T --ns 1,2,4,5,6,7,8    one batch per n, records the top-k
                                         stream of every request
  compare  --ref T --arms T T2 ...
  text     --tag T                       the arithmetic/comprehension battery,
                                         n = 1 and n = 8, greedy

A logprob stream is the oracle because `temperature: 0.0` in the request does
NOT necessarily make this engine greedy (the checkpoint's generation_config is
in force), while the *distribution* is deterministic in any case.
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


def varied_prompt(tokens: int = 640, seed: int = 11) -> str:
    rng = random.Random(seed)
    sents = []
    while len(" ".join(sents).split()) < tokens:
        sents.append(" ".join(rng.choice(WORDS) for _ in range(rng.randint(9, 16))) + ".")
    return " ".join(sents) + "\nQuestion: What is 17 * 23? Answer with the number only."


MAIN = varied_prompt()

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

TEXT_CASES = [
    "What is 17 * 23? Answer with the number only.",
    "Name the capital of France, then of Japan, one per line.",
    "Write a Python one-liner that reverses a string s.",
    "List the first five prime numbers, comma separated.",
    "Translate to French: 'The cat is sleeping on the warm roof.'",
    "Write one sentence about the ocean.",
    "Complete this sentence: The three primary colours are",
    "Explain in one short sentence why the sky is blue.",
]


def post(body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def steps_of(ch: dict) -> list[dict]:
    """(chosen token, its logprob, top-k [(token, logprob)]) per generated step."""
    lp = ch.get("logprobs") or {}
    toks = lp.get("tokens") or []
    chosen = lp.get("token_logprobs") or []
    tops = lp.get("top_logprobs") or []
    out = []
    for i, t in enumerate(toks):
        top = tops[i] if i < len(tops) else None
        pairs = []
        if isinstance(top, dict):
            pairs = sorted(((k, float(v)) for k, v in top.items()), key=lambda p: -p[1])
        elif isinstance(top, list):
            pairs = [(d.get("token"), float(d.get("logprob", 0.0))) for d in top]
        out.append(
            {
                "tok": t,
                "lp": float(chosen[i]) if i < len(chosen) and chosen[i] is not None else None,
                "top": pairs,
            }
        )
    return out


def fingerprint(st: dict) -> list:
    """What two identical contexts must agree on, bit for bit."""
    return [st["tok"], None if st["lp"] is None else round(st["lp"], 6)] + [
        [t, round(v, 6)] for t, v in st["top"]
    ]


def one(body: dict) -> dict:
    r = post(body)
    ch = r["choices"][0]
    return {
        "text": ch["text"],
        "finish": ch.get("finish_reason"),
        "usage": r.get("usage"),
        "steps": steps_of(ch),
    }


def batch(n: int, max_tokens: int, topk: int | None, prompt: str = MAIN) -> list[dict]:
    got: dict[int, dict] = {}
    lock = threading.Lock()
    barrier = threading.Barrier(n)

    def run(i: int) -> None:
        barrier.wait()
        body = {
            "model": MODEL,
            "prompt": prompt,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "seed": 42,
        }
        if topk:
            body["logprobs"] = topk
        try:
            rec = one(body)
        except Exception as e:  # noqa: BLE001 -- a dead request is a finding
            rec = {"error": f"{type(e).__name__}: {e}", "steps": [], "text": ""}
        with lock:
            got[i] = rec

    th = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return [got[i] for i in sorted(got)]


def divergences(reqs: list[dict], ref: list) -> dict:
    """Where does a request's stream stop being the reference's?"""
    fp = [fingerprint(s) for s in reqs["steps"]]
    first = None
    for i in range(min(len(fp), len(ref))):
        if fp[i] != ref[i]:
            first = i
            break
    same = sum(1 for i in range(min(len(fp), len(ref))) if fp[i] == ref[i])
    return {"first_diff_step": first, "steps_identical": same, "steps": len(fp)}


def mode_stats(a) -> int:
    """The battery, repeated: the collapse is not deterministic, so one batch
    per n is not a measurement. Every request asks a different checkable
    product, so a row is scored on its own answer."""
    os.makedirs(a.out, exist_ok=True)
    out = {}
    for n in a.ns:
        reps = []
        for rep in range(a.reps):
            got: dict[int, dict] = {}
            lock = threading.Lock()
            barrier = threading.Barrier(n)

            def go(i: int) -> None:
                barrier.wait()
                q, want = ARITH[i % len(ARITH)]
                body = {
                    "model": MODEL,
                    "prompt": q,
                    "temperature": 0.0,
                    "max_tokens": a.max_tokens,
                    "seed": 42,
                }
                try:
                    txt = one(body)["text"]
                except Exception as e:  # noqa: BLE001
                    txt, want = f"ERROR {type(e).__name__}: {e}", None
                with lock:
                    got[i] = {"want": want, "text": txt}

            th = [threading.Thread(target=go, args=(i,)) for i in range(n)]
            for t in th:
                t.start()
            for t in th:
                t.join()
            rows = [got[i] for i in sorted(got)]
            ok = sum(1 for r in rows if r["want"] and r["want"] in r["text"][:60])
            reps.append({"ok": ok, "n": n, "rows": rows})
            print(f"[{a.tag}] n={n} rep={rep} {ok}/{n}", flush=True)
            for r in rows:
                print(f"    want={r['want']} {r['text'][:70]!r}", flush=True)
        total_ok = sum(r["ok"] for r in reps)
        total = n * a.reps
        out[str(n)] = {"n": n, "ok": total_ok, "total": total, "reps": reps}
        print(f"[{a.tag}] STATS n={n}: {total_ok}/{total}", flush=True)
    path = os.path.join(a.out, f"stats-{a.tag}.json")
    json.dump({"mode": "stats", "tag": a.tag, "records": out}, open(path, "w"), indent=1)
    print(f"WROTE {path}")
    return 0


def mode_load(a) -> int:
    """A plain decode load: n requests in flight, no logprobs, nothing printed
    but the count — the census arms only need the kernels on the wire."""
    n = a.n
    prompt = TEXT_CASES[0] if a.short else MAIN
    reqs = batch(n, a.max_tokens, None, prompt=prompt)
    ok = sum(1 for r in reqs if r.get("text"))
    print(f"LOAD n={n} tokens={a.max_tokens}: {ok}/{n} answered")
    for i, r in enumerate(reqs):
        print(f"    [{i}] {r.get('text','')[:60]!r}")
    return 0


def mode_sweep(a) -> int:
    os.makedirs(a.out, exist_ok=True)
    ref_fp = None
    recs = []
    for n in a.ns:
        reqs = batch(n, a.max_tokens, a.topk)
        base = [fingerprint(s) for s in reqs[0]["steps"]]
        if n == 1:
            ref_fp = base
            # determinism: the same request again, sequentially
            again = batch(1, a.max_tokens, a.topk)[0]
            recs.append(
                {
                    "tag": a.tag,
                    "n": 1,
                    "requests": [reqs[0], again],
                    "det_identical": [fingerprint(s) for s in again["steps"]] == ref_fp,
                    "vs_ref": [divergences(reqs[0], ref_fp)],
                }
            )
            r0 = recs[-1]
            print(
                f"[{a.tag}] n=1 det_identical={r0['det_identical']} "
                f"steps={len(reqs[0]['steps'])} text={reqs[0]['text'][:60]!r}"
            )
            continue
        in_batch = [divergences(r, base) for r in reqs]
        rec = {
            "tag": a.tag,
            "n": n,
            "requests": reqs,
            "vs_ref": in_batch,
            "in_batch_identical": all(d["first_diff_step"] is None for d in in_batch),
            "mean_first_diff_step": _mean([d["first_diff_step"] for d in in_batch]),
        }
        recs.append(rec)
        print(
            f"[{a.tag}] n={n} in_batch_identical={rec['in_batch_identical']} "
            f"first_diff={[d['first_diff_step'] for d in in_batch]} "
            f"step0_top1={[ (r['steps'][0]['top'][0][0] if r['steps'] and r['steps'][0]['top'] else None) for r in reqs ]}"
        )
        for i, r in enumerate(reqs):
            print(f"    [{i}] {r['text'][:70]!r} finish={r['finish']}")
    path = os.path.join(a.out, f"sweep-{a.tag}.json")
    json.dump({"mode": "sweep", "tag": a.tag, "records": recs}, open(path, "w"), indent=1)
    print(f"WROTE {path}")
    return 0


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def load(a, tag: str):
    p = os.path.join(a.out, f"sweep-{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def mode_compare(a) -> int:
    """Across arms: same n, same prompt, so the step-0 distribution must match."""
    data = {t: load(a, t) for t in a.arms}
    ref = data.get(a.ref)
    if ref is None:
        print(f"NO REF {a.ref}")
        return 1
    by_n = {r["n"]: r for r in ref["records"]}
    print(f"reference {a.ref}")
    for t in a.arms:
        d = data.get(t)
        if d is None:
            print(f"{t}: MISSING")
            continue
        for r in d["records"]:
            n = r["n"]
            base = by_n.get(n)
            if base is None:
                continue
            rf = [fingerprint(s) for s in base["requests"][0]["steps"]]
            diffs = [divergences(q, rf) for q in r["requests"]]
            print(
                f"{t:>10} n={n:<2} vs {a.ref}: first_diff={[x['first_diff_step'] for x in diffs]} "
                f"identical_steps={[x['steps_identical'] for x in diffs]}"
            )
    return 0


ANSWER = "391"


def positions_of(pl) -> list[list]:
    """Prompt_logprobs -> per position, the candidates sorted by logprob."""
    out = []
    for p in pl or []:
        pairs: list[tuple] = []
        if isinstance(p, dict):
            for tok, d in p.items():
                lp = d.get("logprob") if isinstance(d, dict) else d
                pairs.append((tok, round(float(lp), 6)))
        elif isinstance(p, list):
            pairs = [(d.get("token"), round(float(d.get("logprob", 0.0)), 6)) for d in p]
        pairs.sort(key=lambda x: -x[1])
        out.append(pairs)
    return out


def mode_ppl(a) -> int:
    """Is the PREFILL already corrupted when several requests share one batch?

    Prompt_logprobs of the SAME prompt returned by n requests prefilled
    together: every one of them must be the same stream, and the same as the
    n = 1 stream. A difference here means the corruption is in the batched
    forward (or the batch composition), not in the decode step.
    """

    def fingerprints(n: int) -> list[list]:
        got: dict[int, list] = {}
        err: dict[int, str] = {}
        lock = threading.Lock()
        barrier = threading.Barrier(n)

        def go(i: int) -> None:
            barrier.wait()
            body = {
                "model": MODEL,
                "prompt": MAIN,
                "temperature": 0.0,
                "max_tokens": 1,
                "logprobs": 1,
                "prompt_logprobs": a.topk,
                "echo": True,
                "seed": 42,
            }
            try:
                r = post(body)
                pl = (
                    r.get("prompt_logprobs")
                    or r["choices"][0].get("prompt_logprobs")
                    or []
                )
                with lock:
                    got[i] = positions_of(pl)
            except Exception as e:  # noqa: BLE001
                with lock:
                    err[i] = f"{type(e).__name__}: {e}"

        th = [threading.Thread(target=go, args=(i,)) for i in range(n)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        if err:
            print(f"    [{n}] ERRORS {err}")
        return [got.get(i, []) for i in range(n)]

    ref = None
    out = {}
    for n in a.ns:
        fps = fingerprints(n)
        if not fps or not fps[0]:
            print(f"[{a.tag}] ppl n={n}: NO prompt_logprobs")
            out[n] = {"available": False}
            continue
        if ref is None:
            ref = fps[0]
        diffs = []
        for fp in fps:
            first = None
            for i in range(min(len(fp), len(ref))):
                if fp[i] != ref[i]:
                    first = i
                    break
            diffs.append(first)
        out[n] = {"available": True, "positions": len(ref), "first_diff_vs_n1": diffs}
        print(
            f"[{a.tag}] ppl n={n}: positions={len(ref)} "
            f"first_diff_vs_n1={diffs} identical={all(d is None for d in diffs)}"
        )
    path = os.path.join(a.out, f"ppl-{a.tag}.json")
    json.dump({"mode": "ppl", "tag": a.tag, "records": out}, open(path, "w"), indent=1)
    print(f"WROTE {path}")
    return 0


def mode_text(a) -> int:
    def run(n: int) -> tuple[int, list[str]]:
        got: dict[int, str] = {}
        lock = threading.Lock()
        barrier = threading.Barrier(n)

        def go(i: int) -> None:
            barrier.wait()
            body = {
                "model": MODEL,
                "prompt": TEXT_CASES[i % len(TEXT_CASES)],
                "temperature": 0.0,
                "max_tokens": a.max_tokens,
                "seed": 42,
            }
            try:
                txt = one(body)["text"]
            except Exception as e:  # noqa: BLE001
                txt = f"ERROR {e}"
            with lock:
                got[i] = txt

        th = [threading.Thread(target=go, args=(i,)) for i in range(n)]
        for x in th:
            x.start()
        for x in th:
            x.join()
        texts = [got[i] for i in sorted(got)]
        ok = sum(1 for t in texts if ANSWER in t[:60])
        return ok, texts

    out = {}
    for n in a.ns:
        ok, texts = run(n)
        out[n] = {"ok": ok, "n": n, "texts": texts}
        print(f"[{a.tag}] text n={n}: {ok}/{n} answer {ANSWER}")
        for i, t in enumerate(texts):
            print(f"    [{i}] {t[:90]!r}")
    path = os.path.join(a.out, f"text-{a.tag}.json")
    json.dump({"mode": "text", "tag": a.tag, "records": out}, open(path, "w"), indent=1)
    print(f"WROTE {path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        required=True,
        choices=("sweep", "compare", "text", "ppl", "load", "stats"),
    )
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--ns", default="1,2,4,5,6,7,8")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--out", default="/results/probe")
    ap.add_argument("--ref", default="base")
    ap.add_argument("--arms", nargs="*", default=["base"])
    # The same battery against a DEPLOYED service: the URL and the served name
    # are the only things a remote target changes. Defaults are the in-pod form.
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    if a.base_url:
        globals()["URL"] = a.base_url
    if a.model:
        globals()["MODEL"] = a.model
    if a.mode != "compare":
        a.ns = [int(x) for x in a.ns.split(",")]
    return {
        "sweep": mode_sweep,
        "compare": mode_compare,
        "text": mode_text,
        "ppl": mode_ppl,
        "load": mode_load,
        "stats": mode_stats,
    }[
        a.mode
    ](a)


if __name__ == "__main__":
    raise SystemExit(main())
