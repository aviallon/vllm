#!/usr/bin/env python3
"""Deterministic PHASED load for the Qwen4 W4A8/BF16 serving profile.

Runs inside the gpu-test session pod, against the in-pod server on
127.0.0.1:8123. It exists because aiperf cannot place a long idle gap between
phases, and the gap is what lets the rocprofv3 kernel trace be sliced with NO
clock calibration:

    [load + cudagraph capture] ... GAP ... [warmup] ... GAP ... [A] ... GAP ... [B] end-of-run

The analyser therefore cuts the trace from its tail at every gap >= GAP_S:
the last segment is B, the one before it is A, the one before that warmup.
Nothing compares a wall clock to a GPU timestamp, so the slicing cannot drift.

Every request asks for an exact completion length (`min_tokens` + `ignore_eos`)
and its REAL token counts are printed from the server's own `usage` block, so
the ISL/OSL in the report are the server's numbers, not the recipe's.

Usage: profile_client.py --mode decode|prefill [--tag LABEL]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

URL = os.environ.get("PROFILE_URL", "http://127.0.0.1:8123/v1/completions")
MODEL = os.environ.get("PROFILE_MODEL", "qwen4-speed")
GAP_S = float(os.environ.get("PROFILE_GAP_S", "12"))

SENTENCE = "The quick brown fox jumps over the lazy dog. "


def make_prompt(tag: str, approx_tokens: int) -> str:
    """A prompt of roughly `approx_tokens` tokens (real count comes from usage)."""
    per = 14  # ~13-14 tokens per sentence on this tokenizer
    reps = max(1, approx_tokens // per)
    # tag in the first sentence makes every prompt distinct (no prefix reuse)
    return f"[{tag}] " + SENTENCE * reps


def monotonic() -> float:
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def mark(what: str) -> None:
    print(f"MARK {what} monotonic={monotonic():.3f} wall={time.time():.3f}", flush=True)


def one(tag: str, isl: int, osl: int) -> dict:
    """One request, STREAMED, so the exact decode window is a measured fact.

    The per-chunk arrival times bound the decode phase from the first generated
    token to the last: the analyser slices that window out of the kernel trace
    and the prefill steps fall outside it. Without streaming the request window
    would drag the (large, for isl 131k) prefill into every per-step figure.
    """
    body = {
        "model": MODEL,
        "prompt": make_prompt(tag, isl),
        "temperature": 0.0,
        "max_tokens": osl,
        "min_tokens": osl,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = monotonic()
    first = last = None
    chunks = 0
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                if ch.get("text"):
                    now = monotonic()
                    first = first if first is not None else now
                    last = now
                    chunks += 1
    dt = monotonic() - t0
    dec = (last - first) if (first and last) else 0.0
    out = {
        "tag": tag,
        "elapsed_s": round(dt, 4),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "decode_tok_s": round(chunks / dec, 3) if dec > 0 else None,
        "chunks": chunks,
        "t_start": round(t0, 6),
        "t_first_token": None if first is None else round(first, 6),
        "t_last_token": None if last is None else round(last, 6),
    }
    print(f"MARK REQ_{tag}_DECODE_START monotonic={out['t_first_token']}", flush=True)
    print(f"MARK REQ_{tag}_DECODE_END monotonic={out['t_last_token']}", flush=True)
    print("REQ " + json.dumps(out), flush=True)
    return out


def phase(name: str, fns, concurrent: bool) -> None:
    mark(f"PHASE_{name}_START")
    if not concurrent or len(fns) == 1:
        for f in fns:
            f()
    else:
        with cf.ThreadPoolExecutor(max_workers=len(fns)) as ex:
            for fut in [ex.submit(f) for f in fns]:
                fut.result()
    mark(f"PHASE_{name}_END")
    print(f"GAP_S={GAP_S} (the trace is sliced at this gap)", flush=True)
    time.sleep(GAP_S)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="decode", choices=["decode", "prefill"])
    ap.add_argument("--tag", default="p1")
    a = ap.parse_args()
    mark("CLIENT_START")
    time.sleep(3)
    if a.mode == "decode":
        # warmup: forces any lazy compile + first-touch allocations
        phase("WARMUP", [lambda: one(f"{a.tag}-w", 1024, 16)], concurrent=False)
        # A: single stream, the F1 shape (isl 1024) — one request at a time
        phase(
            "A",
            [lambda i=i: one(f"{a.tag}-a{i}", 1024, 128) for i in range(3)],
            concurrent=False,
        )
        # A2: the per-step ACCOUNTING phase. Same c=1 decode, but a short prompt
        # (isl 64, one prefill step) and a long completion, so the segment's
        # kernel time is decode time: prefill work would otherwise be charged to
        # the decode steps and inflate every per-step figure.
        phase(
            "A2",
            [lambda i=i: one(f"{a.tag}-x{i}", 64, 256) for i in range(2)],
            concurrent=False,
        )
        # B: c=8, the F2 shape — all eight in flight
        phase(
            "B",
            [lambda i=i: one(f"{a.tag}-b{i}", 1024, 96) for i in range(8)],
            concurrent=True,
        )
    else:
        isl = int(os.environ.get("PROFILE_PREFILL_ISL", "131072"))
        phase("WARMUP", [lambda: one(f"{a.tag}-w", 2048, 16)], concurrent=False)
        phase("A", [lambda i=i: one(f"{a.tag}-a{i}", isl, 32) for i in range(1)],
              concurrent=False)
        phase("B", [lambda i=i: one(f"{a.tag}-b{i}", isl, 32) for i in range(2)],
              concurrent=True)
    mark("CLIENT_END")
    return 0


if __name__ == "__main__":
    sys.exit(main())
