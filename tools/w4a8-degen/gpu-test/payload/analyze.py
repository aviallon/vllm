#!/usr/bin/env python3
"""The verdict table for a degen-diag session, from the exported JSON only.

The invariant being measured: every request of a batch carries the same prompt,
so the model's RAW top-k distribution (logprobs_mode defaults to raw_logprobs)
must be the SAME for every row, to within the run's own noise floor. The noise
floor is measured, not assumed: the n = 1 arm is run twice.

Per (arm, n):
  det        |Δ top-1 logprob| between the two sequential n = 1 runs
  step0 spread  max pairwise |Δ| of the top-1 logprob across the batch's rows
  first diff    first step whose top-5 (token ids/strings, rounded) differs
  greedy        fraction of steps whose chosen token is its own top-1

A forward-pass corruption shows as a step0 spread above the noise floor and a
finite first-diff. A sampler that stopped honouring `temperature: 0` shows as
`greedy` < 1 with the streams still identical. A batched-prefill corruption
shows in `ppl` (identical positions < prompt length).

Usage: analyze.py <results-dir> [arm ...]
"""

from __future__ import annotations

import glob
import json
import os
import sys


def load(path: str):
    try:
        return json.load(open(path))
    except Exception:  # noqa: BLE001
        return None


def steps(req: dict) -> list[dict]:
    return req.get("steps") or []


def top1_lp(st: dict):
    top = st.get("top") or []
    return top[0][1] if top else None


def fp(st: dict) -> list:
    return [[t, round(l, 4)] for t, l in (st.get("top") or [])]


def spread(reqs: list[dict], step: int) -> float:
    vals = []
    for r in reqs:
        st = steps(r)
        if step < len(st):
            v = top1_lp(st[step])
            if v is not None:
                vals.append(v)
    return round(max(vals) - min(vals), 4) if len(vals) > 1 else float("nan")


def first_divergence(reqs: list[dict]) -> int | None:
    if len(reqs) < 2:
        return None
    ref = [fp(s) for s in steps(reqs[0])]
    for other in reqs[1:]:
        got = [fp(s) for s in steps(other)]
        for i in range(min(len(ref), len(got))):
            if ref[i] != got[i]:
                return i
        if len(got) != len(ref):
            return min(len(ref), len(got))
    return None


def greedy_rate(reqs: list[dict]) -> float:
    hit = tot = 0
    for r in reqs:
        for st in steps(r):
            top = st.get("top") or []
            if not top:
                continue
            tot += 1
            hit += st.get("tok") == top[0][0]
    return round(hit / tot, 3) if tot else float("nan")


def main() -> int:
    d = sys.argv[1] if len(sys.argv) > 1 else "/results/probe"
    arms = sys.argv[2:] or sorted(
        os.path.basename(p)[len("sweep-") : -len(".json")]
        for p in glob.glob(os.path.join(d, "sweep-*.json"))
    )
    hdr = (
        f"{'arm':<12} {'n':>3} {'det|d|':>7} {'step0spread':>11} "
        f"{'1st diff':>8} {'greedy':>6}  text"
    )
    print(hdr)
    for arm in arms:
        sw = load(os.path.join(d, f"sweep-{arm}.json"))
        if sw is None:
            print(f"{arm:<12} MISSING")
            continue
        rows = {r["n"]: r for r in sw.get("records", [])}
        for n in sorted(rows):
            reqs = rows[n].get("requests") or []
            if not reqs:
                continue
            det = float("nan")
            if n == 1 and len(reqs) > 1:
                a, b = steps(reqs[0]), steps(reqs[1])
                diffs = [
                    abs(top1_lp(x) - top1_lp(y))
                    for x, y in zip(a, b)
                    if top1_lp(x) is not None and top1_lp(y) is not None
                ]
                det = round(max(diffs), 4) if diffs else float("nan")
            txt = (reqs[0].get("text") or "").replace("\n", " ")[:44]
            print(
                f"{arm:<12} {n:>3} {det:>7} {spread(reqs, 0):>11} "
                f"{str(first_divergence(reqs)):>8} {greedy_rate(reqs):>6}  {txt!r}"
            )
        ppl = load(os.path.join(d, f"ppl-{arm}.json"))
        if ppl:
            for n, rec in (ppl.get("records") or {}).items():
                if rec.get("available"):
                    print(
                        f"{arm:<12} ppl n={n}: positions={rec['positions']} "
                        f"first_diff_vs_n1={rec['first_diff_vs_n1']}"
                    )
                else:
                    print(f"{arm:<12} ppl n={n}: NO prompt_logprobs (cache hit?)")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
