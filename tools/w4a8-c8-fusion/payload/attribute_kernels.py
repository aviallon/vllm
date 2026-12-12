#!/usr/bin/env python3
"""Attribute every GPU kernel of a Qwen4 decode step to the ATen op that issued it.

Reads a kineto/torch.profiler trace (JSON) produced by vLLM's own profiler
(`--profiler-config '{"profiler":"torch", ...}'` + POST /start_profile) and
crosses the two event classes:

  * `cat == "kernel"` / `"gpu_memset"` / `"gpu_memcpy"` events carry
    `args.correlation`, the id of the CPU op that launched them;
  * `cat == "cpu_op"` events carry that same number as `args["External id"]`,
    plus `args["Input Dims"]` (record_shapes=true) and `args["Input type"]`.

Output: per kernel name, its launch count, total GPU us, and the (op, shape)
pairs responsible -- which is the whole point: a kernel census says
`__amd_rocclr_fillBufferUnAligned x84/step`; this says which tensor.

Usage: attribute_kernels.py TRACE.json[.gz] [--steps N] [--top K]
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys


def load(path: str) -> dict:
    if path.endswith(".gz"):
        with gzip.open(path, "rt") as f:
            return json.load(f)
    with open(path) as f:
        return json.load(f)


def shape_of(ev: dict) -> str:
    dims = ev.get("args", {}).get("Input Dims")
    types = ev.get("args", {}).get("Input type") or []
    if not dims:
        return "-"
    txt = "|".join("x".join(str(d) for d in s) if isinstance(s, list) else str(s)
                   for s in dims)
    if types:
        txt += "  " + ",".join(str(t).split(".")[-1] for t in types)
    return txt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--steps", type=int, default=0,
                    help="decode steps in the window (for a per-step column)")
    a = ap.parse_args()

    tr = load(a.trace)
    events = tr.get("traceEvents") or []

    ops: dict[int, tuple[str, str]] = {}
    op_counts: collections.Counter = collections.Counter()
    for ev in events:
        if ev.get("cat") != "cpu_op" or ev.get("ph") != "X":
            continue
        args = ev.get("args") or {}
        ext = args.get("External id")
        name = ev.get("name", "?")
        op_counts[name] += 1
        if ext is not None:
            ops[int(ext)] = (name, shape_of(ev))

    # kernel side
    k_tot: collections.Counter = collections.Counter()
    k_cnt: collections.Counter = collections.Counter()
    k_ops: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    unattributed: collections.Counter = collections.Counter()
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = ev.get("cat")
        if cat not in ("kernel", "gpu_memset", "gpu_memcpy", "gpu_user_annotation"):
            if cat != "gpu_user_annotation":
                continue
        name = ev.get("name", "?")
        args = ev.get("args") or {}
        try:
            dur = int(ev["dur"])
        except (KeyError, TypeError, ValueError):
            dur = 0
        k_tot[name] += dur
        k_cnt[name] += 1
        corr = args.get("correlation")
        hit = ops.get(int(corr)) if corr is not None else None
        if hit is None:
            unattributed[name] += 1
        else:
            k_ops[name][hit] += 1

    print(f"trace: {a.trace}")
    print(f"cpu_op events: {sum(op_counts.values())}  distinct: {len(op_counts)}")
    print(f"kernel events: {sum(k_cnt.values())}  distinct: {len(k_cnt)}")
    n_attrs = sum(len(v) for v in k_ops.values())
    tot_attr = sum(sum(v.values()) for v in k_ops.values())
    print(f"attributed launches: {tot_attr} of {sum(k_cnt.values())}")
    per = f"/step (n={a.steps})" if a.steps else ""

    print()
    print("== GPU kernels, worst total time first ==")
    print(f"{'n':>7} {'n'+per:>9} {'us_total':>11} {'us/call':>8}  kernel")
    for k, v in k_tot.most_common(a.top):
        n = k_cnt[k]
        print(f"{n:7d} {n / a.steps if a.steps else 0:9.1f} {v / 1e3:11.1f} "
              f"{v / max(n, 1) / 1e3:8.2f}  {k[:96]}")
        for (op, shp), c in k_ops[k].most_common(3):
            print(f"        {c:6d} x  {op[:60]:60s} {shp[:70]}")

    print()
    print("== the pure-overhead families, every attributable site ==")
    for k in sorted(k_tot):
        if not any(s in k for s in ("fillBuffer", "copyBuffer", "bfloat16_copy",
                                    "elementwise_kernel", "FillFunctor",
                                    "_hc_", "sigmoid_kernel", "copy_", "memset")):
            continue
        n = k_cnt[k]
        print(f"{n:7d} {n / a.steps if a.steps else 0:9.1f} {k_tot[k] / 1e3:11.1f}  {k[:88]}")
        for (op, shp), c in k_ops[k].most_common(6):
            print(f"        {c:6d} x  {op[:64]:64s} {shp[:80]}")

    print()
    print("== ATen ops by count (top 30), whether or not they launched a kernel ==")
    for op, c in op_counts.most_common(30):
        print(f"{c:8d}  {op[:100]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
