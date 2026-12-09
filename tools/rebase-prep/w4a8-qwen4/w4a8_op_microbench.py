#!/usr/bin/env python3
"""Isolated MoE timing at the SERVING shapes: the seam's W4A8 op vs the BF16
Triton reference the BF16 serving arm actually runs.

Unit of comparison, both sides identical: ONE MoE layer, from
`(x, topk_ids, topk_weights)` to the output, **including** each side's own
alignment, input quantisation, activation and top-k reduction, and **excluding**
the router (the router is the same kernel in both serving arms: 0.698 vs 0.689
ms/step in the c=1 trace). That is the fairness rule the campaign used for its
W8A8 comparison, applied here to the reference that matters — BF16.

Shapes are the TP=2 serving shard of Qwen4-35B-A3B, read from the checkpoint's
own config.json: hidden 2048, moe_intermediate 512, 256 experts, topk 8,
group 128, TP 2 -> w13 [256, 2*512/2, 2048/2], w2 [256, 2048, (512/2)/2].
`--tp 1` is kept because that is the geometry the standalone campaign measured
at I=512; it isolates geometry from protocol.

Three timing protocols, because a standalone harness's protocol is what makes a
per-call number meaningful or not:

  amortized     all calls queued back-to-back, one sync at the end   (a captured
                serving step)
  sync_per_rep  event pair + synchronize around EVERY call            (a
                hipEvent-per-rep harness)
  l2_flush      amortized, with a 256 MB memset between calls          (cold
                caches, the other classic harness artifact)

Two floors are asserted so a timing cannot come from a kernel that did nothing:
the output must be finite and non-zero, and both paths must produce the same
output SHAPE.

Usage:
  moe_path_microbench.py --path both --tp 2 --reps 300 --out /results/mb.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

import torch
import vllm._custom_ops as ops  # loads libvllm_rocm_C (plain `import vllm` does not)
from vllm.model_executor.layers.fused_moe.fused_moe import (
    fused_experts_impl,
    try_get_optimal_moe_config,
)

GROUP = 128


def load_dims(model_dir: str) -> dict:
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    t = cfg.get("text_config", cfg)
    return {
        "hidden": int(t["hidden_size"]),
        "inter": int(t["moe_intermediate_size"]),
        "experts": int(t["num_experts"]),
        "topk": int(t["num_experts_per_tok"]),
    }


def build_w4a8(d: dict, tp: int, dev: str):
    """The seam's packed layout: int4 nibbles as uint8 + fp32 group-128 scales."""
    k, e = d["hidden"], d["experts"]
    i_local = d["inter"] // tp
    torch.manual_seed(0)
    w13 = torch.randint(0, 256, (e, 2 * i_local, k // 2), dtype=torch.uint8, device=dev)
    w13_s = torch.rand((e, 2 * i_local, k // GROUP), dtype=torch.float32, device=dev) * 0.02
    w2 = torch.randint(0, 256, (e, k, i_local // 2), dtype=torch.uint8, device=dev)
    w2_s = torch.rand((e, k, i_local // GROUP), dtype=torch.float32, device=dev) * 0.02
    return {"w13": w13, "w13_s": w13_s, "w2": w2, "w2_s": w2_s}


def build_bf16(d: dict, tp: int, dev: str):
    """The layout the BF16 serving arm holds: bf16 weights sharded by TP."""
    k, e = d["hidden"], d["experts"]
    i_local = d["inter"] // tp
    torch.manual_seed(1)
    w1 = torch.randn((e, 2 * i_local, k), dtype=torch.bfloat16, device=dev) * 0.02
    w2 = torch.randn((e, k, i_local), dtype=torch.bfloat16, device=dev) * 0.02
    return {"w1": w1, "w2": w2}


def make_inputs(d: dict, m: int, topk: int, dev: str):
    """Distinct experts per token, like the router's top-k (no duplicates)."""
    e = d["experts"]
    ids = torch.stack(
        [torch.randperm(e, device=dev)[:topk] for _ in range(m)]
    ).to(torch.int32).contiguous()
    wts = torch.rand((m, topk), dtype=torch.float32, device=dev)
    wts = (wts / wts.sum(-1, keepdim=True)).contiguous()
    x = torch.randn((m, d["hidden"]), dtype=torch.bfloat16, device=dev)
    return x, ids, wts


def run_w4a8(w, x, ids, wts, topk, out):
    ops.moe_w4a8_moe_gfx90a(
        out, x, ids, wts, w["w13"], w["w13_s"], w["w2"], w["w2_s"], topk
    )
    return out


def run_bf16(w, x, ids, wts, topk, out):
    # The functional Triton entry of the same module the serving BF16 arm runs.
    # It allocates and returns its own output (as the modular kernel does); no
    # extra copy is added on top, which would be a tax the BF16 path does not
    # pay in serving.
    return fused_experts_impl(
        x, w["w1"], w["w2"], wts, ids, activation="silu",
        global_num_experts=w["w1"].size(0),
    )


def graph_per_call(call, m: int, reps: int, dev: str) -> dict:
    """Per-call cost of a CUDA-graph replay — the regime serving actually runs.

    This is the only standalone measurement that is free of the host cost the
    BF16 Triton path pays per call in a plain Python loop (tensor allocations,
    config lookup, align), a cost a captured serving step does not pay.
    """
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            res = call()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            res = call()
    except Exception as e:  # a path that cannot be captured is a finding
        return {"M": m, "protocol": "graph", "reps": reps, "ms_per_call": None,
                "graph_error": f"{type(e).__name__}: {e}"}
    torch.cuda.synchronize()
    t0, t1 = torch.cuda.Event(True), torch.cuda.Event(True)
    t0.record()
    for _ in range(reps):
        g.replay()
    t1.record()
    torch.cuda.synchronize()
    return {"M": m, "protocol": "graph", "reps": reps,
            "ms_per_call": round(t0.elapsed_time(t1) / reps, 4), "spread_ms": None}


def cpu_per_call(call, m: int, reps: int, dev: str) -> dict:
    """Host time per call: the CPU cost of issuing the call with nothing blocking.

    Compared with the kernel time from the trace, this says whether a plain loop
    measures the kernel or the host.
    """
    for _ in range(10):
        res = call()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        res = call()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    return {"M": m, "protocol": "cpu", "reps": reps,
            "ms_per_call": round((t1 - t0) / reps * 1000, 4),
            "drain_ms": round((t2 - t1) * 1000, 3)}


def bench(call, m: int, protocol: str, reps: int, dev: str) -> tuple[dict, object]:
    res = None
    for _ in range(10):  # warmup: first touch, lazy init, config lookup
        res = call()
    torch.cuda.synchronize()

    if protocol == "sync_per_rep":
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ts = []
        for _ in range(reps):
            ev0.record()
            res = call()
            ev1.record()
            torch.cuda.synchronize()
            ts.append(ev0.elapsed_time(ev1))
        per_call_ms = sum(ts) / len(ts)
        spread = max(ts) - min(ts)
    else:
        flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)
        f = flush.zero_ if protocol == "l2_flush" else None
        torch.cuda.synchronize()
        t0, t1 = torch.cuda.Event(True), torch.cuda.Event(True)
        t0.record()
        for _ in range(reps):
            if f is not None:
                f()
            res = call()
        t1.record()
        torch.cuda.synchronize()
        per_call_ms = t0.elapsed_time(t1) / reps
        spread = None
    return ({"M": m, "protocol": protocol, "reps": reps,
             "ms_per_call": round(per_call_ms, 4),
             "spread_ms": None if spread is None else round(spread, 4)}, res)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/srv/models/Qwen4-35B-A3B")
    ap.add_argument("--path", default="both", choices=["w4a8", "bf16", "both"])
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--ms", default="1,8,32")
    ap.add_argument("--protocols",
                    default="amortized,sync_per_rep,l2_flush,graph,cpu")
    ap.add_argument("--out", default="/results/moe_path_microbench.json")
    a = ap.parse_args()

    dev = "cuda"
    d = load_dims(a.model)
    ms = [int(v) for v in a.ms.split(",")]
    p = torch.cuda.get_device_properties(0)
    print("dims", d, "tp", a.tp, "ms", ms, flush=True)
    print("device", p.name, getattr(p, "gcnArchName", "?"),
          round(p.total_memory / 2**30, 1), "GiB", flush=True)
    print("w4a8 op:", torch.ops._rocm_C.moe_w4a8_moe_gfx90a, flush=True)
    print("bf16 ref: fused_experts_impl(", fused_experts_impl.__module__, ")",
          flush=True)

    paths = []
    if a.path in ("w4a8", "both"):
        w = build_w4a8(d, a.tp, dev)
        print("w4a8 shapes: w13", tuple(w["w13"].shape), "w13_scale",
              tuple(w["w13_s"].shape), "w2", tuple(w["w2"].shape),
              "w2_scale", tuple(w["w2_s"].shape), flush=True)
        print("w4a8 weight MiB",
              round(sum(t.numel() * t.element_size() for t in w.values()) / 2**20, 1),
              flush=True)
        paths.append(("w4a8", w, run_w4a8))
    if a.path in ("bf16", "both"):
        w = build_bf16(d, a.tp, dev)
        print("bf16 shapes: w1", tuple(w["w1"].shape), "w2", tuple(w["w2"].shape),
              flush=True)
        print("bf16 weight MiB",
              round(sum(t.numel() * t.element_size() for t in w.values()) / 2**20, 1),
              flush=True)
        paths.append(("bf16", w, run_bf16))

    # Fairness record: which Triton config the BF16 reference resolves for each
    # M (a tuned MI210 file, or the default heuristic). Without this line a
    # BF16 number could always be dismissed as "untuned".
    if any(n == "bf16" for n, _, _ in paths):
        wb = next(w for n, w, _ in paths if n == "bf16")
        for m in ms:
            cfg = try_get_optimal_moe_config(
                wb["w1"].size(), wb["w2"].size(), d["topk"], None, m
            )
            print(f"BF16_CONFIG M={m} {json.dumps(cfg, sort_keys=True)}", flush=True)

    rows = []
    for name, w, fn in paths:
        for m in ms:
            x, ids, wts = make_inputs(d, m, d["topk"], dev)
            out = torch.empty((m, d["hidden"]), dtype=torch.bfloat16, device=dev)

            def call(fn=fn, w=w, x=x, ids=ids, wts=wts, out=out):
                return fn(w, x, ids, wts, d["topk"], out)

            for protocol in [p.strip() for p in a.protocols.split(",") if p.strip()]:
                if protocol == "graph":
                    r, res = graph_per_call(call, m, a.reps, dev), None
                elif protocol == "cpu":
                    r, res = cpu_per_call(call, m, a.reps, dev), None
                else:
                    r, res = bench(call, m, protocol, a.reps, dev)
                torch.cuda.synchronize()
                r["path"] = name
                if res is not None:
                    r["output_nonzero_finite"] = bool(
                        torch.isfinite(res).all() and res.abs().max() > 0
                    )
                    r["out_shape"] = list(res.shape)
                rows.append(r)
                print("RESULT " + json.dumps(r), flush=True)
    json.dump({"dims": d, "tp": a.tp, "rows": rows}, open(a.out, "w"), indent=1)
    print("WROTE", a.out, flush=True)
    checked = [r for r in rows if "output_nonzero_finite" in r]
    by_shape = collections.defaultdict(set)
    for r in rows:
        if "out_shape" in r:
            by_shape[r["M"]].add(tuple(r["out_shape"]))
    floors_ok = (
        bool(checked)
        and all(r["output_nonzero_finite"] for r in checked)
        and all(len(shapes) == 1 for shapes in by_shape.values())
    )
    print(f"FLOORS_{'OK' if floors_ok else 'FAILED'} "
          f"(checked={len(checked)} shapes_per_M={dict(by_shape)})", flush=True)
    return 0 if floors_ok else 1


if __name__ == "__main__":
    sys.exit(main())
