#!/usr/bin/env python3
"""Standalone timing of the seam's gfx90a W4A8 MoE op at the SERVING shapes.

Purpose: answer "is the kernel slower in serving than in the standalone bench
(0.189 ms at M=1, PERF-P2B-REPORT §8.1)?" without the serving confounders, by
timing the SAME op on the SAME wheel with three protocols:

  amortized     M calls back-to-back, one sync at the end  -> what a captured
                serving step sees (launch queue never drains)
  sync_per_rep  event pair + synchronize around every call  -> what a
                hipEvent-per-rep standalone harness measures
  l2_flush      amortized, with a large memset between calls -> cold caches,
                the other classic standalone-harness artifact

The dims are the TP=2 rank shard of Qwen4-35B-A3B, read from the checkpoint's
own config.json: hidden 2048, moe_intermediate 512, 256 experts, topk 8,
group 128 -> w13 [256, 2*512/2, 2048/2], w2 [256, 2048, (512/2)/2].

A correctness floor is asserted (the output must be finite and non-zero), so a
timing cannot come from a kernel that silently did nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import vllm._custom_ops as ops  # loads libvllm_rocm_C (plain `import vllm` does not)

GROUP = 128
CODE_MAX = 7


def load_dims(model_dir: str) -> dict:
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    t = cfg.get("text_config", cfg)
    return {
        "hidden": int(t["hidden_size"]),
        "inter": int(t["moe_intermediate_size"]),
        "experts": int(t["num_experts"]),
        "topk": int(t["num_experts_per_tok"]),
    }


def build(d: dict, tp: int, dev: str):
    k = d["hidden"]
    i_local = d["inter"] // tp
    e = d["experts"]
    torch.manual_seed(0)
    w13 = torch.randint(0, 256, (e, 2 * i_local, k // 2), dtype=torch.uint8, device=dev)
    w13_s = torch.rand((e, 2 * i_local, k // GROUP), dtype=torch.float32, device=dev) * 0.02
    w2 = torch.randint(0, 256, (e, k, i_local // 2), dtype=torch.uint8, device=dev)
    w2_s = torch.rand((e, k, i_local // GROUP), dtype=torch.float32, device=dev) * 0.02
    return w13, w13_s, w2, w2_s


def run_once(op, x, ids, wts, out, w13, w13_s, w2, w2_s, topk):
    op(out, x, ids, wts, w13, w13_s, w2, w2_s, topk)


def bench(op, tensors, m: int, topk: int, protocol: str, reps: int, dev: str) -> dict:
    w13, w13_s, w2, w2_s = tensors
    hidden = w2.size(1)
    # distinct experts per token, like the router's top-k (no duplicates)
    ids = torch.stack(
        [torch.randperm(w13.size(0), device=dev)[:topk] for _ in range(m)]
    ).to(torch.int32).contiguous()
    wts = torch.rand((m, topk), dtype=torch.float32, device=dev)
    wts = (wts / wts.sum(-1, keepdim=True)).contiguous()
    x = torch.randn((m, hidden), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, hidden), dtype=torch.bfloat16, device=dev)
    flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)

    def call():
        run_once(op, x, ids, wts, out, w13, w13_s, w2, w2_s, topk)

    for _ in range(10):  # warmup: first-touch, lazy init
        call()
    torch.cuda.synchronize()

    if protocol == "sync_per_rep":
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ts = []
        for _ in range(reps):
            ev0.record()
            call()
            ev1.record()
            torch.cuda.synchronize()
            ts.append(ev0.elapsed_time(ev1))
        per_call_ms = sum(ts) / len(ts)
        spread = (max(ts) - min(ts))
    else:
        f = flush.zero_ if protocol == "l2_flush" else None

        torch.cuda.synchronize()
        t0 = torch.cuda.Event(True)
        t1 = torch.cuda.Event(True)
        t0.record()
        for _ in range(reps):
            if f is not None:
                f()
            call()
        t1.record()
        torch.cuda.synchronize()
        per_call_ms = t0.elapsed_time(t1) / reps
        spread = None

    ok = bool(torch.isfinite(out).all() and out.abs().max() > 0)
    return {
        "M": m,
        "protocol": protocol,
        "reps": reps,
        "ms_per_call": round(per_call_ms, 4),
        "spread_ms": None if spread is None else round(spread, 4),
        "output_nonzero_finite": ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/srv/models/Qwen4-35B-A3B")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--out", default="/results/op_microbench.json")
    a = ap.parse_args()

    dev = "cuda"
    d = load_dims(a.model)
    print("dims", d, "tp", a.tp, flush=True)
    p = torch.cuda.get_device_properties(0)
    print("device", p.name, getattr(p, "gcnArchName", "?"), flush=True)
    op = ops.moe_w4a8_moe_gfx90a
    print("op:", torch.ops._rocm_C.moe_w4a8_moe_gfx90a, flush=True)
    tensors = build(d, a.tp, dev)
    print(
        "w13", tuple(tensors[0].shape), "w13_scale", tuple(tensors[1].shape),
        "w2", tuple(tensors[2].shape), "w2_scale", tuple(tensors[3].shape), flush=True,
    )
    print("weight bytes GPU0 MiB",
          round(sum(t.numel() * t.element_size() for t in tensors) / 2**20, 1), flush=True)

    rows = []
    for m in (1, 8, 32):
        for protocol in ("amortized", "sync_per_rep", "l2_flush"):
            r = bench(op, tensors, m, d["topk"], protocol, a.reps, dev)
            rows.append(r)
            print("RESULT " + json.dumps(r), flush=True)
    json.dump({"dims": d, "tp": a.tp, "rows": rows}, open(a.out, "w"), indent=1)
    print("WROTE", a.out, flush=True)
    return 0 if all(r["output_nonzero_finite"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
