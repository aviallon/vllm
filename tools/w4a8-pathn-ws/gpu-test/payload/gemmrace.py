#!/usr/bin/env python3
"""Two-stream test of path N's process-global split-K workspace.

The served MoE launches its shared expert on an auxiliary stream and the router
on the main stream. The kernel explicitly requires serialized launches. Compare
serialized and concurrent calls on the real TP=2 shapes, bitwise against the
exact dispatcher fall-through.
"""

from __future__ import annotations

import json
import os

import torch


def bits_diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    d = (ai - bi).abs()
    return {
        "different": int((d != 0).sum().item()),
        "elements": a.numel(),
        "max_ulp": int(d.max().item()),
        "max_abs": float((a.float() - b.float()).abs().max().item()),
    }


def main() -> int:
    from vllm import _custom_ops as ops
    from vllm import envs
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    torch.manual_seed(991)
    n = 8
    shapes = [(256, 2048), (512, 2048), (2048, 256), (2048, 2048)]
    x = {
        k: torch.randn(n, k, dtype=torch.bfloat16, device="cuda").contiguous()
        for k in {k for _, k in shapes}
    }
    x2 = {
        k: torch.randn(n, k, dtype=torch.bfloat16, device="cuda").contiguous()
        for k in {k for _, k in shapes}
    }
    w = {
        shape: (
            torch.randn(*shape, dtype=torch.bfloat16, device="cuda") * 0.02
        ).contiguous()
        for shape in shapes
    }
    for weight in w.values():
        ops.dense_gemm_bf16_gfx90a_prewarm(weight, 8)
    old = envs.VLLM_ROCM_DENSE_GEMM_PATH_N
    envs.VLLM_ROCM_DENSE_GEMM_PATH_N = False
    try:
        ref = {
            shape: rocm_unquantized_gemm_impl(x[shape[1]], weight, None)
            for shape, weight in w.items()
        }
        ref2 = {
            shape: rocm_unquantized_gemm_impl(x2[shape[1]], weight, None)
            for shape, weight in w.items()
        }
    finally:
        envs.VLLM_ROCM_DENSE_GEMM_PATH_N = old
    torch.accelerator.synchronize()

    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    pairs = [
        ((256, 2048), (512, 2048)),
        ((256, 2048), (2048, 256)),
        ((512, 2048), (2048, 2048)),
        ((256, 2048), (256, 2048)),
        ((2048, 2048), (2048, 2048)),
    ]
    records = []
    for left, right in pairs:
        for mode in ("serialized", "concurrent"):
            worst_left = worst_right = None
            unstable = 0
            overlap_iterations = 0
            overlap_ms_max = 0.0
            anomalies = []
            a_start, a_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            b_start, b_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            iterations = 30 if mode == "serialized" else 200
            for iteration in range(iterations):
                overlap = 0.0
                if mode == "serialized":
                    with torch.cuda.stream(s1):
                        a = ops.dense_gemm_bf16_gfx90a(x[left[1]], w[left])
                    s2.wait_stream(s1)
                    with torch.cuda.stream(s2):
                        b = ops.dense_gemm_bf16_gfx90a(x2[right[1]], w[right])
                else:
                    # Queue both calls behind GPU-side delays. Without this,
                    # Python's second launch happens after the first 5-10 us
                    # GEMM has already finished and the test is secretly serial.
                    with torch.cuda.stream(s1):
                        torch.cuda._sleep(2_000_000)
                        a_start.record()
                        a = ops.dense_gemm_bf16_gfx90a(x[left[1]], w[left])
                        a_end.record()
                    with torch.cuda.stream(s2):
                        torch.cuda._sleep(2_000_000)
                        b_start.record()
                        b = ops.dense_gemm_bf16_gfx90a(x2[right[1]], w[right])
                        b_end.record()
                torch.accelerator.synchronize()
                if mode == "concurrent":
                    a_end_rel = a_start.elapsed_time(a_end)
                    b_start_rel = a_start.elapsed_time(b_start)
                    b_end_rel = a_start.elapsed_time(b_end)
                    overlap = min(a_end_rel, b_end_rel) - max(0.0, b_start_rel)
                    overlap_iterations += overlap > 0
                    overlap_ms_max = max(overlap_ms_max, overlap)
                da = bits_diff(a, ref[left])
                db = bits_diff(b, ref2[right])
                unstable += da["different"] > 0 or db["different"] > 0
                if overlap > 0 or max(da["max_abs"], db["max_abs"]) > 0.1:
                    anomalies.append(
                        {
                            "iteration": iteration,
                            "overlap_ms": overlap,
                            "left": da,
                            "right": db,
                        }
                    )
                if worst_left is None or da["max_abs"] > worst_left["max_abs"]:
                    worst_left = da
                if worst_right is None or db["max_abs"] > worst_right["max_abs"]:
                    worst_right = db
            rec = {
                "left": left,
                "right": right,
                "mode": mode,
                "iterations": iterations,
                "iterations_with_any_difference": unstable,
                "overlap_iterations": overlap_iterations,
                "overlap_ms_max": overlap_ms_max,
                "anomalies": anomalies,
                "worst_left": worst_left,
                "worst_right": worst_right,
            }
            records.append(rec)
            print(json.dumps(rec), flush=True)
    os.makedirs("/results/probe", exist_ok=True)
    with open("/results/probe/gemmrace.json", "w") as f:
        json.dump(records, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
