#!/usr/bin/env python3
"""Path N after the per-stream workspace: exactness and two-stream identity.

Two claims, both against the shipped dispatcher rather than a fp64 oracle,
because the question is "is the split-K workspace per stream, and did the
arithmetic change on the way":

  1. EXACTNESS. For every routed family and n in 1/4/8, the raw op's output
     against the dispatcher's fall-through on the same inputs: how many
     elements differ, how far in bits, how far in magnitude. Path N was
     vendored as a summation-order change, so the answer must stay at the
     1-ULP scale; a workspace bug shows up as O(1) error here.
     At n=8 the dispatcher must also hand back exactly what the raw op
     returned, i.e. the routing still lands on path N.

  2. TWO STREAMS. The two streams' queues are filled alternately with the same
     call, so the GPU holds work from both at once — the production shape, and
     unlike one pair of launches it does not hinge on a scheduler coincidence.
     Every output must be bit-identical to its serialized reference. Per-call
     events measure the overlap instead of assuming it, and the serialized
     run's wall time is the independent check that the kernels did run
     together. A pair that never overlapped is reported as a test that could
     not have discriminated, not as a pass.

Run: python3 wsnumeric.py [--out /results/probe] [--iterations 24]
"""

from __future__ import annotations

import argparse
import json
import os

import torch


def bits_diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Bit-level difference, with the ULP count restricted to same-sign pairs:
    an int16 difference across the sign boundary is not a ULP distance."""
    ai = a.view(torch.int16).to(torch.int64)
    bi = b.view(torch.int16).to(torch.int64)
    d = (ai - bi).abs()
    same_sign = (ai >= 0) == (bi >= 0)
    return {
        "different": int((d != 0).sum().item()),
        "elements": a.numel(),
        "max_ulp_same_sign": int(d[same_sign].max().item()) if same_sign.any() else 0,
        "max_abs": float((a.float() - b.float()).abs().max().item()),
        "differing_over_0p01": int(
            ((a.float() - b.float()).abs() > 0.01).sum().item()
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/results/probe")
    ap.add_argument("--iterations", type=int, default=24)
    a = ap.parse_args()

    from vllm import _custom_ops as ops
    from vllm import envs
    from vllm.model_executor.layers.utils import (
        _PATH_N_SHAPES,
        rocm_unquantized_gemm_impl,
    )

    shapes = sorted(_PATH_N_SHAPES)
    torch.manual_seed(20261212)
    report: dict = {"exactness": [], "two_stream": []}
    failures: list[str] = []

    def fall_through(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        old = envs.VLLM_ROCM_DENSE_GEMM_PATH_N
        envs.VLLM_ROCM_DENSE_GEMM_PATH_N = False
        try:
            return rocm_unquantized_gemm_impl(x, w, None)
        finally:
            envs.VLLM_ROCM_DENSE_GEMM_PATH_N = old

    # ---- 1. exactness -----------------------------------------------------
    print("== exactness: raw op vs the dispatcher's fall-through ==")
    print(f"{'shape':>16} {'n':>2} {'differs':>9} {'/elem':>7} {'ulp':>4} "
          f"{'max_abs':>10} {'>1e-2':>7} {'routed==op':>10}")
    weights = {
        shape: (torch.randn(*shape, dtype=torch.bfloat16, device="cuda") * 0.02
                ).contiguous()
        for shape in shapes
    }
    for shape in shapes:
        m, k = shape
        w = weights[shape]
        for n in (1, 4, 8):
            x = torch.randn(n, k, dtype=torch.bfloat16, device="cuda").contiguous()
            ref = fall_through(x, w)
            got = ops.dense_gemm_bf16_gfx90a(x, w)
            d = bits_diff(got, ref)
            routed_same = None
            if n == 8:
                old = envs.VLLM_ROCM_DENSE_GEMM_PATH_N
                envs.VLLM_ROCM_DENSE_GEMM_PATH_N = True
                try:
                    routed = rocm_unquantized_gemm_impl(x, w, None)
                finally:
                    envs.VLLM_ROCM_DENSE_GEMM_PATH_N = old
                routed_same = bool(torch.equal(routed, got))
                if not routed_same:
                    failures.append(f"routing at {shape} n={n} did not reach the op")
            print(f"{str(shape):>16} {n:>2} {d['different']:>9} {d['elements']:>7} "
                  f"{d['max_ulp_same_sign']:>4} {d['max_abs']:>10.6f} "
                  f"{d['differing_over_0p01']:>7} {str(routed_same):>10}")
            report["exactness"].append(
                {"shape": list(shape), "n": n, "routed_returns_op": routed_same, **d}
            )
            if d["max_abs"] > 0.05 or d["differing_over_0p01"]:
                failures.append(
                    f"exactness at {shape} n={n}: max_abs {d['max_abs']:.4f}, "
                    f"{d['different']} differ"
                )

    # ---- 2. two streams ---------------------------------------------------
    # A GPU-side sleep on stream 1, then a barrier event that stream 2 waits on,
    # releases both queues at the same instant: the two calls of a pair are then
    # in flight together by construction, not by a scheduler coincidence. (The
    # sleep is only there to give the host time to fill both queues; it is
    # outside every timing bracket.) Per-pair events measure the overlap, so a
    # pair that did not overlap is reported as a test that could not have
    # discriminated rather than as a pass.
    print("== two streams: released together vs serialized ==")
    print(f"{'left':>16} {'right':>16} {'overlap':>9} {'max_us':>8} "
          f"{'left_diff':>9} {'right_diff':>10} {'worst_abs':>10} {'gpu_ratio':>9}")
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    s3 = torch.cuda.Stream()
    x_l = {k: torch.randn(8, k, dtype=torch.bfloat16, device="cuda").contiguous()
           for _, k in shapes}
    x_r = {k: torch.randn(8, k, dtype=torch.bfloat16, device="cuda").contiguous()
           for _, k in shapes}
    depth = a.iterations
    for i, left in enumerate(shapes):
        right = shapes[(i + 1) % len(shapes)]

        # serialized reference: 2*depth calls on one stream, timed on the GPU
        ser_a: list[torch.Tensor] = []
        ser_b: list[torch.Tensor] = []
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(s1):
            t0.record()
            for _ in range(depth):
                ser_a.append(
                    ops.dense_gemm_bf16_gfx90a(x_l[left[1]], weights[left]))
                ser_b.append(
                    ops.dense_gemm_bf16_gfx90a(x_r[right[1]], weights[right]))
            t1.record()
        torch.accelerator.synchronize()
        serial_ms = t0.elapsed_time(t1)
        l_ser, r_ser = ser_a[0], ser_b[0]

        a_start = [torch.cuda.Event(enable_timing=True) for _ in range(depth)]
        a_end = [torch.cuda.Event(enable_timing=True) for _ in range(depth)]
        b_start = [torch.cuda.Event(enable_timing=True) for _ in range(depth)]
        b_end = [torch.cuda.Event(enable_timing=True) for _ in range(depth)]
        gate = torch.cuda.Event()
        a_done = torch.cuda.Event()
        b_done = torch.cuda.Event()
        g0 = torch.cuda.Event(enable_timing=True)
        g1 = torch.cuda.Event(enable_timing=True)
        outs_a: list[torch.Tensor] = []
        outs_b: list[torch.Tensor] = []
        with torch.cuda.stream(s1):
            torch.cuda._sleep(10_000_000)
            gate.record()
            g0.record()
            for k in range(depth):
                a_start[k].record()
                outs_a.append(
                    ops.dense_gemm_bf16_gfx90a(x_l[left[1]], weights[left]))
                a_end[k].record()
            a_done.record()
        with torch.cuda.stream(s2):
            gate.wait(s2)
            for k in range(depth):
                b_start[k].record()
                outs_b.append(
                    ops.dense_gemm_bf16_gfx90a(x_r[right[1]], weights[right]))
                b_end[k].record()
            b_done.record()
        with torch.cuda.stream(s3):
            b_done.wait(s3)
            a_done.wait(s3)
            g1.record()
        torch.accelerator.synchronize()
        concurrent_ms = g0.elapsed_time(g1)

        overlaps = 0
        worst_us = 0.0
        for k in range(depth):
            len_a = a_start[k].elapsed_time(a_end[k])
            len_b = b_start[k].elapsed_time(b_end[k])
            off_b = a_start[k].elapsed_time(b_start[k])
            both = min(len_a, off_b + len_b) - max(0.0, off_b)
            if both > 0:
                overlaps += 1
                worst_us = max(worst_us, both * 1e3)

        d_a = [bits_diff(o, l_ser) for o in outs_a]
        d_b = [bits_diff(o, r_ser) for o in outs_b]
        left_diff = max(d["different"] for d in d_a)
        right_diff = max(d["different"] for d in d_b)
        worst = max(max(d["max_abs"] for d in d_a), max(d["max_abs"] for d in d_b))
        rec = {
            "left": list(left),
            "right": list(right),
            "pairs": depth,
            "pairs_overlapped": overlaps,
            "overlap_us_max": worst_us,
            "left_differs_vs_serialized": left_diff,
            "right_differs_vs_serialized": right_diff,
            "worst_abs_vs_serialized": worst,
            "serialized_ms": serial_ms,
            "concurrent_ms": concurrent_ms,
            "gpu_time_ratio": concurrent_ms / serial_ms if serial_ms else None,
        }
        report["two_stream"].append(rec)
        print(f"{str(left):>16} {str(right):>16} {overlaps:>4}/{depth:<4} "
              f"{worst_us:>8.1f} {left_diff:>9} {right_diff:>10} "
              f"{worst:>10.6f} {concurrent_ms / serial_ms:>9.2f}")
        if overlaps == 0:
            failures.append(
                f"two-stream {left} vs {right}: 0/{depth} pairs overlapped, so the "
                f"test could not have discriminated"
            )
        if left_diff or right_diff:
            failures.append(
                f"two-stream {left} vs {right}: {left_diff}/{right_diff} elements "
                f"differ from serialized, worst {worst:.4f}"
            )

    os.makedirs(a.out, exist_ok=True)
    report["failures"] = failures
    with open(os.path.join(a.out, "wsnumeric.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"FAILURES: {len(failures)}")
    for msg in failures:
        print("  -", msg)
    print("WROTE", os.path.join(a.out, "wsnumeric.json"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
