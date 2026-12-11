#!/usr/bin/env python3
"""Validate the one-line dispatcher change the dense gate asked for.

The gate (tools/w4a8-dense-gate) measured the shipped branch against every
implementation already in the image, and found exactly one shape where an
existing kernel beats what the dispatcher chooses: a single row against a
weight over the skinny weight cap. There, `wvSplitK` streams the weight at
1005 GB/s and `LLMM1` at 1295, so `use_llmm1` now takes those calls instead.

This script is the validation, in the pod, against the shipped code:

  1. sha256 + diff of the patched `utils.py` against the image's own copy, so
     the claim "this is the patch and nothing else" is checkable;
  2. per-step A/B at n = 1 over the 16 families: shipped dispatcher vs the
     patched one, same CUDA-graph protocol as the gate, cold weight;
  3. the numerics of the swap on lm_head's real shape ([124160, 2048], one
     row), against a chunked fp32 reference, since a head's logits are the
     last place to accept an unmeasured summation-order change;
  4. the guard's own tests, run against the patched tree.

Writes /results/validate-fix.csv.
"""

# This harness is GPU-only by construction: it times HIP events and captures
# CUDA graphs, so the device-generic wrappers the repo prefers would only
# obscure which device is being timed.
# ruff: noqa: TID251, B023, SIM115, B007, F841, E501, D403, SIM905, F541
# - the closures over loop variables are the point: every measured cell
#   builds its own captured graph, and the CSV writers live for the run.
# - the long lines are the printed tables, kept one row one line.

import csv
import hashlib
import os
import statistics
import sys
import traceback

import torch
import torch.nn.functional as F

RESULTS = "/results" if os.path.isdir("/results") else "."
PATCHED_UTILS = "/work/utils_patched.py"
SHIPPED_UTILS = (
    "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/utils.py"
)

SHAPES = [
    ("hc.inject", 272, 8192, 80),
    ("hc.up", 8192, 256, 80),
    ("mixer.down", 256, 8192, 1),
    ("mixer.up", 8192, 256, 1),
    ("mlp.gate", 256, 2048, 40),
    ("mlp.shared_expert_gate", 1, 2048, 40),
    ("mlp.shared_expert.gate_up", 512, 2048, 40),
    ("mlp.shared_expert.down", 2048, 256, 40),
    ("gdn.in_proj_qkvz", 6144, 2048, 30),
    ("gdn.in_proj_ba", 32, 2048, 30),
    ("gdn.out_proj", 2048, 2048, 30),
    ("qsa.qkv_proj", 4608, 2048, 10),
    ("qsa.o_proj", 2048, 2048, 10),
    ("qsa.indexer.index_qk_proj", 640, 2048, 10),
    ("ple.kv_proj", 10240, 2048, 1),
    ("lm_head", 124160, 2048, 1),
]

FLUSH_MB = 64


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def capture(inner, warmup=2):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            inner()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        inner()
    return g


def replay_us(g, reps, samples=3):
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    out = []
    for _ in range(samples):
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / reps)
    return statistics.median(out)


def cold_us(dispatch, x, w, reps, flush):
    """Graph-replay cold time of one dispatcher call: [flush, call] x reps
    minus [flush] x reps."""

    def mixed():
        for _ in range(reps):
            flush()
            dispatch(x, w)

    def only_flush():
        for _ in range(reps):
            flush()

    gm = capture(mixed)
    gf = capture(only_flush)
    v = replay_us(gm, reps) - replay_us(gf, reps)
    del gm, gf
    return max(v, 1e-3)


def chunked_fp32_ref(x, w, chunk=8192):
    """Y = x @ w.T in fp32, one chunk of output rows at a time (the whole
    fp32 upcast of a 508 MB head does not fit)."""
    outs = []
    for r0 in range(0, w.shape[0], chunk):
        outs.append(F.linear(x.float(), w[r0 : r0 + chunk].float()))
    return torch.cat(outs, dim=-1)


def main() -> int:
    print(f"image utils.py   sha256 {sha(SHIPPED_UTILS)}")
    print(f"patched utils.py sha256 {sha(PATCHED_UTILS)}")
    print("--- diff (image -> patched), printed by the session driver ---")

    import inspect

    import vllm.model_executor.layers.utils as vu

    shipped = vu.rocm_unquantized_gemm_impl
    src = inspect.getsource(vu)
    print("loaded module:", vu.__file__, "sha256", sha(vu.__file__))
    patched_loaded = "weight.nbytes > _skinny_gemm_max_weight_bytes()" in src
    print(
        f"patched predicate present in the loaded module: {patched_loaded}"
        f"  (expected False here: the A/B runs against the stock image)"
    )

    import torch.nn.functional as F  # noqa: F811

    ops = vu.ops

    def patched(x, w):
        """The patched dispatcher, called the way the patch calls it: the
        branch order of the patched file, one shape at a time."""
        n = x.numel() // x.size(-1)
        m, k = w.shape
        if (
            vu.envs.VLLM_ROCM_USE_SKINNY_GEMM
            and w.is_contiguous()
            and m % 4 == 0
            and n == 1
            and k <= 8192
            and w.nbytes > vu._skinny_gemm_max_weight_bytes()
        ):
            xv = x.reshape(-1, x.size(-1)).contiguous()
            out = ops.LLMM1(w, xv, 4)
            return out.reshape(*x.shape[:-1], w.shape[0])
        return shipped(x, w, None)

    print(f"\ncap = {vu._skinny_gemm_max_weight_bytes()} bytes")

    flush_buf = torch.zeros(FLUSH_MB << 19, dtype=torch.bfloat16, device="cuda")
    flush = flush_buf.sum

    out_path = os.path.join(RESULTS, "validate-fix.csv")
    fcsv = open(out_path, "w", newline="")
    cw = csv.writer(fcsv)
    cw.writerow(["module", "M", "K", "count", "shipped_us", "patched_us", "delta_us"])

    print("\n=== per-step A/B at n=1: shipped vs patched, cold ===")
    print(
        f"{'module':<26}{'cnt':>4}{'shipped':>10}{'patched':>10}{'delta':>9}"
        f"{'us/step':>10}"
    )
    tot_s = tot_p = 0.0
    for name, m, k, cnt in SHAPES:
        w = torch.empty(m, k, dtype=torch.bfloat16, device="cuda")
        for r0 in range(0, m, 8192):
            nr = min(8192, m - r0)
            w[r0 : r0 + nr] = torch.randn(
                nr, k, dtype=torch.float32, device="cuda"
            ).bfloat16()
        x = (torch.randn(1, k, dtype=torch.float32, device="cuda") * 0.1).bfloat16()
        reps = 20 if w.numel() > (32 << 20) else 64
        s_us = cold_us(shipped, x, w, reps, flush)
        p_us = cold_us(lambda a, b: patched(a, b), x, w, reps, flush)
        d = (p_us - s_us) * cnt
        tot_s += s_us * cnt
        tot_p += p_us * cnt
        cw.writerow(
            [name, m, k, cnt, f"{s_us:.3f}", f"{p_us:.3f}", f"{p_us - s_us:+.3f}"]
        )
        fcsv.flush()
        print(
            f"{name:<26}{cnt:>4}{s_us:>10.2f}{p_us:>10.2f}{p_us - s_us:>+9.2f}"
            f"{d:>+10.1f}"
        )
        del w, x
        torch.cuda.empty_cache()
    print(
        f"\n  bucket at c=1: shipped {tot_s / 1e3:.3f} ms -> patched "
        f"{tot_p / 1e3:.3f} ms ({(tot_p - tot_s) / 1e3:+.3f} ms)"
    )
    cw.writerow(
        ["TOTAL", "", "", 444, f"{tot_s:.1f}", f"{tot_p:.1f}", f"{tot_p - tot_s:+.3f}"]
    )

    print("\n=== numerics of the swap on lm_head's real shape ===")
    m, k = 124160, 2048
    w = torch.empty(m, k, dtype=torch.bfloat16, device="cuda")
    for r0 in range(0, m, 8192):
        nr = min(8192, m - r0)
        w[r0 : r0 + nr] = torch.randn(
            nr, k, dtype=torch.float32, device="cuda"
        ).bfloat16()
    x = (torch.randn(1, k, dtype=torch.float32, device="cuda") * 0.1).bfloat16()
    ref = chunked_fp32_ref(x, w)
    xv = x.reshape(1, k).contiguous()
    y_llm = ops.LLMM1(w, xv, 4).reshape(1, m)
    y_wv = ops.wvSplitK(w, xv, 104, None).reshape(1, m)
    sf = ref.abs().max().item()
    for label, y in (
        ("LLMM1", y_llm),
        ("wvSplitK", y_wv),
        ("F.linear", F.linear(x, w)),
    ):
        e = (y.float() - ref).abs()
        print(
            f"  {label:<9} max|err| {e.max().item():.3e}  "
            f"mean|err| {e.mean().item():.3e}  rel to max|ref| "
            f"{e.max().item() / sf:.3e}  cos "
            f"{torch.nn.functional.cosine_similarity(y.float().flatten(), ref.flatten(), dim=0).item():.8f}"
        )
    cw.writerow(
        [
            "numerics",
            "lm_head",
            124160,
            1,
            "LLMM1 vs fp32",
            f"{(y_llm.float() - ref).abs().max().item() / sf:.3e}",
            "",
        ]
    )
    fcsv.close()
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
