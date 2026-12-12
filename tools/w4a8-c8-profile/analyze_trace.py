#!/usr/bin/env python3
"""Roll up a rocprofv3 kernel trace into the buckets a serving step is made of.

Input: one or more `*_kernel_trace.csv` files (rocprofv3 csv output). The
schema quotes strings and leaves numbers bare, so this goes through csv.reader
rather than a field split.

What it answers, per trace:
  * which kernel names dominate (the inventory), in ms and in % of GPU time;
  * the same grouped into MoE / linear+dense / attention / all-reduce /
    copy-cast / norm-elementwise / other;
  * dispatches per decode step, so a per-step cost falls out of a count;
  * the GPU-busy share of the wall step, which is what says whether a step is
    bandwidth-bound or dispatch-bound.

Usage:
  analyze_trace.py inventory FILE [FILE ...] [--top N]
  analyze_trace.py buckets   FILE [FILE ...] [--steps N] [--wall-ms MS]
"""

from __future__ import annotations

import argparse
import csv
import collections
import re
import sys

# Ordered: the first rule that matches wins, so a name that belongs to two
# families is claimed by the more specific one. The vendored W4A8 kernel's own
# helper kernels (moe_hist/schedule/scatter/act_quant/reduce/silu_mul_quant)
# are part of the MoE op and must not fall into the generic elementwise bucket.
RULES: list[tuple[str, str]] = [
    # Ordered: the first rule that matches wins, so a name that belongs to two
    # families is claimed by the more specific one. Every name used here was
    # read out of a real trace of this model, not guessed: `wvSplitK_hf_sml_`
    # is hipBLASLt's skinny-GEMM (the dense linears at decode), the `moe_*`
    # names are the vendored W4A8 wrapper's own helper kernels (part of the MoE
    # op, not generic elementwise), and `triton_*_unquantized_gemm_*` are
    # inductor epilogues fused around the shared-expert MLP.
    # --- collectives -------------------------------------------------------
    ("allreduce-custom", r"cross_device_reduce|custom_ar|quick_all_reduce|quickreduce"),
    ("allreduce-rccl", r"ncclDevKernel|ncclKernel|RCCL|rccl"),
    # --- the W4A8 MoE op: gemms, helper kernels, router --------------------
    ("moe-w4a8", r"moe_hist|moe_schedule|moe_scatter|moe_act_quant|moe_reduce|moe_silu"),
    ("moe-w4a8", r"moe_gemm|moe_w4a8|w4a8"),
    ("moe-w4a8", r"topkGating|topk_softmax|sigmoid_kernel_cuda"),
    # --- any other MoE backend (the BF16 arm's Triton chain) ---------------
    ("moe-other", r"fused_moe|moe_align|moe_sum|_grouped_gemma|moe_"),
    # --- attention (QSA sparse paged, GDN linear attention, softmax mask) --
    ("attention", r"_qsa_|qsa_|paged|mha_fwd|decode_mha|flash_attn|attn"),
    ("attention", r"gdn|gated_delta|causal_conv1d"),
    ("attention", r"masked_fill|topKPerRowDecode|expand_qsa"),
    # --- the multi-hyperconnection seam ------------------------------------
    ("hc-seam", r"_hc_"),
    # --- dense linear: hipBLASLt Tensile, rocBLAS, inductor gemm fusions ---
    ("linear", r"wvSplitK|Cijk_|hipblaslt|rocblas|unquantized_gemm"),
    ("linear", r"gemm|matmul|cutlass|skinny|silu_slice|mul_silu"),
    # --- copies and dtype casts (the W4A8 op's per-call overhead) ----------
    ("copy-cast", r"fillBuffer|copyBuffer|memset|memcpy|_to_copy|FillFunctor|copy"),
    # --- norms, rope, small elementwise, inductor norm/AR fusions ----------
    ("norm-ew", r"rms_norm|layer_norm|norm"),
    ("norm-ew", r"rotary|rope|silu|gelu|sigmoid|clamp|abs"),
    ("norm-ew", r"triton|elementwise|vectorized|unrolled|reduce|where|sort|index|gather"),
]

COMPILED = [(bucket, re.compile(pat)) for bucket, pat in RULES]


def bucket_of(name: str) -> str:
    for bucket, rx in COMPILED:
        if rx.search(name):
            return bucket
    return "other"


def rows(path: str):
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        for row in rd:
            try:
                start = int(row["Start_Timestamp"])
                end = int(row["End_Timestamp"])
            except (KeyError, TypeError, ValueError):
                continue
            yield row["Kernel_Name"], start, end


def inventory(path: str, top: int) -> None:
    tot: collections.Counter[str] = collections.Counter()
    cnt: collections.Counter[str] = collections.Counter()
    n = 0
    first = last = None
    for name, start, end in rows(path):
        tot[name] += end - start
        cnt[name] += 1
        n += 1
        first = start if first is None else min(first, start)
        last = end if last is None else max(last, end)
    span = (last - first) / 1e9 if first is not None else 0.0
    busy = sum(tot.values()) / 1e9
    print(f"=== {path}")
    print(f"    {n} dispatches, window {span:.3f} s, GPU busy {busy:.3f} s")
    print(f"    {'ms':>10} {'%busy':>7} {'n':>8}  kernel")
    for name, t in tot.most_common(top):
        print(f"    {t / 1e9 * 1e3:10.2f} {100 * t / sum(tot.values()):6.2f}% {cnt[name]:8d}  {name[:100]}")


def buckets(path: str, steps: int | None, wall_ms: float | None) -> None:
    per: collections.Counter[str] = collections.Counter()
    cnt: collections.Counter[str] = collections.Counter()
    name_time: collections.defaultdict[str, collections.Counter] = (
        collections.defaultdict(collections.Counter)
    )
    name_cnt: collections.defaultdict[str, collections.Counter] = (
        collections.defaultdict(collections.Counter)
    )
    n = 0
    first = last = None
    for name, start, end in rows(path):
        b = bucket_of(name)
        per[b] += end - start
        cnt[b] += 1
        name_time[b][name] += end - start
        name_cnt[b][name] += 1
        n += 1
        first = start if first is None else min(first, start)
        last = end if last is None else max(last, end)
    span_s = (last - first) / 1e9 if first is not None else 0.0
    busy_s = sum(per.values()) / 1e9
    total = sum(per.values()) or 1
    print(f"=== {path}: {n} dispatches over {span_s:.3f} s (GPU busy {busy_s:.3f} s"
          f", {100 * busy_s / step_div(span_s):.1f}% of the window)")
    print(f"    {'bucket':<18} {'ms':>10} {'%busy':>7} {'n':>8} {'n/step':>8} {'ms/step':>9}")
    for b, t in per.most_common():
        nps = f"{cnt[b] / steps:8.1f}" if steps else f"{'':>8}"
        mps = f"{t / 1e9 * 1e3 / steps:9.3f}" if steps else f"{'':>9}"
        print(f"    {b:<18} {t / 1e9 * 1e3:10.2f} {100 * t / total:6.2f}% {cnt[b]:8d} {nps} {mps}")
    if steps and wall_ms:
        print(f"    wall per step {wall_ms:.2f} ms; GPU busy per step"
              f" {busy_s * 1e3 / steps:.2f} ms ({100 * busy_s * 1e3 / steps / wall_ms:.1f}%)")
    for b, _ in per.most_common():
        print(f"    --- top {b}")
        for name, t in name_time[b].most_common(6):
            print(f"        {t / 1e9 * 1e3:10.2f} ms  n={name_cnt[b][name]:6d}  {name[:95]}")


def step_div(x: float) -> float:
    return x or 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["inventory", "buckets"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--wall-ms", type=float, default=0.0)
    a = ap.parse_args()
    for f in a.files:
        if a.mode == "inventory":
            inventory(f, a.top)
        else:
            buckets(f, a.steps or None, a.wall_ms or None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
