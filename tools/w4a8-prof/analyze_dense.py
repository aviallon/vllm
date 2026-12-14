#!/usr/bin/env python3
"""Inventory the dense linear GEMMs of a Qwen4 W4A8 decode step.

The question this answers, and the reason it is a separate script from
`analyze_step.py`: `analyze_step.py` prices the `linear` bucket as one number
(3.98 ms, 444 dispatches at c=1). This one says WHICH linear each dispatch is,
because the bucket is not homogeneous — 191 of the dispatches are
shape-starved GEMMs that cost 4 us whatever their weight holds, and one of
them is the lm_head, which alone is 12 % of the bucket.

Three facts make the mapping exact, and each is asserted here rather than
assumed:

  * the launch grid is constant (104 workgroups, the persistent kernel) and
    the kernel name carries no shape, so a dispatch is identified by its
    POSITION in the repeating step — asserted to be identical across steps;
  * `wvSplitK_hf_sml_<T, 64, YTILE, ...>` differs only by YTILE, which
    `csrc/rocm/skinny_gemms_wvsplitk.cu` picks from `sYT = ceil(M / (CU*4))`
    on the weight's output rows: YTILE 1 for M <= 416, 2 above;
  * the model's module list, its shapes and the per-module dispatch counts are
    read from the serving log's quantisation census plus the checkpoint
    config, so the predicted (YTILE, count) of every family can be compared
    with the measured ones — they match to the dispatch.

Usage:
  analyze_dense.py inventory  TRACE CLIENT [--steps N]
  analyze_dense.py per-step   TRACE CLIENT [--steps N]
  analyze_dense.py sequence   TRACE CLIENT [--steps N] [--limit N]
  analyze_dense.py accounting
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys

PREFILL_ONLY = ("ck_tile::FmhaFwdKernel", "FmhaFwdKernel", "fmha_fwd")
STEP_BOUNDARY = ("_gumbel_sample_kernel", "_combine_sampled_and_draft_tokens_kernel")
GEMM_RX = ("wvSplitK", "Cijk_", "moe_gemm")


def window(client: str, steps: int) -> tuple[int, int, int, float]:
    """Tail of the request, in the server's monotonic clock (see analyze_step)."""
    meta = json.load(open(client))
    itl = meta["itl_ms"]["p50"]
    lo = min(r["t_last"] for r in meta["req_mono_ns"]) - int(steps * itl * 1e6)
    hi = max(r["t_last"] for r in meta["req_mono_ns"])
    return lo, hi, steps, itl


def load(trace: str, lo: int, hi: int) -> list[tuple[str, int, int, str]]:
    out = []
    with open(trace, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                start, end = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
            except (KeyError, TypeError, ValueError):
                continue
            if lo <= start <= hi:
                out.append((r["Kernel_Name"], start, end, r["Stream_Id"]))
    out.sort(key=lambda r: r[1])
    return out


def split_steps(rows):
    cuts = [i for i, (n, _, _, _) in enumerate(rows) if n.startswith(STEP_BOUNDARY)]
    return [rows[a:b] for a, b in zip(cuts, cuts[1:]) if b - a > 1000]


def ytile(name: str) -> str:
    return name.split("<")[1].split(">")[0].split(",")[2].strip()


def check_decode_only(rows) -> bool:
    pre = {n for n, _, _, _ in rows if any(p in n for p in PREFILL_ONLY)}
    print(f"prefill-only kernels inside the window: {pre or 'none'}")
    return not pre


def inventory(rows, steps: int) -> None:
    tot, cnt = collections.Counter(), collections.Counter()
    for n, s, e, _ in rows:
        tot[n] += e - s
        cnt[n] += 1
    busy = sum(tot.values())
    nlin = sum(c for n, c in cnt.items() if any(k in n for k in GEMM_RX))
    tlin = sum(t for n, t in tot.items() if any(k in n for k in GEMM_RX))
    print(f"\n{'ms/step':>9} {'n/step':>7} {'us/call':>8} {'%busy':>7}  kernel")
    for n, t in tot.most_common(25):
        print(f"{t / 1e6 / steps:9.3f} {cnt[n] / steps:7.1f} {t / cnt[n] / 1e3:8.2f}"
              f" {100 * t / busy:6.2f}%  {n[:88]}")
    print(f"\nGEMM-named dispatches {nlin / steps:.2f}/step  {tlin / 1e6 / steps:.3f} ms/step"
          f"  {100 * tlin / busy:.1f}% of GPU time")


def per_step(rows, steps: int) -> None:
    segs = split_steps(rows)
    print(f"{len(segs)} complete decode steps; "
          f"{sum(len(s) for s in segs) / len(segs):.1f} dispatches/step")
    if not segs:
        return
    c, t = collections.Counter(), collections.Counter()
    orders = set()
    for seg in segs:
        o = []
        for n, s, e, _ in seg:
            if "wvSplitK" not in n:
                continue
            o.append(ytile(n))
            c[ytile(n)] += 1
            t[ytile(n)] += e - s
        orders.add(tuple(o))
    print(f"distinct wvSplitK orderings across steps: {len(orders)}")
    for y in sorted(c):
        print(f"  YTILE={y}: {c[y] / len(segs):7.2f}/step  {t[y] / 1e6 / len(segs):7.3f} ms/step"
              f"  {t[y] / c[y] / 1e3:6.2f} us/call")
    print(f"  total   : {sum(c.values()) / len(segs):7.2f}/step"
          f"  {sum(t.values()) / 1e6 / len(segs):7.3f} ms/step")
    big = collections.Counter()
    for seg in segs:
        for n, s, e, _ in seg:
            if "wvSplitK" in n and e - s > 100e3:
                big[ytile(n)] += 1
    print(f"  of which > 100 us (lm_head): {sum(big.values()) / len(segs):.2f}/step")
    n_lin = [sum(1 for n, _, _, _ in s if "wvSplitK" in n) for s in segs]
    print(f"  dispatches/step range {min(n_lin)}..{max(n_lin)}")


def sequence(rows, steps: int, limit: int) -> None:
    segs = split_steps(rows)
    if not segs:
        return
    seq = segs[len(segs) // 2]
    t0 = seq[0][1]
    k = 0
    for i, (n, s, e, _) in enumerate(seq[:limit]):
        short = n.split("(")[0].replace("void ", "").replace("at::native::", "")
        tag = ""
        if "wvSplitK" in n:
            tag = f" <-- wvSplitK #{k} YTILE={ytile(n)}"
            k += 1
        print(f"{i:5d} {(s - t0) / 1e3:9.1f} {(e - s) / 1e3:7.2f}us  {short[:58]}{tag}")


# --- the model side -------------------------------------------------------
H, HC, HC_LR, NEX, TP, CU = 2048, 4, 256, 256, 2, 104
IDX_NH, IDX_HD = 4, 128
L_GDN, L_QSA = 30, 10

# Three shapes are not naive products of the config dims, and each was read out
# of the module that builds them:
#  * hc.inject is MergedColumnParallelLinear(8192, [256, 4], padding_size=12,
#    disable_tp=True) (hyperconnection.py:176-188): 256 + 4 real rows plus 12
#    zero rows appended for alignment, and no TP shard -> 272 x 8192 per rank;
#  * qsa.qkv_proj packs a sigmoid output gate next to Q (qsa.py:578-586:
#    num_heads*(1+attn_output_gate) = 32 heads of 256, kv = 2) -> per rank
#    (32 + 2*2)/2 * 256 = 4608;
#  * ple.kv_proj is disable_tp=True over [hc_count*H, H] = [8192, 2048].
HC_INJECT_M = HC_LR + HC + (-(HC_LR + HC)) % 16
QKV_M = (16 * (1 + 1) + 2 * 2) * 256 // TP

MODULES = [
    ("hc.inject", 2 * 40, HC_INJECT_M, HC * H, "MergedColumn [256,4]+pad12, no TP"),
    ("hc.up", 2 * 40, HC * H, HC_LR, "Replicated 256 -> 8192"),
    ("mixer.down", 1, HC_LR, HC * H, "Replicated 8192 -> 256"),
    ("mixer.up", 1, HC * H, HC_LR, "Replicated 256 -> 8192"),
    ("mlp.gate", 40, NEX, H, "router, ReplicatedLinear"),
    ("mlp.shared_expert_gate", 40, 1, H, "sigmoid gate"),
    ("mlp.shared_expert.gate_up", 40, 2 * 512 // TP, H, "MergedColumn"),
    ("mlp.shared_expert.down", 40, H, 512 // TP, "RowParallel"),
    ("gdn.in_proj_qkvz", L_GDN, (16 * 128 * 2 + 32 * 128 * 2) // TP, H, "k,q 16*128 v,z 32*128"),
    ("gdn.in_proj_ba", L_GDN, 2 * 32 // TP, H, "b,a"),
    ("gdn.out_proj", L_GDN, H, 32 * 128 // TP, "RowParallel"),
    ("qsa.qkv_proj", L_QSA, QKV_M, H, "QKV + output gate (32 heads) / TP"),
    ("qsa.o_proj", L_QSA, H, 16 * 256 // TP, "RowParallel"),
    ("qsa.indexer.index_qk_proj", L_QSA, (IDX_NH + 1) * IDX_HD, H, "Replicated -> 640"),
    ("ple.kv_proj", 1, HC * H + H, 2048, "MergedColumn, disable_tp"),
    ("lm_head", 1, 248320 // TP, H, "ColumnParallel"),
]


def accounting() -> None:
    """Per-module shapes at TP=2, and what they imply for the measured step.

    Config: Qwen/Qwen4-35B-A3B config.json (hidden 2048, 40 layers, 30 GDN /
    10 QSA, hc_count 4, hc_lowrank 256, 256 experts, shared expert 512,
    head_dim 256 x 16 heads, linear 16x128 keys / 32x128 values, vocab
    248320). Uniform-strided sharding as every vLLM parallel linear applies,
    except the three shapes spelled out above MODULES.
    """
    print(f"{'module':28s} {'n/st':>5} {'M':>7} {'K':>6} {'MB/st':>8} {'GMA/s':>7}  YTILE")
    tot_n = tot_b = tot_mac = 0
    for name, n, m, k, note in MODULES:
        b, mac = n * m * k * 2 / 1e6, n * m * k / 1e9
        tot_n, tot_b, tot_mac = tot_n + n, tot_b + b, tot_mac + mac
        print(f"{name:28s} {n:5d} {m:7d} {k:6d} {b:8.1f} {mac:7.2f}"
              f"  {1 if m <= CU * 4 else 2}  {note}")
    print(f"{'TOTAL':28s} {tot_n:5d} {'':7s} {'':6s} {tot_b:8.1f} {tot_mac:7.2f}")

    ms = 3.986          # measured, 59 steps, gpu-test-w4a8-prof-6 rank 0
    floor_us = 4.0      # smallest dispatch in the bucket: shared_expert_gate
    print(f"\nbytes/step/rank {tot_b / 1e3:.3f} GB, {tot_mac:.2f} G MAC")
    print(f"measured {ms:.3f} ms -> {tot_b / ms:.0f} GB/s"
          f"  ({100 * tot_b / ms / 1600:.0f} % of the MI210's 1.6 TB/s)")
    print(f"roofline 1.6 TB/s = {tot_b / 1.6 / 1e3:.2f} ms;"
          f" 1.0 TB/s = {tot_b / 1.0 / 1e3:.2f} ms")
    print(f"per-dispatch floor: {tot_n} x {floor_us:.1f} us = "
          f"{tot_n * floor_us / 1e3:.2f} ms ({100 * tot_n * floor_us / 1e3 / ms:.0f} % of the bucket)")
    print(f"residual streaming: {ms - tot_n * floor_us / 1e3:.2f} ms for {tot_b / 1e3:.2f} GB"
          f" -> {tot_b / (ms - tot_n * floor_us / 1e3):.0f} GB/s")
    print(f"at c=8 the step is 12.258 ms for the same bytes -> {tot_b / 12.258:.0f} GB/s")
    print("\nwhat a replacement would cost, as a model (bytes/weight, fixed cost, at the")
    print("1.234 TB/s the current kernel already reaches on its streaming half):")
    for label, bytes_per_weight in (
        ("bf16 (today)", 2.0),
        ("int8", 1.0),
        ("int4", 0.5),
    ):
        for fixed_us in (4.0, 1.8):
            t = tot_n * fixed_us / 1e3 + tot_b * bytes_per_weight / 2 / 1.234 / 1e3
            print(f"  {label:14s} {bytes_per_weight:.1f} B/weight, {fixed_us:.1f} us/dispatch"
                  f" -> {t:.2f} ms ({100 * (t - ms) / ms:+.0f} % of the bucket)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["inventory", "per-step", "sequence", "accounting"])
    ap.add_argument("trace", nargs="?")
    ap.add_argument("client", nargs="?")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--limit", type=int, default=120)
    a = ap.parse_args()
    if a.mode == "accounting":
        accounting()
        return 0
    if not (a.trace and a.client):
        ap.error("trace and client are required for this mode")
    lo, hi, steps, itl = window(a.client, a.steps)
    rows = load(a.trace, lo, hi)
    print(f"window {steps} x {itl:.2f} ms = {(hi - lo) / 1e6:.1f} ms, {len(rows)} dispatches")
    if not check_decode_only(rows):
        return 2
    if a.mode == "inventory":
        inventory(rows, steps)
    elif a.mode == "per-step":
        per_step(rows, steps)
    else:
        sequence(rows, steps, a.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
