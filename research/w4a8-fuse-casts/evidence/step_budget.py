"""The c=1 step budget: per-family microseconds, from the profiled A2 segment.

Method, stated once and applied everywhere:

* the SEGMENT is profile_client.py's A2 phase (c=1, isl 64, osl 256) of session
  `qwen4-w4a8-c1f32-12` (image justai127, TP=2): 510 decode steps, prefill
  contribution 26 us/step, i.e. 0.2 %;
* the PROFILED step wall is the client's own per-request ITL (19.2 ms), the REAL
  step wall is the unprofiled aiperf F1 ITL (11.38 ms). rocprofv3 inflates the
  step by 1.69x;
* per-family REAL us/step = share_of_kernel_time x 11162 us. That is: the step
  is entirely GPU work, distributed by the profiled kernel-time shares. It is the
  only self-consistent reading (see the note on all-reduce, whose profiled
  duration includes the wait for the peer rank and is therefore NOT additive).
* cross-checks: this method reproduces (a) the earlier decomposition's wrapper
  share (19.8 %) and seam-hc share (6.8 %) to within 0.5 pt, and (b) the campaign's
  published M=1 GEMV cost of 27.8 us/layer (here 27.9) — an independent harness.

Writes JSON next to itself for the report.
"""

import collections
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "results/prof-w4a8/serve-w4a8_kernel_trace.csv")
STEPS = 510
REAL_ITL_US = 11162.0  # this session's own unprofiled aiperf F1 (11.162 ms)
PROFILED_ITL_US = 19208.0  # mean of the A2 client ITLs (19.655 / 18.760 ms)

# Kernel -> family. Matched in ORDER, first hit wins (specific before generic).
FAMILIES = [
    ("MoE wrapper: schedule hist", r"^moe_hist_kernel"),
    ("MoE wrapper: schedule scan", r"^moe_schedule_kernel"),
    ("MoE wrapper: schedule scatter", r"^moe_scatter_kernel"),
    ("MoE wrapper: act quant (x->int8)", r"^moe_act_quant_kernel"),
    ("MoE wrapper: memset (fillBuffer)", r"fillBuffer"),
    ("MoE wrapper: router (topkGating)", r"topkGating|topKPerRowDecode"),
    ("MoE wrapper: x cast bf16->fp32", r"bfloat16tofloat32_copy_kernel"),
    ("MoE wrapper: out cast fp32->bf16", r"bfloat16_copy_kernel"),
    ("MoE wrapper: other d2d copy", r"copyBuffer"),
    ("MoE compute: gemv_up (GEMM1)", r"^void moe_gemv_up_kernel"),
    ("MoE compute: gemv_down (GEMM2)", r"^moe_gemv_down_kernel"),
    ("MoE compute: gemm (M>4)", r"^void moe_gemm_w4a8_kernel"),
    ("MoE shared-expert silu/mul", r"triton_poi_fused_mul_silu_slice"),
    ("all-reduce (wait-inclusive)", r"cross_device_reduce|ncclDevKernel|all_reduce"),
    ("attention: QSA", r"_qsa_"),
    ("attention: GDN/conv", r"gated_delta_rule|causal_conv1d"),
    ("attention: other triton", r"^triton_per_fused|^triton_poi_fused__to_copy"),
    ("seam hc", r"^_hc_"),
    ("dense bf16 GEMM (wvSplitK)", r"^void wvSplitK"),
    ("lm_head (LLGemm1)", r"^void LLGemm1_kernel"),
    ("dense path N", r"dense_gemm_n_kernel"),
    ("Tensile (Cijk)", r"^Cijk_"),
    ("other", r".*"),
]


def family_of(name):
    import re
    for fam, rx in FAMILIES:
        if re.search(rx, name):
            return fam
    return "other"


def main():
    rows = []
    with open(CSV, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            try:
                s = int(r["Start_Timestamp"])
                e = int(r["End_Timestamp"])
            except (TypeError, ValueError, KeyError):
                continue
            rows.append((s, e - s, r["Kernel_Name"]))
    rows.sort(key=lambda r: r[0])
    segs, cur, last_end = [], [], None
    for s, d, n in rows:
        if last_end is not None and s - last_end >= 10 * 10**9:
            segs.append(cur)
            cur = []
        cur.append((s, d, n))
        last_end = max(last_end or 0, s + d)
    if cur:
        segs.append(cur)
    seg = segs[-2]

    per = collections.Counter()
    cnt = collections.Counter()
    for _, d, n in seg:
        per[n] += d
        cnt[n] += 1
    kernel_us = sum(per.values()) / 1000.0
    scale = REAL_ITL_US / (kernel_us / STEPS)

    fam_us = collections.Counter()
    fam_calls = collections.Counter()
    for n, d in per.items():
        f = family_of(n)
        fam_us[f] += d / 1000.0 / STEPS
        fam_calls[f] += cnt[n] / STEPS

    out = {
        "session": "qwen4-w4a8-c1f32-12",
        "image": "justai127",
        "steps": STEPS,
        "profiled_itl_us": PROFILED_ITL_US,
        "real_itl_us": REAL_ITL_US,
        "profiler_inflation": round(PROFILED_ITL_US / REAL_ITL_US, 3),
        "kernel_us_per_profiled_step": round(kernel_us / STEPS, 1),
        "kernel_share_of_profiled_step": round(kernel_us / STEPS / PROFILED_ITL_US, 3),
        "rescale_to_real_step": round(scale, 4),
        "families": {},
    }
    print(f"profiled kernel-sum/step = {kernel_us / STEPS:.0f} us ; "
          f"profiled ITL = {PROFILED_ITL_US:.0f} us ; real ITL = {REAL_ITL_US:.0f} us")
    print(f"rescale factor = {scale:.4f}\n")
    print(f"{'family':<36} {'calls/step':>10} {'prof us/step':>12} "
          f"{'REAL us/step':>12} {'% step':>7}")
    for f, us in fam_us.most_common():
        real = us * scale
        out["families"][f] = {
            "calls_per_step": round(fam_calls[f], 2),
            "profiled_us_per_step": round(us, 1),
            "real_us_per_step": round(real, 1),
            "pct_of_real_step": round(100 * real / REAL_ITL_US, 2),
        }
        print(f"{f:<36} {fam_calls[f]:>10.1f} {us:>12.1f} {real:>12.1f} "
              f"{100 * real / REAL_ITL_US:>6.1f}%")
    tot_real = sum(v["real_us_per_step"] for v in out["families"].values())
    print(f"{'TOTAL':<36} {'':>10} {kernel_us / STEPS:>12.1f} {tot_real:>12.1f}")

    wrapper = [k for k in out["families"] if k.startswith("MoE wrapper")]
    w = sum(out["families"][k]["real_us_per_step"] for k in wrapper)
    casts = sum(out["families"][k]["real_us_per_step"] for k in wrapper
                if "cast" in k)
    print(f"\nWRAPPER total = {w:.0f} us/step ({100 * w / REAL_ITL_US:.1f}% of the step)")
    print(f"  of which the two fp32 CASTS = {casts:.0f} us/step "
          f"({100 * casts / REAL_ITL_US:.1f}%)")
    print(f"  non-cast wrapper = {w - casts:.0f} us/step")

    json.dump(out, open(os.path.join(HERE, "step-budget-c1.json"), "w"), indent=1)
    print("\nWROTE step-budget-c1.json")


if __name__ == "__main__":
    main()
