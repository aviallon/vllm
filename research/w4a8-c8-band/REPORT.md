# c=8, profiled — where a batch-8 decode step goes, and what it would take to reach 70 tok/s/user

Opérateur (2026-12-12): « Monter le decode batch 8 (c=8) à 75 tok/s/utilisateur,
MINIMUM 70. » This file answers the question that has to come first — *where* the
c=8 step's time actually is — then lands one lever the profile authorises, and
prices the road to 70 with numbers rather than intentions.

Worktree `vllm-c8-opt`, branch `c8-throughput-v1` (base `26854da01a`, the tip
that carries path N + the W1/W2/W3 fuse chain). Qwen4-35B-A3B-W4A8, TP=2 on
2×MI210, `gfx90a`, Kueue `gpu-test`, clocks locked (STABLE_PEAK, sclk 1700 /
mclk 1600 MHz, sampled every 5 s).

---

## 0. Verdict, first

1. **The profile says the same thing at c=8 as at c=1, only more so: dense
   linear is the largest bucket (6.61 ms of an 18.16 ms step, 34.6 %), the MoE
   op is second (5.27 ms, 27.6 %), attention third (3.36 ms, 17.6 %).** Path N
   is on the wire: **428 `dense_gemm_n_kernel` dispatches a step** (the 444
   module families minus the ~14 that stay on hipBLASLt — `lm_head`, `ple.kv_proj`,
   `mixer.down`), and the bucket that cost 12.26 ms before it now costs 6.61 (the
   campaign's −3.2 ms replay estimate understated it; serving gives −5.6).
2. **The MoE op still pays a 1.41 ms/step prep tax at c=8** — act_quant 0.665,
   schedule 0.410, scatter 0.169, hist 0.169 — plus ~0.34 ms of memsets folded
   into `copy-cast`. The single-launch prep (W2) that removes them was banded at
   32 slots, i.e. M ≤ 4, so the concurrency this task targets took the old six-
   launch path. **This report widens that band to 64 slots (M ≤ 8) and measures
   it.**
3. **c=8 is at 49.3 tok/s/user in the aiperf form before this wave — not 48.**
   The fuse chain's 14 % at c=1 also bought c=8 ~3 % (`x32.copy_` per layer,
   which W1 made needless at every M, plus the router), which the pivot brief
   assumed it had not. The client's steady-state ITL on the profile session is
   18.9 ms and the step the trace decomposes is 18.16 ms; §2 is that step.
4. **The wave lands +11.0 % at c=8: 49.30 → 54.74 tok/s/user, ITL 20.31 →
   18.31 ms** (aiperf F2a, both passes, both arms in one pod). Numerically
   identical to the control at 1.6e-07, and the census names the kernels both
   ways. c=1 is unchanged (ITL 9.796 against the W3 image's 9.789).
5. **70 tok/s/user is NOT reachable with the levers that exist in this tree.**
   After this wave the gap is 4.02 ms/step; the one in-tree kernel lever left
   (the LDS-swizzled dense kernel, −1.3 ms by the campaign's estimate) lands at
   **~58.8**. What closes the rest is *fewer bytes in the dense linears*
   (−3.3 ms), i.e. int8 weights for attention, hyper-connection and `lm_head` —
   a **checkpoint and storage-format decision for the operator**, plus a new
   int8 MFMA kernel and an accuracy campaign
   (`vllm-w4a8-profile/DENSE-LINEAR-PROPOSAL.md` §5.2 is the price sheet). With
   int8 **and** the LDS kernel the same arithmetic reads **73**; with int4,
   **83**. That is the honest answer to "75": reachable, but not inside the
   current weight format.
6. **And a full M=8 batch of identical prompts decodes to garbage — on the
   anchor image too, in 3 of 3 passes** (§8.5). 75 tok/s/user of 7-garbled-of-8
   tokens is not a target; that defect outranks this workstream's throughput
   goal, and it is not this wave's (the anchor reproduces it).

---

## 1. What was measured, and how

| item | value |
|---|---|
| image (profile) | `…/vllm-gfx90a:v0.31.1rc0-b8d9baa54d-justai120` — path N + W1/W2/W3, i.e. what `26854da01a` ships (`git diff b8d9baa54d..26854da01a -- csrc vllm` is empty) |
| session | `c8-prof-1` (2 GPUs, `lock_clocks=true`), complete |
| serve flags | the operator's approved set verbatim, + `-cc.pass_config.fuse_norm_quant=True --performance-mode interactivity`; env `VLLM_ROCM_DENSE_GEMM_PATH_N=1`, `VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1`, `HSA_ENABLE_IPC_MODE_LEGACY=0` |
| instrument A | a streaming client in-pod (`tools/w4a8-c8-profile/client.py`): wall ITL, TTFT, and the monotonic timestamps that cut the trace |
| instrument B | `rocprofv3 --kernel-trace` as the server's **parent** (attach does not work in this image: no `rocp-bg-attach` thread), one whole-lifetime trace, decode windows cut by monotonic clock, refused if a prefill-only kernel is inside |
| co-tenancy | another agent's `qwen4w4a8-sbpro-base-02` (2 GPUs, its own pair) started 1 min into the traced run; both arms of every A/B are inside one pod and back to back, and the two passes are quoted rather than averaged |

Two wall numbers, deliberately, because the profiler inflates the step:
unprofiled **17.208 ms** p50 ITL, traced **17.772 ms** (+3.3 % at c=8; at c=1 the
same profiler costs +12 %). Every `ms/step` below is the traced one, so it is an
upper bound; the **shares** are the robust part.

### 1.1 The tool defect that would have inflated every number by 6 %

`analyze_step.py` sizes its window as `keep × ITL_p50`. At c=8 the ITL has a
tail (p50 17.2, mean 18.9), so a "30-step" window is only 30·p50/mean = 27 steps
wide — and every ms/step comes out 6-10 % too high. The table below is
normalised by the **counted** steps (`_gumbel_sample_kernel`, one per step: 34
in the window), which also makes the per-layer counts land on exact integers
(40.0/step for every per-layer kernel). Recorded here rather than quietly fixed
in someone else's tool.

---

## 2. The c=8 step, decomposed (34 decode steps)

Wall **18.157 ms/step** (traced), kernel durations **19.095 ms/step** (two
streams overlap), **1650 dispatches/step**.

| bucket | ms/step | % of kernel time | n/step |
|---|---:|---:|---:|
| **dense linear** (`dense_gemm_n_kernel<…>`, `Cijk_…` for `lm_head`) | **6.613** | **34.6 %** | 525.7 |
| **MoE op, total** | **5.273** | **27.6 %** | 319.8 |
|  · gemm1 `moe_gemm_w4a8_kernel<16,1,…>` | 2.216 | 11.6 % | 40.0 |
|  · gemm2 `moe_gemm_w4a8_kernel<16,2,…>` | 0.984 | 5.2 % | 40.0 |
|  · `moe_act_quant_kernel` | 0.665 | 3.5 % | 40.0 |
|  · router `topkGating` + `sigmoid` | 0.658 | 3.4 % | 80.0 |
|  · `moe_schedule_kernel` | 0.410 | 2.1 % | 40.0 |
|  · `moe_scatter_kernel` + `moe_hist_kernel` | 0.338 | 1.8 % | 80.0 |
| attention (QSA sparse + GDN + conv1d) | 3.363 | 17.6 % | 132.9 |
| hyper-connection seam (`_hc_combine_norm`/`_silu`/`_gate_mix`) | 1.045 | 5.5 % | 241.8 |
| **all-reduce, custom** (`cross_device_reduce_1stage<bf16,2>`) | **1.003** | **5.3 %** | **81.9** |
| copies and memsets (`fillBuffer` 0.338, `copyBuffer` 0.203, `bfloat16_copy` 0.174, …) | 0.983 | 5.1 % | 229.8 |
| norm / small elementwise | 0.611 | 3.2 % | 99.9 |
| RCCL (the logits all-gather, 1/step) | 0.095 | 0.5 % | 1.0 |
| other (`postprocess_mamba`, `_gumbel_sample`) | 0.100 | 0.5 % | 15.7 |

### 2.1 Dense linear, by kernel and by family

| kernel | ms/step | n/step | µs/call |
|---|---:|---:|---:|
| `dense_gemm_n_kernel<1,1,2>` | 1.375 | 145.4 | 9.46 |
| `dense_gemm_n_kernel<2,1,8>` | 1.237 | 38.8 | 31.9 |
| `dense_gemm_n_kernel<2,1,4>` | 1.206 | 77.6 | 15.5 |
| `dense_gemm_n_kernel<2,1,2>` | 0.834 | 78.5 | 10.6 |
| `dense_gemm_n_kernel<1,1,4>` | 0.584 | 77.6 | 7.5 |
| `dense_gemm_n_kernel<1,1,8>` | ~0.09 | 10.1 | 9.0 |
| `Cijk_…MT96x32x64` (**`lm_head`**) | 0.551 | 1.0 | 551 |
| `Cijk_…MT64x16x64` / `MT32x32x64` / `MT128x16x64` | 0.288 | 12.6 | — |

**The 2.728 GB of bf16 dense weights are read at 412-449 GB/s in serving**, not
the 700-1100 the campaign's microbenchmarks reported. The microbenchmark re-runs
one family in a loop (warm L2); serving reads each family **once per step**
against 8 MB of L2 behind a 2.7 GB stream, so every family is a cold read. That
is why the same kernel costs 9.5 µs here and 4.1 µs there, and it means the
dense bucket's headroom is **larger** than `DENSE-LINEAR-PROPOSAL.md` priced —
but it also means the campaign's −1.3 ms estimate for the LDS-staged kernel is
an estimate from warm numbers, not a floor.

`lm_head` is the internal control, as before: 551 µs for 508.6 MB = **923 GB/s**
on the same step, because it is the one shape big enough for hipBLASLt's tuned
kernel to stream well.

### 2.2 The MoE op at c=8 is 43 % wrapper, and the wrapper is the old one

`prep_fused` (W2) is gated `E ≤ 256 && total ≤ 32`, and at c=8 `total = M × topk
= 64`. So the step runs memset + hist + schedule + scatter + act_quant + memset,
six dependent launches for 64 slots — **1.41 ms of helper kernels + 0.34 ms of
memsets = 1.75 ms/step**, 9.6 % of the step, to sort 64 rows across 256 experts.

The router is `topkGating` at 10.9 µs (row-select, W3) — already 32 % cheaper
than the generic loop the campaign measured at 16.6 µs.

---

## 3. The c=1 reference, on the same image

| bucket | ms/step | % | n/step |
|---|---:|---:|---:|
| dense linear (`wvSplitK_hf_sml_`, YTILE 2 + 1) | 3.749 | 33.5 % | 512.5 |
| MoE GEMV band (`gemv_down_out` 0.977 + `gemv_up` 0.607, + prep 0.453) | 2.045 | 18.3 % | 119.5 |
| attention | 1.463 | 13.1 % | 130.3 |
| hyper-connection seam | 0.980 | 8.8 % | 237.1 |
| all-reduce, custom | 0.808 | 7.2 % | 80.3 |
| router + sigmoid | 0.648 | 5.8 % | 78.4 |
| norm / elementwise | 0.533 | 4.8 % | 96.9 |
| copies + casts | 0.441 | 3.9 % | 103.7 |
| `lm_head` (`LLGemm1_kernel`) | 0.392 | 3.5 % | 1.0 |

Wall 10.53 ms traced / **9.369 ms** unprofiled (client p50). The operator's
95.5 tok/s is the aiperf F1 form, whose ITL is 9.789 ms; the same form on this
image in §5.2 reads **9.796**, i.e. reproduced. Occupancy 94.7 %, largest gap
inside the window **18 µs**: at c=1 there is nothing to win from scheduling.

The two concurrencies differ by **+8.8 ms** for 7 extra tokens, and **+2.9 ms of
that is dense linear alone** (3.75 → 6.61) — the single largest reason c=8 is
not ~60 % of c=1's per-user rate. The second is the MoE (2.05 → 5.27, +3.2), of
which 1.4 ms is the prep tax exported above.

---

## 4. The lever landed: the fused prep band, 32 → 64 slots

One condition in `csrc/rocm/moe_w4a8_gfx90a.cu`:

```c
const bool prep_fused = (chain & 2) && (E <= 256) && (total <= 64) && !separate;
```

Nothing else moves: the lean align is bounded by a **slot count**, not a token
count, and with `E ≤ blockDim` every slot's position is its expert's offset plus
its rank among the earlier slots of that expert — at most `total − 1` compares
in one workgroup with 2 kB of shared tables. The multi-block form stays for
prefill, where one workgroup would serialise it. The vendored kernel is
untouched (its sha256 gate still passes).

**What it removes per layer at c=8**: the counts memset, the histogram, the
schedule, the scatter, the standalone `moe_act_quant_kernel`, and the fp32
accumulator memset — six launches replaced by one, whose align and quantizer
blocks overlap. Priced from the profile: `hist 0.169 + schedule 0.410 +
scatter 0.169 + act_quant 0.665 + memsets ~0.34` = **1.59 ms**, against a new
prep launch of ~0.45 ms ⇒ **≈ −1.1 to −1.4 ms/step** predicted. Measured:
**−2.0 ms/step** in serving (§5.1) and −0.94 ms in the isolated op loop (§5.3) —
six dependent launches cost more as bubbles in a graph than their own durations
add up to.

### 4.1 Gates

* **the artifact**: `_rocm_C.abi3.so` of the built image carries
  `cmp $0x41` (65) where the anchor carries `cmp $0x21` (33) — the band is in the
  binary, not only in the source (`tools/w4a8-c8-band/evidence-c372553ea5/
  wrapper-band-disassembly.txt`); `E < 257` (`cmp $0x101`) is unmoved.
* **numerics**: the op against an fp32 emulation of the kernel's pipeline, built
  from the logical int4 codes (the repo's own `reference_w4a8` dequantizes
  whatever it is handed as `[E, N, K/2]`, so it raises on the default V5 layout —
  a defect in that test, recorded in §8.1), at M = 1, 4 and 8, both arms.
* **census**: `moe_prep_decode_kernel` on the wire at M=8 in the default arm,
  with `moe_hist`/`moe_schedule`/`moe_scatter`/`moe_act_quant` gone; and the
  reverse in the control arm.
* **serving A/B** (§5), two passes a form, both arms in one pod, one env var.

## 5. The A/B: one image, one env var, both arms in one pod

aiperf 0.14.0, the campaign's `speed-f3-1` form set, clocks locked, both arms
back to back in one pod, two passes a form, and the only variable is
`VLLM_W4A8_FUSE_CHAIN` — `1` runs the pre-wave six-launch prep at c=8 (the
control), unset is the shipped default `7` with the fused prep. Only bits 0 and 1
of that switch are read anywhere in the code (`rg 'chain & '` in
`csrc/rocm/moe_w4a8_gfx90a.cu`: lines 430, 464, 495), so the two arms differ by
the prep and by nothing else.

### 5.1 c=8 (F2a: isl 1024, osl 256, concurrency 8, 32 requests, 8 warmup)

| arm | pass | out tok/s | tok/s/user avg (p50) | ITL avg (p50) ms | TTFT p50 ms |
|---|---|---:|---:|---:|---:|
| `chain=1` (six-launch prep) | 1 | 251.17 | 48.77 (50.32) | 20.551 (19.871) | 693.7 |
| `chain=1` | 2 | 355.56 | **49.30** (49.51) | **20.306** (20.196) | 585.9 |
| default (fused prep at c=8) | 1 | 388.00 | 54.98 (55.16) | 18.228 (18.145) | 655.5 |
| default | 2 | 384.78 | **54.74** (54.89) | **18.313** (18.217) | 685.4 |

**+11.0 % per-user throughput (49.30 → 54.74), −1.99 ms a step (20.31 → 18.31),
+8.2 % aggregate.** Both passes of each arm agree to 1.1 % and 0.4 %, and the two
arms are 10 % apart — 9× the within-arm spread. The control arm reproduces the
campaign's anchor (47.87 tok/s/user on `justai127`, which is this arm minus W1a's
bf16 input, worth ~3 %), so the baseline this wave starts from is ~49, not 48.

### 5.2 c=1 (F1: isl 1024, osl 256, concurrency 1, 4 requests, 2 warmup)

| arm | pass | tok/s/user | ITL avg (p50) ms |
|---|---|---:|---:|
| `chain=1` | 1 · 2 | 92.95 · 91.36 | 10.759 · 10.959 |
| default | 1 · 2 | 101.82 · 102.08 | **9.821 · 9.796** |

**No c=1 regression, and the invariant to read is the ITL**: 9.796 ms here
against the W3 image's 9.789 / 9.792 (`REPORT-W3-ROUTER.md` §5.3) — +0.07 %,
inside the form's noise. The `tok/s/user` column is *not* comparable across
sessions: it is per-request tokens over (TTFT + decode), so a warm prefix cache
turns 95.5 into 102 for identical kernel behaviour (TTFT 169-184 ms here, and the
4 measured requests follow 2 warmups against the same shared 256-token prefix).
The `chain=1` arm's 10.76-10.96 ms is the useful control it provides: at c=1 that
arm also loses W2's decode-band prep, which is worth ~1 ms — the wave being
extended here is not optional, it is the one already paying at c=1.

### 5.3 The op, isolated: numerics, timing and the census

From `c8-gate-4` (one GPU, the production op, three arms, same inputs):

| arm | M=1 rel_dev | M=4 | M=8 | op µs/call at M=8 (200 reps) |
|---|---:|---:|---:|---:|
| `chain=1` | 2.006e-07 | 1.994e-07 | 1.988e-07 | 147.12 |
| `chain=3` | 1.755e-07 | 1.994e-07 | 1.790e-07 | 123.64 |
| default | — | — | 1.790e-07 | 124.11 |

The gate is 1e-3 (the campaign's) and the margin is 5000×. The oracle is an fp32
emulation of the kernel's pipeline built from the **logical** int4 codes — the
repo's own `reference_w4a8` cannot read a V5 buffer (§8.1). Cross-arm, on the
same inputs: `chain=1` vs `chain=3` **1.591e-07** at M=8 (8802 of 16384 elements
differ, i.e. the fp32 atomic accumulation order, as expected), and `chain=3` vs
the shipped default **7.954e-08** — the arm is the default.

**Isolated, the six launches cost 23.5 µs of a 147 µs op call (−16 %); in
serving the same removal is worth 2.0 ms a step (49 µs a layer).** The
difference is the point of a graph: six dependent launches on a 64-slot job leave
bubbles the isolated loop hides, and the serving number is the one that matters.

The census, by kernel name and count (123 op calls per arm, M=8):

| arm | `moe_prep_decode_kernel` | `moe_schedule` | `moe_scatter` | `moe_hist` | `moe_act_quant` |
|---|---:|---:|---:|---:|---:|
| `chain=1` | — | 123 | 123 | 123 | 123 |
| `chain=3` | **123** | — | — | — | — |
| default | **123** | — | — | — | — |

That is the doctrine's proof at the band boundary: the kernels the wave removes
are gone and the one it adds is on the wire, both arms, one image, one
environment variable, at exactly `total = 64`. (The op probe feeds fp32
activations, hence `<float>`; serving feeds bf16.)

**And the same thing in the engine** (`c8-census-1`, a traced serve of the
shipped default with a 16-request decode load, three 8-in-flight greedy batteries
and three bracket sweeps; rank 0, 4 695 182 rows):

| kernel | calls | per layer |
|---|---:|---:|
| `topkGating` (the router, 1 per MoE call) | 125 360 | 3 134 MoE calls |
| `moe_prep_decode_kernel<__hip_bfloat16>` | **120 480** | 3 012 calls |
| `moe_act_quant_kernel<__hip_bfloat16>` | 4 880 | **122 calls** |
| `moe_schedule` / `moe_scatter` / `moe_hist` | 4 880 each | 122 each |

**120 480 + 4 880 = 125 360 exactly**: every MoE call in the served trace is
accounted for once, 96.1 % of them through the single-launch prep, and the 122
that still take six launches are the prefill forwards — `total = M × 8 > 64` for
any prefill chunk, which is where the band deliberately stops. Before this wave
every decode call with `M > 4` was in those 122.

*What this does not show*: the grid columns of this `rocprofv3` build cannot be
reconciled with either kernel's launch plan (`dense_gemm_n_kernel<1,1,2>`
reports `(4352, 4)` where its plan says 17×2 row blocks), so the trace cannot be
split into M=8 and M=1 launches by grid — the partition above rests on the counts
and the two-arm op census, not on a grid filter (§8.9).

---

## 6. The road to 70, priced

Baseline after this wave: c=8 at **18.31 ms/step = 54.74 tok/s/user** (aiperf
F2a, settled pass; 55.0 on the other pass). 70 tok/s/user is an ITL of 14.29 ms
(**−4.02 ms**), 75 is 13.33 ms (−4.98 ms).

| lever | ms/step | basis | state |
|---|---:|---|---|
| fused prep band, 32 → 64 slots | **−2.0** | measured (§5.1) | **landed, merged** |
| swizzled-LDS staging in path N (`DENSE-MFMA-NOPAD-REPORT.md` §5.3) | −1.3 | campaign's estimate at n=8, from **warm** microbenchmarks; serving streams the same families at 412 GB/s, so the real figure is larger — but it is unproven until that kernel exists | a fourth kernel, not built |
| **int8 dense weights** (`DENSE-LINEAR-PROPOSAL.md` L2) | **−3.3** | halving 2.728 GB at the measured 412-449 GB/s | **needs an operator decision** (a second checkpoint or an online quantiser) + a new int8 MFMA kernel + an accuracy campaign |
| MoE gemm at M=8 (3.20 ms of gemms; ~1.5 GB a step, NON VÉRIFIÉ — estimated from 64 slots over 256 experts) | unknown | needs its own campaign; it is the wave-15 tile at BM=16/WAVES=4/pf=1 | not priced |
| attention at c=8 (3.36 ms, 17.6 %) | — | another agent's workstream (`sbpro`) | out of scope here |

Reading the table off the measured baseline:

* **18.31 − 1.3 (LDS dense) = 17.0 ms → 58.8 tok/s/user.**
* **18.31 − 3.3 (int8 dense) = 15.0 ms → 66.6.** Short of 70 on its own.
* **18.31 − 1.3 − 3.3 = 13.7 ms → 73.0.** This is where 70 and 75 live.
* int4 dense instead of int8 (0.5 byte/weight, `DENSE-LINEAR-PROPOSAL.md` L2):
  −5.0 more, ~12.0 ms → **83**.

### 6.1 What a 70 tok/s/user step has to look like

The wall step is 18.157 ms and the kernel durations inside it sum to 19.095, so
two streams overlap by 0.94 ms. Hold every bucket at today's cost except dense,
and the step becomes:

| dense bucket | dense, kernel time | wall step | tok/s/user |
|---|---:|---:|---:|
| today (bf16, 412 GB/s) | 6.61 ms | 18.16 | 54.7 |
| int8, same effective rate | 3.3 ms | 15.1 | 66 |
| **bf16 at the pure roofline** (2.728 GB / 1.6 TB/s = 2.02 + the 0.9 ms dispatch floor) | 2.5 ms | 14.0 | **71** |
| int8 + a swizzled-LDS kernel (1.1 TB/s effective) | 2.1 ms | 13.7 | 73 |
| int4 + the same kernel | 1.8 ms | 13.4 | 75 |

**70 is exactly "dense linear at the hardware roofline, everything else
unchanged"**, and that is a 2.7× improvement of one bucket. 75 needs int4. No
other bucket is large enough: attention is 3.36 ms and the MoE 5.27, so halving
either buys ~1.7-2.6 ms — an entire campaign each, and both already have owners.

So the pivot's target is **not** a tuning problem. The step has to fall by 22 %,
dense linear is 34.6 % of it, and **no arrangement of the same bytes gets
there** — the bytes have to shrink. That is the sentence at the end of
`SERVING-PROFILE.md` §6, and c=8 is where it is now the binding constraint.

Two decisions follow, and neither is a worker's to take:

1. **Quantise the dense linears** (int8 per-channel first, int4 after). It needs
   a second checkpoint or the fork's online quantiser, a new int8 MFMA kernel
   (gfx90a has no int8/int4 skinny path of its own — `wvSplitK_int8/int4` refuse
   the part at run time and have no CDNA2 body), and an accuracy campaign. The
   accuracy risk is concentrated in the hyper-connection, which *reconstructs*
   the residual stream (26 % of the bytes, 162 of the 444 dispatches).
2. **Or accept ~59** as the c=8 ceiling until attention (17.6 %) and the MoE
   gemms (17.6 %) get campaigns of their own — one of those would have to fall
   by half, which is a bigger project than the dense kernel.

## 7. What this establishes, and what it does not

* **Establishes**: the c=8 decomposition at the shipped tip, with the profiler's
  cost stated; path N on the wire (428 dispatches/step) and its serving value
  (12.26 → 6.61 ms); the MoE prep tax at 1.59 ms/step; the fused prep is
  numerically the same op and is on the wire at M=8; the c=8 A/B of §5.
* **Does not establish**: any number for M=5, 6, 7 (the band covers them, the
  gate ran M=1/4/8); anything about another card (`gfx90a` only, by
  construction); the LDS-staged kernel's serving value (unbuilt, and the
  campaign's −1.3 ms is a warm-microbenchmark estimate); anything about a
  quantised dense arm (not built, not gated, not decided).

---

## 8. Findings and method defects (recorded, not papered over)

1. **`tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py` cannot pass on the
   default layout.** `reference_w4a8` dequantizes the **packed** buffer as
   `[E, N, K/2]`, which is the V1 shape; since the v5 default (`w4a8_weight_layout()
   → ('v5', 4, 512)`) the packed buffer is `[E, (2I)/RB, region + wpad]` and the
   call raises `The size of tensor a (132096) must match … b (2048)` at the
   model's own shape. Not fixed here (a test fix is not this task's, and a test
   edited to pass proves nothing); the gate uses its own oracle from the logical
   codes instead.
2. **`analyze_step.py` sizes the window by ITL p50**, which under-sizes it at any
   concurrency with a tail — 6-10 % inflation of every ms/step at c=8 (§1.1).
   The copy in `tools/w4a8-c8-profile/` now takes `--p50-window` and uses the
   mean by default, and the table above is normalised by counted steps instead.
3. **`analyze_dense.py`'s `GEMM_RX` predates path N** (`wvSplitK|Cijk_|moe_gemm`),
   so at c=8 it reports 103.6 GEMM dispatches/step when the trace has 444
   `dense_gemm_n_kernel` — the family accounting of §2.1 was read from the
   inventory by hand for that reason.
4. **`setsid` under `set -m` forks.** The first A/B session (`c8-ab-1`) lost
   every arm to `SERVE_DIED_EARLY`: with `set -m` each background job is a
   process-group leader, so `setsid` forks, the parent exits 0 immediately, `$!`
   is a dead pid and the health wait gives up while the real server runs
   detached. The served session (`c8-ab-2`) drops `set -m` and adds a
   `SERVE_PID_DEAD_IMMEDIATELY` guard that dumps the log.
5. **The n=8 degeneracy is real, reproducible, and PRE-EXISTING — and it sits
   on the operating point this task targets.** Measured on the **anchor** image
   (`justai120`), one serve, three passes (`c8-degen-1`):
   * the campaign's `bracket` probe — 8 **identical** prompts released through a
     thread barrier, i.e. a full M=8 batch — puts **0, 1 and 1 of 8** answers
     right at n=8 in the three passes, with visibly garbled text
     (`'\n\n\n\ned =ar\n == =?31* = :0:7\n\n  597 …'`), and its own verdict
     *"2 cases wrong <- concurrency threshold at n=8"* all three times;
   * the greedy battery — 8 **different** prompts, started concurrently but
     without the barrier — was **clean, 0/8 salad, in 3/3 passes** on the same
     serve.
   So the symptom does not come from this wave (the anchor reproduces it), and it
   is not "any batch of 8" either: the two probes differ in the prompt identities
   *and* in the barrier, and this session does not separate them.

   Measured on both images with the same three-pass protocol, one serve each:

   | probe | anchor `justai120` | this wave `justai131` |
   |---|---|---|
   | greedy, 8 distinct prompts, no barrier | **0/8 salad, 3/3 passes** | **0/8 salad, 3/3 passes** |
   | `bracket`, 8 identical prompts, barrier | correct answers at n=8: **0/8, 1/8, 1/8**; "2 cases wrong", 3/3 | **0/8, 1/8, 0/8** (6/8 for the `logprobs=0` case in one pass); "2 cases wrong", 3/3 |

   So the wave is neutral on the defect (and the branch that owns it is
   `gfx90a-degen-fix-v1`, another agent's) — but the defect is on the operating
   point this task targets. A probe that
   varies one at a time is the work that would name the cause. Recorded here
   because a throughput target at c=8 is not a goal until it is understood: the
   numbers in §5 are per-token rates, and 7 of 8 garbled tokens are still 7
   tokens. `REPORT-W3-ROUTER.md` §6 and `REPORT-REPAIR.md` §6 already recorded the
   same symptom as pre-existing at n ≥ 5 (`2/5` at n=5, `1/8` at n=8).
6. **`tok/s/user` is not comparable across sessions** when the prefix cache
   state differs: it is per-request tokens over (TTFT + decode), so a warm prefix
   turns 95.5 into 102 for identical kernel behaviour (§5.2). The invariant is
   the ITL.
7. **Kueue counts the clock-lock sidecar**: a `cpu: "4"` session requests
   `4050m` and is refused with *"50m more needed"* — the requests in a session
   spec are the container's, not the pod's.

---

## 9. Evidence

* `research/w4a8-c8-band/evidence-c8-prof-1/` — the profile session's analyses
  (`step-c8.txt`, `step-c1.txt`, `dense-inv-*.txt`), the client JSONs, the
  session log.
* `~/.local/share/w4a8-c8-band-evidence/c8-prof-1/2317_kernel_trace.csv` (242 MB)
  — rank 0's whole-lifetime trace; regenerable from the spec, too bulky for git.
* `tools/w4a8-c8-profile/` — the session renderer and the three analyzers (with
  the p50-window fix), `specs/c8-prof-1.toml` the spec that ran.
* `tools/w4a8-c8-band/` — the image harness (`Dockerfile.c8band`,
  `build-c8band.sh`, gate 1f for the band), the gate and A/B session renderers,
  the probe, and the build evidence (`evidence-c372553ea5/`, including the
  disassembly proof).
* On the node: `/srv/gpu-test-sessions/gpu-test-c8-prof-1/`,
  `…-c8-gate-*/`, `…-c8-ab-*/`.
