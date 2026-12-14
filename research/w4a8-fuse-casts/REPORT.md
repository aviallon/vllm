# Where the fp32 sits on the W4A8 decode path, what it costs, and what fusing the casts returns

Relevé de faits. Session `qwen4-w4a8-c1f32-12` (gpu-test), image `justai127`,
checkpoint `/srv/models/Qwen4-35B-A3B-W4A8`, TP=2 on 2×MI210, 2026-12-11 18:18–18:35 UTC.
All source references are to this branch (`w4a8-fuse-casts-v1`, base `745d9f5c30`).

---

## 1. Verdict, first

**The fp32 is real but small: 250 µs per decode step, 2.2 % of an 11.16 ms step.
Fusing both casts into the kernel is worth +2.0 tok/s (89.6 → 91.7). It does not
reach 100 tok/s, and no arrangement of the casts will: the two casts are 81.8 of
the 1 696 GPU dispatches a step issues, and each MoE-seam dispatch costs 3-17 µs
regardless of how few bytes it moves. The step is 1 696 sequential launches
(11.16 ms / 1 696 = 6.6 µs average), so the count is the cost, not the traffic.**

The wrapper as a whole — the W4A8 seam's own non-arithmetic work — is **2 266 µs/step
(20.3 %)**, of which the casts are 250 µs. The money is in the other 2 016 µs: the
three scheduling kernels (537 µs), the router (557 µs) and the activation
quantization (531 µs).

Path to 100 tok/s, lever by lever (§5 gives the risk of each; the first row
is measured, the others are costed against measured blocks):

| what | µs/step | tok/s |
|---|---|---|
| today, this session | 11 162 | **89.6** |
| + casts fused (the approved change) | 10 912 | **91.7** |
| + schedule triad collapsed to one kernel, one memset folded | 10 252 | **97.5** |
| + router scoring fused (~half of its 557 µs) | 9 973 | **100.3** |

So: the approved fusion is the first 18 % of the gap, and it is the *safest*
18 % (bit-exact, §4). It is not sufficient on its own.

---

## 2. Where the fp32 is, and how it circulates

The dtype chain for one MoE layer at c=1, with every site named:

```
hidden_states                     bf16   [1, 2048]
  └─ at::empty + copy_            ── CAST #1, a separate torch kernel ──────────┐
x32                               fp32   [1, 2048]                              │
  └─ moe_act_quant_kernel(x fp32)  amax = max|x| in fp32, s = amax/127          │
xq (int8) + xscale (fp32 [1])     ── the activation quantization stays fp32 ────┤
  └─ moe_gemv_up_kernel<8>        int8 × int4 -> int32 dot, fp32 fold by        │
                                  (a_scale × w_scale), silu-mul, per-32 quant   │
yq (int8) + ys32 (fp32 [I/32])    ── no fp32 tensor between the two GEMMs ──────┤
  └─ moe_gemv_down_kernel         int32 dot, fp32 fold, atomicAdd into out      │
out_f32                           fp32   [1, 2048]  (accumulates topk=8 experts)│
  └─ out.copy_(out_f32)           ── CAST #2, a separate torch kernel ──────────┘
output                            bf16   [1, 2048]
```

### 2.1 The two removable casts (torch, in the host wrapper)

| site | what | evidence |
|---|---|---|
| `csrc/rocm/moe_w4a8_gfx90a.cu:419-427` | `x32 = at::empty({M,K}, at::kFloat); x32.copy_(x)` — the bf16 input is widened to fp32 before the op runs | measured as `at::native::vectorized_elementwise_kernel<4, bfloat16tofloat32_copy_kernel_cuda>`, 41.5 calls/step |
| `csrc/rocm/moe_w4a8_gfx90a.cu:398` | `out_f32 = at::empty({M,K}, at::kFloat)` — allocated **unconditionally**, bf16 output or not | it is the atomic target of gemm2's epilogue |
| `csrc/rocm/moe_w4a8_gfx90a.cu:549` | `out.copy_(out_f32)` — fp32 → the caller's dtype | measured as `at::native::vectorized_elementwise_kernel<4, bfloat16_copy_kernel_cuda>`, 40.3 calls/step |

Both fire exactly once per MoE layer, 40 layers, i.e. 81.8 dispatches per step.

The header of the same file states the reason plainly — `csrc/rocm/moe_w4a8_gfx90a.cu:42`
`: x [M, K] fp32 (the wrapper casts bf16/fp16 input up)` and `:66`
`: out [M, K] any float dtype (gemm2 accumulates fp32, the wrapper casts down)`.

### 2.2 The fp32 that is intrinsic, and cannot be cast away

| site | why it must stay fp32 |
|---|---|
| `moe_w4a8_gfx90a_kernel.hip:884` `moe_act_quant_kernel(const float* x, …)` | the signature is fp32 *only because of the cast above*; `:923` computes `s = m/127.0f` from `max|x|`, and `moe_q8` (`:175`) rounds `v/scale` with `lrintf` |
| weight scales | fp32 group-128 by contract: `tools/rebase-prep/w4a8-qwen4/FORMAT.md` (one `F32` scale per 128-k group, `s = max|w|/7`), enforced by `Gfx90aW4A8Int8Experts._supports_quant_scheme` (`vllm/model_executor/layers/fused_moe/experts/w4a8_hip_gfx90a_moe.py`) and installed fp32 at `oracle/w4a8_int8.py:506-507` |
| `moe_gemv_up_kernel<8>` `:2989-3000` | GEMM is integer (int8×int4→int32, `moe_gemv_dot16`); the **fold** to fp32 per 128-k group is arithmetic, not a cast |
| `ys32` fp32 `[total, I/32]` | per-32 activation scales between GEMM1 and GEMM2 — no fp32 *tensor* is materialised between them, only these scales |
| `moe_gemv_down_kernel` `:3124-3139` (`float* out`) | `topk=8` experts accumulate into the same row with `atomicAdd`; fp32 is required for the accumulation to be a single rounding |

**There is no fp32 in either GEMM.** Both are integer dot products; fp32 appears
in the epilogue fold and in the accumulators. That part of the campaign's picture
is confirmed.

### 2.3 Per-layer dispatch inventory at c=1 (the thing that actually costs)

Ten GPU operations per MoE layer, from the launch sequence in
`csrc/rocm/moe_w4a8_gfx90a.cu:437-549`:

| # | operation | kind |
|---|---|---|
| 1 | `hipMemsetAsync(counts, E*4)` | memset |
| 2 | `moe_hist_kernel` | schedule |
| 3 | `moe_schedule_kernel` | schedule |
| 4 | `moe_scatter_kernel` | schedule |
| 5 | **x cast bf16→fp32** (torch) | **fp32 cast** |
| 6 | `moe_act_quant_kernel` | quantize |
| 7 | `moe_gemv_up_kernel<8>` | compute |
| 8 | `hipMemsetAsync(out, M*K*4)` | memset |
| 9 | `moe_gemv_down_kernel` | compute |
| 10 | **out cast fp32→bf16** (torch) | **fp32 cast** |

Two of ten are the fp32 casts; five of the other eight exist to *sort eight tokens
across 256 experts*.

---

## 3. What the profile measured

Session `qwen4-w4a8-c1f32-12`, rocprofv3 `--kernel-trace -f csv rocpd`, phased
client: WARMUP / A (F1 shape) / **A2 (isl 64, osl 256 — the accounting phase)** /
B (c=8). One trace file, 1 893 200 dispatches, 7 segments cut at the client's own
12 s gaps.

Two anchor measurements, unprofiled:

| form | tok/s/user | ITL | source |
|---|---|---|---|
| F1 c=1, isl 1024, osl 256 | **89.59** | **11.162 ms** | `evidence/session/f1-c1.json` |
| F2a c=8, isl 1024, osl 128 | 45.00 | 22.40 ms | `evidence/session/f2-c8.json` |
| the live service, 2026-12-11 (ISL 284, OSL 2048) | 87.88 | 11.38 ms | `aragorn/research/qwen4-w4a8-release-2026-12-10/perf-aiperf-2026-12-11/PERF-3-FORMES.md` |

The arm reproduces the deployed service (+1.9 % ITL, within the F1 shape's own
spread). F2a is **not** comparable to the prod c=8 figure — different ISL/OSL —
and is reported only as "the c=8 arm still selects path N and the GEMM band".

Under the profiler the same phase runs at **19.21 ms/step** (client ITL, mean of
19.655 and 18.760 ms), i.e. rocprofv3 inflates the step by **1.72×**. Every
absolute µs below is therefore rescaled: *real µs/step = share-of-kernel-time ×
11 162 µs*. The kernel sum is 15 625 µs/step profiled, so the factor is 0.7144.

Two independent cross-checks that this rescaling is right rather than convenient:

* the earlier decomposition's published shares are reproduced — wrapper **20.3 %**
  vs 19.8 %, seam-hc **6.3 %** vs 6.8 %, attention QSA+GDN+triton **10.7 %** vs 10.5 %;
* the campaign's published M=1 GEMV cost, **27.8 µs/layer**, is reproduced as
  **27.9 µs/layer** (gemv_up 444 + gemv_down 670 = 1 114 µs/step over 40 layers)
  — an independent harness, an independent image.

### 3.1 The c=1 step budget (real µs/step, 11 162 µs total)

| family | calls/step | µs/step | % step |
|---|---|---|---|
| dense bf16 GEMM (`wvSplitK`) | 443.0 | 2 493 | 22.3 |
| **all-reduce** (wait-inclusive, see §3.2) | 123.5 | 2 263 | 20.3 |
| seam hc (`_hc_*`) | 242.9 | 701 | 6.3 |
| MoE gemv_down | 40.0 | 670 | 6.0 |
| other (2 × 1-per-layer torch elementwise, §3.3) | 150.0 | 661 | 5.9 |
| attention QSA | 52.2 | 652 | 5.8 |
| **wrapper: router `topkGating<8,256,…>`** | 40.2 | 557 | 5.0 |
| **wrapper: `moe_act_quant_kernel`** | 40.2 | 531 | 4.8 |
| MoE gemv_up | 40.0 | 444 | 4.0 |
| attention GDN / conv | 60.2 | 357 | 3.2 |
| **wrapper: `moe_schedule_kernel`** | 40.2 | 294 | 2.6 |
| lm_head `LLGemm1` | 1.0 | 285 | 2.6 |
| **wrapper: memset (`fillBuffer`)** | 80.3 | 246 | 2.2 |
| attention other triton | 60.2 | 191 | 1.7 |
| **wrapper: other d2d copy** | 57.7 | 144 | 1.3 |
| MoE shared-expert silu/mul | 40.2 | 128 | 1.1 |
| **wrapper: x cast bf16→fp32** | 41.5 | **127** | **1.1** |
| **wrapper: out cast fp32→bf16** | 40.3 | **124** | **1.1** |
| **wrapper: `moe_hist_kernel`** | 40.2 | 122 | 1.1 |
| **wrapper: `moe_scatter_kernel`** | 40.2 | 120 | 1.1 |
| Tensile (Cijk) | 1.9 | 31 | 0.3 |
| MoE gemm M>4 band (prefill only) | 0.3 | 19 | 0.2 |
| **TOTAL** | **1 696** | **11 162** | 100 |

`dense path N` = **0 calls at c=1, 41 454 calls in the c=8 segment** — the mission's
premise is confirmed by the trace, not by the log line.

### 3.2 Two numbers that must not be read naively

* **All-reduce 2 263 µs is not additive.** `cross_device_reduce_1stage` runs on both
  ranks and each rank's kernel spans the wait for the other's signal, so the two
  durations overlap. The earlier decomposition priced all-reduce at 5.1 %
  (~570 µs); 20.3 % is the profiler showing both ranks waiting on each other.
  It is listed because it is what the trace says, and flagged because summing it
  with everything else over-subscribes the step.
* **Profiled duration ≠ real duration.** Consequence of §3: use shares, not µs.

### 3.3 An honest attribution limit

The router row counts only `topkGating<8,256,4,16,64,int,__hip_bfloat16,(ScoringFunc)0,…>`
— 17.2 µs/call, 557 µs/step. Two further kernels fire exactly once per layer and
are almost certainly the same router block (`sigmoid_kernel_cuda` 5.2 µs/call;
`elementwise_kernel_manual_unroll<128,8,gpu_kernel_impl_nocast>` 9.3 µs/call,
together ~580 µs/step), but the trace does **not** prove the owner — it proves
only the multiplicity. They are in the `other` row, not the router row, and §5's
router lever is costed on the named kernel only, with the pair named as upside.

---

## 4. What fusing the casts returns, and why it is safe

**250 µs/step** (127 + 124), i.e. **89.6 → 91.7 tok/s**, −2.2 % ITL.

The measured cost is dominated by the *dispatch*, not the conversion: each cast
kernel is 4.3 µs profiled (3.1 µs real) to move 4 KiB of bf16 and 8 KiB of fp32.
At the locked 1.6 TB/s the conversion itself is ~0.01 µs. **250 µs is exactly
81.8 dispatches at 3.05 µs each** — and 3.05 µs real is what the cheapest
MoE-seam kernel in the trace costs (`moe_hist_kernel`, 4.27 µs profiled). The
casts buy nothing but a launch.

That is the shape of the whole step. It is a chain of **1 696 dispatches
averaging 6.58 µs**, and it is dispatch-bound, not bandwidth-bound: 841 of the
1 696 already cost ≤4 µs real, and if *every* one of them cost 4 µs the step
would still take 6 784 µs (61 %). The cheapest kernels anywhere in the trace are
multi-block triton/elementwise fusions at 1.25-1.40 µs — so the per-dispatch cost
is not a single constant, and the MoE seam sits well above the floor: its
schedule, quantize and GEMV kernels pay 3-17 µs each because each one is a
single-wave dependency, not because they move bytes.

Consequence for planning: only deleting dispatches scales, and the casts are
81.8 of the 1 696. §5's cast number is measured; its schedule-triad and router
numbers are estimates of what a replacement kernel would cost, and are labelled
as such.

**Safety (the part that matters for the next wave):**

* **Cast #1 is bit-identical to remove.** bf16→fp32 widening is exact, so a
  `moe_act_quant_kernel` that reads `const __hip_bfloat16*` and widens in-register
  computes the *same* `max|x|`, the same `s = m/127`, the same `lrintf(v/s)` as
  today's kernel reading the widened copy. No new rounding, no new ordering.
* **Cast #2 must keep a single fp32 rounding** to stay bit-identical: the 8 experts
  must still accumulate in fp32 and the row must be rounded once. Two shapes
  satisfy that — the *last arriving block converts* (an arrival counter, then one
  pass over the row), or the *consumer* (residual add) reads fp32 — and one does
  not (accumulating in bf16, which changes the rounding).
* The kernel file already carries the pattern for the first shape: the GEMM launch
  passes the vendored split-K completion flag explicitly
  (`csrc/rocm/moe_w4a8_gfx90a.cu:481-486`, "no split-K here (ksplit = 1)"), so the
  arrival-counter mechanism exists in this file and is simply not used by
  `moe_gemv_down_kernel`.

---

## 5. The path to 100 tok/s, costed

Target: 10.0 ms/step from 11.16 ms — **−1.16 ms**, not the −1.38 ms the mission
quoted (that is against the prod 11.38 ms baseline; both are stated so neither is
mistaken for the other).

| lever | µs/step | how many dispatches it removes | tok/s after | risk |
|---|---|---|---|---|
| **L1 + L2: casts fused** | **250** | 81.8 / 1 696 | **91.7** | bit-exact (§4); L2 needs the arrival-counter or a consumer change |
| **L3: schedule triad → one kernel** | **387** (537 → ~150) | 120.5 → 40 | **97.5** (with L4) | at `total ≤ 32` slots the sort is over 8 items; a direct slot→(expert, rank) map replaces hist+scan+scatter. Numerically inert (same slots, same order), but it is a real rewrite of the align stage |
| **L4: fold one of the two memsets** | **123** | 40.2 (the `counts` zeroing; `out` must stay zeroed) | (included above) | inert |
| **L5: router** | **557** named (+~580 unnamed, §3.3) | 40.2 → 1 fused | **100.3** if half of it is recovered | a *different owner* (`fused_topk`, shared with every other MoE model); not part of the approved MoE-seam work |

Read the table as: **the approved change buys 2 of the 12 tok/s needed.** Getting
to 100 requires L3 and L4 (a second, larger change inside the same kernel seam)
and at least half of L5 (a change outside it).

For completeness, the other big blocks are not obviously cheaper to attack:
dense bf16 GEMM is 2 493 µs at 443 calls/step (a 10 % win there = 250 µs, the same
as both casts together, but it is shared-expert + attention projection work with
no dispatch to delete), and all-reduce is already a custom kernel whose true cost
(~570 µs) is 5 % of the step.

### 5.1 One headroom fact worth recording

The M=1 GEMV is **not** bandwidth-bound. Per layer the 8 selected experts move
8 × (512×2048 int4 + 2048×256 int4) = 6 MiB; over 40 layers that is 245 MiB
(258 MB) per step, which at the locked 1.6 TB/s mclk of an MI210 is ~161 µs. It
measures 1 114 µs — **6.9× off peak**, because each block fetches only 8 KiB (one
64-row tile) and then waits. Real headroom exists there, but it is a
latency/occupancy problem in a kernel the campaign already tuned to 27.8 µs, not
a byte problem, and it is not costed in §5 because nobody has measured the
replacement.
The same latency thesis as §4, at the other end of the layer. Not a lever this
mission was asked to cost, and not one to take without a kernel-level A/B.

---

## 6. The sketch for the next wave (no code changed here)

Three edits, in increasing risk. Only W1 is the approved cast fusion; W2 is its
second half; W3 is the lever that actually reaches 100.

**W1 — `moe_act_quant_kernel` reads bf16 (removes cast #1, 127 µs, bit-exact).**

```
 kernel/moe_w4a8.hip:884   __global__ void moe_act_quant_kernel(
   -    const float* __restrict__ x,
   +    const __hip_bfloat16* __restrict__ x,     // templated on the real dtype
        int8_t* __restrict__ x_q, float* __restrict__ x_scale, int K)
```
Inside, the `float4` loads become packed `__hip_bfloat162` pairs widened by
`__bfloat162float` before the same `fmaxf` tree and the same `moe_q8`. The
`MAXV = 8` register buffer holds 8 float4 today; the same 32 values/lane now
occupy half the bytes, so the loop shape is unchanged. Host side
(`csrc/rocm/moe_w4a8_gfx90a.cu:419-427`): delete `x32` and pass `x` directly;
keep the `at::kFloat` branch for a caller that already has fp32.
*Why bit-exact:* every value the kernel sees is today's fp32 value, exactly.

**W2 — the output cast (removes cast #2, 124 µs).**

Preferred shape, inside `moe_gemv_down_kernel` (`kernel/moe_w4a8_gfx90a_kernel.hip:3124`):
keep `float* out` accumulation as-is, add an arrival counter; the block that sees
the counter reach `topk` converts the row to the requested dtype and resets the
counter for the next step. The host wrapper then passes the caller's `out` buffer
instead of allocating `out_f32`, and `out.copy_(out_f32)` (`:549`) disappears.
The vendored file already implements this pattern for split-K — reuse it rather
than invent one.

Body-swap alternative if the counter is judged too clever: leave the fp32
accumulator, and have the residual-add that consumes `hidden_states` accept an
fp32 MoE output. That deletes the same dispatches but moves the change into a
shared layer, which is a worse blast radius for the same 124 µs.

**W3 — the align stage (removes 387 + 123 µs).** At `M ≤ 4`, `total = M·topk ≤ 32`
slots over 256 experts. `moe_hist/schedule/scatter` compute a histogram, a scan
and a permutation for those ≤32 items. A single kernel that assigns each slot its
(block, row-within-block) directly — `nblocks_max = ceil(total/BM) + E` already
caps the grid — makes the permutation implicit: `gemv_up`/`gemv_down` index
`topk_ids[slot/topk][slot%topk]` and test membership. The `counts` memset folds
into it; the `out` memset must stay.

**Expected outcome if all three land: 11 162 → 10 129 µs = 98.7 tok/s**, with
100.3 only once the router is also folded. That is the number to put in front of
the operator: *the approved fusion, plus the align rewrite, lands just short.*

---

## 7. Claims checked, and claims left open

Checked against sources (not memory):

* `I = 512` global, `hidden 2048`, `E = 256`, `topk 8`, 40 layers — `/srv/models/Qwen4-35B-A3B-W4A8/config.json`, read on the node.
* The `I == 256` clause that gates the GEMV band
  (`csrc/rocm/moe_w4a8_gfx90a.cu:348`) is satisfied **only because TP=2 halves 512**.
  At TP=1 the c=1 path would fall back to the GEMM band and this whole budget
  would move. The GEMV band is confirmed live by the trace: 20 400 calls at
  c=1 = 40 layers × 510 steps.
* `moe | 40 | Gfx90aW4A8Int8Experts [w=int4, a=none]` and
  `dense GEMM path N ACTIVE … routed at n=6..8` — `serve-w4a8-plain.log:101,133-136`.
* The two env variables the campaign brief lists and the live Deployment does not
  set are dead in this tree: `VLLM_USE_V2_MODEL_RUNNER` reads nowhere
  (`REBASE-PREP-REPORT.md:382`: upstream removed it), `VLLM_MEMORY_PROFILER_ESTIMATE_CUDGRAPHS`
  is absent from `vllm/envs.py`. The session ran the live Deployment's own five
  variables, so the arm is the one 87.9 tok/s was measured on.

Left open, deliberately:

* the owner of the two 1-per-layer torch elementwise kernels (§3.3) — costed, not attributed;
* whether the profiled *durations* of the small kernels are inflated in addition to
  the step. The rescaling is validated only in aggregate (§3), by two independent
  cross-checks; a per-kernel correction would need an unprofiled counter (e.g. a
  dispatch-count line in the kernel) and was not attempted;
* the reconciliation of the earlier decomposition's `gemms 16.5 %` with this
  session's 10.0 %. The most economical explanation, **not** verified: on
  `justai124` the M=1 row still ran the GEMM path, and the wave-14/15 GEMV band
  (present on `justai127`, 20 400 calls) accounts for the difference — which would
  mean the release already banked ~740 µs of it. Untested because the earlier
  image's trace is not in this evidence set.
