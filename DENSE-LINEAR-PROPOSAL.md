# DENSE-LINEAR-PROPOSAL — the 444 dense GEMMs of a Qwen4-35B-A3B W4A8 step

Status: **phase 1 — investigation and proposal only.** No kernel was written, no
production code was touched, nothing was deployed. This file answers *what the
dense linear bucket is made of, why it costs what it costs, and which lever is
worth building*; the numbering of the levers does not authorise building one.

Inputs, all read for this file:

* `SERVING-PROFILE.md` (sub-383, commits `b1acdad` → `2a6818c`), which
  established that *dense linear* is 28.2 % of the c=1 step and 45.6 % of the
  c=8 step, in 442.7 dispatches per step.
* The `rocprofv3` kernel trace of session `w4a8-prof-6` (image `…justai124`),
  rank 0, read with a new tool: `tools/w4a8-prof/analyze_dense.py`.
* The serving log's quantisation census (`serve-base.log:95-102`) and the
  checkpoint config (`Qwen/Qwen4-35B-A3B` `config.json`, fetched 2026-12-11).
* The vLLM dispatcher, the module that builds each linear, and the kernel they
  land on, read in this tree: `vllm/model_executor/layers/utils.py:482-670`,
  `vllm/model_executor/layers/linear.py:754-830`,
  `vllm/models/qwen4_exp/amd/{hyperconnection,qsa,ple_layer,qsa_indexer}.py`,
  `csrc/rocm/skinny_gemms_wvsplitk.cu`, `csrc/rocm/skinny_gemms.cuh`.
* The two whole-serve traces of the previous night
  (`~/.local/share/w4a8-prof-evidence/crosscheck-dec9/`), used only to compare
  the two arms.

---

## 0. Short answer

1. **The bucket is exactly 444 dispatches, not "442 tiny GEMMs".** It is 16
   module families: 191 dispatches on the `YTILE=1` kernel variant and 253 on
   `YTILE=2`, one of which is **`lm_head` — 508.6 MB of weight per step, 494 µs,
   12.4 % of the bucket's time on its own**. The next largest is `ple.kv_proj`
   (41.9 MB), then `gdn.in_proj_qkvz` (25.2 MB); the smallest dispatch in the
   bucket reads 4 kB.
2. **They are not dispatch-bound and not compute-bound: they are
   weight-streamed.** 2.728 GB of bf16 (bfloat16) weights are read per step per
   rank against 1.36 G MAC (multiply-accumulate) — 1 FLOP per byte at c=1, 8 at
   c=8. The whole bucket is a bandwidth problem in both regimes.
3. **The bucket is 2.3× off its roofline at c=1 (1.71 ms at peak, 3.986
   measured) and 7× off at c=8** (1.71 ms, 12.258 measured), for two different
   reasons: at c=1, **45 % of the 3.986 ms is the per-dispatch floor** (444 ×
   4.0 µs; the smallest dispatch in the bucket reads 4 kB and still costs
   4.00 µs), and the remaining streaming runs at 77 % of peak; at n ≥ 6 there is
   **no skinny path at all** — `wvSplitK` stops at n = 5 and hipBLASLt/Tensile
   takes over at **190 GB/s** for every family except `lm_head`, which reaches
   904 GB/s on the same step.
4. **The recommended lever is one kernel: a dense weight-streamed GEMM for
   gfx90a covering n = 1…64 with a low fixed cost** (lever L1, §5.1). It is
   arm-agnostic (both arms use this path — measured, §3.5), needs no checkpoint
   change and no accuracy decision, and its value is concentrated where the
   step's share is largest: **c=8 −9.2 ms of a 22.61 ms step (×1.5
   throughput)**, c=1 **−0.98 ms (−7.3 %)**. That is a *model* (§5, assumptions
   stated), not a measurement; the gate is a microbenchmark of the 16 real
   shapes (phase 2, step 0).
5. **Quantising the dense linears (L2) is the only lever that separates W4A8
   from BF16, and it is the bigger of the two at c=1: −1.11 ms with int8,
   −1.66 with int4** (the same whether taken on top of L1 or instead of it,
   because it removes bytes and leaves the floor alone) against **−0.98 ms for
   L1 alone**. At c=8 L1 is the bigger lever (−9.25 ms) but L2 is not
   negligible: on top of L1 it adds the same −1.11/−1.66 ms, and even on today's
   poor kernels halving the bytes is worth ~−6 ms of that 22.61 ms step. It
   cannot be "just switched on": on gfx90a there is **no int8/int4 skinny
   kernel** — vLLM's `wvSplitK_int8/int4` refuse the part at run time and have
   no CDNA2 body, and `wvSplitKQ` is fp8, excluded by the 2026-12-02 decision.
   L2 needs a kernel of its own (an int8 MFMA one), a quantised checkpoint and
   an accuracy campaign, including on the hyper-connection projections, which
   mix the residual stream.

---

## 1. The cartography: which linear, which shape, how many

Qwen4-35B-A3B at TP=2 (tensor parallelism 2) — `config.json`: hidden 2048,
40 layers, 30 `linear_attention` (GDN, gated delta net) + 10 `full_attention`
(QSA, Qwen sparse attention), `hc_count` 4, `hc_lowrank` 256, 256 experts
top-8, shared expert 512, head_dim 256 × 16 heads + a packed sigmoid output
gate, GDN 16×128 keys / 32×128 values, indexer 4 heads × 128, vocab 248320.

Counts are per step per rank. `MB/st` is weight traffic per step.

| module | n/st | M | K | MB/st | kernel variant |
|---|---:|---:|---:|---:|---|
| `hc.inject` (`down`+`block_inject`, ×2 per layer) | 80 | **272** | 8192 | 356.5 | YTILE=1 |
| `hc.up` (×2 per layer) | 80 | 8192 | 256 | 335.5 | YTILE=2 |
| `mixer.down` / `mixer.up` | 1 + 1 | 256 / 8192 | 8192 / 256 | 8.4 | 1 + 2 |
| `mlp.gate` (router) | 40 | 256 | 2048 | 41.9 | YTILE=1 |
| `mlp.shared_expert_gate` | 40 | 1 | 2048 | 0.2 | YTILE=1 |
| `mlp.shared_expert.gate_up` | 40 | 512 | 2048 | 83.9 | YTILE=2 |
| `mlp.shared_expert.down` | 40 | 2048 | 256 | 41.9 | YTILE=2 |
| `gdn.in_proj_qkvz` | 30 | 6144 | 2048 | **755.0** | YTILE=2 |
| `gdn.in_proj_ba` | 30 | 32 | 2048 | 3.9 | YTILE=1 |
| `gdn.out_proj` | 30 | 2048 | 2048 | 251.7 | YTILE=2 |
| `qsa.qkv_proj` | 10 | **4608** | 2048 | 188.7 | YTILE=2 |
| `qsa.o_proj` | 10 | 2048 | 2048 | 83.9 | YTILE=2 |
| `qsa.indexer.index_qk_proj` | 10 | 640 | 2048 | 26.2 | YTILE=2 |
| `ple.kv_proj` (layer 1 only) | 1 | 10240 | 2048 | 41.9 | YTILE=2 |
| `lm_head` | 1 | 124160 | 2048 | **508.6** | YTILE=2 |
| **total** | **444** | | | **2728.3** | 191 + 253 |

Reproduce: `python3 tools/w4a8-prof/analyze_dense.py accounting`.

Three shapes are not naive products of the config dims, and each was taken from
the module that builds it rather than from arithmetic:

* `hc.inject` is `MergedColumnParallelLinear(8192, [256, 4], padding_size=12,
  disable_tp=True)` (`hyperconnection.py:176-188`, `linear.py:800-804`): 260 real
  rows **plus 12 zero rows appended for alignment**, and no TP shard, so the
  weight is [272, 8192] on every rank.
* `qsa.qkv_proj` packs a sigmoid output gate next to Q
  (`qsa.py:574-586`: `num_attention_heads * (1 + attn_output_gate)` = 32 heads
  of 256), so per rank it is (32 + 2·2)/2 × 256 = **4608** rows, not the 2560 a
  bare q/k/v reading gives.
* `ple.kv_proj` is `disable_tp=True` over `[hc_count·hidden, hidden]` =
  [8192, 2048], so 10240 rows.

**Why 11 per layer, and why 444 per step.** Every one of the 40 layers projects
through 11 dense linears: 4 hyper-connection projections (2 pairs ×
down-inject and up), 3 attention projections, and 4 in the MLP block (router,
shared-expert gate, shared-expert `gate_up`, shared-expert `down`). The 30
GDN / 10 QSA split changes *which* three attention projections a layer has, not
how many. The routed experts are **not** in this count — they are the W4A8
kernels priced in `SERVING-PROFILE.md` §2.1; what is dense in the MLP block is
the router and the shared expert. At batch = 1 a decode step therefore has
nothing to batch over: each of the 444 is one GEMV, one token row against
0.004-42 MB of weight, and each pays its own launch and its own full weight
read.

**What is exact here, and what is not.** Three observables fix the module names
and their counts to the dispatch; the *shapes* come from the code, and two of
them were wrong in the first draft of this file (the padding and the output
gate above) — which is why they are spelled out with their line references.

1. **The count.** The trace has 444 `wvSplitK_hf_sml_` dispatches per step,
   identically ordered in all 59 decode steps of the window (`per-step` mode
   asserts `distinct orderings: 1`), 191 with `YTILE=1` and 253 with `YTILE=2`.
   The table sums to 191 and 253.
2. **The variant.** `skinny_gemms_wvsplitk.cu:130-139` picks `YTILE=1` for
   `sYT = ceil(M / (104 × 4)) ≤ 1`, i.e. M ≤ 416, and `YTILE=2` above, at n = 1
   (the tile row is a function of n: at n ≥ 2 it can also pick 3 or 4). Every
   module lands on the side the trace shows, and the values closest to that
   threshold are what make it a test: `mlp.gate` and `mixer.down` at M=256
   (YTILE=1) against `shared_expert.gate_up` at M=512 (YTILE=2). `hc.inject` at
   M=272 sits in the 191 (272 ≤ 416); its duration does **not** discriminate 272
   rows from the bare 260 (both are in band, §3.1), which is why that shape is
   taken from `hyperconnection.py:176-188` and not from the trace.
3. **The module list.** `serve-base.log:101` lists the 586 unquantised bf16
   linears by name and count; removing the 110 vision-tower linears,
   `embed_tokens` and `lm_head` leaves 474 language-model entries, of which the
   30 GDN `conv1d`s and the PLE ngram embedding are not GEMMs — the remaining
   443, plus `lm_head` itself, is the 444 the trace shows.
4. **The one family that could have escaped.** The router `gate` is a
   `GateLinear` with its own multi-tier dispatch, so it could have been served
   by something other than `wvSplitK`. It is not: the c=1 window contains
   **zero** `Cijk_` dispatches, and both of `GateLinear`'s hipBLASLt/GEMV tiers
   are gated on `out_dtype == float32` (and its tuned shape list holds
   (3072, 256), (6144, 256)… but not this model's (2048, 256)), so the gate
   falls through to `ReplicatedLinear` → `rocm_unquantized_gemm` → `wvSplitK`
   like every other linear — which is what makes the 191 sum exact.

The 40 `mlp.gate`, 40 `shared_expert_gate` and 30 `in_proj_ba` dispatches read
**46.0 MB between them (1.7 % of the traffic) and cost ≈ 0.49 ms (12 % of the
bucket)** — the clearest statement that this bucket is not purely a bandwidth
problem at c=1.

---

## 2. The current path, and where it stops

Per call, `rocm_unquantized_gemm_impl` (`layers/utils.py:482-670`) decides; the
branches that matter here, in order:

| condition | path | source |
|---|---|---|
| `0 < n ≤ 5`, fp16/bf16, `k % 8 == 0`, weight contiguous, `m == 1 or m > 8`, not (gfx90a and n == 5) | `ops.wvSplitK` → `csrc/rocm/skinny_gemms_wvsplitk.cu` → `wvSplitK_hf_sml_` | `utils.py:591-616` |
| `m % 4 == 0`, `n == 1`, `k ≤ 8192`, no bias, only after the above | `ops.LLMM1` | `utils.py:601-608,620` |
| otherwise | `nn.functional.linear` → hipBLASLt/Tensile (`Cijk_Alik_Bljk_BBS_…`) | `utils.py:670` |

`aiter.tuned_gemm` (`tgemm`) is **not** in this chain on gfx90a:
`is_tgemm_enabled()` returns `is_linear_enabled() and on_gfx950()`
(`vllm/_aiter_ops.py:3091-3094`). For every shape in §1 the second row is inert
— `m == 1 or m > 8` already holds — so `LLMM1` never fires for this model.

So the concurrency axis has three regimes, and the serve flags put the operator's
measured points in the two extremes:

* **c = 1, 2, 3, 4:** everything on `wvSplitK`, except `lm_head` from n = 2 (its
  508 MB weight exceeds the 256 MB skinny weight cap, and the guard is logged in
  the serve log, `serve-base.log:161`).
* **c = 5:** nothing on `wvSplitK` — `n == 5` is excluded on gfx90a on purpose
  (`utils.py:576-590`).
* **c ≥ 6:** nothing on `wvSplitK` — the kernel's `switch (N_in)` covers
  `case 1..5` and throws above (`skinny_gemms_wvsplitk.cu:149-170`), and the
  dispatcher's `0 < n ≤ 5` is what keeps it from ever being offered.

**The kernel itself.** `wvSplitK_hf_sml_` reserves `__shared__ scalar_t
s[32768]` = **64 KB of LDS (local data share) on gfx90a**
(`skinny_gemms.cuh:61-63,1015,1043`), i.e. the whole LDS of a CU (compute unit),
so the launch is **always 104 workgroups, one per CU**, with `block(64, 16)`.
Each wave owns `YTILE` columns of the weight and splits the K dot across its 64
lanes, then reduces by six shuffle steps (`skinny_gemms.cuh:1136-1157`). How
many of the 16 waves are active is `mindiv(M, 104·YTILE, 16)`, and `mindiv`
(`skinny_gemms.cuh:1829-1837`) only searches d ∈ {4…16}, returning the smallest d
that keeps the round count unchanged: **15 of the 16 waves for M = 6144, 14 for
M = 8192, but 4 for M = 272, 256 and 640, and 4 for M = 1**. Because one wave
takes one (or two) columns per pass, a weight with 272 columns engages 272 of the
416 wave slots the launch provides — 2.6 waves per CU, about two thirds of each
CU's four SIMDs, and 4 waves for a 4 kB weight. **The machine is filled by
columns of the weight**, which is why the small GEMMs cost a floor.

This is also why the bucket is not "hipBLASLt skinny GEMM + inductor epilogues"
as `SERVING-PROFILE.md` describes it: the c=1 bucket is **vLLM's own in-tree
`wvSplitK`** (the same kernel family aiter ships, `csrc/rocm/skinny_gemms.cuh`),
and hipBLASLt only appears from n = 5 up for the 443 non-`lm_head` modules (and
from n = 2 for `lm_head`). The epilogue kernels are counted in the `norm-ew`
bucket, not here — the 3.986 ms is pure GEMM.

---

## 3. Where the 3.986 ms goes

### 3.1 Per family (c=1, one step, dispatches matched by position)

Durations of a single step; the same shape spreads ±20 % between two
occurrences in the step (a different predecessor leaves the L2 colder), so read
them as ranges.

| module | MB/call | µs/call | GB/s |
|---|---:|---:|---:|
| `lm_head` | 508.6 | 494-502 | **1030** |
| `ple.kv_proj` | 41.94 | 34.4 | 1220 |
| `gdn.in_proj_qkvz` | 25.17 | 21.1, 22.4 | **1120-1190** |
| `qsa.qkv_proj` | 18.87 | 16.6 | 1140 |
| `gdn.out_proj`, `qsa.o_proj` | 8.39 | 9.4-10.1 | 830-890 |
| `hc.inject` | 4.46 | 6.4-8.5 | 525-695 |
| `hc.up` | 4.19 | 8.6-9.8 | 430-490 |
| `qsa.index_qk_proj` | 2.62 | 4.6 | 570 |
| `shared_expert.gate_up` | 2.10 | 4.5-4.8 | 440-470 |
| `shared_expert.down`, `mlp.gate` | 1.05 | 4.0-4.2 | 220-260 |
| `gdn.in_proj_ba` | 0.13 | 4.5-4.6 | 29 |
| `shared_expert_gate` | 0.004 | 4.0-4.8 | — |

The shape curve is not smooth and it is not "the more bytes the better GB/s":
`in_proj_qkvz` (K=2048, 6144 output rows) reaches 74 % of peak while `hc.up`
(K=256, 8192 rows) reaches 29 %. Reading the kernel, the second case splits a
256-deep K across 64 lanes — four elements per lane — so the reduction is paid
per 512 B of weight read and cannot be amortised; `shared_expert.down` (K=256,
2048 rows) is the same disease with a smaller weight.

### 3.2 The decomposition that matters

`444 × 4.0 µs = 1.78 ms` (45 %) is the per-dispatch floor: the smallest
dispatch in the bucket (`shared_expert_gate`, 4 kB of weight, one output row)
costs 4.00 µs. The remaining **2.21 ms streams 2.728 GB at 1235 GB/s**, which is
**77 % of the MI210's 1.6 TB/s** (AMD spec, `amd.com`, MI210 page) — consistent
with the campaign's own measurement of the same GPU on a different kernel family
(bf16 MoE gemm at M=128: 815 GB/s, `gfx90a-kernels/BENCH-REPORT.md`).

So at c=1 the bucket is **45 % floor, 55 % streaming**, and the streaming half is
already close to what this GPU gives a weight-streamed GEMM. The floor is the
largest *recoverable* term; past it, a better kernel can only win back the
families that stream below 600 GB/s (`hc.up`, `shared_expert.down`, `mlp.gate`,
`in_proj_ba`), and the rest of the road needs fewer bytes or fewer dispatches.

### 3.3 The c=8 cliff (the largest single number in this file)

Same trace, c=8 window: the bucket is **12.258 ms** (`SERVING-PROFILE.md` §3,
which is the number to quote: `analyze_dense.py` finds ~524 GEMM dispatches per
step there against 444 at c=1, and ~80 of those I could not attribute to a
module — so the dispatch total is not comparable across concurrencies, while the
weights are the same modules). `analyze_dense.py inventory` names them:
`MT32x32x64` 3.596 ms / 169.8 calls, `MT64x16x64` 2.966 / 128.5,
`MT64x64x32` 2.752 / 42.5, `MT128x16x64` 1.396 / 87, `MT16x64x64` 1.119 / 42.5,
plus the `SB_…PostGSU8/16` split-K solutions of the tiny shapes and `lm_head`
0.562. None of the `Cijk_Alik_Bljk` / `Ailk_Bljk` solutions carries a
global-split marker, and split-K divides K across workgroups without re-reading
a weight element, so there is no traffic amplification to blame. The same
2.728 GB therefore cost **3.1× more per byte** at n = 8:

| | bytes/step | dense linear | achieved |
|---|---:|---:|---:|
| c=1 (`wvSplitK`) | 2.728 GB | 3.986 ms | 684 GB/s |
| c=8 (`hipBLASLt` Tensile) | 2.728 GB | 12.258 ms | **223 GB/s** |

`lm_head` is the internal control *on the same step*: 904 GB/s at c=8, 1030 GB/s
at c=1, because it is the one shape big enough for any kernel to stream well.
Everything else at c=8 runs at **190 GB/s** (2.220 GB in 11.70 ms). The cliff is
the kernel choice, not the hardware.

### 3.4 … and it is not the token count either

At c=8 the kernel time per step is 26.86 ms for a 22.61 ms wall step, and the
dense bucket is 45.6 % of it. If the dense bucket were served at c=1's per-byte
rate it would cost 3.99 ms — so **~8.3 ms of the c=8 step is pure kernel
inefficiency**, not work the model asked for.

### 3.5 The two arms pay this path identically (measured)

Whole-serve traces of the previous night, `wvSplitK` only, per decode step
(`_gumbel_sample_kernel` as the step boundary):

| arm | dispatches/step | ms/step | mean |
|---|---:|---:|---:|
| BF16 (`serve-bf16-interactivity_kernel_trace.csv`) | 435.4 | 3.977 | 9.13 µs |
| W4A8 (`serve-w4a8-interactivity_kernel_trace.csv`) | 434.8 | 3.946 | 9.08 µs |

0.8 % apart. **Therefore any improvement to the bf16 dense path helps both arms
equally** — this is the fact that corrects §6 of `SERVING-PROFILE.md` (§7
below).

---

## 4. What the bandwidth is being spent on

| consumer | MB/step | share of bytes |
|---|---:|---:|
| GDN projections (`in_proj_qkvz`, `out_proj`, `in_proj_ba`) | 1010.6 | 37.0 % |
| hyper-connection (inject + up + mixer, 162 dispatches) | 700.4 | 25.7 % |
| `lm_head` | 508.6 | 18.6 % |
| QSA projections + indexer | 298.8 | 11.0 % |
| shared expert + router (`gate`) + `shared_expert_gate` | 167.9 | 6.2 % |
| `ple.kv_proj` | 41.9 | 1.5 % |

Nothing here is redundant: every bf16 weight is read once per step, and at c=1
there is no reuse to exploit. The four ways to reduce the cost are therefore
(a) read fewer bytes per step (quantise), (b) read them in fewer, better-shaped
launches (merge, better kernel), (c) shrink the per-dispatch floor, (d) change
what the model must read — which is a model-level decision, not this file's
business.

---

## 5. The levers, priced

Every number below comes from one model, stated once so it can be attacked:

> `t = n_dispatch × fixed_cost + bytes / BW`, calibrated on the measured step
> (fixed 4.0 µs, 1235 GB/s → 444 × 4.0 µs + 2.728 GB / 1235 = 3.99 ms, matching
> the measured 3.986), then re-run with the fixed cost a leaner kernel could
> reach (1.8 µs) and with fewer bytes per weight. Compute is ignored: at c=8 the
> whole bucket is 21.8 GFLOP, 0.12 ms against the MI210's 181 TFLOPs bf16
> (AMD spec). **These are projections, not measurements — NON VÉRIFIÉ.** The
> lean-kernel scenarios keep today's 1235 GB/s, which is what keeps them honest:
> they do not assume a streaming improvement that has not been measured.

`analyze_dense.py accounting` prints this model; its three knobs are independent
and roughly additive — **bytes/weight** (2 → 1 → 0.5), **fixed cost**
(4.0 → 1.8 µs), **dispatch count** (444 → ~404 if the same-input linears merge):

| scenario | c=1 dense | vs today |
|---|---:|---:|
| today (2.0 B/w, 4.0 µs) | 3.99 ms | — |
| L1 lean bf16 (2.0 B/w, 1.8 µs) | **3.01 ms** | −0.98 (−25 % of the bucket) |
| L1 + L2 int8 (1.0 B/w, 1.8 µs) | **1.90 ms** | −2.09 (−52 %) |
| L1 + L2 int4 (0.5 B/w, 1.8 µs) | **1.35 ms** | −2.63 (−66 %) |
| L2 int8 only (1.0 B/w, 4.0 µs) | 2.88 ms | −1.11 (−28 %) |
| L2 int4 only (0.5 B/w, 4.0 µs) | 2.33 ms | −1.66 (−42 %) |

**On the "a linear 2× faster ≈ +14-23 % of the step" rule of thumb.** The
arithmetic holds — 3.986 → 1.99 ms saves 2.0 ms, 15 % of the 13.40 ms c=1
step — and at c=1 that is **not reachable with a bf16 kernel**: the floor alone
is 1.78 ms, and even at the hardware's peak 1.6 TB/s a 1.8 µs kernel lands at
2.50 ms (1.6×). At c=8 the same 2× is reached with room to spare
(12.258 → 6.1 ms, against a 3.01 ms model). A 2× linear at c=1 needs the bytes
to shrink, i.e. L2.

### 5.1 L1 — a dense weight-streamed GEMM for gfx90a, n = 1…64 (recommended)

**What it is.** One HIP kernel in `gfx90a-kernels`, routed from
`rocm_unquantized_gemm_impl` in place of `F.linear` for 6 ≤ n ≤ 64 first, then
in place of `wvSplitK` for n ≤ 5 where it wins. Design constraints the data
imposes:

* one code path per shape class, chosen by (M, K, n), not one tile for all:
  `M ≤ 416` needs column-parallel work with a K split *and* a low-cost
  reduction (the current 64-lane K split is what caps `hc.up` at 460 GB/s);
  `K ≤ 512` needs a form that does not pay a warp reduction per 512 B of
  weight; `M ≥ 2048, K ≥ 1024` is the classic tiled K-loop the current kernel
  already runs at 74 % of peak;
* a fixed cost well under the current 4 µs: no 64 KB LDS reservation, grid
  sized to the work rather than pinned at 104 workgroups;
* n as a compile-time parameter 1…8 and a tile-M loop above, so that c=6…64
  stops falling off the cliff. This is the only part of the bucket where the
  model predicts a 4× speedup (12.258 → 3.01 ms) rather than 1.3×.

**Projected gain** (model, §5):

| | c=1 | c=8 |
|---|---|---|
| dense linear | 3.986 → **3.01 ms** (−0.98, −25 % of the bucket) | 12.258 → **3.01 ms** (−9.25) |
| step | 13.40 → **12.42 ms** (−7.3 %) | 22.61 → **~13-15 ms** (×1.5) |

The c=1 gain is modest by construction: 45 % of the bucket is a floor that only
falls to 1.8 µs per dispatch, not to zero. The c=8 column is bounded below by
the rest of the step and above by the measured kernel time; it assumes the
remaining buckets do not become the critical path, which they do not (MoE
6.5 ms, attention 3.4 ms, all-reduce 1.1 ms).

**Cost.** One kernel + one dispatcher patch + a per-shape microbenchmark. **No
checkpoint change, no accuracy risk, no numerics change beyond summation order**
(which the doctrine already accepts). It is the cheapest item in this file.

**Risk.** At n ≤ 5 it has to beat a kernel that is already the best available on
gfx90a at those shapes (aiter's own MI210 tuning). The honest order is
**n ≥ 6 first** — where there is nothing to beat — then n ≤ 5 shape by shape,
keeping `wvSplitK` for every shape the new kernel does not win.

### 5.2 L2 — quantise the dense linears (int8, then int4)

**What it is.** Store the 2.728 GB of bf16 weights at 1 byte (int8, per-channel
weight × per-token activation) or 0.5 (int4, group-wise). This is the same
treatment the routed experts already have.

**Projected gain.** On top of L1: int8 3.01 → **1.90 ms** (−1.11); int4 →
**1.35 ms** (−1.66). Without L1, keeping today's 4 µs floor: int8 **2.88 ms**
(−1.11), int4 **2.33 ms** (−1.66). At c=8 the arithmetic of halving or
quartering the bytes is the same, and measured against today's 12.258 ms it is
worth more, not less — ~−6 ms for int8 — because that path is already 5× off its
own streaming rate, so the bytes are what it pays for.

**Cost, and why it is not free:**

* **There is no gfx90a int8 or int4 skinny kernel to route to.** `wvSplitK_int8`
  (N ≤ 5) and `wvSplitK_int4_g` (N ≤ 8) exist in this tree, but both refuse the
  part at run time — `TORCH_CHECK(on_gfx1x(), "wvSplitK_int8 supports
  gfx11/gfx12 only")` (`skinny_gemms_int8.cuh:228`) — and neither kernel has a
  CDNA2 body: their device code is guarded by `__GFX11__`/`__GFX12__`
  (`skinny_gemms_int4.cuh:18-31`), and their only callers are the RDNA
  `w8a16`/`w4a16` methods. `wvSplitKQ` is fp8 — excluded on gfx90a by the
  2026-12-02 decision. So L2 also means **writing a kernel** (this one wants
  int8 MFMA, i.e. a different kernel from L1, not a flag on it).
* **The checkpoint is raw bf16** (`quantization_config` absent from
  `Qwen/Qwen4-35B-A3B`), so either an offline quantisation pass or the fork's
  existing online machinery (`Int8PtpcOnlineLinearMethod`, used by DS4.1) has to
  produce the weights.
* **Accuracy risk is concentrated in one place.** 26 % of the bytes and 162 of
  the 444 dispatches are the hyper-connection: its `up` GEMM reconstructs the
  residual stream (`hc_count × hidden` = 8192 rows from a 256-wide low-rank
  code). Quantising the *routed-expert* weights is what the campaign already
  does; quantising a residual-stream mixer is a different risk class and needs
  its own gate (task-level coherence, per the doctrine: performance + end-to-end
  coherence, not bit-parity).
* It is the only lever whose gain **also closes the W4A8-vs-BF16 c=1 gap**
  (§7), because BF16 keeps bf16 dense weights whichever way the experts are
  stored.

### 5.3 L3 — merge same-input linears (−80 dispatches)

Three groups share their activation and could be one GEMM each: `mlp.gate` +
`shared_expert_gate` (both read the block input, M 256 + 1 = 257 → one
`[2048, 257]` weight, −40 dispatches), `gdn.in_proj_qkvz` + `in_proj_ba` (M 6144
+ 32, −30), `qsa.qkv_proj` + `index_qk_proj` (M 4608 + 640, −10).

**Gain.** 80 × 4.0 µs = **0.32 ms** at the current floor (and 80 × 1.8 = 0.14 ms
once L1 lands). It also removes 70 of the 191 shape-starved dispatches
(`shared_expert_gate` and `in_proj_ba` disappear; the router's own 40 survive as
one half of the merged GEMM).

**Cost.** A checkpoint sidecar carrying the packed weights (the tree already has
this pattern: `_EXTRA_WEIGHTS_MAPPER` packs `input_mix_weight_down` +
`block_inject_weight` into one `MergedColumnParallelLinear`). The merged
sharding has to be made uniform first — `index_qk_proj` is replicated today
while `qkv_proj` is column-parallel. Loader work, no precision risk.

### 5.4 L4 — graphs, launch overhead, scheduling: nothing

`SERVING-PROFILE.md` §6.5 measured 96 % occupancy, 0.54 ms/step of non-kernel
time and a largest gap of 0.20 ms in 60 steps. This file's per-dispatch floor is
*inside* the kernels (4.00 µs of measured duration for a 4 kB read), so it is not
recoverable by launching differently — only by dispatching fewer, or better,
kernels. Nothing to win there.

---

## 6. Recommendation

**The two regimes do not rank the levers the same way, and that is the decision
this file asks for.** At c=8 the kernel is the larger lever by a factor of 1.5
(−9.25 ms of a 22.61 ms step, ×1.5 throughput, no accuracy risk), with
quantisation second at ~−6 ms, and the two compose (12.258 → 1.90 ms with int8,
i.e. −10.4 ms). At c=1 the kernel is worth −0.98 ms (−7.3 %) and the
*quantisation* is worth more (−1.11 with int8, −1.66 with int4).

For a first build, **L1 with the gfx90a dispatcher routing `6 ≤ n ≤ 64` to
`kernel/dense_gemm_bf16.hip` in `gfx90a-kernels`**, then extend it down to
n = 1…5 shape by shape against `wvSplitK`, then evaluate L2 and L3 on the
measured result. Why this order, in one line each:

* it is where the biggest measured inefficiency sits (223 GB/s of 1.6 TB/s at
  c=8, against 904 GB/s for `lm_head` on the same step);
* it needs no accuracy decision, no checkpoint, and no new dtype;
* it is arm-agnostic, so it does not depend on which arm the operator serves;
* L2 needs a kernel of its own whatever happens, and an int8 kernel is easier to
  design on top of a bf16 kernel that already streams than beside one that does
  not; L3 is an order of magnitude smaller.

**Phase 2, step 0 is a measurement, and it is the gate for everything else:** a
microbenchmark in a `gpu-test` session of the 16 shape families of §1 at
n = 1, 2, 4, 8, 16, 32, comparing the implementations already present in the
image (`ops.wvSplitK`, `F.linear`, `aiter.gemm_a16w16`) and reporting GB/s and
µs per shape. That benchmark (a) re-measures the shipped path outside the
profiler, (b) says which shapes already have a better implementation available
than the dispatcher chooses, and (c) sets the target the new kernel must beat.
It costs one session and no build. **If `F.linear` already beats `wvSplitK` on
some shapes at n = 1, the first fix is a one-line dispatcher change, not a
kernel** — that possibility is not excluded by anything measured so far and is
the cheapest thing in this file to test.

**What it requires, concretely.**

* In `gfx90a-kernels` (read-only for this phase; sub-386 owns the repo's remote
  and submodule wiring): `kernel/dense_gemm_bf16.hip` following the existing
  convention (standalone HIP, CPU reference + GPU self-test in the same file,
  `scripts/build.sh` cross-compiling for gfx90a in the ROCm container,
  `scripts/make-*-session.py` + `sessions/*.toml` for the GPU session,
  `DENSE-GEMM-REPORT.md` for the measurement). Shapes to cover are §1's table
  verbatim — no invented shapes, and the three non-obvious ones (272, 4608,
  10240) come with their line references above.
* In this tree: a `csrc/rocm/skinny_gemms_dense.cu` (or a new op) exposing the
  kernel, and one branch in `rocm_unquantized_gemm_impl` gated on `6 ≤ n ≤ 64`
  first. The dispatcher is the only production file touched, and the A/B is one
  environment variable, like `VLLM_ROCM_USE_SKINNY_GEMM`.
* Verification, per the doctrine: the kernel must be proven *used* in serving
  (its own dispatch counter / a `rocprofv3` name in the trace), not merely
  enabled, and the A/B must come from one serving session with both arms in the
  same chart.

**Coordination.** sub-386 is standing up the kernel repo (remote, submodule,
build); this phase touched nothing there. The natural split afterwards is one
kernel file per owner on the same skeleton, and the dispatcher patch is a
separate commit from the kernel so it can be reverted alone.

---

## 7. Corrections to `SERVING-PROFILE.md`

Recorded because each of them changes how the dense bucket should be read:

1. **"442.7 dispatches" is 444**, and it is not 442 tiny GEMMs: `lm_head` is one
   dispatch of 494 µs (12.4 % of the bucket), `ple.kv_proj` another (34 µs), and
   the other 442 average 7.8 µs (largest 25.2 MB, smallest 2 kB).
2. **The c=1 bucket is vLLM's own `wvSplitK`, not hipBLASLt.** hipBLASLt appears
   from n = 5 for the 443 modules other than `lm_head` (and from n = 2 for
   `lm_head`, whose weight trips the skinny cap). The consequence is not
   cosmetic: the mechanism named in §6.1 ("weight-bandwidth-bound … part of each
   9 µs call is launch and tail") is right, but the kernel to replace is
   `wvSplitK_hf_sml_`, and the *reason* the small shapes cannot be fixed by
   bandwidth alone is its 64 KB-LDS, one-workgroup-per-CU design.
3. **"The same int4 treatment … is the only way the 0.81× ever becomes ≥ 1.0×"
   holds only against the *unchanged* BF16 arm.** The dense path is measured
   identical in both arms (§3.5, 0.8 % apart), so a better dense kernel is
   shared and the ratio does not close with it. With L1 on both arms and int8 on
   W4A8 only, the modelled c=1 step goes 11.77 → 9.68 against BF16's
   9.35 → 8.37 ms, i.e. **~0.87×, not ≥ 1.0×** (int4 instead of int8: ~0.92×).
   Closing the gap fully needs the W4A8 arm to shed more than the BF16 arm does
   (int4 dense *and* the wrapper work of `SERVING-PROFILE.md` §6.2). NON
   VÉRIFIÉ: both columns are the model of §5, not a measurement.
4. **The c=8 number is 7× off the roofline**, not 2.3× like the c=1 bucket: the
   same 2.728 GB cost 3.986 ms at c=1 and 12.258 ms at c=8, i.e. 684 GB/s
   against 223 GB/s (§3.3). The 45.6 % share is the right weight to put on it;
   the headroom behind that share is three times larger than the c=1 reading
   suggests.

---

## 8. Open questions for the operator

1. **Which concurrency is the target?** At c=8 the dense lever is −9.25 ms of a
   22.61 ms step (×1.5 on the step, and it touches nothing else); at c=1 it is
   −7.3 %, and it is the int8/int4 dense lever that is worth more there. A
   kernel built for n ≤ 64 covers both, and the c=8 half is where the larger
   share of the headroom sits — the two regimes point at different first
   builds.
2. **Does `lm_head` stay in scope?** 508.6 MB/step, 19 % of the bytes, already
   at 1030 GB/s: it is the bucket's largest single object and the one with the
   least headroom. Any change to it (quantised head) is a checkpoint decision,
   not a kernel one, and the lever proposed here leaves it untouched.
3. **Quantise the hyper-connection?** It is 26 % of the bytes and 162 of 444
   dispatches, and it is a residual-stream mixer, not a projection. That is a
   model-fidelity question, not a kernel one, and it is the accuracy risk that
   L2 carries.
4. **Is the `n == 5` exclusion on gfx90a still wanted?** It is a deliberate
   measured choice (`utils.py:576-590`, a wvSplitK n=5 shard pathology). A new
   kernel that handles n = 5 well would remove a cliff that currently drops the
   whole bucket to hipBLASLt for exactly one concurrency level.
5. **Where does the dense kernel live and who owns the dispatch patch?**
   `gfx90a-kernels/kernel/` is the operator's stated home for it; the dispatcher
   branch lives in this fork, so the two repos must be versioned together (the
   image tag pins both).

---

## 9. Evidence and repro

* Tool: `tools/w4a8-prof/analyze_dense.py`
  * `inventory TRACE CLIENT` — kernel inventory of the window;
  * `per-step TRACE CLIENT` — the 444/191/253 split and the ordering assertion;
  * `sequence TRACE CLIENT --limit 400` — dispatch order with names, for the
    position-to-module mapping of §3.1;
  * `accounting` — §1's table and the §3.2/§5 model, no trace needed.
* Trace: `~/.local/share/w4a8-prof-evidence/w4a8-prof-6/trace-trace/gpu-test-w4a8-prof-6-zzrzn/2286_kernel_trace.csv`
  (rank 0, 874 368 dispatches lifetime), clients
  `…/w4a8-prof-6/client-trace-{c1,c8}.json`.
* Cross-arm: `~/.local/share/w4a8-prof-evidence/crosscheck-dec9/serve-{bf16,w4a8}-interactivity_kernel_trace.csv`
  (previous night's wheel `05ebd35c43`; the dense path has not changed since).
* Config: `https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json`
  (fetched 2026-12-11); quantisation census `serve-base.log:95-102`.
* GPU spec: `https://www.amd.com/en/products/accelerators/instinct/mi200/mi210.html`
  (104 CUs, HBM2e 4096-bit 1.6 GHz, peak memory bandwidth 1.6 TB/s, 181 TFLOPs
  bf16).

---

## Glossary

* **bf16** — bfloat16, 2 bytes per weight.
* **CDNA2 / gfx90a** — AMD's GPU architecture and ISA name; the MI210 is a
  gfx90a part.
* **CU** — compute unit (104 on the MI210); a *wave* is 64 lanes on this ISA.
* **dense linear** — a plain (non-MoE) `y = xWᵀ` projection: here the attention,
  hyper-connection, shared-expert, router and `lm_head` weights.
* **FLOP / MAC** — floating-point operation; multiply-accumulate (one MAC = 2
  FLOP).
* **GDN** — Gated Delta Net, the linear-attention layer type (30 of the 40
  layers).
* **hipBLASLt / Tensile** — AMD's tuned GEMM library and the code generator it
  uses; the `Cijk_Alik_Bljk_…` kernel names in the trace are its Tensile
  solutions.
* **HBM / L2 / LDS** — the GPU's high-bandwidth memory (1.6 TB/s peak on the
  MI210) / its second-level cache / the per-CU local data share (64 KB on
  gfx90a).
* **hyper-connection (HC)** — Qwen4-Exp's residual-stream scheme: `hc_count` = 4
  parallel streams of `hidden` = 2048, mixed through a 256-wide low-rank code,
  hence `hyper_hidden` = 8192.
* **inductor** — PyTorch's compile backend; the `triton_poi_fused_*` kernels.
* **int4 / int8 / W4A8** — 4-bit / 8-bit integer weights; W4A8 = int4 weights
  with int8 activations, the format of the routed experts.
* **`lm_head`** — the final vocabulary projection, weight [248320, 2048],
  sharded to [124160, 2048] per rank at TP=2.
* **MFMA** — matrix fused multiply-add, the CDNA2 matrix instruction.
* **MoE** — mixture of experts; here 256 routed experts, top-8, plus one shared
  expert.
* **PLE** — the per-layer embedding block (`ple_layer.py`), on layer 1 only: an
  embedding, a conv and a gate that add into the residual stream.
* **QSA** — Qwen Sparse Attention, the full-attention layer type (10 layers),
  with a 4-head sparse indexer.
* **skinny GEMM** — a GEMM whose one dimension is tiny (here 1-8 token rows);
  the regime where ordinary tiled GEMMs lose most of the bandwidth (measured
  here: 223 GB/s of 1.6 TB/s at n = 8).
* **TP** — tensor parallelism (2 on this serving): column-parallel weights are
  split along their output rows, row-parallel ones along their input columns.
* **wvSplitK** — the wave-split-K skinny GEMM kernel in this tree
  (`csrc/rocm/skinny_gemms.cuh`), the subject of §2.
