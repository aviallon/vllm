# Attribution of the four copy/memset kernels in a c=8 decode step

Qwen4-35B-A3B-W4A8 (hidden 2048, MoE intermediate 512, 256 experts, top-8, 40
layers: 30 Gated Delta Net linear attention + 10 QSA indexed attention, 2
GatedResidual hyper-connection modules per layer), TP=2 on 2xMI210 / gfx90a,
decode under `cudagraph_mode=FULL_DECODE_ONLY`.

Read-only reconnaissance. No GPU was run and nothing was measured here; every
count below comes from the trace already in the tree
(`research/w4a8-c8-band/evidence-c8-prof-1/`) or from reading the code.

---

## 0. Two denominators, and a correction to the brief's numbers

The brief's numbers are the `n/step` column of
`evidence-c8-prof-1/dense-inv-c8.txt`, which divides by **30** (the window's
`keep` argument) while the window actually spans **31.24** decode steps: the
window is sized `30 x ITL_p50` and the c=8 ITL has a tail (p50 17.2 ms, mean
18.9 ms). Anchoring on the MoE GEMM, whose per-step value is not in doubt (one
launch per layer, 40 layers), gives the scale factor:

```
moe_gemm_w4a8_kernel<16, 1, 4, 64, 0, 1, 64, 0>   41.7 (printed)  ->  40.0 (true)   factor 1.0425
```

`REPORT.md` §1.1 of the same directory reaches the same conclusion independently
(it normalises by the **34** counted `_gumbel_sample_kernel` launches, one per
step, "which also makes the per-layer counts land on exact integers (40.0/step
for every per-layer kernel)").

| kernel | printed n/step (÷30) | normalised | integer, per step | us/call in trace | check (n x us) |
|---|---:|---:|---:|---:|---:|
| `__amd_rocclr_fillBufferUnAligned` | 83.3 | 79.9 | **80** = 2 x 40 | 4.21 | 0.337 ms (report: 0.338) |
| `__amd_rocclr_copyBuffer` | 59.4 | 57.0 | **57** | 3.63 | 0.207 ms (report: 0.203) |
| `vectorized_elementwise_kernel<4, bfloat16_copy_kernel_cuda>` | 43.0 | 41.3 | **41 (+/-1)** | 4.26 | 0.175 ms (report: 0.174) |
| `elementwise_kernel_manual_unroll<128, 8, gpu_kernel_impl_nocast<...>>` | 41.6 | 39.9 | **40** = 1 x 40 layers | 9.20 | 0.368 ms (report 0.383) |

The brief's `fillBuffer` figure (84.3) is the printed value of
`_hc_gate_mix_kernel` / `_hc_silu_kernel` in the same file, not of
`fillBufferUnAligned` (83.3). The arithmetic below is unaffected: 2 x 41.7
printed = 83.4, against 83.3 measured.

---

## 1. `__amd_rocclr_fillBufferUnAligned` — 80 launches/step

**Attribution: the two `hipMemsetAsync` of the MoE op's NON-FUSED prep path.
2 per call x 40 calls = 80.**

| # | site | code | launches/step |
|---|---|---|---:|
| 1 | `csrc/rocm/moe_w4a8_gfx90a.cu:516` | `W4A8_GFX90A_CHECK(hipMemsetAsync(d_counts, 0, static_cast<size_t>(E) * 4, stream));` | 40 |
| 2 | `csrc/rocm/moe_w4a8_gfx90a.cu:590-592` | `if (!separate && !prep_fused) W4A8_GFX90A_CHECK(hipMemsetAsync(d_out, 0, static_cast<size_t>(n_zero) * 4, stream));` | 40 |

Why this and nothing else:

* **Arithmetic that closes to zero.** 83.3 printed = exactly 2 x the MoE launch
  count (41.7). No other candidate in the step has a 2:1 relation with the MoE
  call count.
* **The c=1 control in the SAME trace removes them completely.** `step-c1.txt`
  and `step-c8.txt` are two windows of one trace (both cite "of 885720" rows).
  At c=1 `moe_prep_decode_kernel<__hip_bfloat16>` is on the wire (39.2 printed)
  and `__amd_rocclr_fillBufferUnAligned` **has zero launches in the window**.
  The prep kernel's own comment (`:487-494`) says it "replaces memset + hist +
  schedule + scatter + act_quant + memset, i.e. six dependent launches", and it
  receives `n_zero` (`:512`) precisely to do memset #2 in-kernel.
* **`tensor.zero_()` is NOT in this bucket.** In the same trace, `zero_()` shows
  up as its own ATen kernel: `vectorized_elementwise_kernel<8,
  FillFunctor<c10::BFloat16>>` at 10.4 printed (= 10.0/step, one per QSA layer,
  `vllm/models/qwen4_exp/amd/qsa.py:426`) and `FillFunctor<int>` at 3.9 (= 4/step,
  the `Qwen4ExpModelState` fills). Because those are accounted for separately and
  `fillBuffer` still closes exactly to 2 x MoE, `fillBufferUnAligned` in this
  trace is `hipMemset` only.

Shapes and dtypes, and how they were determined (all from the C++ header block
`:221-236` and the offset computation `:200-216`):

* `d_counts` — `E x 4 B`, one `int` per expert. `E = w13_scale.size(0)` = **256**
  (the router kernel in the same trace is `topkGating<8, 256, 4, 16, 64, ...>`,
  i.e. 8-of-256, so expert parallelism is not splitting the table). 1 KiB.
* `d_out` — `n_zero = M * K` (`:437`, since `direct_out` is false). `M = 8`
  tokens, `K = 2048` hidden, fp32: **64 KiB**, the accumulator that the gemm2
  epilogue atomically accumulates into.
* `M = 8` is established three ways: `total = M x topk = 64`; `total > 32` is
  required for the prep to be non-fused at c=8 while it is fused at c=1; and
  `dense_gemm_n_kernel` is on the wire (Path N requires
  `6 <= n <= 8`, `vllm/model_executor/layers/utils.py:52-53`).

Dependency class:

1. `d_counts` — **(c) scratch clear.** Pure histogram counters for the ragged
   schedule; nothing reads them before the histogram increments them.
2. `d_out` — **(c) scratch clear** of an atomic target. The zero is a real
   requirement of `atomicAdd`, not a defensive clear, but it is a clear of a
   scratch buffer and the producer launch owns it.

**Verdict: ELIMINABLE, and already eliminated on this branch.** `prep_fused`
(`:495`) is `(chain & 2) && (E <= 256) && (total <= 64) && !separate`; at c=8
`total = 64` satisfies it, `chain` defaults to 7 (`:131`). Commit
**`c372553ea5 perf(rocm): fuse the MoE prep at batch 8, not only at batch 4`**
widened that band from 32 to 64 slots; the measured result is **-1.99 ms/step**
(ITL 20.31 -> 18.31 ms, +11.0 % tok/s/user) and the wave's own census requires
`moe_prep_decode_kernel` on the wire at M=8 "with
`moe_hist`/`moe_schedule`/`moe_scatter`/`moe_act_quant` gone".

Consequence for the brief's trace: a c=8 step that still shows 80
`fillBufferUnAligned` launches **is not the current branch** — it is an image
whose artifact carries `cmp $0x21` (33) at the band instead of `cmp $0x41` (65)
(`REPORT.md` §4.1). One-line check on any future trace: is
`moe_prep_decode_kernel` present? If yes, `fillBuffer` must be 0; if no, the
`VLLM_W4A8_FUSE_CHAIN` bit 1 is off or the batch exceeded 8 tokens.

---

## 2. `bfloat16_copy_kernel_cuda` — 41 launches/step (40 attributed)

**Attribution: the MoE op's fp32 -> bf16 accumulator cast. 1 per call x 40.**

| # | site | code | launches/step |
|---|---|---|---:|
| 1 | `csrc/rocm/moe_w4a8_gfx90a.cu:641-642` | `if (!direct_out) out.copy_(acc.view({M, K}));` | 40 |

Why it is this kernel and not a memcpy: the source is `acc`, a **flat fp32**
allocation of `M*K` (`:433`), and the destination is `out`, **bf16 [M, K]**. The
dtype changes, so PyTorch cannot use `cudaMemcpyAsync` and dispatches the copy
loop with the bf16-destination functor — which is exactly the symbol in the
trace. Corroboration from the c=1 window of the same trace: at c=1 `use_gemv &&
direct_out` is true (`moe_gemv_down_out_kernel` is on the wire) and
**`bfloat16_copy_kernel_cuda` has zero launches at all**. The only bf16-dst copy
in the step that disappears under `direct_out` is this one.

Shapes and dtypes: `acc` `[M*K]` fp32 viewed `[M, K]`; `out` `[M, K]` bf16;
`M = 8`, `K = 2048` (see §1 for how `M` and `E` were fixed). Determined from
`:429-437` (`direct_out`, `acc`, `n_zero`) plus the model config.

Why it cannot be avoided *as written* at c=8: `direct_out` requires `use_gemv`
(`:429`), and `use_gemv` is `(MOE_GEMV_M1 != 0) && (M <= 4) && (total <= 32) &&
!separate && gemv_shape` (`:376`). At `M = 8` it is false by construction.

The residual 1 launch/step (41.3 vs 40, inside the +/-1 of the window
arithmetic) is **NON ATTRIBUÉ**; see §6. Note `x32.copy_(x)` at `:468` is *not*
running — it is gated on fp32 input or on `!(chain & 1)` and writes fp32.

Dependency class: **(a) a real dependency** — the accumulator is fp32 and the
output dtype is bf16 — but it is a scratch-to-output cast that belongs in the
producer's epilogue.

**Verdict: FUSABLE into the gemm2 epilogue.** This is precisely what W1b already
did for the GEMV band: `moe_gemv_down_out_kernel` rounds the fp32 accumulator in
its own last-arriving block (`:593-601`, "the fp32->out copy node disappears").
The GEMM-band equivalent — round in the `dispatch_gemm<2>` EPI-2 epilogue (or in
`moe_reduce_kernel<float>` for the separate arm) — removes 40 launches and
0.183 ms/step. `direct_out` already allocates the 8-float arrival counter it
needs (`:433`, `n_zero` `+8`), and that counter's zero rides in the prep launch,
so no new memset appears.

---

## 3. `elementwise_kernel_manual_unroll<128, 8, gpu_kernel_impl_nocast<...>>` — 40 launches/step

**Attribution: the shared expert's output gate multiply.
1 per layer x 40 layers.**

| # | site | code | launches/step |
|---|---|---|---:|
| 1 | `vllm/model_executor/models/qwen3_moe.py:132` | `out = F.sigmoid(self.expert_gate(x)[0]) * out` | 40 |
| (alt) | `vllm/model_executor/models/qwen3_next.py:292` | `final_hidden_states += replicated_shared_output` | ruled out, see below |

Evidence chain:

* `Qwen4ExpSparseMoeBlock` (`vllm/models/qwen4_exp/amd/model.py:163`) inherits
  `Qwen3NextSparseMoeBlock.forward` (`qwen3_next.py:270-300`), whose shared
  expert is `Qwen3MoeMLP` (`qwen3_next.py:65`, an alias import of
  `qwen3_moe.Qwen3MoeMLP`). `Qwen3MoeMLP.forward` is `gate_up_proj` ->
  `SiluAndMul` -> `down_proj` -> `F.sigmoid(self.expert_gate(x)[0]) * out`.
* `nocast` means the op preserves dtype: a bf16 -> bf16 elementwise. `* out` is
  exactly that; `[M, 1] * [M, 2048]` broadcasts, dtype unchanged.
* The step shows the **sigmoid of the same line as a standalone ATen kernel**
  (`at::native::vectorized_elementwise_kernel<8, sigmoid_kernel_cuda>` at 41.6
  printed = 40/step). A standalone ATen `sigmoid` proves that region is *not*
  torch-compiled-and-fused: inductor would have fused `sigmoid * mul` into one
  `triton_poi_fused_*` symbol. So the matching `mul` is also an eager ATen
  kernel, and there is exactly one nocast ATen kernel per layer to be it.
* `qwen3_next.py:292` (`+=`, would be a *second* nocast ATen kernel per layer)
  is ruled out by the same count: only ONE nocast ATen symbol exists at 40/step.
  Consistent with `replicate_shared_expert` being false, so the shared expert
  runs inside the MoE runner and the block-level `+=` never executes — and with
  `cross_device_reduce_1stage` being exactly 2/layer (82/step: `o_proj` and
  `down_proj`), not 3.

Shape and dtype: two operands of `[8, 2048]` bf16 (8 tokens x 2048 hidden) and a
`[8, 1]` bf16 gate weight output, from `Qwen3MoeMLP.forward` and the config
(`shared_expert_intermediate_size > 0`; `Qwen4ExpSparseMoeBlock.__init__` sets
`n_shared_experts = 1`). 9.2 us/call for 32 KiB is launch/queue overhead, not
bandwidth — the same signature as `_hc_silu_kernel` at 4.2 us/call for `[8, 8]`.

Dependency class: **(a) a real dependency.**

**Verdict: FUSABLE into the shared expert's `down_proj` epilogue** (or into the
`SiluAndMul`/`maybe_fused_act_quant` chain as a scalar-per-row multiply folded in
its epilogue), removing 40 launches and 0.383 ms/step. The cheapest in-tree
version of the same win is to keep the gate as a `[M, 1]` factor and let the
down GEMM's epilogue apply it — the value is already computed one launch earlier
by `expert_gate(x)`. Folding `sigmoid` too (the `expert_gate` GEMM's epilogue)
recovers a further 40 launches and 0.221 ms/step, but that crosses into the
linear's epilogue and is a bigger change.

---

## 4. `__amd_rocclr_copyBuffer` — 57 launches/step: mostly NON ATTRIBUÉ

**Batch-invariant, so metadata/index copies, not activation copies.**
56.9/step at c=1 and 57.0/step at c=8 in the same trace — the count does not
follow the token count, so it is not per-token work.

Attributed so far (all once per step, all `int`/`int64`/same-dtype contiguous):

| # | site | code | launches/step |
|---|---|---|---:|
| 1 | `vllm/v1/worker/gpu/input_batch.py:278` | `input_batch.positions[:n].copy_(...)` | 1 |
| 2 | `vllm/v1/worker/gpu/model_runner.py:1730` | `block_table[:num_reqs, 0].copy_(state_slots)` | 1 |
| 3 | `vllm/v1/worker/gpu/sample/sampler.py:244` | `... .copy_(logits)` | 1 |
| 4 | `vllm/models/qwen4_exp/amd/model_state.py:78` | `context[:num_reqs].copy_(...)` (n-gram context, int32) | 1 |
| 5 | `vllm/models/qwen4_exp/amd/model_state.py:99` | `query_start_loc.copy_(...)` (int32) | 1 |
| 6 | `vllm/v1/worker/gpu/ubatch_utils.py:256` | `out.copy_(seq_lens[...])` | <=1 |

**~51 launches/step NON ATTRIBUÉ.** Leading hypothesis, stated as a hypothesis
and not as a finding: ~1 per layer (40) plus ~1 extra per QSA layer (10), i.e.
the per-layer index/state buffers of the 30 GDN and 10 QSA layers, plus the ~7
globals above. 40 + 10 + 7 = 57, which fits, but no single call site with that
count has been located in the code, so this is not yet an attribution.

Ruled out, with the reason (so this does not have to be re-derived):

* **Every `.contiguous()` in the decode path.** A `.contiguous()` on a
  non-contiguous source can never become a `cudaMemcpyAsync`; for bf16 output it
  becomes `bfloat16_copy_kernel_cuda` and for same-dtype contiguous input it is
  a no-op returning `self`. So `.contiguous()` cannot populate this bucket.
* **The QSA slot-mapping pairs** `out.fill_(PAD_SLOT_ID)` +
  `out[: slots.numel()].copy_(slots)`
  (`vllm/models/qwen4_exp/common/qsa_indexer.py:166-167` and `:197-198`): they
  live in `_build_qsa_metadata_torch`, while the module binds
  `build_qsa_metadata = build_qsa_metadata_triton if HAS_TRITON`
  (`common/qsa_indexer.py:613`), and the trace confirms the Triton one:
  `_build_qsa_metadata_kernel` is on the wire at ~2/step (2 cache types), not
  ~10.
* **The QSA attention path.** `vllm/models/qwen4_exp/amd/qsa.py` and
  `amd/ops/qsa.py` contain no `.copy_(` on the decode path at all (the only hit,
  `amd/qsa_indexer.py:410`, is the `metadata is None` fallback); the splitk
  output is written in place by `_qsa_merge_splitk_kernel`.
* **`rocm_unquantized_gemm_impl`** (`vllm/model_executor/layers/utils.py:517`).
  Its Path-N branch (`:586-604`) calls `ops.dense_gemm_bf16_gfx90a(x_view,
  weight)` and returns `out.view(...)`, and the C++ refuses non-contiguous
  operands (`csrc/rocm/dense_gemm_bf16_gfx90a.cu:276`). No copy. Its
  `x.reshape(-1, x.size(-1)).contiguous()` calls (`:572`, `:648`) sit on the gfx950-skinny and
  RDNA4-skinny branches, neither of which this run enters.
* **`torch.mm`/`matmul` fallbacks that allocate + copy**: none on the wire in
  either window.

Dependency class: unknown. Sizes would decide: a 64 KiB copy is an activation, a
few-hundred-byte one is an index tensor.

**Verdict: UNKNOWN, so MUST STAY until named.** The cheap decisive experiment is
`rocprofv3 --hip-trace` (or `--api-trace`) on the same window: `hipMemcpyAsync`
records carry the byte count and the calling API, so 57 anonymous memcpys
collapse to a handful of sizes and then to the tensors.

---

## 5. Ranked eliminations, by launches removed per c=8 step

| rank | lever | launches/step removed | ms/step | status |
|---|---|---:|---:|---|
| 1 | MoE prep fusion (`VLLM_W4A8_FUSE_CHAIN` bit 1, band `total <= 64`) | **240** (2 memset + hist + schedule + scatter + act_quant, 6 x 40, replaced by 1 x 40) | **-2.0** measured | **ALREADY LANDED** (`c372553ea5`); present only on a pre-band image |
| 2 | Move the fp32->bf16 accumulator cast into the gemm2 epilogue (GEMM-band twin of W1b's `moe_gemv_down_out_kernel`) | 40 | -0.183 | not done; the GEMV band already shows the shape of the fix |
| 3 | Fold the shared expert's `sigmoid(gate) * out` into the `down_proj` epilogue | 40 (or 80 with the sigmoid) | -0.383 (-0.604) | not done |
| 4 | Identify and remove the 51 unattributed `copyBuffer` launches | <=51 | <=0.19 | **NON ATTRIBUÉ**, needs `--hip-trace` |

For scale, the whole "copies and memsets" bucket is 0.983 ms/step / 229.8
launches printed (`REPORT.md` §2), i.e. 5.1 % of kernel time, of which ranks 1-3
above are the identifiable 2/3.

Bonus finding outside the four, because it is free and defensive: the QSA layer
zeroes its whole attention output before writing it —
`vllm/models/qwen4_exp/amd/qsa.py:426 output.zero_()` — which is
`FillFunctor<c10::BFloat16>` at 10 launches/step (0.048 ms). At c=8 all 8 rows
are real tokens, so every row it clears is overwritten; it is needed only for the
padded rows of a partial batch (the reason is spelled out at `:748-752`:
"padded rows must stay finite so they keep the zero output forward gives"). A
predicate on `num_tokens == output.shape[0]` removes it. Class **(b) defensive
zero of something already overwritten**.

---

## 6. NON ATTRIBUÉ

1. **~51 of the 57 `copyBuffer` launches/step** — see §4. Not guessed at.
2. **~1 launch/step of `bfloat16_copy_kernel_cuda`** beyond the 40 MoE casts
   (41.3 vs 40, inside the window's own +/-1 arithmetic uncertainty). The other
   bf16-destination copies in the tree are all cold paths: MTP
   (`amd/model.py:647`, `_mtp_hidden_buffer is None` with no drafter in this run
   — one `_gumbel_sample_kernel` per step proves no speculative decode), the PLE
   weight loader (`ple_layer.py:375`, load time), and the QSA npu/octave
   fallbacks (`amd/qsa.py:459`, not on this backend).
3. Whether the HC seam's own launch counts (`_hc_silu` / `_hc_gate_mix` at 84.3
   printed = ~81/step, `_hc_combine_norm` at 82.3 = ~79/step,
   `_grouped_gemma_rmsnorm` at 2/step) close exactly to `2 per layer` is outside
   this brief: they are ~1 launch off from 80 because the two `mix`-only sites
   (which norm but do not combine) and the final mixer do not pair up evenly.
   Recorded, not resolved.

---

## 7. Where to look first

* `csrc/rocm/moe_w4a8_gfx90a.cu:480-600` — the whole prep/accumulator-zero region
  (§9 and §2 both live here), then `:641` for the cast.
* `vllm/model_executor/models/qwen3_moe.py:126-134` — the shared expert's forward,
  the §3 launch pair.
* `research/w4a8-c8-band/evidence-c8-prof-1/step-c8.txt` against
  `step-c1.txt` — the c=1/c=8 differential is the strongest single instrument
  here: three of the four kernels vanish or change shape between the two, which
  is what pins them to `direct_out`, to the GEMV band and to the prep band.
