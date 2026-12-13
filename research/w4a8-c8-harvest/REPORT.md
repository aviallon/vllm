# c=8 micro-wins, one at a time: the blit nobody named, the gate nobody fused

Opérateur (2026-12-12): « les petites rivières font les grands fleuves : 0,5 ms
d'amélioration, ce n'est pas grand-chose, mais retirer 0,5 ms 50 fois sur quelque
chose qui en prend 50 s, ça fait un débit doublé. **Donc on prend même des
micro-améliorations.** » Reference arithmetic: an 18.078 ms step at 55.3
tok/s/user means every millisecond removed is **+5.8 %**.

Worktree `vllm-c8-harvest`, branch `c8-micro-win-harvest`, base `origin/gfx90a`
= `c37f716c68` (the code of `6842863e69`, i.e. the delivered `justai137` digest —
`git diff 6842863e69 c37f716c68 -- vllm csrc` is empty, verified). Qwen4-35B-A3B-W4A8,
TP=2 on 2×MI210, `gfx90a`, clocks locked (`STABLE_PEAK`, sclk 1700 / mclk 1600).

---

## 0. Verdict, first

| item | what it was | status | gain measured |
|---|---|---|---|
| **3 · the shared-expert gate** (`sigmoid`+`nocast`, 0.679 ms/step) | `qwen3_moe.py:132`: two ATen launches a layer, never fused because the region is not compiled | **fused into one Triton kernel** (`VLLM_ROWGATE_FUSION`), bit-identical | **−0.514 ms/step at c=8 (+2.83 %), −0.171 ms at c=1 (+1.75 %)**, §5 |
| 1 · `copyBuffer` (57 launches, 0.203 ms/step) | the MoE finalize's write-back, named by upstream's own code comment | **attributed**, one-condition patch (`VLLM_MOE_OUTPUT_ALIAS`) | 40 blits/step removed (census), wall **−0.10 ms at c=8 (inside the noise)**, −0.034 ms at c=1, §4/§5 |
| 4 · `bfloat16_copy` (0.174) | the MoE op's fp32→bf16 output cast, `moe_w4a8_gfx90a.cu:641`; folded into the GEMV at c=1 (`direct_out`), still a launch at c≥5 | **priced, not taken**: the fold lives in the vendored kernel's GEMM2 epilogue (sha-gated) | §6 |
| 2 · `_hc_combine_norm` (0.353) + AR (1.003) | AR → combine → RMSNorm, three launches, the AR output round-trips HBM | **mechanism found in-tree and unbranched**: `allreduce_rms_fusion.py` + `custom_all_reduce.cuh` (ours) | §7 (design, not measured) |

Cumulative, measured: **−0.514 ms/step demonstrated (row gate)**, and −0.099 ms
more with the alias whose census is exact but whose wall time is inside the
noise, i.e. **−0.61 ms/step of kernel work removed, of which 0.51 is wall time
this pod can prove**. Reference arithmetic: 18.31 ms → 17.80 ms is +2.9 %; at
c=8 that is **52.03 → 53.50 tok/s/user**, and c=1 moves 9.914 → 9.743 ms.

**The frame of the brief was wrong in one place, and that is the most useful
result here.** Two items were filed as "blocked on vendored/upstream GEMM
epilogues". Neither is: `sigmoid` and the bf16 `mul` are ATen kernels launched
from Python this fork owns (`qwen3_moe.py`), and the `copyBuffer` that nobody
could attribute is not in any kernel at all — it is a `torch.Tensor.copy_`
between two bf16 tensors, which torch turns into a `cudaMemcpyAsync`, which
rocclr turns into a blit kernel. A blit is invisible to a source grep and to a
GEMM-epilogue reading; what names it is the *dispatch neighbourhood* in the
trace, plus the fact that vLLM's own source says so.

---

## 1. The method, and the one instrument decision that mattered

* Every claim is a **paired** A/B inside one pod, one image, both arms back to
  back, ≥2 passes a form per arm; the arms differ by environment variables only.
* **Census both ways** per item: the new kernel on the wire *and* the old ones
  gone, from a `rocprofv3 --kernel-trace` serve of each side.
* Numerics: bit-exactness where the design promises it (the fused gate rounds
  the gate to its own dtype before the product, which is what the unfused chain
  materialises), asserted as equality, not as a tolerance.
* `aiperf` 0.14.0, F2a (c=8) and F1 (c=1); c=1 must not regress.
* Degeneracy battery n=1,4,8,16 ×2 reps, both arms.

The instrument decision: **no GPU was needed to attribute `copyBuffer`.** A
kernel census gives kernel names, counts and durations — not sizes, not callers.
The mistake that kept it "unknown" was reading "the count is invariant to
concurrency" as "so these are metadata copies"; a copy that happens *once per
layer* has an invariant count even when its size follows M. What closed it was
(a) the predecessor kernel on the same stream, and (b) the fact that vLLM's own
`modular_kernel.py` names `__amd_rocclr_copyBuffer` in a comment about its alias
gate.

---

## 2. The step, re-measured with a denominator that lands on integers

The existing `evidence-c8-prof-1/` tables divide by 30 while the window spans
31.24 steps. Normalising by the **34** counted `_gumbel_sample_kernel` launches
(the sampler, one per step) makes every per-layer count land on an integer,
which is the check that the window is cut right:

| kernel | printed (÷30) | normalised | integer/step | µs/call |
|---|---:|---:|---:|---:|
| `__amd_rocclr_copyBuffer` | 59.4 | 57.0 | **57** | 3.6 |
| `bfloat16_copy_kernel_cuda` | 43.0 | 41.3 | **41** | 4.2 |
| `sigmoid_kernel_cuda` (bf16) | 41.6 | 40.0 | **40** | 5.5 |
| `elementwise_kernel_manual_unroll<128,8,nocast<MulFunctor<BFloat16>>>` | 41.6 | 40.0 | **40** | 10.6 |
| `cross_device_reduce_1stage<bf16,2>` | 85.4 | 81.9 | **82** = 2×41 | 12.2 |
| `_hc_combine_norm_kernel` | 82.3 | 79.0 | **79** | 4.5 |

Reproducible: `tools/inventory_full.py` in this directory.

---

## 3. Item 1 — `copyBuffer`: the MoE finalize's write-back

### 3.1 What the trace said, before any code was read

For every one of the 1 924 blits in the c=8 window, the same-stream neighbours
(`tools/copybuffer_signatures.py`):

| n (of 34 steps) | n/step | grid | prev (−1) | next (+1) |
|---:|---:|---|---|---|
| 928 | 27.3 | 2048/512 | `bfloat16_copy_kernel_cuda` | `triton_poi_fused_add_all_reduce_2` |
| 320 | 9.4 | 2048/512 | `bfloat16_copy_kernel_cuda` | `triton_poi_fused_add_all_reduce_1` |
| 58 | 1.7 | 1536/512 | `bfloat16_copy_kernel_cuda` | `triton_poi_fused_add_all_reduce_2` |

— and the same analysis on the **c=1** window of the same trace gives the same
counts, with `moe_gemv_down_out_kernel` as the predecessor and **no**
`bfloat16_copy` in front of it:

| n (of 30 steps) | n/step | prev (−1) |
|---:|---:|---|
| 859 | 28.6 | `moe_gemv_down_out_kernel` |
| 297 | 9.9 | `moe_gemv_down_out_kernel` |

37–38 of the ~57 blits a step are therefore **one per MoE layer**, glued to the
MoE op's own output, and they exist at c=1 where the fp32→bf16 cast does not
(the `direct_out` fold at `csrc/rocm/moe_w4a8_gfx90a.cu:428-432` makes the down
GEMV round in its own launch). *The copy follows the MoE's output, not the cast.*

The remaining ~19 are metadata: the sampler's accepted-token scatter, the mamba
align/block-table chain, the QSA metadata, the PLE n-gram ids — all `grid=512`,
all a few hundred bytes.

### 3.2 The source

`vllm/model_executor/layers/fused_moe/topk_weight_and_reduce.py:74`, in
`TopKWeightAndReduceNoOP.apply`:

```python
        output.copy_(fused_expert_output, non_blocking=True)
```

Both operands are bf16, contiguous, same device ⇒ torch takes the
`cudaMemcpyAsync` path ⇒ rocclr's blit kernel (`__amd_rocclr_copyBuffer`). And
vLLM's own code says it, in `vllm/model_executor/layers/fused_moe/modular_kernel.py`
just above the alias it uses on CUDA:

```
        # If caller's output buffer already matches fused_out shape/dtype, alias
        # to skip the redundant copy in TopKWeightAndReduceNoOP.apply downstream.
        # This eliminates ~94% of __amd_rocclr_copyBuffer events (Copy 2 of the
        # double-copy MoE write-back path).
```

Our experts reach exactly that site: `Gfx90aW4A8Int8Experts` derives from
`TritonWNA16Experts` and inherits
`finalize_weight_and_reduce_impl() -> TopKWeightAndReduceNoOP()`
(`experts/triton_moe.py:262`), and its `apply()` writes the whole weighted,
reduced result into the `output` it is handed
(`experts/w4a8_hip_gfx90a_moe.py:145-163`) — the very property that makes the
write-back redundant.

### 3.3 Why the copy happened anyway: a gate that asks the wrong question

`modular_kernel.py:1527` (before this wave):

```python
        if current_platform.is_rocm():
            from vllm._aiter_ops import rocm_aiter_ops
            if use_output_alias and rocm_aiter_ops.is_fused_moe_enabled():
                fused_out = output_alias
        elif use_output_alias:
            fused_out = output_alias
```

On CUDA the alias is taken whenever the buffer matches. On ROCm it is taken only
when **AITER's fused MoE** is enabled — the only ROCm expert verified when that
gate was written. The property that actually makes the copy redundant is that
**the finalize is a no-op** (such an expert has already written the complete
result), not the identity of the kernel. Every non-AITER ROCm expert therefore
paid a write-back its own finalize says is unnecessary — including ours.

### 3.4 The patch (10 lines, no new kernel)

`modular_kernel.py`: the ROCm branch now also aliases when
`finalize_weight_and_reduce_impl()` is a `TopKWeightAndReduceNoOP`, behind
`VLLM_MOE_OUTPUT_ALIAS` (default **on**; `0` restores the write-back for the
A/B). The CUDA branch is untouched: its unconditional alias is unchanged
behaviour, and `use_output_alias`'s shape/dtype/contiguity checks are what
actually guard the aliasing (a non-NoOP finalize's `fused_out` is
`(m, topk, K)`, which does not match the caller's `(m, K)`).

Hip-trace is *not* needed: the source names itself, and the size question stops
mattering once the copy is redundant rather than relocated.

### 3.5 The attribution reproduces on another agent's trace

Worker `sub-428` re-ran the neighbourhood analysis on their own independent
c=8 control trace (`vllm-c8-fusion`, `research/w4a8-c8-fusion/evidence/copy-attribution.txt`)
and got **3 520 blits against 3 240 MoE calls** — 1:1, one copy per MoE call —
split exactly as this section predicts: 3 197 after `bfloat16_copy_kernel_cuda`
(the c=8 cast, then the copy) and 320 after `moe_gemv_down_out_kernel` (the
M ≤ 4 band, where `direct_out` folds the cast). Two independent traces, the same
signature.

They also flag a bucket this analysis must not absorb: over the trace's **whole
lifetime** (prefill and warmups included) the dominant predecessor is
`FillFunctor<BFloat16>` — 31 408 events, ~91 % of all blits — i.e. a
zero-then-copy pair, not a settle-on-write pair. That bucket is outside the
decode window analysed here (it does not appear in §3.1's signature table), and
the alias cannot touch it; naming it (candidate: the `output.zero_()` before
`output[:num_tokens].copy_(fp32_output)` at `vllm/models/qwen4_exp/amd/qsa.py`)
is a separate item. **A gain must not be claimed against 57 blits a step as if
all 57 were this one: 40 are, ~17 are not.**

---

## 4. Item 3 — the shared-expert gate: two launches into one

### 4.1 The site

`vllm/model_executor/models/qwen3_moe.py:132`:

```python
        if self.expert_gate is not None:
            out = F.sigmoid(self.expert_gate(x)[0]) * out
```

`Qwen4ExpSparseMoeBlock` inherits `Qwen3NextSparseMoeBlock`, whose shared expert
is `Qwen3MoeMLP` (aliased at `qwen3_next.py:65`), and every Qwen4 layer builds a
`shared_expert_gate` (`ReplicatedLinear(hidden, 1)`), so this line runs **once
per layer**: `sigmoid` on `[M, 1]` (5.5 µs) and a bf16 `mul` of `[M, 2048]`
against `[M, 1]` (10.6 µs).

Both are `at::native::*` kernels in the trace, not inductor triton kernels —
which is the proof that this region is **not** inside a compiled piece (inductor
would have emitted one `triton_poi_fused_sigmoid_mul`), and therefore that no
"vendored epilogue" blocks it. It is eager Python this fork owns.

### 4.2 The mechanism already existed

`vllm/kernels/triton/fused_sigmoid_gate_mul.py` already fuses
`x * sigmoid(gate)` — for the **per-element** gate of Qwen3.5's attention output
gate. The shared-expert gate is the **broadcast** case (one gate per row), so the
wave adds `fused_rowgate_sigmoid_mul` next to it rather than a new module.

Its numerics are **bit-identical by construction**: it rounds
`sigmoid(gate)` to the gate's own dtype before multiplying in fp32, because that
is exactly what the unfused chain materialises (`sigmoid` stores bf16, then
`MulFunctor<float>` computes and rounds). The test asserts `atol=rtol=0`, not a
tolerance.

### 4.3 Wiring and its guard

`Qwen3MoeMLP.forward` calls it; `VLLM_ROWGATE_FUSION` (default **on**) selects
the arm. The image's build gate refuses a tree where the op is defined but not
called **inside `Qwen3MoeMLP.forward`** — read with `ast`, not `grep`, and
without importing `vllm` (a GPU-less build container cannot: `platforms/rocm.py:217`
initialises torch.cuda at import).

---

## 5. Measurements — one image, one pod, four arms, one env var each

Image `v0.31.1rc0-056e421556-justai143` (thin overlay on the delivered
`6842863e69`/`justai137` digest, 4 Python files, identity gate: exactly those 4
differ). Session `c8harv-ab-3`, 2×MI210, clocks locked (sclk 1700 / mclk 1600
sampled every 5 s). Both arms of every pair inside one pod, back to back.
`aiperf` 0.14.0, F2a = isl 1024 / osl 256 / concurrency 8 / 32 requests / 8
warmup; F1 = concurrency 1 / 4 requests / 2 warmup. The arms differ only by
`VLLM_ROWGATE_FUSION` and `VLLM_MOE_OUTPUT_ALIAS`.

| arm | rowgate | alias | c=8 ITL ms (p1, p2 → mean) | c=8 tok/s/user | c=1 ITL ms (mean) | c=1 tok/s/user |
|---|---|---|---:|---:|---:|---:|
| `a0` control | 0 | 0 | 19.315, 19.192 → **19.254** | 52.03 | **9.9136** | 100.87 |
| `a1` rowgate | 1 | 0 | 18.947, 18.532 → **18.739** | **53.50** | **9.7427** | **102.64** |
| `a2` alias | 0 | 1 | 19.473, 18.835 → **19.154** | 52.33 | 9.8798 | 101.22 |
| `a3` both | 1 | 1 | 19.236, 18.932 → **19.084** | 52.52 | 9.8294 | 101.74 |

Paired differences against the control, both forms:

| item | c=8 ΔITL | c=8 Δ tok/s/user | c=1 ΔITL | c=1 Δ tok/s/user |
|---|---:|---:|---:|---:|
| **rowgate** (`a1−a0`) | **−0.514 ms (−2.67 %)** | **+2.83 %** | **−0.171 ms (−1.72 %)** | +1.75 % |
| alias (`a2−a0`) | −0.099 ms (−0.52 %) | +0.59 % | −0.034 ms (−0.34 %) | +0.34 % |
| both (`a3−a0`) | −0.170 ms (−0.88 %) | +0.94 % | −0.084 ms (−0.85 %) | +0.86 % |

**The within-arm pass-to-pass scatter at c=8 is 0.12-0.64 ms (0.6-3.3 %), mean
0.37 ms.** So:

* **the row gate is demonstrated**: −0.51 ms exceeds the scatter of both of its
  own arms (0.42 ms) and lands on the prediction (−0.5 ms from 40 × 12.6 µs),
  in both forms. **c=8: 52.03 → 53.50 tok/s/user.**
* **the alias is not demonstrated at c=8** (−0.10 ms, inside its own 0.64 ms
  scatter). At c=1 it is: −0.034 ms against a c=1 scatter of 0.010 ms (≈4σ of
  the within-arm spread, and c=1 is the tight form). Its *sign is inconsistent*
  between the two comparisons we can make (`a2−a0 = −0.10`, `a3−a1 = +0.35`),
  which is what "inside the noise" looks like — it is **reported as neutral at
  c=8, not as a gain**, and the profile's 0.203 ms/step for that kernel time was
  **overlapped work, not wall time** (§5.2).
* `a3` (both) is *worse* than `a1` (row gate alone) by 0.35 ms — again inside the
  scatter, but recorded because it is the direction that would be convenient to
  omit.

### 5.1 The census, both ways

Two traced serves (`rocprofv3 --kernel-trace`, `--log-level fatal`), whole
lifetime, both ranks:

| kernel | control (`pa0`) | both on (`pa12`) |
|---|---:|---:|
| `at::native::vectorized_elementwise_kernel<8, sigmoid_kernel_cuda>` | **22 600** | **absent** |
| `elementwise_kernel_manual_unroll<128,8,nocast<MulFunctor<BFloat16>>>` | **22 620** | **absent** |
| `_fused_rowgate_sigmoid_mul_kernel` (new) | absent | **22 600** |
| `__amd_rocclr_copyBuffer` | **68 071** | **45 471** |

Both halves of the doctrine are on the wire: the new kernel appears at *exactly*
the count of each kernel it replaces (22 600), both old kernels are gone, and the
blit count falls by **22 600 = exactly one blit per MoE call** — the alias's
claim, measured, and the reason it may stay even though its wall time is square
in the noise.

### 5.2 Why a removed kernel is not always a removed millisecond

The c=8 step carries 19.1 ms of kernel durations inside an 18.15 ms wall step
(two streams), i.e. ~1 ms of overlap. The 40 blits a step are 0.20 ms of *kernel
time* that partially overlaps the MoE GEMMs, so removing all 40 buys ~0.1 ms of
wall, not 0.20. The profile's attribution (0.203 ms/step) was correct as kernel
duration and wrong as wall — and that is the difference the A/B measures.

### 5.3 c=1, and the off-by-1.3 % the pod carries

The non-regression invariant is the c=1 ITL, not `tok/s/user` (which moves with
the prefix cache). This pod's **control** reads 9.914 ms, against the W3 image's
9.789 ms anchor — i.e. this pod runs the same kernels ~1.3 % slower than the
anchor pod, which is why only *paired* differences are quoted here. Against that
control, the row gate improves c=1 by 1.72 % (9.914 → 9.743) — the same 40
launches, at 4.3 µs each — and `a1`'s 9.743 is *below* the historical anchor, so
**c=1 does not regress; it improves**, and the 102.6 tok/s/user column agrees.

### 5.4 Numerics and the degeneracy battery

* **Bit-identical, not "within 1 ULP"**: `fused_rowgate_sigmoid_mul` returns the
  same bytes as `sigmoid(gate) * x` at M = 1,2,4,5,8,16,32 × 2 seeds, bf16,
  hidden 2048, `differing=0`. The kernel rounds the gate into its own dtype
  before the product because that is what the unfused chain materialises.
* **Degeneracy battery** (the W4A8 degen probe, `--mode stats`, ns = 1,4,8,16,
  2 reps): n=1 clean in all four arms (2/2); n=8 identical across arms (14-16 of
  16); n=16 28-29 of 32. **The arms are indistinguishable, and the n ≥ 4 misses
  are pre-existing** — the c=8-band REPORT §8.5 already recorded a full M=8
  batch decoding to garbage *on the anchor image*. Note on the denominator: the
  brief's "21-23 of 24" is a different battery (24 slots); this probe's
  denominator is 8 prompts a batch, so the two are not comparable and this run
  claims only "unchanged relative to its own control".

### 5.5 The harness defects this session found (two OOMKills, both mine)

1. `rocprofv3` without `--log-level fatal` writes a line per dispatch: the serve
   log reached **10.8 GB** and the session container was OOMKilled at 01:18.
2. `rocprofv3`'s parent **survives SIGTERM to its process group** and keeps its
   trace buffers (~270 MB a rank) inside the pod's cgroup; the *next* serve then
   OOMKilled the container at 01:59 while loading weights. The harness now kills
   it by full-path pid and **proves** it is gone (`PROFILER_GONE_AFTER=10s`)
   before anything else starts, and the traced serves run **last**.
3. A census arm after another serve also needs the *VRAM* to be free: a third
   OOM (CUDA-side, `Engine core initialization failed`) came from starting a
   traced serve while the previous serve's allocation was still resident. The
   wait-for-VRAM loop is now fatal, not silent.
4. `vram_released` as copied from the campaign checks `max()` over *every* device
   rocm-smi reports; on a node where another pod holds other cards that is
   always false. (Inside the session container only the granted cards are
   visible, so it does work — but the loop must be loud either way.)
5. `memory: "160Gi"` was raised from 94Gi to absorb the profiler's buffers; it
   occupies most of the Kueue `gpu-test` quota (256Gi), i.e. **this session
   shape guarantees no other session fits beside it**. That is the intent for a
   measurement window, and must not become the default.

---

## 6. Item 4 — the fp32→bf16 cast, priced and not taken

`csrc/rocm/moe_w4a8_gfx90a.cu:641`: `if (!direct_out) out.copy_(acc.view({M, K}))`.
At c≥5 the down GEMM writes an fp32 accumulator and a separate cast kernel moves
it to bf16 — 41 launches a step, 0.174 ms. `direct_out` already folds this into
the *GEMV's* last block for the c=1..4 band
(`src/rocm/moe_w4a8_gfx90a_kernel.hip`, the W1b path), so the mechanism is
proven; extending it to the GEMM band means a bf16 store in the vendored kernel's
GEMM2 epilogue, which is sha256-gated as the campaign artifact. **Priced at
−0.174 ms/step (−1.0 %) for a vendored-file change**, which is a decision for the
operator, not a worker's to take silently.

---

## 7. Item 2 — AR + combine + norm: the mechanism is in the tree and unbranched

Per layer the step runs `cross_device_reduce_1stage` (12.25 µs) → `_hc_combine_norm`
(4.47 µs) → …, so the AR's output is written to HBM and immediately re-read by
the combine. The fusion the mission asks for (one kernel doing reduce + combine +
RMSNorm) has a **template already in this tree**:

* `vllm/compilation/passes/fusion/allreduce_rms_fusion.py` — a
  `VllmPatternMatcherPass` that matches `all_reduce` → RMSNorm and replaces the
  pair with a fused op. It is platform-generic on CUDA (flashinfer) and on ROCm
  is gated on `rocm_aiter_ops.is_enabled()` (`vllm/config/vllm.py:232`) — AITER,
  which this stack does not run. **A present, unbranched mechanism.**
* `csrc/custom_all_reduce.cuh` (ours) owns the reduction kernel including its
  barriers, so the epilogue has a place to live; `vllm/models/qwen4_exp/amd/ops/hc.py`
  (ours, Triton) owns the combine and the norm.

Design, in the idiom the tree already uses: an opaque custom op
(`direct_register_custom_op`, the pattern `qwen4_exp_hc_combine_norm` already
follows) plus a pattern-matching pass that rewires `all_reduce → hc_combine_norm`
onto it. The two hard constraints, stated rather than discovered later:

1. the reduction needs the *first* rank's input to sit in the IPC-registered
   buffer, which is a producer-side change (the same plumbing item 1's alias
   starts); and
2. a fused kernel that changes the reduction order or the write moment can
   recreate the n=8 race this workstream already hit (path N's split-K
   workspace), so it needs a per-stream workspace if it touches split-K.

This is a kernel + a pass + model wiring, i.e. a wave of its own; it is **not**
measured here and must not be reported as a gain.

### 7.1 The exact seam, and a second unbranched mechanism behind the same gate

The consumer of the AR output is `GatedResidual.combine_and_mix`
(`vllm/models/qwen4_exp/amd/hyperconnection.py:287`), whose first act is
`hc_combine_norm(hidden_states, prev_block_output, prev_injection, …)` — i.e. the
tensor the AR just produced, re-read from HBM. That is the pair to fuse.

And the same file already carries a **two-stage fused seam**, gated on AITER
(`hyperconnection.py:216-230`): when
`rocm_aiter_ops.is_hc_two_stage_enabled()`, the whole
`combine_norm → down-projection → silu → up-projection → gate-mix` chain becomes
one opaque custom op (`qwen4_exp_hc_two_stage_combine_and_mix`, registered with
`direct_register_custom_op` and a fake impl — exactly the pattern that survives
vLLM's no-graph-breaks rule). At c=8 that chain is
`_hc_combine_norm` 4.47 + `_hc_silu` 4.26 + `_hc_gate_mix` 4.24 µs plus two
GEMM dispatches, per layer, twice a layer. It is **not** usable here as it
stands (AITER is off on this stack and the branch is AITER's kernel), but it is
the measured shape of the win, and it says the seam was designed for this fusion.

So item 2 has two rungs, in increasing order of work:

| rung | what | who owns the code | blocked by |
|---|---|---|---|
| 2a | fuse AR + `hc_combine_norm` into one kernel | `csrc/custom_all_reduce.cuh` (ours) + `hc.py` (ours) + a pattern pass | the AR input must be IPC-registered = the producer-side plumbing item 1's alias starts |
| 2b | the whole two-stage seam | `hyperconnection.py:216` (ours) + AITER | AITER not enabled on gfx90a in this stack |

Rung 2b is a *configuration* question for the operator (is AITER supported on
this image/checkpoint?), not a kernel to write — which is why it is named here
rather than attempted.

---

## 8. Findings and method defects

1. **"Blocked on a vendored epilogue" was wrong twice** and both items were
   reopened by reading the *call site* instead of the kernel: `sigmoid`/`mul` is
   eager Python in `qwen3_moe.py`, and the blit is a `Tensor.copy_`. The rule
   that produced the correction: name the file:line and the mechanism that would
   replace it before accepting a blocker.
2. **An invariant launch count does not mean invariant size.** The `copyBuffer`
   census stayed "unknown" partly because 57 launches a step at both
   concurrencies was read as "metadata". A once-per-layer activation copy has
   exactly that signature. The discriminant is the dispatch neighbourhood.
3. **`analyze_step.py`'s window sizing** still divides by `keep` while the
   window spans `keep × mean/p50` steps (§2). Numbers in §2 are normalised by
   counted steps instead.
4. **A thin overlay image is a legitimate build for a Python-only wave**, and it
   makes a *stronger* identity claim than a wheel build: `overlay_gate.py`
   records a sha256 manifest of all 3 977 `.py` files in the installed package
   and asserts the set of changed files is **exactly** the four the wave ships.
   No csrc, no wheel, seconds instead of an hour.
5. **vLLM's compile path rejects graph breaks** (worker `sub-428`, same night:
   a traceable `logger.info_once` inside a traced predicate, and
   `@torch.compiler.disable`, both killed the engine at init). Anything
   shape-dependent inside a Qwen4 decode graph must be an opaque custom op with a
   fake impl. The row-gate fusion is safe by the trace's own evidence — the
   region runs ATen kernels today, so there is no compiled graph there to break.
