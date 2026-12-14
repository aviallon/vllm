# SERVING-PROFILE — where a Qwen4-35B-A3B W4A8 decode step actually goes

Operator directive (2026-12-10): « Ok pour le reprofilage de l'intégration. Il y
a clairement des gains à faire ailleurs, peut être en linear. [...] Enfin,
vérifie bien l'usage du custom all reduce (Deepseek et Qwen3.8 et Qwen3.6
avaient gagné 10-15% à petit batch). »

The question this file answers is the one `tools/w4a8-wave12/E2E-QWEN4-W4A8.md`
§3 left open and named as its follow-up: the wave-12 kernel beats BF16 1.47-1.71×
at kernel level, yet serving shows 0.81× at c=1 and parity at c≥8. Where does a
step's time actually go, is the custom all-reduce really on the wire, and what
is left to win?

**Short answer.**

1. **The step is GPU-occupied to 96 %, not launch-bound.** At c=1 the union of
   kernel intervals covers 12.86 ms of a 13.40 ms step and the largest single
   idle gap in 60 steps is 0.20 ms. Nothing is to be won from scheduling, CUDA
   graphs or launch overhead; a win has to remove work.
2. **The MoE op is 36 % of the c=1 step and 24 % at c=8 — not a small share.**
   And **55 % of that op's GPU time at c=1 is work the campaign's kernel table
   never prices**: four helper kernels, the router, and two dtype casts per
   call. The two gemms are 2.32 ms/step; the wrapper around them is 2.78 ms.
3. **Dense linear is the single largest bucket at c=8 (45.6 %) and co-largest at
   c=1 (28.2 %)**, in 442.7 tiny bf16 GEMMs per step. The operator's guess is
   right, and it is the one bucket with a large, cheap headroom: those weights
   are still bf16.
4. **The custom all-reduce is already on the wire and already earning its
   keep.** `CUSTOM` is first in the TP group's dispatch chain, its
   `cross_device_reduce_1stage<bf16,2>` kernel runs 81.8 times per step, and an
   A/B with `--disable-custom-all-reduce` costs **+5.7 % at c=1 and +15.2 % at
   c=8**. The 10-15 % the operator remembers is what this model is *already*
   getting at small batch; there is no unclaimed lever there.

## 1. What was served, and how it was measured

| item | value |
|---|---|
| image | `…/vllm-gfx90a:v0.31.1rc0-987685cbd8-justai124@sha256:1957b55fc0e9137c126e2b1d459fed3e6999f44aa7629f8176bcc9c4d8b7ab2b` (the E2E's) |
| wheel | `vllm 0.31.1rc0+987685cbd8` — this worktree, `w4a8-profile-v1` off `gfx90a` @ `5fe9218583` (integration merged) |
| GPUs | 2× AMD Instinct MI210 `gfx90a:sramecc+:xnack-`, TP=2, one exclusive DRA claim, same NUMA |
| checkpoints | `/srv/models/Qwen4-35B-A3B-W4A8` (V5 layout) and `/srv/models/Qwen4-35B-A3B` |
| serve flags | the E2E's, verbatim: `--max-num-seqs 128 --async-scheduling --enable-prefix-caching --seed 42 --generation-config=auto --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 --optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY --max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True --performance-mode interactivity` |
| clocks | **not locked** (`lock_clocks=false`, they are not lockable in-session). `rocm-smi` sampler at 5 s for the whole run: GPU use p50 0 %, p90 92 %, max 100 % |
| co-tenancy | none: `kubectl get jobs -n microbench` was empty of other sessions for the whole run (the queue is StrictFIFO and my own sessions serialised) |
| harness | `tools/w4a8-prof/` — `make_profile_session.py` (session TOML), `analyze_trace.py` (inventory), `analyze_step.py` (decode-window decomposition) |
| sessions | `w4a8-prof-1` (W4A8), `-2` (W4A8), `-3` (BF16), `-6` (W4A8: base + no-AR + traced). `-4` was deleted unstarted. All `done` |

**Two instruments, deliberately.** Wall time comes from a client that streams
SSE and stamps every token (`tools/w4a8-prof/make_profile_session.py`, in-pod,
no aiperf dependency for this); GPU time comes from `rocprofv3 --kernel-trace`.
Neither is asked to testify about the other.

**Why the trace is a whole-serve-lifetime trace.** `rocprofv3 --attach` does not
work against this image: the rocprofiler-register build creates no
`rocp-bg-attach` thread, so the tool answers

```
Cannot attach to process 457: 'rocp-bg-attach' thread not found. The target
process does not appear to have attach support enabled. Start the target with
ROCP_TOOL_ATTACH=1, ...
```

even with `ROCP_TOOL_ATTACH=1` in the server's environment (measured, sessions
`-1`, `-2`, `-3` — and it is the vendor shim `librocprofiler-sdk-attach.so`
that carries the thread; it is present, so the env path is what fails). The
profiler therefore runs as the server's **parent** and each worker writes its
own trace. The decode windows are then cut back out of it by monotonic clock —
the client records `time.monotonic_ns()` at the first and last token, which is
the clock rocprofv3 stamps dispatches with — and `analyze_step.py` **refuses the
slice** if a prefill-only kernel (`ck_tile::FmhaFwdKernel`) appears inside it.
It did not.

**The profiler's own cost is stated, not hidden.** In the traced serve the c=1
ITL is 13.399 ms against 11.770 ms unprofiled (+13.8 %). Kernel durations are
device-side and largely survive that, but the traced step is the larger one, so
every `ms/step` below is an **upper bound** and the **shares** are the robust
part.

## 2. The step, at c=1

Qwen4-35B-A3B, `osl 256`, `isl ~1.04 k`, 60 consecutive decode steps, rank 0
(`…/2286_kernel_trace.csv`, window 803.95 ms, 100 775 dispatches of 874 368).

| bucket | ms/step | % of kernel time | dispatches/step |
|---|---|---|---|
| **dense linear** (`wvSplitK_hf_sml_`, hipBLASLt skinny GEMM + inductor epilogues) | **3.975** | **28.2 %** | **442.7** |
| **MoE op, total** | **5.106** | **36.2 %** | 319.7 |
|  · gemm1 `moe_gemm_w4a8_kernel<16,1,…>` | 1.570 | 11.1 % | 39.9 |
|  · gemm2 `moe_gemm_w4a8_kernel<16,2,…>` | 0.753 | 5.4 % | 39.9 |
|  · wrapper helpers (`moe_hist`, `moe_schedule`, `moe_scatter`, `moe_act_quant`) | 1.537 | 10.9 % | 159.5 |
|  · router (`moe::topkGating<8,256,…>`, `sigmoid`) | 0.912 | 6.5 % | 79.8 |
|  · dtype casts (`bfloat16tofloat32_copy`, `bfloat16_copy`) | 0.334 | 2.4 % | 79.8 |
| attention (`_qsa_sparse_paged_gqa_splitk`, `fused_recurrent_gated_delta_rule`, conv1d) | 1.481 | 10.5 % | 131.6 |
| hyperconnection seam (`_hc_combine_norm`, `_hc_gate_mix`, `_hc_silu`) | 0.955 | 6.8 % | 241.3 |
| **all-reduce, custom** (`cross_device_reduce_1stage<bf16,2>`) | **0.717** | **5.1 %** | **81.8** |
| norm / small elementwise | 0.840 | 6.0 % | 149.2 |
| memsets and copies (`__amd_rocclr_fillBufferUnAligned`, `copyBuffer`) | 0.617 | 4.4 % | 152.4 |
| shared expert (`triton_poi_fused_mul_silu_slice_0`, `…unquantized_gemm…`) | 0.350 | 2.5 % | 79.8 |
| all-reduce, RCCL (the logits all-gather, 1/step) | 0.039 | 0.3 % | 1.0 |
| sum of kernel durations | 14.09 | | |

Read the table as shares of the 14.09 ms of kernel time that a 13.40 ms step
carries (kernel time exceeds the step because two streams overlap by ~1.2 ms —
the shared-expert stream carries 0.66 ms of it). Occupancy, i.e. the union of
the dispatch intervals, is **12.86 ms of 13.40 (96.0 %)**, largest gap 0.200 ms,
leaving 0.54 ms/step of non-kernel time. **There is no launch bottleneck to
recover: the GPU is busy.**

### 2.1 The W4A8 op, decomposed against what the kernel table prices

`csrc/rocm/moe_w4a8_gfx90a.cu` does, per call: 2 `hipMemsetAsync`, then
`moe_hist_kernel` + `moe_schedule_kernel` + `moe_scatter_kernel` +
`moe_act_quant_kernel`, then gemm1, then gemm2, then `out.copy_(out_f32)` — plus
`x32 = at::empty(...); x32.copy_(x)` when `x` is not fp32, and two `at::empty`
workspaces. The campaign's kernel table prices **the two gemms only**.

At c=1:

* gemms **2.323 ms/step** (45.5 % of the op) — this is what the kernel table sees;
* wrapper **2.783 ms/step** (54.5 %) — 159.5 helper dispatches + 79.8 casts;
* of which the W4A8-specific part is the helpers + casts = **1.871 ms/step**;
  the 0.912 ms router is common to both arms.

That is the arithmetic the E2E report could not do: the paper saving was 6.8 ms
per step at c=32 while the step gained 0.7 ms, **because 43-55 % of the op is
overhead the table never prices, and because at c=1 the op as a whole is
*slower* than the BF16 chain** (§3).

## 3. The step, at c=8

Same trace, window of 30 steps at `osl 128`, c=8 (678.31 ms, 57 891 dispatches).

| bucket | ms/step | % of kernel time | dispatches/step |
|---|---|---|---|
| **dense linear** (`Cijk_Alik_Bljk_BBS_BH_…` hipBLASLt tuned) | **12.258** | **45.6 %** | 524.6 |
| **MoE op, total** | **6.485** | **24.1 %** | 323.3 |
|  · gemms | 3.687 | 13.7 % | 80.4 |
|  · helpers + router + casts | 2.798 | 10.4 % | 321.3 |
| attention (QSA + GDN) | 3.416 | 12.7 % | 144.1 |
| hyperconnection seam | 1.218 | 4.5 % | 243.1 |
| norm / small elementwise | 1.081 | 4.0 % | 150.8 |
| **all-reduce, custom** | **1.080** | **4.0 %** | **82.4** |
| memsets and copies | 0.631 | 2.4 % | 153.7 |
| shared expert | 0.581 | 2.2 % | 80.3 |
| all-reduce, RCCL (logits) | 0.097 | 0.4 % | 1.0 |
| sum of kernel durations | 26.86 | | occupancy 23.98 ms / 22.61 ms step |

The shape flips with batch: **dense linear takes over (45.6 %) and the MoE op
drops to 24 %**. The wrapper overhead does not scale with `M` — it is ~1.68 ms
of helpers + ~0.99 ms router + ~0.35 ms casts whatever the batch — so it is a
fixed per-call tax that the batching cannot amortise.

## 4. Custom all-reduce: used, available, and already worth 5.7 % / 15.2 %

**(a) Was it used in the E2E?** Yes — and the serve logs say so directly, in
both arms, in all 8 launches (`--disable-custom-all-reduce` was never passed):

```
(W) INFO [cuda_communicator.py:386] Using ['CUSTOM', 'PYNCCL'] all-reduce
backends (in dispatch order) for group 'tp:0' out of potential backends:
['FLASHINFER_PCIE_IPC', 'FLASHINFER', 'NCCL_SYMM_MEM', 'QUICK_REDUCE',
 'AITER_CUSTOM', 'CUSTOM', 'SYMM_MEM', 'PYNCCL'].
```

I reproduced it (`w4a8-prof-6`, `serve-base.log` line 46, and the BF16 arm's
`w4a8-prof-3`). `CUSTOM` being *first in dispatch order* is not the same as
*used*, so I checked the wire: the trace carries
`void vllm::cross_device_reduce_1stage<__hip_bfloat16, 2>` — the world_size==2
one-shot path of `csrc/custom_all_reduce.cuh`'s `REDUCE_CASE` — **81.8 times per
decode step at c=1 and 82.4 at c=8**, at 8.8 µs and 13.1 µs per call. That is
80 (2 per layer × 40 layers) plus the tail, which is the expected count for a
model whose attention `o_proj` and MoE `down_proj` both carry
`reduce_results=True` (`use_hc_sequence_parallel` is off: `enable_hc_sp` and
`use_sequence_parallel_moe` are both unset).

**(b) Is it available/configured for Qwen4 W4A8 TP=2 on gfx90a?** Yes, and it is
not a per-model decision: it is the TP communicator's, and the gating is
`world_size ∈ {2,4,6,8,16}` + bf16/fp16/fp32 + `numel*elsize % 16 == 0` +
contiguous + `inp_size < max_size (8 MiB)`, all satisfied. The two other
candidates are **not** available on this build: `QUICK_REDUCE` and
`AITER_CUSTOM` are absent from the enabled list in every launch (the potential
list names them, the enabled list does not), so on MI210 the vLLM `CUSTOM`
one-shot kernel is the only custom collective there is — and it is what ran.

**(c) Would activating it help c=1?** It is already activated, so the honest
question is what it is *worth*: measured A/B in one pod, same checkpoint, same
flags, back-to-back, only `--disable-custom-all-reduce` added:

| form | `CUSTOM` (base) | `PYNCCL` only | cost of removing custom AR |
|---|---|---|---|
| c=1, osl 256, ITL p50 | **11.770 ms** | 12.436 ms | **+0.666 ms/step (+5.7 %)** |
| c=8, osl 128, ITL p50 | **21.283 ms** | 24.509 ms | **+3.226 ms/step (+15.2 %)** |

The two launches' own backend lines prove the variable that moved: base reads
`for group 'tp:0' → Using ['CUSTOM', 'PYNCCL']`, and with the flag it reads
`for group 'tp:0' → Using ['PYNCCL']` — nothing else changed between them.

Two independent instruments agree here, which is the reason to believe both: the
trace prices the custom AR at **0.717 ms/step** and the A/B measures **0.666
ms/step** — 8 % apart, on different runs.

So the operator's memory of "10-15 % at small batch" is real and this model is
**already collecting it**, and then some: at c=8 removing it costs 15.2 %. For
Qwen4 it is not a lever left to pull, it is the reason c=8 is not 15 % slower
than it is. What the 0.81× at c=1 is *not* is an all-reduce problem: AR is 5.1 %
of the step, and even eliminating it entirely would leave W4A8 slower than BF16
at c=1.

## 5. Why c=1 is 0.81× — the arm difference

In-session wall, same client, `osl 256`, `isl ~1.04 k`:

| arm | ITL p50 | vs BF16 |
|---|---|---|
| BF16 (`w4a8-prof-3`) | 9.352 ms | — |
| W4A8 (`w4a8-prof-6` base) | 11.770 ms | **+2.418 ms (+25.8 %)** |
| W4A8 (`w4a8-prof-1`) | 11.654 ms | +24.6 % (a second W4A8 run, 1 % apart) |

That reproduces the E2E's 1.230× (12.13 vs 9.86 ms) on a different day with a
different client, so the penalty is a property of the path, not of the harness.

Its cause is visible one level down. Decomposing the *BF16* arm's MoE from its
kernel trace (cross-check only — see the caveat below) gives, per step:

| BF16 MoE | ms/step | vs W4A8 |
|---|---|---|
| `fused_moe_kernel` (Triton, 2/layer) | 0.914 | W4A8 gemms 2.323 → **2.5× slower** |
| `vllm::moe::moe_sum_vec_kernel` | 0.229 | W4A8 fuses the reduction into gemm2's epilogue |
| `act_and_mul_kernel` (silu) | 0.209 | W4A8 fuses silu-mul into gemm1 |
| router (`topkGating` + `sigmoid`) | 0.940 | 0.912 — the same |
| **total** | **2.29** | **W4A8 5.106 → +2.82 ms/step** |

+2.82 ms predicted, +2.42 ms measured. So at c=1 the W4A8 MoE op costs **2.2×
what BF16's costs**, in two parts that are roughly equal: the gemms themselves
are slower at M=1 (the wave-12 table reads 52.0 µs vs BF16 38.0 µs per layer —
same direction, my serving figures are 58 vs 23 µs because they include the
router's dispatch pattern and the profiled window), and the wrapper adds
1.87 ms/step that BF16 does not pay at all.

*Caveat, stated plainly:* that BF16 trace is from a **previous night's session**
(`gpu-test-qwen4-prof-decode-2`, wheel `05ebd35c43`, i.e. before wave-12), read
with structural step counting rather than the monotonic slice, because the BF16
arm of *this* night has no trace (`w4a8-prof-3` inherited the broken attach
path). The BF16 MoE chain has not changed since, and the conclusion is
corroborated by the independent +2.42 ms wall delta, but it is a cross-session
comparison and should be read as such.

## 6. Verdict: where the serving gains actually are

Ranked, with the number that would justify the work. Nothing here is an
optimisation that was run — this section is the measurement that authorises (or
refuses) one.

1. **Dense linear, quantised (the big one).** 3.975 ms at c=1 (28.2 %) and
   12.258 ms at c=8 (45.6 %), in 442.7 bf16 GEMM dispatches per step, each one
   ~9 µs at c=1 — i.e. weight-bandwidth-bound on bf16 weights that are read in
   full every step. The same int4 treatment the MoE already has is the only
   change on this list whose ceiling is a third of the step. It is also the one
   with a real engineering cost: the checkpoint must quantise the attention and
   shared-expert linears, and the skinny-GEMM path has to have an int4 kernel at
   `M ≤ 8` — which is exactly the work the campaign already did for the MoE.
   *Ceiling at c=1: ~3.0 ms/step (25 %) if the 442 GEMMs became purely
   weight-bandwidth-bound at 1 byte/weight; fewer in practice, because part of
   each 9 µs call is launch and tail. It is also the only way the 0.81× ever
   becomes ≥ 1.0×, since BF16 keeps the same weights in bf16.*
   **Followed up in `DENSE-LINEAR-PROPOSAL.md`**: the bucket is 444 dispatches
   (one of them `lm_head`, 494 µs), it is vLLM's own `wvSplitK` rather than
   hipBLASLt at c=1, 45 % of it is a per-dispatch floor, and the cheapest first
   lever is a dense bf16 kernel for n ≥ 6 rather than the int4 treatment.
2. **The W4A8 op's per-call wrapper, 1.87 ms/step at c=1 (16 % of the step).**
   Four helper kernels (hist/schedule/scatter/act_quant) plus two dtype casts
   plus two memsets per call, every call, whatever `M`. `moe_act_quant_kernel`
   alone is 0.797 ms/step — it quantises a `[M,2048]` bf16 input to int8 per
   token, and at M=1 that is 40 × 20 µs of a 12-token-payload job. This is the
   bucket the campaign's table never priced and the E2E report named as "the op
   pays an overhead per call"; it is now quantified, and it is **larger than the
   gemms' share of the op at c=1**.
3. **Attention at c=8 (3.416 ms, 12.7 %) and the hyperconnection seam
   (0.96-1.22 ms/step, 241 dispatches/step).** Real but second-order; the HC
   seam is already the fused variant from the previous campaign.
4. **Custom all-reduce: nothing left.** 5.1 % of the c=1 step, 4.0 % at c=8,
   already the fastest backend available on this hardware, already worth
   +5.7 %/+15.2 % versus the alternative. Any further AR work would be chasing
   ≤ 5 % of a step whose problem is 30 % of dense bf16 weights.
5. **Launch overhead / cudagraph / scheduling: nothing.** 96 % occupancy, 0.54
   ms/step of non-kernel time, largest gap 0.2 ms in 60 steps.

The E2E report's instruction — "no further MoE-kernel work should be justified
by the kernel table alone" — is confirmed and sharpened: at c=1 the two gemms
are **16.5 %** of the kernel time (19.7 % of the untraced step) while the helpers
and casts the W4A8 path adds on top are **13.3 %**, and the dense linears it does
not touch are **28.2 %**. The next serving win is not in the MoE kernel at all.

## 7. Method defects found (recorded, not fixed away)

1. **`rocprofv3 --attach` cannot work in this image.** The failure mode is
   silent-ish: `--attach-duration-msec` still exits 1 and writes a trace
   directory with only `attach.log`, so a harness that only checks "did the dir
   appear" would read an empty trace as a measurement. Sessions `-1` and `-2`
   were wasted on this before the fix (wrapper mode) was found.
2. **`pgrep -f 'VLLM::EngineCore'` matches the session's own shell**, whose
   command line contains the whole script. Session `-1` pointed the profiler at
   a `tee` child. The fix is to anchor (`^VLLM::EngineCore$`) and cross-check
   with `pgrep -P`.
3. **`rocprofv3` in wrapper mode ignores `-o` collisions across ranks**: with a
   single output name only one rank's trace survives (measured on the previous
   night's session, which kept one of two). Omitting `-o` makes rocprofv3 write
   one directory per pid, which is what this work does.
4. **The inductor/torch.compile cache lives in the pod's `emptyDir`**, so each
   of the three serve launches in a session pays its own compile (~4 min). Any
   future session that launches the server more than once should mount a cache.
5. `--max-num-seqs 128` with `cudagraph_capture_sizes` up to 256 means a c=32
   run and a c=8 run use different captured graphs; comparisons across
   concurrency levels are only meaningful within one arm. The cross-arm numbers
   quoted in §5 are all `osl 256`, c=1, which is comparable.

## 8. Where the evidence lives

* Local: `~/.local/share/w4a8-prof-evidence/w4a8-prof-6/` (traces, client JSONs,
  serve logs), `…/w4a8-prof-{1,3}/`, and `…/crosscheck-dec9/` (the previous
  night's BF16 and W4A8 traces, used only as cross-check).
* On the node: `/srv/gpu-test-sessions/gpu-test-w4a8-prof-{1,2,3,6}/`.
* Repro: `tools/w4a8-prof/make_profile_session.py --arm w4a8 --image …` then
  `analyze_step.py <trace csv> client-trace-c1.json --steps 60 --per-step`.
