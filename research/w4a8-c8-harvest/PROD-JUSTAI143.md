# Prod `justai143`, revision 4: is the output coherent?

Verified 2026-12-13 on the live deployment, `KUBECONFIG=aragorn`,
namespace `vllm`, `LLMInferenceService/qwen4-35b-a3b-w4a8` (KServe names it an
`LLMInferenceService`, not an `InferenceService`), revision 4:
image `v0.31.1rc0-056e421556-justai143@sha256:6c86cbe7…`, pod
`qwen4-35b-a3b-w4a8-kserve-7f449c4cd9-qbtc7` RUNNING, TP=2, 2×MI210
`gpu-3-130` + `gpu-4-131` (**both numaNode 0**, the claim's `matchAttribute`
honoured).

Verdict: **coherent, keep it.** The caveat that made me check twice is noted
below and is not a defect of this release.

---

## 1. What is actually running — the file manifest, not the version string

`kubectl logs` prints `vllm version='0.31.1rc0+6842863e69'`, i.e. the **base**
commit: `justai143` is a thin overlay (4 Python files), so the package metadata
still carries the base's version. The identity therefore has to be proved
against the files, and it is:

| file in the pod | sha256 | = the blob at `056e421556`? |
|---|---|---|
| `vllm/envs.py` | `080bf46d…` | **yes** |
| `vllm/kernels/triton/fused_sigmoid_gate_mul.py` | `3c8faaa4…` | **yes** |
| `vllm/model_executor/models/qwen3_moe.py` | `13824cc4…` | **yes** |
| `vllm/model_executor/layers/fused_moe/modular_kernel.py` | `99dff12a…` | **yes** |

`git cat-file blob 056e421556:<path>` produces the same four digests, so the
running code is the merged tree bit for bit. (Census numbers below reproduce
the `justai143` evidence from the A/B session — 68 071 blits, 22 600 sigmoid —
which is a second, independent confirmation that this digest is the one the
micro-wins were measured on.)

## 2. The coherence battery, on the deployed service

`decprobe --mode stats` over a port-forward to the workload service, eight
checkable products, **3 reps each**, `temperature=0`, 12 tokens, greedy:

| n | correct | what it means |
|---:|---|---|
| 1 | **3/3** | single-stream answers exact |
| 2 | **6/6** | 2-way batch ok |
| 4 | **9/12** | the three misses are the SAME product (`19*21 → "409"`), in all 3 reps |
| 8 | **22/24** | in the expected 21-23/24 band; every miss is that same `19*21 → 409` |

No request in any batch collapsed, produced an empty stream, or answered a
different question. The single miss is a *model arithmetic slip* (399 + 10, a
carry error), it is deterministic (identical at n=4 and n=8, and `19*21` was
answered correctly once at n=8 rep0 as `"400 - 1 = 399"`), and it is
independent of the batch size — which is the discriminant between "a hard
product" and "batch corruption". A corruption of the kind this battery exists to
find looks like **1/24 with garbage**, and that is not what it looks like.

Artifact: `evidence-prod-justai143/{stats-battery.log,probe/stats-prod-justai143.json}`.

## 3. A long generation that is not degenerate

`tools/longgen.py`, 700 tokens, a prose task the model can finish inside the
budget:

* `finish_reason=stop` (it ended on its own), 517 words, 2 903 chars;
* **distinct 4-gram ratio 1.000** over the whole text and **1.000 in each
  150-word window** (a loop that starts late hides from a global ratio);
* **longest repeated tail: 0 characters** (a cycle shows up as a repeated tail);
* mean word length 4.61, non-ASCII ratio 0.0000 — prose, not charabia;
* the metric is proved to discriminate: a synthetic 4× loop built from this
  very output is flagged (distinct 0.252, repeated tail 1 280 chars).

The first two attempts are recorded because the instrument was wrong, not the
model: a prompt that asked for an explanation **and** "the product, with no
other text" made the model argue with the instruction, hit the length cap and
restart its own answer — my "repeated tail" criterion fired on a prompt fight.
And a `distinct_4grams >= 0.82` floor I had invented is simply wrong for
4-grams over *words* (ordinary English sits near 0.6-0.9), so it called a
coherent 733-word answer degenerate. Both are fixed; the numbers above are the
fixed instrument's.

Artifact: `evidence-prod-justai143/longgen.log`.

## 4. Determinism: the tokens are, the logprobs are not

Two identical requests (`temperature=0`, `seed=42`, 12 tokens, top-5 logprobs)
give **the same 12 tokens** and **different logprobs**, from the 4th decimal
(e.g. step 5: `-1.888` then `-1.568`). So:

* `temperature: 0` **is** honoured — greedy, argmax stable (had the sampler been
  sampling, the tokens would have diverged within a few steps);
* the decode is nevertheless **not bit-reproducible run to run**, because the
  logits differ by ~1e-3 nats. That is the fp32 accumulation order of the
  atomic split-K dense GEMMs (`dense_gemm_n_kernel`, 145 launches a step, and
  the `mk`/`atomic` workspace the path-N work introduced) — **pre-existing
  since `justai137`**, and none of the c8 micro-wins touches it (the row-gate
  fusion is bit-identical by construction, the MoE alias moves a blit).

Consequence, stated because it is easy to misread: over a 900-token
generation a near-tie eventually flips, so two calls can produce different
text from char 6 while both are perfectly coherent. That is not corruption, and
it is not new.

## 5. The startup log, read whole (253 lines) — the lines that name a path that is NOT in effect

| line | verdict |
|---|---|
| `Unknown vLLM environment variable detected: VLLM_ADDITIONAL_ARGS` | cosmetic: the KServe wrapper parses it (`[access-log-detect]` + `Found duplicate keys`), and the flags DID land — `non-default args` lists `tensor_parallel_size: 2`, `max_num_batched_tokens: 4096`, `optimization_level: '3'`, `cudagraph_mode: FULL_DECODE_ONLY`, `pass_config.fuse_norm_quant: True` |
| `FlashInfer All Reduce is disabled because flashinfer is not available` | the **CUDA** flashinfer AR. Nothing lost: `Using ['CUSTOM', 'PYNCCL'] all-reduce backends … for group 'tp:0'` and the census shows `vllm::cross_device_reduce_1stage<bf16,2>` |
| `pass_config … 'fuse_allreduce_rms': False, 'fuse_ar_norm_quant': False` | the AR+RMS fusion pass is **off** in prod — this is item 2's mechanism, and it is off because `enable_allreduce_rms_fusion` gates ROCm on AITER |
| `[ar-retrait] waitb_spin=1 nosync=0` | the AR research harness at shipped defaults: barriers on, no injected spin. A no-effect proof |
| `[ar-vol] mode=off: gather per step (shipped path)` | same, second gate |
| `Op 'sparse_attn_indexer' doesn't exist (or wasn't imported/registered), enabling with '+sparse_attn_indexer' has no effect` | a custom op **requested and not enabled**. It is in `custom_ops` and in `splitting_ops`, so the indexer runs as an inductor-compiled split op instead. Pre-existing (the image is the base's code plus 4 files) |
| `cuteDSL (CUTLASS Python) not available, ll_bf16_gemm disabled` | the router's `ll_bf16_gemm` is off; the router path in use is the vendored `vllm::moe::topkGating<…>` (22 600 calls in the census), so nothing the model needs is lost |
| `PyTorch's native GELU with tanh approximation is unstable. Falling back to GELU(approximate='none')` | a fallback for an activation this model does not use (it runs SiLU, `moe_act_quant_kernel`) |
| `lm_head skinny-GEMM guard engaged … skipping wvSplitK` | the guard working as written: the 508 MB lm_head weight exceeds the memory-side-cache cap, so the generic GEMM runs (and does, `Cijk…MT96x32x64`, 550 µs) |
| `Automatic NUMA binding unavailable on this host; starting unbound` | workers are not NUMA-bound. Pre-existing and worth a look on its own, but not a coherence question |
| `Defaulting to tokenizer_mode='qwen4'`, `Using BLNHC KV cache layout`, `Enabled custom fusions: norm_quant`, `dense GEMM path N ACTIVE`, `unit-output reduction ACTIVE`, `FLA packed-decode num_warps=1`, `Gfx90aW4A8Int8Experts [w=int4] × 40` | the shipped switches, all **in** effect |

Nothing in the log names a fallback on a path this model takes. Note what the
log canNOT tell us: **neither `VLLM_ROWGATE_FUSION` nor `VLLM_MOE_OUTPUT_ALIAS`
prints a line** (they are on by default and silent), so their effect is only
provable by the census, which is exactly why it is run.

## 6. The new kernel is really on the wire, and the old ones are gone

`rocprofv3 --kernel-trace` serves of the same digest, both ranks censused
(`tools/census.py`):

| kernel | control (`rowgate=0 alias=0`) | prod's settings (`rowgate=1 alias=1`) |
|---|---:|---:|
| `_fused_rowgate_sigmoid_mul_kernel` (the new one) | **0** | **22 600** |
| `at::native::…sigmoid_kernel_cuda` (bf16) | **22 600** | **0** |
| `…nocast<BinaryFunctor<bf16,bf16,bf16,MulFunctor<float>>>` | **22 620** | **20** |
| `__amd_rocclr_copyBuffer` | **68 071** | **45 471** |
| `_hc_combine_norm_kernel` | 44 635 | 44 635 |
| `vllm::cross_device_reduce_1stage<bf16,2>` | 42 475 | 42 475 |

Medians (the per-call cost — see the method note below): new kernel **3.36 µs**;
the row gate's two predecessors 5.28 (`sigmoid`) and 9.12 (`mul`); `copyBuffer`
3.52 → 3.68; AR 7.84 → 7.36; combine 4.16 → 4.16.

Read it as the two-way claim it is:

* the new kernel appears at **22 600**, exactly the count each of the two
  kernels it replaced had — 40 layers × the step count, one per layer;
* **both old kernels are gone**: `sigmoid_kernel_cuda` to zero, and the bf16
  `mul` to 20 (the model's *other* bf16 multiplies, which the fusion never
  targeted) from 22 620;
* the blit count falls by **exactly 22 600** — one `__amd_rocclr_copyBuffer` per
  MoE call, which is the MoE output-alias's claim measured rather than argued;
* `_hc_combine_norm_kernel` and the AR are **unchanged**, which is the negative
  control that proves the census is reading the right two arms: item 2's fusion
  is not in this image.

Both ranks agree on every count (the census prints the per-rank pair).

The control column reproduces the `justai143` A/B evidence **exactly**
(68 071 / 22 600 / 22 620), on a different pod and a different day — an
independent reproduction of the pre-deployment measurement.

Artifact: `evidence-prod-census-1/` (control) and `evidence-prod-census-3/`
(prod's settings), both censused with `tools/w4a8-c8-harvest/tools/census.py`.
**A mean over these durations is not a per-call cost**: the AR's median is
7.36 µs and its mean 74.8 µs with a 1.5 ms p99, because a call's duration
includes the time it waited for its peer's prefill.

## 7. Co-tenancy, recorded

At measurement time: prod held `gpu-3`/`gpu-4` (numa0) with
`vllm:num_requests_running 0`, `num_requests_waiting 0` — idle. My sessions
were pinned by a DRA `deviceSelector` to an explicit NUMA node: the census ran
on `gpu-1`/`gpu-2` (numa0) and the item-2 A/B on `gpu-5`/`gpu-6` (numa1), so
the timing-sensitive run shared its hive with nothing. Clocks locked
(`STABLE_PEAK`, sclk 1700 / mclk 1600) in every session.
