# The small-M decode degeneracy: n >= 5 in flight, from the first token

Relevé de faits. Worktree `vllm-degen-fix`, branch `gfx90a-degen-fix-v1`, base
`745d9f5c30` (tip of `gfx90a`, i.e. WITHOUT the fuse chain — the defect is
pre-existing and is being diagnosed in isolation). Model Qwen4-35B-A3B-W4A8
(hidden 2048, MoE intermediate 512, 256 experts, top-8, 40 layers, head_dim 256,
2 KV heads, 30 GDN + 10 QSA layers), TP=2 on 2x MI210, Kueue `gpu-test`.

This file is written while the first session is queued: the protocol and the
questions are settled, the results are filled in as they land.

---

## 1. What is established, and by whom

From `research/w4a8-fuse-chain/REPORT-REPAIR.md` §6 (session `fix-4`), NOT
re-established here:

* with `n` requests in flight (`probe.py --mode bracket`, temperature 0, one
  checkable answer `17*23 -> 391`): `n = 1, 2, 4` correct (`1/1, 2/2, 4/4`);
  `n = 5` and `n = 8` wrong (`0/5`, `1/5`, `1/8`, `0/8`), with and without the
  `logprobs` field, with the same prompt and with eight *different* prompts;
* it reproduces on the production anchor image (`justai127`, `42b3d6bea7`) and
  on the repaired chain image (`justai130`), so it is neither the fuse chain nor
  the wrapper repair;
* prefill at 1274 tokens is bit-identical across arms and images (Δlogprob 0
  over 7081 entries), so the large-M GEMM bands are not obviously implicated;
* the threshold lands on the W4A8 seam's own band switch (`use_gemv` needs
  `M <= 4 && total <= 32`), which is the *hypothesis* — several other
  dispatches also key on the same number (§3).

## 2. Why the numbers, not the text

The checkpoint's `generation_config.json` is `do_sample: true, temperature 1.0,
top_k 20, top_p 0.95`, and `--generation-config=auto` puts it in force, so the
*default* is sampling. A request that sets `temperature: 0` IS honoured, measured
here rather than assumed: in every arm and at every n, the token the engine
emitted is the top-1 of its own returned top-5 (greedy rate 1.0, from
`analyze.py`). What is NOT deterministic is the *distribution*: two sequential
identical `n = 1` requests agree bit-for-bit at step 0 and disagree from step 1
on (§4.3), so equality of *text* between two runs is still not an oracle, while
equality of the raw top-k stream *within one batch* is.

What IS an oracle: every request of a batch carries the same prompt and greedy
sampling, and the rows of a batch are independent sequences. So, within one
batch, the top-k `(token, logprob)` stream must be the SAME for every request,
and equal to the `n = 1` stream of the same arm. `decprobe.py` records that
stream per request; a difference is the corruption, wherever it comes from, and
it names the first step at which the forward pass stopped being the same
function.

The `ppl` mode asks the other half of the question before any decode question:
does a batch of 5 identical prompts return the same `prompt_logprobs` as a batch
of 1? If not, the batched *prefill* is already corrupted and the decode step is
not the subject.

## 3. The suspects, and the arm that separates them

Everything that switches between 4 and 5 sequences in this stack:

| # | what switches | where | arm that removes it |
|---|---|---|---|
| 1 | the W4A8 seam's GEMV band (`use_gemv`: `M <= 4 && total <= 32`) | `csrc/rocm/moe_w4a8_gfx90a.cu:349` | `chunk4` — the same op called in <= 4-row slices (exact: the seam's rows are independent) |
| 2 | the vendored path-N dense bf16 kernel, band `n = 6..8` | `vllm/model_executor/layers/utils.py:585` | `pathn0` (`VLLM_ROCM_DENSE_GEMM_PATH_N=0`) |
| 3 | dense decode: `wvSplitK` for `n <= 5` (and never `n == 5` on gfx90a) vs the fall-through | `utils.py:692` | covered by 2 + `gnone` |
| 4 | the CUDA-graph batch is PADDED to the next capture size (`[1,2,4,8,16,...]`), so a 5-sequence step runs 8 rows while `n = 8` runs 8 | `vllm/v1/worker/gpu/input_batch.py` | `gnone` (`cudagraph_mode=NONE`) |
| 5 | every reduction that depends on batch composition | whole model | `bi` (`VLLM_BATCH_INVARIANT=1`) |
| 6 | the TP=2 custom all-reduce (message = 4 KB per row) | `cuda_communicator` | `noar` (`--disable-custom-all-reduce`) |

The arms are one pod, one image (`justai127`), one client, one variable each:
`base`, `pathn0`, `gnone`, `pathn0gnone`, `bi`, `noar`, `chunk4` — session
`degen-diag-4`.

## 4. Results

### 4.1 One authorized shot on a THIRD deployment (sub-405's pod, not mine)

Before my own session was admitted, sub-405 (owner of
`gpu-test-qwen4w4a8-deepswe-11`, same checkpoint `/srv/models/Qwen4-35B-A3B-W4A8`,
their own flags: `--max-num-seqs 32`, a different image build) authorized ONE
probe on their endpoint (`127.0.0.1:18765`): 5 identical requests in flight,
`temperature 0`, `max_tokens 12`, `logprobs 5`. Recorded at
`~/.local/share/w4a8-degen-evidence/oneshot-sub405/probe5-n5-18765.json`.

What it shows:

* the defect is **not mine and not this image**: their deployment produces the
  same collapse (`'\n3 = -dr = wg,s ='`, `'\nStep::::=Question: 17'`);
* the **first two steps are still sane and on-answer**: step 0's raw top-2 is
  `('\n', ~-0.7)` / `('\n\n', ~-1.1)` for every row, and step 1's top-1 is `'3'`
  (the first digit of `391`) or `'Step'` at -0.9..-1.8 — a *sharp, plausible*
  distribution;
* by step 4-6 the top-5 has collapsed to single characters and fragments
  (`'-dr'`, `'钻'`, `'n'`, `'-'`, `'t'`) at -1 to -3, i.e. the model has lost the
  context rather than "gone random" from the start;
* the rows of the batch are **close but not identical at step 0** (top-1
  logprob spreads 0.18-0.22 nats) — measured on *their* pod, where the five
  prompts may have been prefilled in different shapes, so this is a hint rather
  than a result: no arm of that shot controlled the prefill batching.

So "the first token is already wrong" is approximate: the first *one or two*
tokens are right and the decode then loses the thread. That reorders the
suspects (see §5) but does not yet name one.

### 4.2 The arm matrix: nothing that keys on four explains it

Session `degen-diag-4` (image `justai127`, TP=2 on the same two cards, one pod,
one client, one variable per arm; `decprobe.py` sweep at n = 1,2,4,5,6,7,8 plus
the eight-question text battery at n = 1 and 8). `--generation-config=auto` is in
force, so the engine samples; the battery's oracle is `391` in the first 60
characters, exactly as in §1's bracket.

| arm | what it removes | text n=1 | text n=8 |
|---|---|---|---|
| `base` | — (production switch set) | 1/1 | **1/8** |
| `pathn0` | the vendored path-N dense band at n = 6..8 | 1/1 | **1/8** |
| `gnone` | CUDA graphs entirely (`cudagraph_mode=NONE`) | 1/1 | **0/8** |
| `pathn0gnone` | both | 1/1 | **1/8** |
| `noar` | the custom all-reduce (PYNCCL only, verified in the log) | 1/1 | **0/8** |
| `chunk4` | the W4A8 seam's M > 4 GEMM band (called in <= 4-row slices) | 1/1 | **1/8** |
| `bi` | every batch-dependent reduction (`VLLM_BATCH_INVARIANT=1`) | — | ARM REFUSED: *"VLLM batch_invariant mode is not supported for GDN_ATTN"* |

**Four dispatches exonerated in one pod**, each verified to have taken effect
(`PYNCCL` alone in the serve log; `cudagraph_mode=NONE`; `VLLM_DBG_MOE_CHUNK4`
armed and chunking; path N off). The defect survives all of them, so the 4 -> 5
boundary is not the MoE band, not the dense band, not the graph regime and not
the custom all-reduce. `VLLM_BATCH_INVARIANT` cannot be used on this model at all
— a finding about the batch-invariance story, not about the defect.

### 4.3 The row-invariance probe was confounded, and the offline bisect shows why

With `--enable-prefix-caching` (production) the rows of a batch are a MIX of
cached and recomputed sequences, so "the rows disagree" cannot be attributed to
the batch mathematics: at n = 2 the row that MATCHES the n = 1 stream exactly is
the cached one. Every arm shows the same pattern, and it is not the defect.

Session `degen-bisect-6` (`layerbisect.py`: offline LLM API, in-process engine,
TP=1, prefix caching off, 120-word prompt, eager) answers the row question
properly. Hooking all 1029 leaf modules and comparing row blocks:

* n = 2 and n = 5, eager: the **first** module whose rows disagree is
  `language_model.model.layers.0.linear_attn.in_proj_qkvz`, by **6.25e-2 — one
  bf16 ULP** at that magnitude, and 503/504 of 1029 modules are above 1e-2
  downstream (the MoE routing amplifies a ULP into O(1) within two layers);
* the **decode** rows are bit-identical (0.0) at that first module;
* and all five identical requests still return **one distinct completion**
  (`'\nStep 1'`): the ULP-level non-determinism does not corrupt the text.

So the dense GEMM is non-deterministic at the ULP level (a split-K reduction that
is not row-stable), the model is chaotically sensitive to it because top-8-of-256
routing is a step function, and that is *not* the reported defect — it does not
reproduce the collapse. The defect therefore needs one of the four things that
differ between that offline run and the served one: TP=2, the HTTP +
`--async-scheduling` path, prefix caching, or a decode longer than three tokens.
Session `degen-arms2-2` varies exactly those four; three of them are measured
below and the fourth (`tp1`) could not start (see §4.5).

### 4.4 Three more arms, and the instrument that refutes the campaign's hypothesis

Session `degen-arms2-2` (same image, same pod discipline, `max_tokens` 24 for the
sweep and 64 for the battery, so the collapse has room to appear):

| arm | what it removes | text n=1 | text n=8 | instrument proof |
|---|---|---|---|---|
| `nopc` | prefix caching (`--no-enable-prefix-caching`) | 1/1 | **0/8** | — |
| `noasync` | `--async-scheduling` | 1/1 | **0/8** | — |
| `qsa` | the Qwen4 sparse attention's split-K degree (64 splits for rows <= 4, 32 above): called one row at a time, which pins 64 for every row count | 1/1 | **0/8** | `[degen-dbg] qsa rowloop ACTIVE: first looped call at rows=256` |

So prefix caching, async scheduling and the QSA split-K degree are out too. In
particular **the campaign's own hypothesis is refuted by a controlled
instrument**: `chunk4` sliced the routed-expert call into <= 4-row pieces — the
band the seam is known good in — and the log proves it engaged
(`moe chunk4 ACTIVE: first chunked call at M=4096`, i.e. every M > 4 afterwards,
decode included), and `n = 8` still answers `0/8`/`1/8`. **The W4A8 seam's GEMV
band is not the cause.**

### 4.5 The all-reduce arm that could not be started

`tp1` (`--tensor-parallel-size 1`, i.e. no all-reduce at all) failed to start on
one MI210 with `max_model_len` left at the checkpoint's 1048576:

```
ValueError: To serve at least one request with the model's max seq len (1048576),
20.91 GiB KV cache is needed, larger than the available KV cache memory (20.61 GiB)
```

A retry with `--max-model-len 4096` (session `degen-tp1-1`) came up healthy
(`SERVE_HEALTH_OK=1`) and then **lost the arm to a harness bug**: `wait_health`
ends in a `grep` for the instrument lines, `set -o pipefail` turns "no such line"
into a non-zero pipeline status, and the arm was skipped as `ARM_START_FAILED`
while the engine was serving. That is a harness finding, not a result: the TP=1
arm has *not* been measured. The TP=1 question matters because of §4.3's asymmetry: the
offline TP=1 run shows a **1-ULP** row difference while the served TP=2 run shows
**0.185 to 0.48 nats** — three orders of magnitude — so whatever multiplies the
row difference that much lives on the TP=2 path or on the served path.

### 4.6 The row difference is deterministic and arm-independent

Step-0 spread (max - min of the top-1 raw logprob across a batch's rows), per
arm and n, from the same JSON:

| n | base | pathn0 | gnone | pathn0gnone | noar | chunk4 |
|---|---|---|---|---|---|---|
| 2 | 0.185 | 0.185 | 0.185 | 0.185 | 0.185 | 0.107 |
| 4 | 0.248 | 0.248 | 0.248 | 0.248 | 0.190 | 0.170 |
| 5 | 0.294 | 0.294 | 0.294 | 0.294 | 0.213 | 0.121 |
| 8 | 0.294 | 0.331 | 0.294 | 0.294 | 0.331 | 0.482 |

The same value to three decimals in five arms that differ in path N, the graph
regime and the all-reduce: the row difference is **deterministic** and comes from
a code path all of them share. `chunk4` is the only arm that moves it (and it
does not fix anything), which is what a shared MoE *config* difference would look
like — but not a *band* difference, since the band swap changes the numbers
without changing the outcome.

## 5. What a root cause would have to explain

The criteria any candidate must satisfy, all measured here:

1. n <= 4 clean and n >= 5 ruined, with **eight different prompts** as well as
   eight copies of one (so it is not a shared-prompt or copy-on-write effect);
2. **independent of** path N, the cudagraph regime, the custom all-reduce and the
   W4A8 GEMV band (§4.2);
3. the first one or two tokens are plausible and the collapse follows (§4.1);
4. **not** reproduced by the offline `LLM()` path at TP=1, eager, no prefix
   caching, three decode tokens (§4.3).

## 6. Verdict

**The cause is not any of the dispatches that key on four.** Measured, each with
its instrument proved to have engaged, on the production image, in one pod, one
client, one pod-per-arm:

| candidate | arm | verdict |
|---|---|---|
| W4A8 seam's `use_gemv` band (M <= 4) | `chunk4` | **excluded** — forced into the <= 4-row band, still 1/8 |
| vendored path-N dense band (n = 6..8) | `pathn0` | **excluded** — off, still 1/8 |
| CUDA-graph regime / batch padding | `gnone` | **excluded** — eager, 0/8 |
| custom all-reduce | `noar` | **excluded** — PYNCCL only (verified), 0/8 |
| prefix caching | `nopc` | **excluded** — off, 0/8 |
| `--async-scheduling` | `noasync` | **excluded** — off, 0/8 |
| QSA sparse-attention split-K (64/32) | `qsa` | **excluded** — pinned to 64, 0/8 |
| every batch-dependent reduction | `bi` | **unavailable** — refused for GDN_ATTN |

What survives, and where the cause must therefore be:

1. the defect needs **>= 5 sequences decoding in one engine step** (n <= 4 clean,
   reproduced with 8 different prompts as well as 8 copies of one);
2. it is **independent** of the seven switches above, which are the only
   block-scoped dispatches in this tree that key on 4/5;
3. the row difference in the served engine is **0.185-0.48 nats and
   deterministic**, while the same measurement offline at TP=1 is **1 bf16 ULP**
   and harmless — so the amplification lives on the **TP=2 / served decode path**,
   not in the model's op-level arithmetic;
4. the collapse follows two or three *decode* steps: the first tokens come from
   the prefill (correct, §4.1) and the derailment starts in the served decode;
5. **but per-row divergence alone is not the defect.** Session `degen-bisect-7`
   (TP=1, eager, same 5 identical requests, 24 decode tokens instead of 3) does
   diverge — five distinct completions — and the first module whose rows differ
   is `language_model.model.embed_tokens` with **prefill 0.0 and decode 8.97e-2**,
   i.e. the rows took different *tokens* at a step. The five completions are
   still **coherent alternatives** (`'Step 1: Identify the question…'`,
   `'Step 1: Extract the relevant information…'`, …), not the degenerate
   repetition the served engine produces. So the offline model diverges
   *benignly*: something on the served TP=2 path turns the same divergence into
   degenerate text.

The surviving candidates are therefore the ones my arms could not touch inside
one pod: the **served decode step itself** at >= 5 rows — the per-rank
`input_batch`/`slot_mapping`/`block_table` preparation, the GDN decode kernel
(`FLA packed-decode`), the fused MoE op's *host orchestration* (grid and
workspace sizing at M = 5..8, which `chunk4` replaced rather than exercised), or
the sampler's per-request state.

## 7. What I would run next (in order, each cheap)

1. **`degen-tp1-1`** (already rendered and submitted): TP=1 serving with
   `--max-model-len 4096`. If the collapse disappears, the cause is on the TP=2
   path and *not* the all-reduce kernel (PYNCCL still failed), i.e. the per-rank
   input preparation; if it stays, TP is irrelevant and the served decode step is
   the whole story.
2. **The kernel census** (`degen-census-1`, rendered): `kcensus.py --diff` on two
   rocprofv3 traces of the same pod, n = 4 vs n = 5. The honest form of "what
   changes at 4 -> 5": kernel *names and counts*, not a guessed dispatch.
3. **The module bisect at TP=2** — `layerbisect.py` needs the module tree
   in-process, which works at TP=1 only (`VLLM_ENABLE_V1_MULTIPROCESSING=0`). At
   TP=2 it has to go through `LLM.collective_rpc`: install the hooks in both
   workers, generate, then collect the per-module aggregates. That is the
   measurement that names the module, and it is one session once the RPC
   plumbing exists.
4. **`degen-tp1-1` re-run** with the `wait_health` bug fixed (end the function
   with an `if …; then … ; fi` instead of letting a `grep` be the last command,
   or drop `pipefail` there). One GPU, `--max-model-len 4096`, the same two
   questions. This is the cheapest remaining discriminator and it is already
   built.
5. **The seam op in isolation at M = 5..8** (the kernel harness, `--selftest`
   style, with the served weight layout) to separate "the wrapper's host
   orchestration at small M" from "the kernel": the M=8 gate in the campaign ran
   the harness's `main()`, never the wrapper's resolve.

## 8. Evidence

| what | where |
|---|---|
| session specs that ran | `tools/w4a8-degen/gpu-test/specs/` (`degen-diag-4`, `degen-arms2-2`, `degen-bisect-6`) |
| probe payloads | `tools/w4a8-degen/gpu-test/payload/` (`decprobe.py`, `layerbisect.py`, `kcensus.py`, `analyze.py`, `sitecustomize.py`) |
| exported probe JSON (all arms) | `~/.local/share/w4a8-degen-evidence/diag-4/` |
| the third-deployment shot | `~/.local/share/w4a8-degen-evidence/oneshot-sub405/` |
| node-side session trees | `aragorn:/srv/gpu-test-sessions/gpu-test-degen-{diag-4,arms2-2,bisect-6}/` |
| served arm logs (identity, switches, instruments) | `…/gpu-test-degen-diag-4/serve-*.log`, `…/gpu-test-degen-arms2-2/serve-*.log` |

Instruments used, and why they are instruments and not fixes: `sitecustomize.py`
patches a module *when vLLM imports it* in every spawned rank (a meta-path hook,
nothing imported at startup), which is the only way to reach the workers; each
switch is off unless its env var is set, and each prints one line when it first
engages, so "armed" and "used" are different facts in the log.

## 9. Glossary

- **bf16 ULP**: unit in the last place, 2^-8 relative for bfloat16 (one step of
  the 8-bit mantissa).
- **GDN**: Gated Delta Net, the linear-attention layer of 30 of this model's 40.
- **MoE**: Mixture of Experts; here 256 experts, top-8 per token.
- **path N**: the fork's vendored dense bf16 MFMA GEMM, routed for n = 6..8.
- **PYNCCL**: vLLM's NCCL all-reduce backend; **CUSTOM** is its own IPC kernel.
- **QSA**: Qwen Sparse Attention, the indexer plus sparse attention of the 10
  full-attention layers.
- **TP**: tensor parallelism (2 on this deployment).
- **W4A8**: 4-bit weights / 8-bit activations, the MoE seam of this checkpoint;
  `use_gemv` is its M <= 4 band.

## 5. Verdict and fix

(to be filled)

## 6. Evidence

(to be filled: session names, node result paths, out-of-repo evidence dir)
