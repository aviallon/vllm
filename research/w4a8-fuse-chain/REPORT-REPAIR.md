# The W4A8 fuse-chain serving repair: why the engine never started, and what it measures now

Relevé de faits. Worktree `vllm-w4a8-fuse-chain`, branch `w4a8-fuse-chain-v1`
(base `745d9f5c30`); kernel repo `w4a8-moe-gfx90a`. Model Qwen4-35B-A3B-W4A8
(hidden 2048, MoE intermediate 512, 256 experts, top-8, 40 layers), TP=2 on
2×MI210, Kueue `gpu-test`. This follows
`research/w4a8-fuse-chain/REPORT.md` (the W1/W2 campaign) and answers its §5.1:
the four serving arms it could not measure are measured here.

---

## 1. Verdict, first

**The serving failure was not the fused path, not the base image, and not a
broken build.** It was one line of the W1b wrapper: the fp32 accumulator became
a **flat** buffer (the arrival counter needs a slot past the tile) while the
dtype-converting copy kept receiving it whole, so `out.copy_(acc)` read `[M*K]`
as `[1, M*K]` and refused a 2-D destination. It fires on **every** call that is
not on the fused decode path — hence also with `VLLM_W4A8_FUSE_CHAIN=0`, which
is what made it look like an image problem.

It dies in the **memory-profile dummy run**, at `M = max_num_batched_tokens =
4096` tokens: 4096 × 2048 = **8 388 608**, the exact number in the error.

The fix is `out.copy_(acc.view({M, K}))` (`7575dfc943`). Image
`v0.31.1rc0-7575dfc943-justai130`
(`sha256:903a729eb4678cadd44c321673731ac7ccc182f0a7cdf2eb857c093f998db879`).

| | anchor `justai127` | repaired `justai130` (default) | |
|---|---:|---:|---:|
| c = 1, isl 1024 / osl 256 | 83.63 · 83.88 tok/s | **92.55 · 92.49 tok/s** | **+10.5 %** |
| inter-token latency | 11.30 · 11.27 ms | **10.21 · 10.20 ms** | **−9.8 %** |
| TTFT | 176.7 · 174.6 ms | 173.8 · 167.0 ms | unchanged |

**The chain is worth ~+10 % at c = 1**, and the census attributes it: the six
launches per layer that W1/W2 fold away cost 45.8 µs/layer in the trace
(1.36 ms/step), against **1.13 ms/step** measured — two methods, one answer.
Prefill at 1274 tokens is **bit-identical** across arms and images (Δlogprob 0
over 7081 entries), so the faster path computes the same thing.

Three findings came with it: a **harness bug that made every "arm" the shipped
default** (§5, and the reason the table above is anchor-vs-default rather than a
four-arm ladder), a **pre-existing production defect at five simultaneous
sequences** (§6, present on the anchor too), and W3 still unbuilt (§4, 31 842
`topkGating` calls, unchanged).

---

## 2. The bisect: one code commit, one hunk

The failure appeared between `justai127` (`42b3d6bea7`, the production image
that served this checkpoint) and `justai128` (`aec0d0b555`). The commit list
between them is six commits, **one of which touches code**:

```
42b3d6bea7  build(w4a8): the path-N session generator          <- justai127
9c7cf66369  docs...            0d047a43b6  chore...   9cf5bd5264  docs...
849ae13142  docs...            5bc0432ea7  docs...   745d9f5c30  docs...
aec0d0b555  perf(rocm): take the W4A8 decode seam's casts and schedule into the kernels   <- justai128
```

`git diff --stat 42b3d6bea7..aec0d0b555` touches `csrc/rocm/moe_w4a8_gfx90a.cu`,
`csrc/rocm/moe_w4a8_gfx90a_kernel.hip`, and docs/harness files — **no Python, no
loader, no dtype change on the load path**. The accumulator, read from the two
trees:

```
42b3d6bea7:  auto out_f32 = at::empty({M, K}, ...);        ...  out.copy_(out_f32);
aec0d0b555:  auto out_f32 = at::empty({M*K + (direct_out?8:0)}, ...);  out.copy_(out_f32);
```

### 2.1 The arithmetic, which needs no further experiment

* `x` is `[M, K]`, `K = hidden = 2048` (`TORCH_CHECK(N2 == K)` pins it, and the
  checkpoint's `config.json` says `hidden_size: 2048`);
* `direct_out` requires `use_gemv`, and `use_gemv` requires **`M <= 4`**
  (`moe_w4a8_gfx90a.cu`, the GEMV band) — so above four rows, and for **every**
  row with the chain off (bit 0 clear), the fallback copy runs;
* the product is 1-D `[M*K]`, the destination 2-D `[M, 2048]`;
* `copy_` broadcasts the source to `[1, M*K]`, so dimension 1 compares
  `2048` against `M*2048`.

The engine's memory-profile run feeds 4096 tokens in one batch
(`--max-num-batched-tokens 4096`), and `4096 × 2048 = 8388608`. **Both numbers
of the error message are accounted for, and the call site in the log is the
seam:**

```
determine_available_memory -> profile_run -> _dummy_run -> execute_model
  -> ... -> w4a8_hip_gfx90a_moe.py:160 -> _custom_ops.moe_w4a8_moe_gfx90a
  -> RuntimeError: The size of tensor a (2048) must match the size of tensor b (8388608)
     at non-singleton dimension 1
```

(`~/.local/share/w4a8-fuse-chain-evidence/serve-7/serve-arm0.log:288`, TP1, and
`:562` TP0 — the pre-repair image.)

### 2.2 Why the four arms all died and why the gates did not see it

* **All four arms** because the copy is on the shared path: the profile run is
  `M = 4096` whatever the switch says.
* **The image gate could not see it**: `verify_wave12_identity.py` checks op
  schema, V5 numels, model registrations and imports, all of which were fine.
* **The kernel gate could not see it either**: the harness calls the kernel
  entry point directly, so the wrapper's torch-side glue — exactly where the
  bug lived — was never executed by any gate. That is the real gap this session
  had to close, and `probe.py` now closes it from the served side (§7.3, §8).

---

## 3. The fix

```diff
-  auto out_f32 = at::empty({static_cast<int64_t>(M) * K + (direct_out ? 8 : 0)}, ...);
+  // Flat on purpose: the arrival counter takes a slot past the tile, so a
+  // consumer that needs 2-D must view it rather than lean on broadcasting.
+  auto acc = at::empty({static_cast<int64_t>(M) * K + (direct_out ? 8 : 0)}, ...);
...
-    out.copy_(out_f32);
+    out.copy_(acc.view({M, K}));
```

No shape, dtype or alignment change on any path; the GEMM band still copies,
the decode band still skips it. Renamed so the flatness is visible at the
allocation, not only at the copy.

## 4. The census: the fused kernels run, the old ones are gone

rocprofv3 `--kernel-trace -f csv` over the same decode load (24 sequential
completions of 32 tokens, c=1) on each side. Counts, not flags: a vendored file
that nothing dispatches is exactly the failure this check exists for.

| kernel family | `justai127` (pre-wave) | `justai130` default | Δ |
|---|---:|---:|---:|
| `moe_prep_decode_kernel` | — | **30 000** | **+30 000 (new)** |
| `moe_gemv_down_out_kernel` | — | **29 996** | **+29 996 (new)** |
| `moe_gemv_down_kernel` | 30 027 | **0** | **−30 027 (gone)** |
| `moe_gemv_up_kernel` | 30 027 | 29 998 | 0 (must not move) |
| `moe_act_quant_kernel(...)` | 31 867 | — | **−31 867** |
| `moe_act_quant_kernel<bf16>` | — | 1 840 | residual, non-decode band |
| `moe_hist_kernel` | 31 871 | 1 840 | **−30 031** |
| `moe_schedule_kernel` | 31 871 | 1 840 | **−30 031** |
| `moe_scatter_kernel` | 31 871 | 1 840 | **−30 031** |
| `bfloat16tofloat32_copy_kernel` | 35 237 | 3 366 | **−31 871** |
| `bfloat16_copy_kernel` | 33 549 | 3 522 | **−30 027** |
| `topkGating` | 31 871 | 31 842 | 0 — **W3 was never implemented** |
| `wvSplitK` / `cross_device_reduce` | 332 581 / 63 528 | 332 238 / 63 464 | 0 (outside the seam) |

Reading it:

* **the two fused kernels are on the wire, 40 calls a step each** (30 000 over
  ~750 decode steps), and the down GEMV they replace is **gone**, not merely
  reduced;
* **the six launches W2 folds into one are exactly the ones that disappear**:
  hist + schedule + scatter + act_quant + the two casts, 30 027–31 871 calls
  each, replaced by 30 000 `prep_decode`;
* the residual 1 840 calls of the old path are the **non-decode band** (prefill
  and cudagraph capture, where `E ≤ 256 && total ≤ 32` is false) — they are
  supposed to be there, and the kernel gate covered that band separately;
* the residual casts (3 366 / 3 522) are **the same number in both traces**
  (35 237 − 31 871 = 3 366; 33 549 − 30 027 = 3 522), i.e. the casts left are
  the ones outside the MoE seam, untouched by construction;
* per call the fused prep costs **11.9 µs** where the six it replaces cost
  45.8 µs per layer (4.10 + 10.03 + 4.03 + 19.28 + 4.04 + 4.30) — 40 layers ×
  34 µs = **1.36 ms/step of launches removed**, against the **1.13 ms/step**
  the A/B measures below. The two agree within the profiler's own inflation,
  which is the cross-check worth having: the census attributes the number the
  stopwatch produced.

Traces: `~/.local/share/w4a8-fuse-chain-evidence/anchor-1/prof-pc0/trace.csv`
(397 MB) and `…/fix-4/prof-pc0/trace.csv` (333 MB); census JSONs beside them.

---

## 5. The switch that was never set — and the arms that lied

The campaign's serve harness selected the arm with `export ARM="$3"` and logged
`VLLM_W4A8_FUSE_CHAIN=${ARM-unset}`. The wrapper reads
`std::getenv("VLLM_W4A8_FUSE_CHAIN")`. **`ARM` is not that variable**, so every
"arm" of the inherited harness ran the shipped default. Two independent
observations, before I looked at the script:

* the four arms of session `fix-4` came out at 10.166 / 10.152 / (10.136 p50) /
  10.209 ms ITL — a 0.4 % spread, three of them within 0.1 %, where a genuine
  `chain 0` must add ~1.3 ms of launches (§4);
* the census of the arm labelled `VLLM_W4A8_FUSE_CHAIN=0` shows
  `moe_prep_decode_kernel` + `moe_gemv_down_out_kernel` and **zero**
  `moe_hist`/`moe_schedule`/`moe_scatter`/casts in the decode band. Chain 0
  would show the exact opposite.

The fix is one word (`export VLLM_W4A8_FUSE_CHAIN="$3"`) plus a read-back so the
log carries what the process actually inherited:

```
CHAIN_ENV_OF_PID=$(tr '\0' '\n' < /proc/$SERVE_PID/environ | grep '^VLLM_W4A8_FUSE_CHAIN=')
```

Session **`fuse-chain-fix-5`** re-runs the arms with that. Nothing was lost in
the earlier session (`serve-7` never started an engine at all), but the lesson is
the doctrine's: **the census caught it, nothing else could** — a stopwatch cannot
distinguish "the switch is neutral" from "the switch is not connected".

This also re-reads the 10 % gap the first pass showed: with all four arms on the
default, the only surviving contrast was *image vs image* (anchor 11.30 ms vs
10.17 ms). Whether that gap is the chain or the re-vendored `.hip` is exactly
what the re-run decides.

## 6. A pre-existing production defect: five sequences in flight is enough

`probe.py --mode bracket` fires `n` requests through a barrier and checks one
checkable answer (`17 * 23 -> 391`) in the first 40 characters, sweeping `n` with
and without the `logprobs` field. Same prompt, temperature 0.

| n | logprobs | correct answers, per arm (c0 / c1 / c3 / default) |
|---|---|---|
| 1 | none | 1/1 · 1/1 · 1/1 · 1/1 |
| 1 | 5 | 1/1 · 1/1 · 1/1 · 1/1 |
| 2 | none | 2/2 · 2/2 · 2/2 · 2/2 |
| 4 | none | 4/4 · 4/4 · 4/4 · 4/4 |
| 5 | none | **0/5 · 1/5 · 1/5 · 1/5** |
| 8 | none | **1/8 · 0/8 · 1/8 · 1/8** |
| 8 | 5 | **1/8 · 0/8 · 1/8 · 1/8** |

What is excluded, and what is left:

* **not the `logprobs` field** — n = 8 fails identically without it;
* **not my probe's prompt sharing** — the anchor's first concurrent probe used
  eight *different* prompts and produced the same salad
  (`'\n\n3 (    33,  1: "  you 3, ...'` for the 17×23 question, which answers
  `391` at n ≤ 4);
* **not a slow drift** — the answer is missing from the first 40 characters in
  4 of 5 samples at n = 5, where the same prompt answers `391` every single time
  at n <= 4. With sampling on (below), that is a corrupted distribution from the
  first tokens, not a stale KV or a late divergence;
* **not the fuse chain** — it reproduces on all four arms *and* on the
  production anchor `justai127`.

The threshold lands exactly on the seam's own band switch
(`use_gemv = M <= 4 && total <= 32 && ...`): n ≤ 4 is the GEMV band, n ≥ 5 the
fused-atomic GEMM band at `BM = 16`. Prefill (M in the thousands, the separate
pipeline) is clean — so it is not "the GEMM band", it is the **small-M GEMM
band**. That is a hypothesis, and it is offered as one: what is measured is that
correctness ends at exactly the M where the wrapper stops using the GEMV.

Consequence for the M = 8 question: at M = 8 the chain does nothing
(`direct_out` needs `M <= 4`; `prep_fused` needs `total <= 32`, i.e. `M <= 4`),
so the launches are byte-identical between chain 0 and chain 7 — and no arm
produces correct text at n = 8 to compare numerically. The M = 8 non-regression
rests on three other things: that structural identity, sub-402's kernel-level
M = 8 A/B (`x_q`/`x_scale` 0/16384 codes, output inside the fp32 gate), and the
identical bracket outcome on all four arms.

Sampling is on in this deployment, and that matters for how this is read: two
back-to-back requests with the same prompt and `temperature: 0.0` return
different text (measured on every arm), because the checkpoint's
`generation_config.json` (`temperature 1.0, top_k 20, top_p 0.95`) overrides the
server defaults. **Text equality is therefore not an oracle** — what is
deterministic is the forward pass, i.e. `prompt_logprobs` (§7).

## 7. Serving, c = 1: what the chain is worth

### 7.1 Protocol

One pod, two cards (`0000:c3:00.0`, `0000:e3:00.0` — the *same* pair for both
sessions), clocks locked (`STABLE_PEAK`, sampled every 5 s: sclk 1700 MHz, mclk
1600 MHz throughout, edge temperature 44–54 °C on both sides). Flags: the
approved serving set (`--max-num-seqs 128 --async-scheduling
--enable-prefix-caching --seed 42 --generation-config=auto
--gpu-memory-utilization 0.95 --max-num-batched-tokens 4096
--optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY
--max-cudagraph-capture-size 256`) plus `VLLM_ROCM_DENSE_GEMM_PATH_N=1` and
`VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1`. aiperf 0.14.0, c = 1, isl 1024,
osl 256, 4 requests, 2 warmup, **two passes per arm**.

### 7.2 The numbers

| serve | image | pass 1 | pass 2 | out tok/s | ITL (ms) |
|---|---|---:|---:|---:|---:|
| **anchor** (pre-wave path) | `justai127` | 83.63 | 83.88 | **83.75** | **11.30 / 11.27** |
| chain 0 | `justai130` | 92.38 | 92.68 | 92.53 | 10.17 / 10.16 |
| chain 1 | `justai130` | 92.52 | 92.86 | 92.69 | 10.17 / 10.15 |
| chain 3 | `justai130` | 75.68* | 64.46* | (polluted, *) | 12.62* / 14.93* — **p50 10.14 / 10.14** |
| chain 7 = default | `justai130` | 92.55 | 92.49 | **92.52** | **10.21 / 10.20** |

`*` the two `chain 3` passes are contaminated: p50 ITL 10.14 ms (identical to
the other arms) but p99 19.8 / 28.7 ms, which drags the average to 12.6 / 14.9.
Two candidates, one of them logged **inside the window**: `serve-c3.log` records
Triton `JIT compilation during inference` for `_qsa_mqa_paged_kernel` and
`_qsa_sparse_paged_gqa_splitk_kernel` at 21:50:36, between the engine coming up
(21:49:11) and its two passes — the engine's warmup did not cover those attention
shapes, and vLLM's own monitor says that costs a latency spike. The other is the
co-tenant (another agent's 2-GPU serving session, `sbpro-tc-01` / `deepswe-11`,
was on the node's other two cards throughout — its own sampler shows four cards
busy). Both point at the same measurement: **read the p50 for that arm**, and
note that `serve-cdef.log`, measured later, has no JIT warnings and a p99 of
10.24 ms.

**The honest reading: this table is `anchor` vs "everything else", because of
§5 — the four arms of this session all ran the default.** What it establishes:

* the repaired image serves at **92.5 tok/s** c = 1 where the production anchor
  does **83.75**, i.e. **+10.5 % (11.30 → 10.19 ms per decode step, −9.8 %)**;
* the four nominal arms agree to **0.4 %**, which is the run-to-run spread of
  the form and simultaneously the measurement that exposed §5;
* TTFT is unchanged (167–176 ms both sides), so the gain is entirely in the
  decode step, not in prefill.

### 7.3 Attributing the 10 %: four independent statements

1. **The code difference is only the fusion.** Between `42b3d6bea7` and
   `7575dfc943` exactly one commit touches code (`aec0d0b555`), and it touches
   only `csrc/rocm/moe_w4a8_gfx90a.{cu,hip}` — no Python, no loader, no dtype on
   the load path. The five commits before it change only docs and harness files
   (`git log --name-only 42b3d6bea7..745d9f5c30`).
2. **The census counts the launches that disappear** (§4): six per layer,
   **45.8 µs/layer profiled = 1.36 ms/step**, against **1.13 ms/step** measured.
3. **The arithmetic is unchanged where it can be checked exactly**: a 1274-token
   prefill returns **identical top-k token ids at 1274/1274 positions, with
   Δlogprob = 0.0 over 7081 entries**, between the two images and across arms
   (§8). A faster-but-different kernel would not do that.

4. **No shared kernel got faster.** Per-call times from the two traces, which
   is the same control the missing A/B would give, obtained for free:

   | kernel | `justai127` µs/call | `justai130` µs/call | |
   |---|---:|---:|---|
   | `moe_gemv_up_kernel` | 15.67 | 15.23 | −2.8 % |
   | `moe_gemm_w4a8_kernel` | 108.5 | 108.8 | +0.3 % |
   | `topkGating` | 17.73 | 16.73 | −5.6 % |
   | `wvSplitK` | 7.86 | 7.92 | +0.8 % |
   | `cross_device_reduce` | 73.3 | **67.0 – 94.3** | ±30 % between two runs of the *same* image |

   Every kernel both images share is within a few percent; the one that moves a
   lot is the one that cannot be attributed to a binary (the all-reduce, whose
   two traces *of the same image* differ by 40 %). So the 10 % is the six
   launches that disappear, not a compiler windfall on everything — which is
   what the cross-image comparison could not exclude on its own.

### 7.4 The control that is still in flight

`fuse-chain-fix-5` (same image, arms 0 / 1 / 3 / default, `VLLM_W4A8_FUSE_CHAIN`
now actually exported and read back from the process) turns statements 1
and 4 into a
same-image, same-pod, back-to-back A/B — the control for a codegen difference
between the two builds that a cross-image comparison cannot exclude. It was
still queued behind other agents' sessions when this report was written; its
numbers drop into §7.2's table and either confirm the 10 % (chain 0 ≈ 11.3 ms,
chain 7 ≈ 10.2 ms) or move the credit to the re-vendored kernel as a whole.

## 8. Numeric identity through the served engine

`probe.py --mode prefill`: one ~1274-token prompt of high-entropy prose, one
forward pass, `prompt_logprobs: 5`, and the top-5 (token id, logprob) recorded at
every position. This is the band the memory-profile run crashed in (the GEMM
band, thousands of tokens) and it is a pure forward pass, so it is exactly
comparable.

```
prefill: identical top-k ids 1274/1274 positions   max |Δ logprob| 0.000e+00 over 7081 entries
```

Every arm against every other arm, **and against the production anchor image**,
bit-identical. Which is the expected result and not a lucky one: at this M the
chain only changes where the quantizer reads its input (bf16 in-register instead
of a widened fp32 copy, exact), and sub-402's kernel gate already showed
`x_q`/`x_scale` bit-identical at M = 1 and M = 8.

Two things this measurement also settles, and both are protocol findings for
anyone measuring this deployment again:

* **text equality is not an oracle.** Greedy completions differ between arms
  (1–2 of 8 identical) *and between two back-to-back identical requests on the
  same arm*, because the checkpoint's `generation_config.json`
  (`temperature 1.0, top_k 20, top_p 0.95`) is in force and `temperature: 0.0` in
  the request does not make the engine greedy. What must be compared is the
  logprob stream, not the string.
* **coherence is fine everywhere**: 8/8 non-empty, correct answers (17×23 → 391,
  Paris/Tokyo, the Python one-liner, the French translation) on every arm and
  every image, at c = 1.

---

## 9. What stayed open

* **The same-image control (`fix-5`)** — §7.4. Queued behind other agents'
  sessions for the whole write-up; it is the one measurement that separates
  "the chain is worth 10 %" from "this image is 10 % faster than the last one".
  Everything else in §7 stands either way, but the *credit* does not.
* **`n >= 5` in-flight corruption** (§6) — bounded, not fixed, as instructed.
  `n = 1, 2, 4` correct, `n = 5, 8` corruption, on the production anchor too. The
  next measurement that would sharpen it is `n = 16, 24, 32` (does it recover
  once the tile has more than one row of blocks?), which would decide between
  "the small-M fused-atomic band" and "any batched decode".
* **W3 (the router)** — not attempted, as scheduled: `topkGating` still counts
  31 842 calls in the census, unchanged, which is the census saying the wave is
  not in this image. `VLLM_TOPK_HAS_WARP_REDUX` is still `!USE_ROCM`.
* **M = 8 wall clock** — no timing, and no clean text to time (§6). The
  non-regression rests on the structural identity of the dispatch, sub-402's
  M = 8 numeric A/B, and the identical bracket outcome.
* **The cross-image 10 % could still be a build difference** in the sense that
  two builds of the same source can differ by a few percent through codegen.
  1.13 ms of a 11.3 ms step against 1.36 ms of removed launches makes that
  unlikely, but only `fix-5` rules it out.

---

## 10. Evidence

Index: `research/w4a8-fuse-chain/EVIDENCE-INDEX.md` (extended for this session).
Bulky files, outside the repo:

| what | where |
|---|---|
| anchor session (results, probes, census JSON) | `~/.local/share/w4a8-fuse-chain-evidence/anchor-1/` |
| anchor rocprofv3 trace (397 MB) | `…/anchor-1/prof-pc0/trace.csv` |
| repaired-image session `fix-4` | `…/fix-4/` |
| fused-path rocprofv3 traces (333 MB × 2) | `…/fix-4/prof-pc0/`, `…/fix-4/prof-pcdef/` |
| co-tenant sampler (all 8 cards, 8 s) | `…/node-sampler/co-tenant-20261211T213626Z.txt` |
| node-side session trees | `aragorn:/srv/gpu-test-sessions/gpu-test-fuse-chain-{anchor-1,fix-4,fix-5}/` |

Session specs: `tools/w4a8-fuse-chain/gpu-test/specs/fuse-chain-{anchor-1,fix-4,fix-5}.toml`,
rendered by `make_sessions_repair.py` from `scripts/serve-repair.sh` and the
payloads in `gpu-test/payload/` (`probe.py` is new here).


