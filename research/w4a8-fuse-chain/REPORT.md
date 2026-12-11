# The W4A8 decode chain (W1 casts, W2 scheduling, W3 router): what shipped, what it returned

Relevé de faits. Branch `w4a8-fuse-chain-v1` (base `745d9f5c30`); kernel branch
`w4a8-moe-gfx90a` `fuse-chain-v1` (base `6ba26cea16`); images
`v0.31.1rc0-aec0d0b555-justai128` (`sha256:40c8fa3f…`, the first build) and
`v0.31.1rc0-0abf3aef31-justai129` (`sha256:d7ed20a7…`, with the fence fix of
§4.3). Qwen4-35B-A3B-W4A8, TP=2 on 2×MI210. The investigation this follows is
`vllm-w4a8-fuse-casts/research/w4a8-fuse-casts/REPORT.md` — every cost quoted
below and not measured here names its section there.

---

## 1. Verdict, first

| wave | what it removes | costed (sub-400) | measured | verdict |
|---|---|---|---|---|
| **W1a** (bf16 input) | the per-layer `x32.copy_(x)` widening | 127 µs/step | **`x_q` and `x_scale` BIT-IDENTICAL** to the fp32 arm at M=1 and M=8, on the same x | **verified exact** |
| **W1b** (bf16 output) | the per-layer `out.copy_(out_f32)` | 124 µs/step | **0/2048 elements differ** from `bf16(fp32 arm)` at M=1 after two real bugs the gate caught (§4.3) | **verified: bit-identical to the fp32 arm's bf16 rounding** |
| **W2** (fused prep) | memset+hist+schedule+scatter+act_quant+memset → 1 launch | 510 µs/step | schedule gate `ragged valid=yes` at M=1 (nblocks=8) and M=8 (55); x_q/x_scale exact; M=8 output within the fp32 gate | **numerically clean** |
| **W3** (router) | one generic `topkGating` per layer | 280 µs/step | not implemented — §6 gives the mechanism and why | **not attempted** |
| **serving tok/s** | — | 89.6 → 91.7 → 97.5 → 100.3 | **no number**: the engine never became healthy in the serving session (arm 0 included) — see §5.1 | **blocked** |

The honest headline: **W1 and W2 are implemented and arithmetically verified
(the gate found two real bugs in W1b before it did), W3 is not implemented, and
the end-to-end number is missing because the image does not load the
checkpoint.** No serving claim is made in this report.

---

## 2. What was changed, and why it is (supposed to be) arithmetically inert

The decode step is dispatch-bound: 1 696 launches at 6.58 µs
(`REPORT.md` §3.1). At the decode band the W4A8 seam spends **ten** launches per
layer on a few KiB of work, of which two are dtype casts and four exist to sort
eight tokens across 256 experts. Each wave deletes launches.

### 2.1 W1 — the kernels take the caller's dtype (`VLLM_W4A8_FUSE_CHAIN` bit 0)

* **in:** the quantizer is templated on the input dtype (`moe_quant_row<XT>`,
  one 16-byte chunk per load — `float4` for fp32, `uint4` = 8 bf16 widened by
  `__bfloat162float`). Widening bf16→fp32 is **exact**, so the row maximum,
  `s = m/127` and every `moe_q8()` compute the same numbers. `x32` and its
  `copy_` disappear.
* **out:** `moe_gemv_down_out_kernel` keeps the fp32 atomics verbatim and adds
  an arrival counter; the last arriving block rounds the whole `[M, K]` tile to
  bf16 and resets the counter, so the row is still summed in fp32 and rounded
  **once**. `out.copy_(out_f32)` disappears. fp16 callers and the GEMM band
  keep the old path (nothing at M ≥ 8 changes shape).

### 2.2 W2 — one prep launch (`bit 1`)

`moe_prep_decode_kernel` replaces, at the decode band only (`E ≤ 256`,
`total ≤ 32`), six launches: counts memset, hist, schedule, scatter, act_quant,
and the fp32-accumulator memset. Block 0 is an align that sorts nothing — at
`total ≤ 32` a slot's position is `offsets[expert] + its rank among the earlier
slots of that expert` — and blocks 1..M quantize while every block zeroes the
accumulator and the counter. Same artifacts (offsets, `sorted_token_ids` /
`inv_slot`, block table, `num_blocks`); only the *intra-expert order* of the
compact rows may differ, and the output is order-invariant. The GEMM band keeps
`memset + hist + schedule + scatter` verbatim, so **M=8 cannot regress by
construction**.

### 2.3 The switch

`VLLM_W4A8_FUSE_CHAIN`, read once in the wrapper, default **7** (the whole
chain), `0` restores the pre-wave path verbatim — the same mechanism as
`VLLM_ROCM_DENSE_GEMM_PATH_N` in this tree. It is what makes one image the whole
A/B: the arms differ by one environment variable.

---

## 3. How it was verified

`tools/w4a8-fuse-chain/gpu-test/` (Kueue `gpu-test`, clocks locked):

* **kernel gate** (1 GPU): rebuild the vendored `.hip` with the image's own
  hipcc; run the campaign's external fp64 reference on the fp32 arm; then the
  **exact A/B** — the fp32 pipeline runs first on the *same* x (rounded to bf16
  once) and the arms are diffed: `x_q`/`x_scale` **bitwise**, `out` in bf16 ulps.
* **serving arms** (2 GPUs): one serve per arm (`0`, `1`, `3`, default-unset),
  greedy battery + aiperf F1 (c=1, isl 1024, osl 256, rc=4, warmup 2), then a
  profiled serve per side for the census.

The census scripts and the extractor are in `gpu-test/payload/`; the specs are
rendered by `make_sessions.py`.

---

## 4. Kernel gates (session `fuse-chain-kernel-6`, complete, rc=0)

### 4.1 W1a — exact, twice

```
ab-casts x_q/x_scale vs fp32-cast arm: 0/2048  codes differ, 0/1 scales differ   (M=1)
ab-casts x_q/x_scale vs fp32-cast arm: 0/16384 codes differ, 0/8 scales differ   (M=8)
```

Bit-identical int8 codes and fp32 scales, at both bands, on the same input — the
statement the cast fusion had to survive, and it does.

### 4.2 W2 — the schedule and the M=8 control

```
M=1: schedule: ragged valid=yes (nblocks dev=8,  BM=16)   output max abs diff 3.9e-03  (gate 1e-2*rms = 90)
M=8: schedule: ragged valid=yes (nblocks dev=55, BM=16)   output max abs diff 1.2e-02  (gate 1e-2*rms = 89)
M=8 bf16-in arm: ab-casts out vs fp32-cast arm: max abs diff 3.9e-03
```

The schedule gate is the harness's own: `sorted_token_ids` a permutation of
`[0,total)`, `inv_slot` its inverse, the block→expert table **exactly** the
reference table, `nblocks == Σ ceil(count/BM)`. The lean align passes it, which
is what "the same artifacts" means operationally.

### 4.3 W1b — the gate caught a real bug, and it is the reason to run one

```
ab-casts bf16 out vs bf16(fp32-cast arm): 1792/2048 elements differ, 1792 beyond 1 bf16 ulp
output: max abs diff 3.1e+04  (gate 4e-2*rms = 362)   max rel diff 1.0
```

87.5 % of the row was wrong while `x_q`/`x_scale` were exact, i.e. the fault was
in the epilogue and nowhere else. Root cause, read back from the source: the
arrival vote was fenced with `__threadfence()` **only**, and the epilogue's
atomics are issued by the `s == 0` lane of each group — so thread 0 could
announce "this block is done" while its own block's other lanes still had an
atomic in flight, and the last block rounded a partially accumulated row. The
fix is one `__syncthreads()` before the fence (the canonical
threadFenceReduction order), committed in the kernel repo and re-vendored
(`e1c4105e…`, image `justai129`).

The barrier fix changed **nothing** — session `fuse-chain-kernel-9` reproduced
`1792/2048` exactly, and that determinism is the finding: a race would have
moved. The extent was wrong, not the ordering:

```
  const int n4 = (M * K) >> 2;    // K is the CONTRACTION (I = 256) here
  const int n4 = (M * N) >> 2;    // N is the OUTPUT width (2048)
```

In the down GEMV `K = I` and `N = hidden`, so `M*K` converted **256 of 2048**
values and left the other seven eighths at their memset — which is exactly the
256-correct / 1792-wrong split, and why `max rel diff` was exactly 1.0.

After that fix (session `fuse-chain-kernel-12`):

```
ab-casts x_q/x_scale vs fp32-cast arm: 0/2048 codes differ, 0/1 scales differ
ab-casts bf16 out vs bf16(fp32-cast arm): 0/2048 elements differ, 0 beyond 1 bf16 ulp
output: max abs diff 6.35e+01  (gate 4e-2*rms = 3.62e+02)
```

The fused epilogue is **bit-identical to rounding the fp32 arm's accumulator**,
i.e. the cast is deleted and the single fp32 rounding is preserved — the claim
the wave was supposed to make, now measured. Two failures it took to get there
(an unneeded barrier, added and kept because the ordering argument holds, and
the extent bug) are the argument for running the gate at all.

### 4.4 Per-layer graph timing (harness, expert path only)

```
fp32 arm       GRAPH reps=300  ms_per_call=0.0277
bf16/prep arm  GRAPH reps=300  ms_per_call=0.0269
```

−0.8 µs/layer, i.e. the *harness* can only show the quantizer's dtype and the
lean align: the two torch casts this wave deletes do not exist in the harness
(it never had them). **The serving gain of W1 is therefore not measurable in the
standalone harness at all** — only in a served arm, which is what §5 was for.

---

## 5. Serving arms — no measurement

### 5.1 What happened

Session `fuse-chain-serve-7` started every arm and **none became healthy**:

```
=== vllm serve tag=arm0  VLLM_W4A8_FUSE_CHAIN=0 ===      SERVE_HEALTH_OK=0
=== vllm serve tag=arm1  VLLM_W4A8_FUSE_CHAIN=1 ===      SERVE_HEALTH_OK=0
=== vllm serve tag=arm3  VLLM_W4A8_FUSE_CHAIN=3 ===      SERVE_HEALTH_OK=0
=== vllm serve tag=armdef VLLM_W4A8_FUSE_CHAIN=unset ===  SERVE_HEALTH_OK=0
```

Root cause, from `serve-arm0.log` (the switch-OFF arm, i.e. not the fused path):

```
(Worker_TP1) RuntimeError: The size of tensor a (2048) must match the size of
              tensor b (8388608) at non-singleton dimension 1
(Worker_TP0) ... same
RuntimeError: Engine core initialization failed.
```

So the failure is at **engine/weight init**, not in the fused path, and it fires
with the chain disabled as well. It is therefore either (a) a defect in my
image's base (my base `745d9f5c30` is three docs commits past the campaign's
`justai127`, which served this checkpoint), or (b) something my two commits
change in the load path. Distinguishing them is a bisect, not an argument: the
next step is to serve the same checkpoint on `justai127` and on this image with
`VLLM_W4A8_FUSE_CHAIN=0` and compare — one 10-minute session, because the
identity gate inside the image (op schema, V5 layout numel, model
registrations, `serve`-time imports) passed.

**No tok/s number, no census, no c=1 comparison is reported from this session.**

---

## 6. W3 (the router): not implemented, and the mechanism it needs

The router row is real — 40.2 calls/step, 17.2 µs profiled each, 557 µs/step
(`REPORT.md` §3.1) — and the cost is not what the kernel computes. Read from the
source, not assumed: `csrc/moe/topk_softmax_kernels.cu:277` defines
`VLLM_TOPK_HAS_WARP_REDUX` **only** for `__CUDA_ARCH__ >= 800 && !USE_ROCM`, and
the fast `selectTopkFullWarp` path (`:290-355`) is gated on it. On gfx90a the
kernel therefore runs the generic 8-round butterfly selection over
`THREADS_PER_ROW = 32` lanes (5 shuffles × 3 values per round plus the
`-10000` clear) — 4× the cheapest kernel in the trace.

So W3 is not a rewrite: it is **the CUDA path made portable**. `redux.sync` does
not exist on AMD, but the algorithm only needs a max and a min over the row's
lanes, which `__shfl_xor` does in 5 steps (the same spelling already used two
files over). Concretely: drop the `!USE_ROCM` from the macro, guard the two
`__reduce_*_sync` calls with a shuffle implementation, and let the launcher set
`FULL_WARP_SELECT` for full-warp rows without a bias — exactly the decode shape
(`<8,256,4,16,64,int,bf16,…>`).

Not attempted here: it is outside the MoE seam (shared with every other MoE
model), it needs its own numeric gate against `fused_topk`'s tie-breaking, and
the session budget went to W1+W2 measured. The estimation risk is also real —
sub-400 itself could not attribute the 17.2 µs to work (`REPORT.md` §3.3, §7),
so +2.8 tok/s is an extrapolation from a number whose cause is unproven.

---

## 7. Claims checked, and what stayed open

Checked against sources / measurements:

* `x_q`, `x_scale` bit-identical between the bf16 and fp32 arms, M=1 and M=8 —
  §4.1, from the session logs (`verify.*.log`, `session.log`).
* the lean align's artifacts pass the harness's exact schedule gate at M=1 and
  M=8 — §4.2.
* `VLLM_W4A8_FUSE_CHAIN` is the only difference between the arms: the wrapper
  reads it once (`csrc/rocm/moe_w4a8_gfx90a.cu`), default 7, `0` = pre-wave.
* the image's own gates passed: vendored sha256, W1/W2 kernels vendored **and**
  dispatched, the switch's default, op schema, V5 numel, model registrations
  (`tools/w4a8-fuse-chain/evidence-0abf3aef31/build-*.log`).
* B300 line of the chain: **not measured** (no engine).

Open:

* W1b after the fence fix (§4.3) — re-verification session submitted, log
  pending;
* the serving arms and the census (§5.1) — blocked on the engine-init failure;
* M=8 wall clock: the non-regression argument is structural (identical dispatch,
  only the quantizer's input dtype moves) plus the M=8 numeric A/B; no separate
  M=8 timing was taken;
* the triad-build per-stage graph timings printed nothing (the `-DMOE_PLUMB_FUSED=0`
  arm produced no `GRAPH reps` line) — a harness gap to fix before W2's launch
  delta is quoted as a measurement rather than an inference.

---

## 8. Evidence

Index: `research/w4a8-fuse-chain/EVIDENCE-INDEX.md`. Locally:
`~/.local/share/w4a8-fuse-chain-evidence/kernel-6/` (the complete kernel gate:
session + per-arm logs + dumps). On the node:
`/srv/gpu-test-sessions/gpu-test-fuse-chain-{kernel-6,kernel-9,serve-7}/`.
Bulky: the profiled serves' rocprofv3 traces, regenerable from the specs.
